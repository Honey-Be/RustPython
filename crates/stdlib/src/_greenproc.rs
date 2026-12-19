// Experimental (fip-beam research): BEAM-style green processes on generators.
//
// A process is a generator. It talks to the runtime by yielding commands:
//   msg = yield recv()            -- wait for the next message
//   yield send(pid, msg)          -- send; suspends the sender while the mailbox is full (backpressure)
//   pid = yield spawn(f, *args)   -- start f(*args) (a generator function) as a new process
//   me  = yield self_()           -- own pid
//   p   = yield async_(f, *args)  -- start f(*args) as a process; p (a Promise) settles with its result
//   v   = yield await_(p)         -- wait for promise p (a rejection is raised here)
//   yield resolve(p, v) / yield reject(p, exc)
//   yield reply(p, v)             -- resolve and give p up (its local names are unbound)
//   yield become(f, *args)        -- tail call: the process continues as f(*args) in constant space
//   box = iso(v); v = box.take()  -- an isolated value as a capability: moving `box` is O(1)
// Returning ends the process. run(main, *args) starts main as process 0 on `workers` OS threads and
// returns (main's return value, stats) when main returns (or when no process can run any more).
//
// Spawn arguments and promise values follow the message rules below. Awaiting a promise copies its
// value unless the awaiter holds the last reference to the promise, which then gives its value up
// (a destructive read, as in functional-but-in-place updates); a JS promise instead hands every awaiter the same object.
// Messages are isolated: `send_mode="auto"` moves a message whose mutable containers are referenced
// only from inside the message (reference count 1, checked at send) and deep-copies it otherwise;
// "copy" always deep-copies (BEAM), "move" raises on a shared message, "share" passes the reference.
// With the `fipbeam` feature (mimalloc fork) each process allocates in its own heap taken from a
// per-worker pool; on death the heap's live blocks (messages it sent, ...) move to the worker heap
// and the empty heap returns to the pool. A process that holds a heap is bound to its worker until it
// dies; others run on the worker that woke them (runnext) and idle workers steal them.

pub(crate) use _greenproc::module_def;

#[pymodule]
mod _greenproc {
    use alloc::collections::VecDeque;
    use alloc::sync::Arc;
    use core::sync::atomic::{
        AtomicBool, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release, SeqCst},
    };
    use core::time::Duration;
    use parking_lot::{Condvar, Mutex, RwLock};
    use rustpython_fipbeam as fb;
    use std::time::Instant;

    use crate::vm::{
        AsObject, Py, PyObject, PyObjectRef, PyPayload, PyRef, PyResult, VirtualMachine,
        builtins::{
            PyBaseException, PyBaseExceptionRef, PyBoundMethod, PyBytes, PyComplex, PyDict,
            PyFloat, PyFrozenSet, PyFunction, PyGenerator, PyInt, PyList, PyNone, PyStr, PyTuple,
            PyTupleRef, PyType,
        },
        common::lock::PyMutex,
        frame::FrameObjectRef,
        function::{FuncArgs, PosArgs},
        object::{Traverse, TraverseFn},
        protocol::PyIterReturn,
        types::{Constructor, DefaultConstructor},
    };

    const RECV: u8 = 0;
    const SEND: u8 = 1;
    const SPAWN: u8 = 2;
    const SELF: u8 = 3;
    const AWAIT: u8 = 4;
    const RESOLVE: u8 = 5;
    const REJECT: u8 = 6;
    const ASYNC: u8 = 7;
    const REPLY: u8 = 8;
    const BECOME: u8 = 9;
    const UNBOUND: usize = usize::MAX;
    const SPIN: u32 = 2048;

    fn cmd(vm: &VirtualMachine, tag: u8, mut rest: Vec<PyObjectRef>) -> PyTupleRef {
        rest.insert(0, vm.ctx.new_int(tag).into());
        vm.ctx.new_tuple(rest)
    }

    /// Command: wait for the next message (`msg = yield recv()`).
    #[pyfunction]
    fn recv(vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, RECV, vec![])
    }

    /// Command: send `msg` to process `pid` (`yield send(pid, msg)`).
    #[pyfunction]
    fn send(pid: usize, msg: PyObjectRef, vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, SEND, vec![vm.ctx.new_int(pid).into(), msg])
    }

    /// Command: start `func(*args)` as a process (`pid = yield spawn(func, *args)`).
    #[pyfunction]
    fn spawn(func: PyObjectRef, args: PosArgs, vm: &VirtualMachine) -> PyTupleRef {
        let args = vm.ctx.new_tuple(args.into_vec());
        cmd(vm, SPAWN, vec![func, args.into()])
    }

    /// Command: own pid (`pid = yield self_()`).
    #[pyfunction]
    fn self_(vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, SELF, vec![])
    }

    /// Command: wait until promise `p` settles (`v = yield await_(p)`); a rejection is raised.
    #[pyfunction]
    fn await_(p: PyRef<PyPromise>, vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, AWAIT, vec![p.into()])
    }

    /// Command: fulfil promise `p` with `v` (`yield resolve(p, v)`); `v` is sent like a message.
    /// Settling a promise that is already settled does nothing.
    #[pyfunction]
    fn resolve(p: PyRef<PyPromise>, v: PyObjectRef, vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, RESOLVE, vec![p.into(), v])
    }

    /// Command: fulfil promise `p` with `v` and give `p` up (`yield reply(p, v)`): the caller's local
    /// names for `p` are unbound, so that an awaiter can hold the last reference and take `v`
    /// without a copy. For a server answering a request that carried `p`.
    #[pyfunction]
    fn reply(p: PyRef<PyPromise>, v: PyObjectRef, vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, REPLY, vec![p.into(), v])
    }

    /// Command: tail call (`yield become(func, *args)`): the process continues as `func(*args)` and its
    /// current generator (with every generator it delegates to) is dropped, as in an Erlang
    /// `loop(State)` tail call. The arguments stay in the process (no isolation check). A promise that the process
    /// settles on exit (`async_`) is settled by the new generator's return value.
    ///
    /// In a coroutine, `return await become(func, *args)` is the same tail call (fip-beam B6-5):
    /// when `func` is the coroutine's own function and nothing else can tell, its frame restarts
    /// with the new arguments in place, so an `async def` state machine runs in constant space;
    /// otherwise it awaits `func(*args)`.
    #[pyfunction(name = "become")]
    fn become_(func: PyObjectRef, args: PosArgs, _vm: &VirtualMachine) -> PyBecome {
        crate::vm::scaling::BECOME_PARTS.get_or_init(|| become_parts);
        PyBecome {
            func,
            args: args.into_vec(),
        }
    }

    fn become_parts(obj: &PyObject) -> Option<(PyObjectRef, Vec<PyObjectRef>)> {
        obj.downcast_ref::<PyBecome>()
            .map(|b| (b.func.clone(), b.args.clone()))
    }

    /// What `become(func, *args)` returns: a command for `yield` in a process, an awaitable
    /// in a coroutine.
    #[pyattr]
    #[pyclass(name = "Become", module = "_greenproc", traverse)]
    #[derive(Debug, PyPayload)]
    struct PyBecome {
        func: PyObjectRef,
        args: Vec<PyObjectRef>,
    }

    #[pyclass]
    impl PyBecome {
        /// The plain await, used where the frame cannot restart in place: `func(*args)`.
        #[pymethod]
        fn __await__(zelf: &Py<Self>, vm: &VirtualMachine) -> PyResult {
            let awaitable = zelf.func.call(zelf.args.clone(), vm)?;
            vm.call_method(&awaitable, "__await__", ())
        }
    }

    /// Command: reject promise `p` with exception `exc` (`yield reject(p, exc)`).
    #[pyfunction]
    fn reject(p: PyRef<PyPromise>, exc: PyBaseExceptionRef, vm: &VirtualMachine) -> PyTupleRef {
        cmd(vm, REJECT, vec![p.into(), exc.into()])
    }

    /// Command: start `func(*args)` as a process and return a promise of its return value
    /// (`p = yield async_(func, *args)`); an uncaught exception rejects the promise.
    #[pyfunction]
    fn async_(func: PyObjectRef, args: PosArgs, vm: &VirtualMachine) -> PyTupleRef {
        let args = vm.ctx.new_tuple(args.into_vec());
        cmd(vm, ASYNC, vec![func, args.into()])
    }

    const PENDING: u8 = 0;
    const FULFILLED: u8 = 1;
    const REJECTED: u8 = 2;
    const TAKEN: u8 = 3;

    #[derive(Debug, Default)]
    struct PromiseCell {
        state: u8,
        value: Option<PyObjectRef>,
        waiters: Vec<usize>,
    }

    // SAFETY: `value` is the only object reference in the cell
    unsafe impl Traverse for PromiseCell {
        fn traverse(&self, traverse_fn: &mut TraverseFn<'_>) {
            self.value.traverse(traverse_fn);
        }
    }

    /// A one-shot cell (JS-style promise). Awaiting copies the value into the awaiting process,
    /// except that an awaiter holding the only reference to the promise takes the value itself
    /// (the promise is consumed and the awaiter's local names for it are unbound); immutable
    /// values are shared. The handle itself is shared freely between processes.
    #[pyattr]
    #[pyclass(name = "Promise", module = "_greenproc", traverse)]
    #[derive(Debug, Default, PyPayload)]
    struct PyPromise {
        cell: PyMutex<PromiseCell>,
    }

    impl DefaultConstructor for PyPromise {}

    #[pyclass(with(Constructor))]
    impl PyPromise {
        /// "pending", "fulfilled", "rejected" or "taken" (moved to an awaiter)
        #[pygetset]
        fn state(zelf: &Py<Self>) -> &'static str {
            let state = zelf.cell.lock().state;
            match state {
                PENDING => "pending",
                FULFILLED => "fulfilled",
                REJECTED => "rejected",
                _ => "taken",
            }
        }

        #[pymethod]
        fn __copy__(zelf: PyRef<Self>) -> PyRef<Self> {
            zelf
        }

        #[pymethod]
        fn __deepcopy__(zelf: PyRef<Self>, _memo: PyObjectRef) -> PyRef<Self> {
            zelf
        }
    }

    #[derive(Debug, Default)]
    struct IsoCell(Option<PyObjectRef>);

    // SAFETY: the content is the only object reference in an `Iso`
    unsafe impl Traverse for IsoCell {
        fn traverse(&self, traverse_fn: &mut TraverseFn<'_>) {
            self.0.traverse(traverse_fn);
        }
    }

    /// An isolated value carried as a capability (Pony's `iso`): `iso(v)` checks once that `v` is
    /// isolated, and from then on the content is reachable only through the `Iso`, whose `take()`
    /// hands it out and leaves the `Iso` empty. So an `Iso` with no other reference is unique in O(1):
    /// sending it (alone or inside a message) moves it without walking the content.
    #[pyattr]
    #[pyclass(name = "Iso", module = "_greenproc", traverse)]
    #[derive(Debug, Default, PyPayload)]
    struct PyIso {
        cell: PyMutex<IsoCell>,
    }

    #[pyclass]
    impl PyIso {
        /// The content; the `Iso` is empty afterwards.
        #[pymethod]
        fn take(zelf: &Py<Self>, vm: &VirtualMachine) -> PyResult {
            zelf.cell
                .lock()
                .0
                .take()
                .ok_or_else(|| vm.new_value_error("Iso is empty (its content was taken)"))
        }

        #[pygetset]
        fn empty(zelf: &Py<Self>) -> bool {
            zelf.cell.lock().0.is_none()
        }

        /// A copy is a new `Iso` around a deep copy of the content.
        #[pymethod]
        fn __deepcopy__(
            zelf: &Py<Self>,
            memo: PyObjectRef,
            vm: &VirtualMachine,
        ) -> PyResult<PyRef<Self>> {
            let v = zelf.cell.lock().0.clone();
            let v = match v {
                Some(v) => Some(
                    vm.import("copy", 0)?
                        .get_attr("deepcopy", vm)?
                        .call((v, memo), vm)?,
                ),
                None => None,
            };
            Ok(Self {
                cell: PyMutex::new(IsoCell(v)),
            }
            .into_ref(&vm.ctx))
        }
    }

    /// `iso(v)`: wrap `v` as an `Iso`. `v` must be isolated (its mutable containers referenced only
    /// from inside it; the argument itself is the one reference allowed to the root), otherwise
    /// ValueError. This is the one O(size) check; moving the `Iso` afterwards is O(1).
    #[pyfunction]
    fn iso(v: PyObjectRef, vm: &VirtualMachine) -> PyResult<PyRef<PyIso>> {
        if !is_isolated(&v, 1, 0, &mut LocalRefs::default()) {
            return Err(vm.new_value_error(
                "iso: value is not isolated (a mutable part is also referenced from outside it)",
            ));
        }
        Ok(PyIso {
            cell: PyMutex::new(IsoCell(Some(v))),
        }
        .into_ref(&vm.ctx))
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SendMode {
        Auto,
        Copy,
        Move,
        Share,
    }

    struct MBox {
        q: VecDeque<PyObjectRef>,
        cap: usize,
        waiters: VecDeque<usize>,
    }

    struct Body {
        r#gen: Option<PyRef<PyGenerator>>,
        resume: Option<PyObjectRef>,
        throw: Option<PyBaseExceptionRef>,
        want_recv: bool,
        pending: Option<(usize, PyObjectRef)>,
        /// awaited promise (the process waits until it settles)
        want_promise: Option<PyRef<PyPromise>>,
        /// promise settled by this process's return value or uncaught exception (`async_`)
        on_exit: Option<PyRef<PyPromise>>,
        heap: fb::Heap,
        alive: bool,
        /// execution slices run so far (`heap_after`)
        slices: u32,
    }

    struct Proc {
        mbox: Mutex<MBox>,
        body: Mutex<Body>,
        scheduled: AtomicBool,
        dirty: AtomicBool,
        home: AtomicUsize,
        mcount: AtomicUsize,
        /// The pid whose mailbox lists this process as a suspended sender (UNBOUND if none).
        /// A sender waits on one mailbox at a time, so this replaces a scan of the waiter list.
        waiting_on: AtomicUsize,
        /// end of its last slice, ns since `Sys::epoch` (0: never ran, or dead); `steal_hot`
        ran_at: AtomicU64,
        /// worker that ran its last slice (`place`)
        last_worker: AtomicUsize,
        /// worker whose message last woke it (`place="auto"`)
        woken_from: AtomicUsize,
        /// the generator's code object: processes running the same code cost alike
        kind: usize,
        /// running average of its slices in ns (0: never measured), for `steal_min`
        cost: AtomicU64,
    }

    struct RunQInner {
        next: Option<usize>,
        q: VecDeque<usize>,
    }
    impl RunQInner {
        fn len(&self) -> usize {
            self.q.len() + usize::from(self.next.is_some())
        }
    }
    struct RunQ {
        q: Mutex<RunQInner>,
        len: AtomicUsize,
        cv: Condvar,
    }

    #[derive(Default)]
    struct Stats {
        spawned: AtomicU64,
        sends: AtomicU64,
        moved: AtomicU64,
        copied: AtomicU64,
        shared: AtomicU64,
        unbound: AtomicU64,
        suspends: AtomicU64,
        slices: AtomicU64,
        heaps: AtomicU64,
        awaits: AtomicU64,
        becomes: AtomicU64,
        reused: AtomicU64,
        steals: AtomicU64,
        /// idle workers woken (condvar notify)
        wakes: AtomicU64,
        /// times a worker went to sleep on its condvar
        sleeps: AtomicU64,
        /// processes scheduled onto another worker's queue
        remote: AtomicU64,
        settled: AtomicU64,
        batched: AtomicU64,
        pushes: AtomicU64,
    }

    struct Sys {
        procs: RwLock<Vec<Arc<Proc>>>,
        queues: Vec<RunQ>,
        sleeping: Vec<AtomicBool>,
        /// in `idle`: spinning or asleep, with nothing to run
        idle: Vec<AtomicBool>,
        workers: usize,
        budget: u32,
        mailbox: usize,
        mode: SendMode,
        heaps: bool,
        /// own heap only from this many slices on (`heap_after`)
        heap_after: u32,
        /// do not steal a process that ran less than this many ns ago (its cache is still warm
        /// on the worker it ran on); 0 disables (`steal_hot`, given in µs)
        steal_hot: u64,
        epoch: Instant,
        /// where a woken unbound process runs: 0 the waker's worker (runnext), 1 the worker it
        /// last ran on, 2 auto: the waker's worker if the same worker woke it last time too
        /// (a conversation), else the worker it last ran on (many senders, one receiver)
        place: u8,
        /// a worker steals from, or wakes an idle worker for, a run queue only this long
        spread: usize,
        /// steal (or wake an idle worker for) a process only if its slices are expected to
        /// take at least this many ns: moving a short one costs more than running it here
        steal_min: u64,
        /// `steal_min` compares the cost per message instead of per slice
        steal_per_msg: bool,
        kind_cost: Box<[AtomicU64]>,
        /// ns each worker spent running slices (measured with `steal_min` only)
        busy: Box<[AtomicU64]>,
        /// give the heap back (and become unbound) whenever the process waits for a message
        release_on_wait: bool,
        /// unbind the sender's locals that name a moved message (`unbind=True`)
        unbind: bool,
        /// `become` to the running function reuses its generator and frame
        reuse: bool,
        batch: bool,
        done: AtomicBool,
        deadlock: AtomicBool,
        active: AtomicUsize,
        result: Mutex<Option<PyObjectRef>>,
        error: Mutex<Option<PyBaseExceptionRef>>,
        deepcopy: PyObjectRef,
        stats: Stats,
    }

    std::thread_local! {
        static CUR_WORKER: core::cell::Cell<usize> = const { core::cell::Cell::new(UNBOUND) };
        static POOL: core::cell::RefCell<Vec<fb::Heap>> = const { core::cell::RefCell::new(Vec::new()) };
        static WORKER_HEAP: core::cell::Cell<fb::Heap> = const { core::cell::Cell::new(fb::Heap::NULL) };
        /// messages this thread delivered or received, and processes it spawned (`steal_per="message"`)
        static MSGS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    }
    fn count_msg() {
        MSGS.with(|c| c.set(c.get() + 1));
    }
    fn cur_worker() -> usize {
        CUR_WORKER.with(core::cell::Cell::get)
    }

    impl Sys {
        fn proc(&self, pid: usize) -> Option<Arc<Proc>> {
            self.procs.read().get(pid).cloned()
        }

        fn new_proc(&self, r#gen: PyRef<PyGenerator>) -> usize {
            let kind = r#gen.as_coro().code().as_object() as *const PyObject as usize;
            let p = Arc::new(Proc {
                mbox: Mutex::new(MBox {
                    q: VecDeque::with_capacity(self.mailbox),
                    cap: self.mailbox,
                    waiters: VecDeque::new(),
                }),
                body: Mutex::new(Body {
                    r#gen: Some(r#gen),
                    resume: None,
                    throw: None,
                    want_recv: false,
                    pending: None,
                    want_promise: None,
                    on_exit: None,
                    heap: fb::Heap::NULL,
                    alive: true,
                    slices: 0,
                }),
                scheduled: AtomicBool::new(false),
                dirty: AtomicBool::new(false),
                home: AtomicUsize::new(UNBOUND),
                mcount: AtomicUsize::new(0),
                waiting_on: AtomicUsize::new(UNBOUND),
                ran_at: AtomicU64::new(0),
                last_worker: AtomicUsize::new(UNBOUND),
                woken_from: AtomicUsize::new(UNBOUND),
                kind,
                cost: AtomicU64::new(0),
            });
            let mut procs = self.procs.write();
            procs.push(p);
            self.stats.spawned.fetch_add(1, Relaxed);
            count_msg(); // handing work to a new process is communication too
            procs.len() - 1
        }

        fn schedule(&self, pid: usize, p: &Proc) {
            p.dirty.store(true, SeqCst);
            if p.scheduled.swap(true, SeqCst) {
                return;
            }
            let home = p.home.load(Acquire);
            let me = cur_worker();
            let (w, local) = if home != UNBOUND {
                (home, home == me)
            } else if me != UNBOUND {
                let last = p.last_worker.load(Relaxed);
                let w = match self.place {
                    _ if last == UNBOUND => me,
                    1 => last,
                    2 => {
                        if p.woken_from.swap(me, Relaxed) == me {
                            me
                        } else {
                            last
                        }
                    }
                    // the worker it last ran on, unless that one is busy and another is idle
                    // and the process is worth moving (Linux's wake-up idle-sibling search)
                    3 => {
                        if self.idle[last].load(Relaxed) || self.too_cheap(p) {
                            last
                        } else {
                            (0..self.workers)
                                .find(|&o| self.idle[o].load(Relaxed))
                                .unwrap_or(last)
                        }
                    }
                    _ => me,
                };
                (w, w == me)
            } else {
                (pid % self.workers, false)
            };
            let rq = &self.queues[w];
            let qlen = {
                let mut q = rq.q.lock();
                if local && home == UNBOUND {
                    // runnext: run the woken process next on this worker; the previous one goes to the back
                    if let Some(old) = q.next.replace(pid) {
                        q.q.push_back(old);
                    }
                } else {
                    q.q.push_back(pid);
                }
                rq.len.store(q.len(), Release);
                q.q.len()
            };
            if !local {
                self.stats.remote.fetch_add(1, Relaxed);
                if self.sleeping[w].load(SeqCst) {
                    self.stats.wakes.fetch_add(1, Relaxed);
                    rq.cv.notify_one();
                }
            } else if qlen >= self.spread
                && !self.too_cheap(p)
                && let Some(o) =
                    (0..self.workers).find(|&o| o != w && self.sleeping[o].load(Relaxed))
            {
                self.stats.wakes.fetch_add(1, Relaxed);
                self.queues[o].cv.notify_one();
            }
        }

        fn pop_local(&self, w: usize) -> Option<usize> {
            let rq = &self.queues[w];
            if rq.len.load(Acquire) == 0 {
                return None;
            }
            let mut q = rq.q.lock();
            let r = q.next.take().or_else(|| q.q.pop_front());
            rq.len.store(q.len(), Release);
            r
        }

        /// Too cheap to be worth moving to another worker?
        fn too_cheap(&self, p: &Proc) -> bool {
            if self.steal_min == 0 {
                return false;
            }
            let c = match p.cost.load(Relaxed) {
                0 => self.kind_cost[kind_slot(p.kind)].load(Relaxed),
                c => c,
            };
            // never measured, and nothing running the same code was either: it stays until
            // its first slice shows what it costs (a long one waits one slice to spread out)
            c < self.steal_min
        }

        fn steal(&self, w: usize) -> Option<usize> {
            for k in 1..self.workers {
                let o = (w + k) % self.workers;
                let rq = &self.queues[o];
                if rq.len.load(Acquire) == 0 {
                    continue;
                }
                if rq.len.load(Acquire) < self.spread {
                    continue;
                }
                let procs = self.procs.read();
                let now = self.now();
                // a busy queue is not worth waiting for; nor is scanning all of a long one,
                // which would hold its owner up (only the newest STEAL_SCAN are candidates)
                let Some(mut q) = rq.q.try_lock() else {
                    continue;
                };
                let lo = q.q.len().saturating_sub(STEAL_SCAN);
                if let Some(i) = q.q.range(lo..).rposition(|&pid| {
                    let pp = &procs[pid];
                    pp.home.load(Acquire) == UNBOUND
                        && !self.too_cheap(pp)
                        && (self.steal_hot == 0
                            || now.saturating_sub(pp.ran_at.load(Relaxed)) >= self.steal_hot)
                }) {
                    let pid = q.q.remove(lo + i).unwrap();
                    rq.len.store(q.len(), Release);
                    self.stats.steals.fetch_add(1, Relaxed);
                    return Some(pid);
                }
            }
            None
        }

        /// Ok(()) if delivered; Err(msg) if the mailbox is full (`me` is registered as a waiter).
        fn deliver(&self, to: usize, msg: PyObjectRef, me: usize) -> Result<(), PyObjectRef> {
            let Some(p) = self.proc(to) else {
                return Ok(()); // unknown pid: dropped (as in BEAM, sending to a dead process is fine)
            };
            let mut mb = p.mbox.lock();
            if mb.q.len() >= mb.cap {
                let registered = match self.proc(me) {
                    // set and cleared only under this mailbox's lock
                    Some(sp) => sp.waiting_on.swap(to, Relaxed) == to,
                    None => mb.waiters.contains(&me),
                };
                if !registered {
                    mb.waiters.push_back(me);
                }
                return Err(msg);
            }
            mb.q.push_back(msg);
            p.mcount.fetch_add(1, Release);
            drop(mb);
            count_msg();
            self.schedule(to, &p);
            Ok(())
        }

        fn receive(&self, p: &Proc) -> Option<PyObjectRef> {
            if p.mcount.load(Acquire) == 0 {
                return None;
            }
            let mut mb = p.mbox.lock();
            let m = mb.q.pop_front();
            if m.is_some() {
                count_msg();
                p.mcount.fetch_sub(1, Release);
            }
            let waiter = if m.is_some() {
                mb.waiters.pop_front()
            } else {
                None
            };
            let waiter = waiter.and_then(|w| self.proc(w).map(|wp| (w, wp)));
            if let Some((_, wp)) = &waiter {
                wp.waiting_on.store(UNBOUND, Relaxed);
            }
            drop(mb);
            if let Some((w, wp)) = waiter {
                self.schedule(w, &wp); // a cell is free again: wake one suspended sender
            }
            m
        }

        fn deep_copy(&self, msg: PyObjectRef, vm: &VirtualMachine) -> PyResult {
            self.stats.copied.fetch_add(1, Relaxed);
            self.deepcopy.call((msg,), vm)
        }

        /// `r#gen` is the sending process: a local variable of its frame that names the message root
        /// does not count against moving it; when the message moves, those locals are unbound
        /// (the sender gives the message up, as after a move in Rust).
        fn transfer(
            &self,
            msg: PyObjectRef,
            r#gen: Option<&PyRef<PyGenerator>>,
            vm: &VirtualMachine,
        ) -> PyResult {
            self.stats.sends.fetch_add(1, Relaxed);
            match self.mode {
                SendMode::Share => {
                    self.stats.shared.fetch_add(1, Relaxed);
                    Ok(msg)
                }
                SendMode::Copy => self.deep_copy(msg, vm),
                SendMode::Move | SendMode::Auto if is_deep_immutable(&msg, 0) => {
                    // immutable values are shared, and the sender keeps its names for them
                    self.stats.moved.fetch_add(1, Relaxed);
                    Ok(msg)
                }
                SendMode::Move | SendMode::Auto => {
                    let frames = self.frames(r#gen, vm);
                    let mut lr = LocalRefs::new(&frames);
                    if is_isolated(&msg, 1, 0, &mut lr) {
                        // the sender gives up its local names for the parts that move
                        let n = lr.unbind(&frames);
                        self.stats.unbound.fetch_add(n as u64, Relaxed);
                        self.stats.moved.fetch_add(1, Relaxed);
                        Ok(msg)
                    } else if self.mode == SendMode::Move {
                        Err(vm.new_value_error(
                            "message is not isolated: a mutable part is also referenced from outside it",
                        ))
                    } else {
                        self.deep_copy(msg, vm)
                    }
                }
            }
        }

        /// The sending process's frames whose locals may name message parts (none with `unbind=False`:
        /// then every local reference counts against moving, as in plain reference counting).
        fn frames(
            &self,
            r#gen: Option<&PyRef<PyGenerator>>,
            vm: &VirtualMachine,
        ) -> Vec<FrameObjectRef> {
            if self.unbind {
                frames(r#gen, vm)
            } else {
                Vec::new()
            }
        }

        /// Settle `pr` (first settlement wins) and wake its waiters.
        fn settle(&self, pr: PyRef<PyPromise>, ok: bool, v: PyObjectRef) {
            let waiters = {
                let mut c = pr.cell.lock();
                if c.state != PENDING {
                    return;
                }
                c.state = if ok { FULFILLED } else { REJECTED };
                c.value = Some(v);
                core::mem::take(&mut c.waiters)
            };
            drop(pr); // before the waiters run: one of them may then hold the last reference
            self.stats.settled.fetch_add(1, Relaxed);
            for w in waiters {
                if let Some(wp) = self.proc(w) {
                    self.schedule(w, &wp);
                }
            }
        }

        /// The awaited value, or None while `pr` is pending (`pid` is then registered as a waiter).
        /// `pr` is the caller's own reference (the one the process held while waiting).
        fn take_settled(
            &self,
            pid: usize,
            pr: &PyRef<PyPromise>,
            r#gen: Option<&PyRef<PyGenerator>>,
            vm: &VirtualMachine,
        ) -> Option<PyResult> {
            let mut c = pr.cell.lock();
            let v = match c.state {
                PENDING => {
                    if !c.waiters.contains(&pid) {
                        c.waiters.push(pid);
                    }
                    return None;
                }
                REJECTED => {
                    let exc = c.value.clone().expect("rejected promise has an exception");
                    drop(c);
                    let exc = exc
                        .downcast::<PyBaseException>()
                        .unwrap_or_else(|_| vm.new_runtime_error("bad rejection"));
                    return Some(Err(exc));
                }
                TAKEN => {
                    return Some(Err(vm.new_value_error(
                        "the promise's value was moved to another awaiter",
                    )));
                }
                _ => c.value.clone().expect("fulfilled promise has a value"),
            };
            self.stats.awaits.fetch_add(1, Relaxed);
            if self.mode == SendMode::Share || is_deep_immutable(&v, 0) {
                self.stats.shared.fetch_add(1, Relaxed);
                return Some(Ok(v));
            }
            if self.mode != SendMode::Copy {
                // the last reference to the promise: take the value and consume the promise
                let frames = self.frames(r#gen, vm);
                let locals = frame_locals(&frames, pr.as_object());
                if pr.as_object().strong_count() == 1 + locals {
                    c.state = TAKEN;
                    c.value = None;
                    drop(c);
                    if locals > 0 {
                        unbind_locals(&frames, pr.as_object());
                        self.stats.unbound.fetch_add(locals as u64, Relaxed);
                    }
                    self.stats.moved.fetch_add(1, Relaxed);
                    return Some(Ok(v));
                }
                if self.mode == SendMode::Move {
                    return Some(Err(vm.new_value_error(
                        "awaited promise is shared: its mutable value would be aliased",
                    )));
                }
            }
            drop(c);
            Some(self.deep_copy(v, vm))
        }

        /// Start `func(*args)`; each argument is sent like a message (moved, copied or shared).
        fn start(
            &self,
            func: PyObjectRef,
            args: Vec<PyObjectRef>,
            r#gen: Option<&PyRef<PyGenerator>>,
            on_exit: Option<PyRef<PyPromise>>,
            vm: &VirtualMachine,
        ) -> PyResult<usize> {
            let args = args
                .into_iter()
                .map(|a| self.transfer(a, r#gen, vm))
                .collect::<PyResult<Vec<_>>>()?;
            let g = func.call(FuncArgs::from(args), vm)?;
            let g = g
                .downcast::<PyGenerator>()
                .map_err(|_| vm.new_type_error("spawn needs a generator function"))?;
            let new = self.new_proc(g);
            if let Some(np) = self.proc(new) {
                np.body.lock().on_exit = on_exit;
                self.schedule(new, &np);
            }
            Ok(new)
        }

        /// ns since `epoch`, never 0 (0 marks "not hot")
        fn now(&self) -> u64 {
            if self.steal_hot == 0 {
                return 0;
            }
            u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX) | 1
        }

        fn die(&self, p: &Proc, body: &mut Body) {
            body.alive = false;
            body.r#gen = None;
            body.resume = None;
            body.pending = None;
            body.want_promise = None;
            body.on_exit = None;
            fb::set_current_heap(fb::Heap::NULL);
            let h = core::mem::replace(&mut body.heap, fb::Heap::NULL);
            heap_release(h);
            p.home.store(UNBOUND, Release);
        }

        /// Run one slice of process `pid` on this worker.
        fn run_proc(&self, pid: usize, vm: &VirtualMachine) {
            let Some(p) = self.proc(pid) else { return };
            p.dirty.store(false, SeqCst);
            self.stats.slices.fetch_add(1, Relaxed);
            let mut body = p.body.lock();
            p.last_worker.store(cur_worker(), Relaxed);
            if body.alive {
                body.slices = body.slices.saturating_add(1);
                // A process gets its own heap only from its `heap_after`-th slice on: a heap costs
                // at least one 64 KiB page per size class it uses, too much for a short-lived or
                // mostly idle process, whose blocks stay in the worker heap instead.
                if self.heaps && body.heap.is_null() && body.slices > self.heap_after {
                    body.heap = heap_acquire();
                    self.stats.heaps.fetch_add(1, Relaxed);
                    if !body.heap.is_null() {
                        p.home.store(cur_worker(), Release); // bound to this worker while it holds the heap
                    }
                }
                fb::set_current_heap(body.heap);
                let t0 = (self.steal_min > 0).then(|| (Instant::now(), MSGS.with(|c| c.get())));
                self.run_body(pid, &p, &mut body, vm);
                if let Some((t0, m0)) = t0 {
                    let dt = t0.elapsed().as_nanos() as u64;
                    // per slice, or per message the slice sent or received: a process that
                    // talks once per long stretch of work is worth moving, a chatty one is not
                    let c = if self.steal_per_msg {
                        dt / MSGS.with(|c| c.get()).saturating_sub(m0).max(1)
                    } else {
                        dt
                    };
                    p.cost.store(running_avg(p.cost.load(Relaxed), c), Relaxed);
                    let k = &self.kind_cost[kind_slot(p.kind)];
                    k.store(running_avg(k.load(Relaxed), c), Relaxed);
                    if let Some(b) = self.busy.get(cur_worker()) {
                        b.fetch_add(dt, Relaxed);
                    }
                }
                fb::set_current_heap(fb::Heap::NULL);
                let waiting = body.alive && body.want_recv && body.pending.is_none();
                if waiting && self.release_on_wait && !body.heap.is_null() {
                    // its live blocks move to the worker heap; the process may now run on any worker
                    heap_release(core::mem::replace(&mut body.heap, fb::Heap::NULL));
                    p.home.store(UNBOUND, Release);
                }
            }
            if self.steal_hot > 0 {
                // a dead process's warm cache is of no use to anyone
                p.ran_at
                    .store(if body.alive { self.now() } else { 0 }, Relaxed);
            }
            drop(body);
            if self.batch {
                fb::free_flush(); // end of the slice: push batched cross-thread frees
            }
            p.scheduled.store(false, SeqCst);
            if p.dirty.swap(false, SeqCst) {
                self.schedule(pid, &p);
            }
        }

        fn run_body(&self, pid: usize, p: &Proc, body: &mut Body, vm: &VirtualMachine) {
            let mut red = 0;
            loop {
                if self.done.load(Relaxed) {
                    return;
                }
                // a send that was suspended on a full mailbox
                if let Some((to, msg)) = body.pending.take()
                    && let Err(msg) = self.deliver(to, msg, pid)
                {
                    body.pending = Some((to, msg));
                    return;
                }
                let value = if let Some(pr) = body.want_promise.take() {
                    match self.take_settled(pid, &pr, body.r#gen.as_ref(), vm) {
                        None => {
                            body.want_promise = Some(pr);
                            return; // wait until the promise settles
                        }
                        Some(Ok(v)) => v,
                        Some(Err(exc)) => {
                            body.throw = Some(exc);
                            vm.ctx.none()
                        }
                    }
                } else if body.want_recv {
                    match self.receive(p) {
                        Some(m) => {
                            body.want_recv = false;
                            m
                        }
                        None => return, // wait for a message
                    }
                } else {
                    body.resume.take().unwrap_or_else(|| vm.ctx.none())
                };
                let Some(r#gen) = body.r#gen.clone() else {
                    return;
                };
                let coro = r#gen.as_coro();
                let res = match body.throw.take() {
                    Some(exc) => coro.throw(
                        r#gen.as_object(),
                        exc.into(),
                        vm.ctx.none(),
                        vm.ctx.none(),
                        vm,
                    ),
                    None => coro.send(r#gen.as_object(), value, vm),
                };
                drop(r#gen); // so that `become` can see the process's reference as the only one
                match res {
                    Ok(PyIterReturn::Return(c)) => {
                        if let Err(exc) = self.command(pid, p, body, c, vm) {
                            body.throw = Some(exc);
                        }
                        if body.pending.is_some() {
                            self.stats.suspends.fetch_add(1, Relaxed);
                            return; // sender suspended (backpressure)
                        }
                    }
                    Ok(PyIterReturn::StopIteration(ret)) => {
                        if let Some(pr) = body.on_exit.take() {
                            let ret = ret.unwrap_or_else(|| vm.ctx.none());
                            match self.transfer(ret, body.r#gen.as_ref(), vm) {
                                Ok(v) => self.settle(pr, true, v),
                                Err(exc) => self.settle(pr, false, exc.into()),
                            }
                            self.die(p, body);
                            return;
                        }
                        if pid == 0 {
                            *self.result.lock() = Some(ret.unwrap_or_else(|| vm.ctx.none()));
                            self.done.store(true, SeqCst);
                        }
                        self.die(p, body);
                        return;
                    }
                    Err(exc) => {
                        if let Some(pr) = body.on_exit.take() {
                            self.settle(pr, false, exc.into());
                            self.die(p, body);
                            return;
                        }
                        if pid == 0 {
                            *self.error.lock() = Some(exc); // re-raised by run()
                            self.done.store(true, SeqCst);
                        } else {
                            vm.print_exception(&exc);
                        }
                        self.die(p, body);
                        return;
                    }
                }
                red += 1;
                if red >= self.budget {
                    p.dirty.store(true, SeqCst); // preempted: run again later
                    return;
                }
            }
        }

        fn command(
            &self,
            pid: usize,
            _p: &Proc,
            body: &mut Body,
            c: PyObjectRef,
            vm: &VirtualMachine,
        ) -> PyResult<()> {
            if let Some(b) = c.downcast_ref::<PyBecome>() {
                let (func, args) = (b.func.clone(), b.args.clone());
                drop(c);
                return self.become_command(body, func, args, vm);
            }
            let t = c
                .downcast::<PyTuple>()
                .map_err(|_| vm.new_type_error("a process must yield a _greenproc command"))?;
            let item = |i: usize| {
                t.get(i)
                    .cloned()
                    .ok_or_else(|| vm.new_type_error("malformed command"))
            };
            let tag: u8 = item(0)?.try_to_value(vm)?;
            match tag {
                RECV => body.want_recv = true,
                SEND => {
                    let to: usize = item(1)?.try_to_value(vm)?;
                    let msg = item(2)?;
                    drop(t); // the command tuple must not count as a reference to the message
                    let msg = self.transfer(msg, body.r#gen.as_ref(), vm)?;
                    if let Err(msg) = self.deliver(to, msg, pid) {
                        body.pending = Some((to, msg));
                    }
                }
                BECOME => {
                    let func = item(1)?;
                    let args = item(2)?
                        .downcast::<PyTuple>()
                        .map_err(|_| vm.new_type_error("bad become"))?
                        .as_slice()
                        .to_vec();
                    drop(t);
                    return self.become_command(body, func, args, vm);
                }
                SPAWN | ASYNC => {
                    let func = item(1)?;
                    // only the arguments themselves may hold references (not the args tuple)
                    let args = item(2)?
                        .downcast::<PyTuple>()
                        .map_err(|_| vm.new_type_error("bad spawn"))?
                        .as_slice()
                        .to_vec();
                    drop(t);
                    if tag == SPAWN {
                        let new = self.start(func, args, body.r#gen.as_ref(), None, vm)?;
                        body.resume = Some(vm.ctx.new_int(new).into());
                    } else {
                        let pr = PyPromise::default().into_ref(&vm.ctx);
                        self.start(func, args, body.r#gen.as_ref(), Some(pr.clone()), vm)?;
                        body.resume = Some(pr.into());
                    }
                }
                AWAIT => {
                    let pr = item(1)?
                        .downcast::<PyPromise>()
                        .map_err(|_| vm.new_type_error("await_ needs a Promise"))?;
                    drop(t); // the command tuple must not count as a reference to the promise
                    body.want_promise = Some(pr);
                }
                RESOLVE | REJECT | REPLY => {
                    let pr = item(1)?
                        .downcast::<PyPromise>()
                        .map_err(|_| vm.new_type_error("resolve/reject need a Promise"))?;
                    let v = item(2)?;
                    drop(t);
                    if tag == REPLY {
                        let frames = self.frames(body.r#gen.as_ref(), vm);
                        let n = frame_locals(&frames, pr.as_object());
                        unbind_locals(&frames, pr.as_object());
                        self.stats.unbound.fetch_add(n as u64, Relaxed);
                    }
                    if tag != REJECT {
                        let v = self.transfer(v, body.r#gen.as_ref(), vm)?;
                        self.settle(pr, true, v);
                    } else {
                        self.settle(pr, false, v);
                    }
                }
                SELF => body.resume = Some(vm.ctx.new_int(pid).into()),
                _ => return Err(vm.new_value_error("unknown _greenproc command")),
            }
            Ok(())
        }

        /// `yield become(func, *args)`: the process continues as `func(*args)`.
        fn become_command(
            &self,
            body: &mut Body,
            func: PyObjectRef,
            args: Vec<PyObjectRef>,
            vm: &VirtualMachine,
        ) -> PyResult<()> {
            // the arguments stay in this process: nothing to isolate or copy
            let mut args = FuncArgs::from(args);
            // A tail call to the function the process is running, from its only reference
            // to its generator: reuse the generator and its frame, as reference-counted reuse does.
            if self.reuse
                && let Some(f) = func.downcast_ref::<PyFunction>()
                && let Some(g) = body.r#gen.as_ref()
                && g.as_object().strong_count() == 1
            {
                match f.reuse_generator_frame(g, args, vm)? {
                    Ok(()) => {
                        body.resume = None;
                        self.stats.becomes.fetch_add(1, Relaxed);
                        self.stats.reused.fetch_add(1, Relaxed);
                        return Ok(());
                    }
                    Err(a) => args = a,
                }
            }
            let g = func
                .call(args, vm)?
                .downcast::<PyGenerator>()
                .map_err(|_| vm.new_type_error("become needs a generator function"))?;
            let old = body.r#gen.replace(g);
            body.resume = None;
            self.stats.becomes.fetch_add(1, Relaxed);
            drop(old); // the old frames go away (a `finally` in them runs, as on close())
            Ok(())
        }

        fn worker(&self, w: usize, vm: &VirtualMachine) {
            CUR_WORKER.with(|c| c.set(w));
            if self.heaps {
                WORKER_HEAP.with(|c| c.set(fb::heap_new()));
            }
            if self.batch {
                fb::free_batch(true);
            }
            while !self.done.load(Relaxed) {
                let pid = self.pop_local(w).or_else(|| {
                    if self.batch && fb::free_pending() > 0 {
                        fb::free_flush(); // going idle: let owners reuse the blocks
                    }
                    // wait detached so that a stop-the-world (GC) is not held up by an idle worker
                    vm.allow_threads(|| self.idle(w))
                });
                if let Some(pid) = pid {
                    self.active.fetch_add(1, SeqCst);
                    self.run_proc(pid, vm);
                    self.active.fetch_sub(1, SeqCst);
                }
            }
            // processes bound to this worker give their heaps back (live blocks move to the worker heap)
            if self.heaps {
                let procs = self.procs.read().clone();
                for p in &procs {
                    if p.home.load(Acquire) == w {
                        let mut b = p.body.lock();
                        let h = core::mem::replace(&mut b.heap, fb::Heap::NULL);
                        heap_release(h);
                    }
                }
            }
            if self.batch {
                fb::free_batch(false);
                let (b, pu, _) = fb::free_batch_stats();
                self.stats.batched.fetch_add(b as u64, Relaxed);
                self.stats.pushes.fetch_add(pu as u64, Relaxed);
            }
            if self.heaps {
                POOL.with(|p| p.borrow_mut().drain(..).for_each(fb::heap_delete));
                fb::heap_delete(WORKER_HEAP.with(|c| c.replace(fb::Heap::NULL)));
            }
            CUR_WORKER.with(|c| c.set(UNBOUND));
        }

        fn idle(&self, w: usize) -> Option<usize> {
            self.idle[w].store(true, Relaxed);
            let r = self.idle_wait(w);
            self.idle[w].store(false, Relaxed);
            r
        }

        fn idle_wait(&self, w: usize) -> Option<usize> {
            for i in 0..SPIN {
                if self.done.load(Relaxed) {
                    return None;
                }
                if let Some(p) = self.pop_local(w) {
                    return Some(p);
                }
                if i % 4 == 3
                    && let Some(p) = self.steal(w)
                {
                    return Some(p);
                }
                if i % 64 == 63 {
                    std::thread::yield_now();
                } else {
                    core::hint::spin_loop();
                }
            }
            let rq = &self.queues[w];
            let mut quiet = 0u32;
            self.sleeping[w].store(true, SeqCst);
            let r = loop {
                {
                    let mut g = rq.q.lock();
                    if let Some(p) = g.next.take().or_else(|| g.q.pop_front()) {
                        rq.len.store(g.len(), Release);
                        break Some(p);
                    }
                }
                if self.done.load(Relaxed) {
                    break None;
                }
                if let Some(p) = self.steal(w) {
                    break Some(p);
                }
                // nothing runs and nothing is queued anywhere: no message can ever arrive again
                if self.active.load(SeqCst) == 0
                    && self.queues.iter().all(|q| q.len.load(SeqCst) == 0)
                {
                    quiet += 1;
                    if quiet > 50 {
                        self.deadlock.store(true, SeqCst);
                        self.done.store(true, SeqCst);
                        break None;
                    }
                } else {
                    quiet = 0;
                }
                let mut g = rq.q.lock();
                if g.len() == 0 && !self.done.load(Relaxed) {
                    self.stats.sleeps.fetch_add(1, Relaxed);
                    rq.cv.wait_for(&mut g, Duration::from_millis(1));
                }
            };
            self.sleeping[w].store(false, SeqCst);
            r
        }
    }

    /// Slice costs by code object (hashed; a collision only blurs the estimate), so a fresh
    /// process is judged by what earlier processes running the same code cost.
    const KIND_SLOTS: usize = 256;
    /// how far from the back of a run queue a thief looks for a process it may take
    const STEAL_SCAN: usize = 64;

    fn kind_slot(kind: usize) -> usize {
        (kind >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (usize::BITS - 8)
    }

    fn running_avg(old: u64, new: u64) -> u64 {
        if old == 0 {
            new.max(1)
        } else {
            ((old * 3 + new) / 4).max(1)
        }
    }

    fn heap_acquire() -> fb::Heap {
        if !fb::ENABLED {
            return fb::Heap::NULL;
        }
        POOL.with(|p| p.borrow_mut().pop())
            .unwrap_or_else(fb::heap_new)
    }

    /// Process death: the heap may still hold live blocks (messages it sent, objects it stored in
    /// shared places), so they move to the worker heap instead of being freed; the empty heap is reused.
    fn heap_release(h: fb::Heap) {
        if h.is_null() {
            return;
        }
        let wh = WORKER_HEAP.with(core::cell::Cell::get);
        if fb::heap_transfer(wh, h) {
            POOL.with(|p| p.borrow_mut().push(h));
        } else {
            fb::heap_delete(h);
        }
    }

    /// The frames of a suspended process: its generator's frame and those of the generators it
    /// delegates to with `yield from` (the innermost one is the one that yielded the command).
    fn frames(r#gen: Option<&PyRef<PyGenerator>>, vm: &VirtualMachine) -> Vec<FrameObjectRef> {
        let mut out = Vec::new();
        let mut g = r#gen.cloned();
        while let Some(cur) = g {
            if let Some(f) = cur.as_coro().frame_opt() {
                out.push(f);
            }
            g = cur
                .as_object()
                .get_attr("gi_yieldfrom", vm)
                .ok()
                .and_then(|y| y.downcast::<PyGenerator>().ok());
            if out.len() > 1000 {
                break;
            }
        }
        out
    }

    /// How many local variables of the process's suspended frames name `obj`.
    fn frame_locals(frames: &[FrameObjectRef], obj: &PyObject) -> usize {
        frames
            .iter()
            // SAFETY: the process is suspended at its `yield`, so none of its frames is executing
            .map(|f| unsafe {
                f.fastlocals()
                    .iter()
                    .filter(|x| x.as_ref().is_some_and(|x| x.is(obj)))
                    .count()
            })
            .sum()
    }

    /// References to message parts from the sender's local variables: they do not keep a part
    /// from moving, but the locals that name a moved part are unbound.
    #[derive(Default)]
    struct LocalRefs {
        counts: std::collections::HashMap<usize, usize>,
        hit: Vec<usize>,
    }

    impl LocalRefs {
        fn new(frames: &[FrameObjectRef]) -> Self {
            let mut counts = std::collections::HashMap::new();
            for f in frames {
                // SAFETY: as in `frame_locals`
                for x in unsafe { f.fastlocals() }.iter().flatten() {
                    if !is_atom(x) {
                        *counts
                            .entry(x.as_object() as *const PyObject as usize)
                            .or_insert(0) += 1;
                    }
                }
            }
            Self {
                counts,
                hit: Vec::new(),
            }
        }

        fn extra(&self, obj: &PyObject) -> usize {
            if self.counts.is_empty() {
                return 0;
            }
            self.counts
                .get(&(obj as *const PyObject as usize))
                .copied()
                .unwrap_or(0)
        }

        fn hit(&mut self, obj: &PyObject) {
            self.hit.push(obj as *const PyObject as usize);
        }

        /// Unbind the locals that name a part counted with `hit`; returns how many.
        fn unbind(&self, frames: &[FrameObjectRef]) -> usize {
            let mut n = 0;
            if self.hit.is_empty() {
                return 0;
            }
            for f in frames {
                // SAFETY: as in `frame_locals`
                for x in unsafe { f.fastlocals_mut() } {
                    if x.as_ref().is_some_and(|o| {
                        self.hit
                            .contains(&(o.as_object() as *const PyObject as usize))
                    }) {
                        *x = None;
                        n += 1;
                    }
                }
            }
            n
        }
    }

    /// Unbind the local variables of the process's suspended frames that name `obj`.
    fn unbind_locals(frames: &[FrameObjectRef], obj: &PyObject) {
        for f in frames {
            // SAFETY: as in `frame_locals`
            for x in unsafe { f.fastlocals_mut() } {
                if x.as_ref().is_some_and(|x| x.is(obj)) {
                    *x = None;
                }
            }
        }
    }

    /// Values passed between processes by reference: immutable atoms, and handles (promises,
    /// functions, methods, classes) that a process uses but does not own.
    fn is_atom(obj: &PyObject) -> bool {
        obj.downcast_ref::<PyNone>().is_some()
            || obj.downcast_ref::<PyInt>().is_some()
            || obj.downcast_ref::<PyFloat>().is_some()
            || obj.downcast_ref::<PyStr>().is_some()
            || obj.downcast_ref::<PyBytes>().is_some()
            || obj.downcast_ref::<PyComplex>().is_some()
            || obj.downcast_ref::<PyFrozenSet>().is_some()
            || obj.downcast_ref::<PyPromise>().is_some()
            || obj.downcast_ref::<PyFunction>().is_some()
            || obj.downcast_ref::<PyBoundMethod>().is_some()
            || obj.downcast_ref::<PyType>().is_some()
    }

    /// A message part is isolated when every mutable container in it is referenced only by its parent
    /// (`expected` references) and by the sender's local variables, and its leaves are immutable
    /// atoms. Immutable values can be shared.
    fn is_isolated(obj: &PyObject, expected: usize, depth: usize, lr: &mut LocalRefs) -> bool {
        if depth > 10_000 {
            return false;
        }
        if is_atom(obj) {
            return true;
        }
        let rc = obj.strong_count();
        let extra = lr.extra(obj);
        if let Some(t) = obj.downcast_ref::<PyTuple>() {
            // a tuple may be shared only if everything below it is immutable; otherwise it is a container
            if !t
                .as_slice()
                .iter()
                .all(|x| is_isolated(x, 1, depth + 1, lr))
            {
                return false;
            }
            if rc <= expected || t.as_slice().iter().all(|x| is_deep_immutable(x, depth + 1)) {
                return true;
            }
            if rc <= expected + extra {
                lr.hit(obj);
                return true;
            }
            return false;
        }
        if rc > expected + extra {
            return is_deep_immutable(obj, depth);
        }
        if rc > expected {
            lr.hit(obj);
        }
        if obj.downcast_ref::<PyIso>().is_some() {
            // the content is reachable only through the Iso: no need to look inside
            return true;
        }
        if let Some(l) = obj.downcast_ref::<PyList>() {
            return l
                .borrow_vec()
                .iter()
                .all(|x| is_isolated(x, 1, depth + 1, lr));
        }
        if let Some(d) = obj.downcast_ref::<PyDict>() {
            return d
                .items_vec()
                .iter()
                .all(|(k, v)| is_deep_immutable(k, depth + 1) && is_isolated(v, 2, depth + 1, lr));
        }
        false
    }

    fn is_deep_immutable(obj: &PyObject, depth: usize) -> bool {
        if depth > 10_000 {
            return false;
        }
        if is_atom(obj) {
            return true;
        }
        if let Some(t) = obj.downcast_ref::<PyTuple>() {
            return t.as_slice().iter().all(|x| is_deep_immutable(x, depth + 1));
        }
        false
    }

    /// scaling() -> {feature: on} for the interpreter's multi-thread scaling features: each is
    /// switched by RUSTPYTHON_<FEATURE>=1/0, else by RUSTPYTHON_SCALING=1/0, else on in this build
    /// only if it was built with the `fipbeam` feature.
    #[pyfunction]
    fn scaling(vm: &VirtualMachine) -> PyResult<crate::vm::builtins::PyDictRef> {
        let d = vm.ctx.new_dict();
        for name in crate::vm::scaling::ALL {
            d.set_item(
                name.to_lowercase().as_str(),
                vm.ctx.new_bool(crate::vm::scaling::enabled(name)).into(),
                vm,
            )?;
        }
        Ok(d)
    }

    /// fip_profile_start(all=True): record, for every Python function called on this thread (or
    /// only the watched ones if all is False), how many objects each call allocated and freed,
    /// callees included. Turns the tracing hooks on.
    #[pyfunction]
    fn fip_profile_start(all: crate::vm::function::OptionalArg<bool>, vm: &VirtualMachine) {
        crate::vm::fipprof::start(all.unwrap_or(true));
        vm.update_use_tracing();
    }

    /// fip_watch(func): record calls of func while not profiling everything (the @fip decorator).
    #[pyfunction]
    fn fip_watch(func: PyObjectRef, vm: &VirtualMachine) -> PyResult<()> {
        let code = func
            .get_attr("__code__", vm)?
            .downcast::<crate::vm::builtins::PyCode>()
            .map_err(|_| vm.new_type_error("fip_watch needs a Python function"))?;
        crate::vm::fipprof::watch(&code);
        vm.update_use_tracing();
        Ok(())
    }

    /// fip_profile_stop() -> list of (qualname, filename, firstlineno, calls, allocs, frees,
    /// alloc_free_calls, neutral_calls, result_only_calls, min_net, max_net); stops profiling
    /// this thread. Neutral: frees >= allocations; result only: at most one object kept.
    #[pyfunction]
    fn fip_profile_stop(vm: &VirtualMachine) -> crate::vm::builtins::PyListRef {
        let rows = crate::vm::fipprof::stop();
        vm.update_use_tracing();
        fip_rows(rows, vm)
    }

    /// fip_profile_snapshot() -> the same rows as fip_profile_stop, without stopping.
    #[pyfunction]
    fn fip_profile_snapshot(vm: &VirtualMachine) -> crate::vm::builtins::PyListRef {
        fip_rows(crate::vm::fipprof::snapshot(), vm)
    }

    /// fip_counters() -> (allocations, frees) counted on this thread while profiling.
    #[pyfunction]
    fn fip_counters() -> (u64, u64) {
        crate::vm::fipprof::counters()
    }

    fn fip_rows(
        rows: Vec<crate::vm::fipprof::Entry>,
        vm: &VirtualMachine,
    ) -> crate::vm::builtins::PyListRef {
        let out: Vec<PyObjectRef> = rows
            .into_iter()
            .map(|e| {
                let c = &e.code.code;
                let line = c.first_line_number.map_or(0, |l| l.get());
                let fields: Vec<PyObjectRef> = vec![
                    vm.ctx.new_str(c.qualname.as_str()).into(),
                    vm.ctx.new_str(c.source_path.as_str()).into(),
                    vm.ctx.new_int(line).into(),
                    vm.ctx.new_int(e.calls).into(),
                    vm.ctx.new_int(e.allocs).into(),
                    vm.ctx.new_int(e.frees).into(),
                    vm.ctx.new_int(e.alloc_free_calls).into(),
                    vm.ctx.new_int(e.neutral_calls).into(),
                    vm.ctx.new_int(e.result_only_calls).into(),
                    vm.ctx.new_int(e.min_net).into(),
                    vm.ctx.new_int(e.max_net).into(),
                ];
                vm.ctx.new_tuple(fields).into()
            })
            .collect();
        vm.ctx.new_list(out)
    }

    /// run(main, *args, workers=4, mailbox=64, budget=2000, send_mode="auto", heaps=True, batch=True,
    ///     heap_after=4, heap_policy="bound", unbind=<not RUSTPYTHON_LAST_USE>, reuse=True, steal_hot=0,
    ///     place="balance", spread=1, steal_min=30, steal_per="message") -> (result, stats)
    ///
    /// Placement: `place` puts a woken process on the waker's worker ("waker"), on the worker
    /// it last ran on ("last"), or on the waker's worker only when that worker woke it last
    /// time too ("auto"), or on the worker it last ran on unless that one is busy and another
    /// idle ("balance"; never for a process `steal_min` keeps in place). `spread` is the run-queue length below which nobody steals from
    /// it. `steal_min` (µs) leaves on its worker any process whose slices, or those of
    /// earlier processes running the same code, took less on average (or were never measured);
    /// with `steal_per="message"`, less per message sent or received (or process spawned) in the
    /// slice. steal_min=0 with place="waker" is the scheduler before these options (Go-style).
    #[pyfunction]
    fn run(mut fa: FuncArgs, vm: &VirtualMachine) -> PyResult<PyTupleRef> {
        let kw_usize = |fa: &mut FuncArgs, k: &str, d: usize| -> PyResult<usize> {
            fa.take_keyword(k).map_or(Ok(d), |v| v.try_to_value(vm))
        };
        let kw_bool = |fa: &mut FuncArgs, k: &str| -> PyResult<bool> {
            fa.take_keyword(k).map_or(Ok(true), |v| v.try_to_bool(vm))
        };
        let workers = kw_usize(&mut fa, "workers", 4)?;
        let mailbox = kw_usize(&mut fa, "mailbox", 64)?;
        let budget = kw_usize(&mut fa, "budget", 2000)?;
        let heaps = kw_bool(&mut fa, "heaps")?;
        let heap_after: u32 = match fa.take_keyword("heap_after") {
            Some(v) => v.try_to_value(vm)?,
            None => 4,
        };
        let batch = kw_bool(&mut fa, "batch")?;
        let place = match fa
            .take_keyword("place")
            .map(|v| v.try_to_value::<String>(vm))
            .transpose()?
            .as_deref()
        {
            Some("waker") => 0u8,
            Some("last") => 1,
            Some("auto") => 2,
            None | Some("balance") => 3,
            Some(_) => return Err(vm.new_value_error("place must be waker, last, auto or balance")),
        };
        let spread = kw_usize(&mut fa, "spread", 1)?.max(1);
        let steal_min_us: f64 = match fa.take_keyword("steal_min") {
            Some(v) => v.number().try_float(vm)?.to_f64(),
            None => 30.0,
        };
        let steal_per_msg = match fa
            .take_keyword("steal_per")
            .map(|v| v.try_to_value::<String>(vm))
            .transpose()?
            .as_deref()
        {
            Some("slice") => false,
            None | Some("message") => true,
            Some(_) => return Err(vm.new_value_error("steal_per must be slice or message")),
        };
        let steal_hot_us: u64 = match fa.take_keyword("steal_hot") {
            Some(v) => v.try_to_value(vm)?,
            None => 0,
        };
        // Unbinding the sender's locals at run time and clearing them at their last use at compile
        // time (RUSTPYTHON_LAST_USE=1) are alternatives: code compiled with the latter may assume
        // that a local it reads is still bound, so unbinding is off by default there.
        let unbind = match fa.take_keyword("unbind") {
            Some(v) => v.try_to_bool(vm)?,
            None => rustpython_host_env::os::var_os("RUSTPYTHON_LAST_USE").is_none_or(|v| v != "1"),
        };
        // `become` to the running function reuses its generator and frame (reuse=False: always new)
        let reuse = match fa.take_keyword("reuse") {
            Some(v) => v.try_to_bool(vm)?,
            None => true,
        };
        let heap_policy: Option<String> = fa
            .take_keyword("heap_policy")
            .map(|v| v.try_to_value(vm))
            .transpose()?;
        let release_on_wait = match heap_policy.as_deref() {
            None | Some("bound") => false,
            Some("release_on_wait") => true,
            Some(_) => {
                return Err(vm.new_value_error("heap_policy must be bound or release_on_wait"));
            }
        };
        let send_mode: Option<String> = fa
            .take_keyword("send_mode")
            .map(|v| v.try_to_value(vm))
            .transpose()?;
        if let Some((k, _)) = fa.kwargs.clone().into_iter().next() {
            return Err(
                vm.new_type_error(format!("run() got an unexpected keyword argument '{k}'"))
            );
        }
        if fa.args.is_empty() {
            return Err(vm.new_type_error("run() needs a main generator function"));
        }
        let main = fa.args.remove(0);
        let mode = match send_mode.as_deref() {
            None | Some("auto") => SendMode::Auto,
            Some("copy") => SendMode::Copy,
            Some("move") => SendMode::Move,
            Some("share") => SendMode::Share,
            Some(_) => {
                return Err(vm.new_value_error("send_mode must be auto, copy, move or share"));
            }
        };
        let workers = workers.max(1);
        let deepcopy = vm.import("copy", 0)?.get_attr("deepcopy", vm)?;
        let main_gen = main
            .call(FuncArgs::from(fa.args), vm)?
            .downcast::<PyGenerator>()
            .map_err(|_| vm.new_type_error("main must be a generator function"))?;
        let sys = Arc::new(Sys {
            procs: RwLock::new(Vec::new()),
            queues: (0..workers)
                .map(|_| RunQ {
                    q: Mutex::new(RunQInner {
                        next: None,
                        q: VecDeque::new(),
                    }),
                    len: AtomicUsize::new(0),
                    cv: Condvar::new(),
                })
                .collect(),
            sleeping: (0..workers).map(|_| AtomicBool::new(false)).collect(),
            idle: (0..workers).map(|_| AtomicBool::new(false)).collect(),
            workers,
            budget: u32::try_from(budget.max(1)).unwrap_or(u32::MAX),
            mailbox: mailbox.max(1),
            mode,
            heaps: heaps && fb::ENABLED,
            heap_after,
            steal_hot: steal_hot_us.saturating_mul(1000),
            place,
            spread,
            steal_min: (steal_min_us.max(0.0) * 1000.0) as u64,
            steal_per_msg,
            kind_cost: (0..KIND_SLOTS).map(|_| AtomicU64::new(0)).collect(),
            busy: (0..workers).map(|_| AtomicU64::new(0)).collect(),
            epoch: Instant::now(),
            release_on_wait,
            unbind,
            reuse,
            batch: batch && fb::ENABLED,
            done: AtomicBool::new(false),
            deadlock: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            result: Mutex::new(None),
            error: Mutex::new(None),
            deepcopy,
            stats: Stats::default(),
        });
        let main_pid = sys.new_proc(main_gen);
        if let Some(p) = sys.proc(main_pid) {
            sys.schedule(main_pid, &p);
        }
        let t0 = Instant::now();
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let sys = sys.clone();
                std::thread::spawn(vm.new_thread().make_spawn_func(move |vm| sys.worker(w, vm)))
            })
            .collect();
        vm.allow_threads(|| {
            for h in handles {
                let _ = h.join();
            }
        });
        let secs = t0.elapsed().as_secs_f64();
        // processes still alive (main returned first) are dropped here, on a thread with a vm
        let procs = core::mem::take(&mut *sys.procs.write());
        let alive = procs.iter().filter(|p| p.body.lock().alive).count();
        for p in &procs {
            let mut b = p.body.lock();
            b.r#gen = None;
            b.resume = None;
            b.pending = None;
            b.want_promise = None;
            b.on_exit = None;
            p.mbox.lock().q.clear();
        }
        drop(procs);
        let error = sys.error.lock().take();
        if let Some(exc) = error {
            return Err(exc);
        }
        let result = sys.result.lock().take();
        if sys.deadlock.load(SeqCst) && result.is_none() {
            return Err(vm.new_runtime_error(format!(
                "_greenproc deadlock: {alive} processes wait for messages or promises that cannot arrive"
            )));
        }
        let s = &sys.stats;
        let stats = vm.ctx.new_dict();
        for (k, v) in [
            ("spawned", s.spawned.load(Relaxed)),
            ("sends", s.sends.load(Relaxed)),
            ("moved", s.moved.load(Relaxed)),
            ("copied", s.copied.load(Relaxed)),
            ("shared", s.shared.load(Relaxed)),
            ("unbound_locals", s.unbound.load(Relaxed)),
            ("suspends", s.suspends.load(Relaxed)),
            ("slices", s.slices.load(Relaxed)),
            ("heaps", s.heaps.load(Relaxed)),
            ("awaits", s.awaits.load(Relaxed)),
            ("becomes", s.becomes.load(Relaxed)),
            ("reused", s.reused.load(Relaxed)),
            ("steals", s.steals.load(Relaxed)),
            ("wakes", s.wakes.load(Relaxed)),
            ("sleeps", s.sleeps.load(Relaxed)),
            ("remote", s.remote.load(Relaxed)),
            ("settled", s.settled.load(Relaxed)),
            ("batched_frees", s.batched.load(Relaxed)),
            ("batch_pushes", s.pushes.load(Relaxed)),
            ("alive_at_end", alive as u64),
        ] {
            stats.set_item(k, vm.ctx.new_int(v).into(), vm)?;
        }
        stats.set_item("seconds", vm.ctx.new_float(secs).into(), vm)?;
        if sys.steal_min > 0 {
            let busy: Vec<PyObjectRef> = sys
                .busy
                .iter()
                .map(|b| vm.ctx.new_float(b.load(Relaxed) as f64 / 1e6).into())
                .collect();
            stats.set_item("busy_ms", vm.ctx.new_list(busy).into(), vm)?;
        }
        stats.set_item("fork_allocator", vm.ctx.new_bool(fb::ENABLED).into(), vm)?;
        Ok(vm
            .ctx
            .new_tuple(vec![result.unwrap_or_else(|| vm.ctx.none()), stats.into()]))
    }
}
