// Experimental (fip-beam research): BEAM-style green processes on generators.
//
// A process is a generator. It talks to the runtime by yielding commands:
//   msg = yield recv()            -- wait for the next message
//   yield send(pid, msg)          -- send; suspends the sender while the mailbox is full (backpressure)
//   pid = yield spawn(f, *args)   -- start f(*args) (a generator function) as a new process
//   me  = yield self_()           -- own pid
// Returning ends the process. run(main, *args) starts main as process 0 on `workers` OS threads and
// returns (main's return value, stats) when main returns (or when no process can run any more).
//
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
        AsObject, PyObject, PyObjectRef, PyRef, PyResult, VirtualMachine,
        builtins::{
            PyBaseExceptionRef, PyBytes, PyComplex, PyDict, PyFloat, PyFrozenSet, PyGenerator,
            PyInt, PyList, PyNone, PyStr, PyTuple, PyTupleRef,
        },
        function::{FuncArgs, PosArgs},
        protocol::PyIterReturn,
    };

    const RECV: u8 = 0;
    const SEND: u8 = 1;
    const SPAWN: u8 = 2;
    const SELF: u8 = 3;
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
        heap: fb::Heap,
        alive: bool,
    }

    struct Proc {
        mbox: Mutex<MBox>,
        body: Mutex<Body>,
        scheduled: AtomicBool,
        dirty: AtomicBool,
        home: AtomicUsize,
        mcount: AtomicUsize,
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
        batched: AtomicU64,
        pushes: AtomicU64,
    }

    struct Sys {
        procs: RwLock<Vec<Arc<Proc>>>,
        queues: Vec<RunQ>,
        sleeping: Vec<AtomicBool>,
        workers: usize,
        budget: u32,
        mailbox: usize,
        mode: SendMode,
        heaps: bool,
        /// give the heap back (and become unbound) whenever the process waits for a message
        release_on_wait: bool,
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
    }
    fn cur_worker() -> usize {
        CUR_WORKER.with(core::cell::Cell::get)
    }

    impl Sys {
        fn proc(&self, pid: usize) -> Option<Arc<Proc>> {
            self.procs.read().get(pid).cloned()
        }

        fn new_proc(&self, r#gen: PyRef<PyGenerator>) -> usize {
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
                    heap: fb::Heap::NULL,
                    alive: true,
                }),
                scheduled: AtomicBool::new(false),
                dirty: AtomicBool::new(false),
                home: AtomicUsize::new(UNBOUND),
                mcount: AtomicUsize::new(0),
            });
            let mut procs = self.procs.write();
            procs.push(p);
            self.stats.spawned.fetch_add(1, Relaxed);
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
                (me, true)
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
                if self.sleeping[w].load(SeqCst) {
                    rq.cv.notify_one();
                }
            } else if qlen > 0
                && let Some(o) =
                    (0..self.workers).find(|&o| o != w && self.sleeping[o].load(Relaxed))
            {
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

        fn steal(&self, w: usize) -> Option<usize> {
            for k in 1..self.workers {
                let o = (w + k) % self.workers;
                let rq = &self.queues[o];
                if rq.len.load(Acquire) == 0 {
                    continue;
                }
                let procs = self.procs.read();
                let mut q = rq.q.lock();
                if let Some(i) =
                    q.q.iter()
                        .rposition(|&pid| procs[pid].home.load(Acquire) == UNBOUND)
                {
                    let pid = q.q.remove(i).unwrap();
                    rq.len.store(q.len(), Release);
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
                if !mb.waiters.contains(&me) {
                    mb.waiters.push_back(me);
                }
                return Err(msg);
            }
            mb.q.push_back(msg);
            p.mcount.fetch_add(1, Release);
            drop(mb);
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
                p.mcount.fetch_sub(1, Release);
            }
            let waiter = if m.is_some() {
                mb.waiters.pop_front()
            } else {
                None
            };
            drop(mb);
            if let Some(w) = waiter
                && let Some(wp) = self.proc(w)
            {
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
                    let frame = r#gen.and_then(|g| g.as_coro().frame_opt());
                    // SAFETY: the generator is suspended at its `yield`, so its frame is not executing
                    let locals = frame.as_ref().map_or(0, |f| unsafe {
                        f.fastlocals()
                            .iter()
                            .filter(|x| x.as_ref().is_some_and(|x| x.is(&msg)))
                            .count()
                    });
                    if is_isolated(&msg, 1 + locals, 0) {
                        if locals > 0
                            && let Some(f) = &frame
                        {
                            // SAFETY: as above
                            for x in unsafe { f.fastlocals_mut() } {
                                if x.as_ref().is_some_and(|x| x.is(&msg)) {
                                    *x = None;
                                }
                            }
                            self.stats.unbound.fetch_add(locals as u64, Relaxed);
                        }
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

        fn die(&self, p: &Proc, body: &mut Body) {
            body.alive = false;
            body.r#gen = None;
            body.resume = None;
            body.pending = None;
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
            if body.alive {
                if self.heaps && body.heap.is_null() {
                    body.heap = heap_acquire();
                    self.stats.heaps.fetch_add(1, Relaxed);
                    if !body.heap.is_null() {
                        p.home.store(cur_worker(), Release); // bound to this worker while it holds the heap
                    }
                }
                fb::set_current_heap(body.heap);
                self.run_body(pid, &p, &mut body, vm);
                fb::set_current_heap(fb::Heap::NULL);
                let waiting = body.alive && body.want_recv && body.pending.is_none();
                if waiting && self.release_on_wait && !body.heap.is_null() {
                    // its live blocks move to the worker heap; the process may now run on any worker
                    heap_release(core::mem::replace(&mut body.heap, fb::Heap::NULL));
                    p.home.store(UNBOUND, Release);
                }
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
                let value = if body.want_recv {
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
                        if pid == 0 {
                            *self.result.lock() = Some(ret.unwrap_or_else(|| vm.ctx.none()));
                            self.done.store(true, SeqCst);
                        }
                        self.die(p, body);
                        return;
                    }
                    Err(exc) => {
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
                SPAWN => {
                    let func = item(1)?;
                    let args = item(2)?
                        .downcast::<PyTuple>()
                        .map_err(|_| vm.new_type_error("bad spawn"))?;
                    let g = func.call(FuncArgs::from(args.as_slice().to_vec()), vm)?;
                    let g = g
                        .downcast::<PyGenerator>()
                        .map_err(|_| vm.new_type_error("spawn needs a generator function"))?;
                    let new = self.new_proc(g);
                    if let Some(np) = self.proc(new) {
                        self.schedule(new, &np);
                    }
                    body.resume = Some(vm.ctx.new_int(new).into());
                }
                SELF => body.resume = Some(vm.ctx.new_int(pid).into()),
                _ => return Err(vm.new_value_error("unknown _greenproc command")),
            }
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
                    rq.cv.wait_for(&mut g, Duration::from_millis(1));
                }
            };
            self.sleeping[w].store(false, SeqCst);
            r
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

    /// A message part is isolated when every mutable container in it is referenced only by its parent
    /// (`expected` references) and its leaves are immutable atoms. Immutable values can be shared.
    fn is_isolated(obj: &PyObject, expected: usize, depth: usize) -> bool {
        if depth > 10_000 {
            return false;
        }
        if obj.downcast_ref::<PyNone>().is_some()
            || obj.downcast_ref::<PyInt>().is_some()
            || obj.downcast_ref::<PyFloat>().is_some()
            || obj.downcast_ref::<PyStr>().is_some()
            || obj.downcast_ref::<PyBytes>().is_some()
            || obj.downcast_ref::<PyComplex>().is_some()
            || obj.downcast_ref::<PyFrozenSet>().is_some()
        {
            return true;
        }
        if let Some(t) = obj.downcast_ref::<PyTuple>() {
            // a tuple may be shared only if everything below it is immutable; otherwise it is a container
            return t.as_slice().iter().all(|x| is_isolated(x, 1, depth + 1))
                && (obj.strong_count() <= expected
                    || t.as_slice().iter().all(|x| is_deep_immutable(x, depth + 1)));
        }
        if obj.strong_count() > expected {
            return is_deep_immutable(obj, depth);
        }
        if let Some(l) = obj.downcast_ref::<PyList>() {
            return l.borrow_vec().iter().all(|x| is_isolated(x, 1, depth + 1));
        }
        if let Some(d) = obj.downcast_ref::<PyDict>() {
            return d
                .items_vec()
                .iter()
                .all(|(k, v)| is_deep_immutable(k, depth + 1) && is_isolated(v, 2, depth + 1));
        }
        false
    }

    fn is_deep_immutable(obj: &PyObject, depth: usize) -> bool {
        if depth > 10_000 {
            return false;
        }
        if obj.downcast_ref::<PyNone>().is_some()
            || obj.downcast_ref::<PyInt>().is_some()
            || obj.downcast_ref::<PyFloat>().is_some()
            || obj.downcast_ref::<PyStr>().is_some()
            || obj.downcast_ref::<PyBytes>().is_some()
            || obj.downcast_ref::<PyComplex>().is_some()
            || obj.downcast_ref::<PyFrozenSet>().is_some()
        {
            return true;
        }
        if let Some(t) = obj.downcast_ref::<PyTuple>() {
            return t.as_slice().iter().all(|x| is_deep_immutable(x, depth + 1));
        }
        false
    }

    /// run(main, *args, workers=4, mailbox=64, budget=2000, send_mode="auto", heaps=True, batch=True)
    /// -> (result, stats)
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
        let batch = kw_bool(&mut fa, "batch")?;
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
            workers,
            budget: u32::try_from(budget.max(1)).unwrap_or(u32::MAX),
            mailbox: mailbox.max(1),
            mode,
            heaps: heaps && fb::ENABLED,
            release_on_wait,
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
                "_greenproc deadlock: {alive} processes wait for messages that cannot arrive"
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
            ("batched_frees", s.batched.load(Relaxed)),
            ("batch_pushes", s.pushes.load(Relaxed)),
            ("alive_at_end", alive as u64),
        ] {
            stats.set_item(k, vm.ctx.new_int(v).into(), vm)?;
        }
        stats.set_item("seconds", vm.ctx.new_float(secs).into(), vm)?;
        stats.set_item("fork_allocator", vm.ctx.new_bool(fb::ENABLED).into(), vm)?;
        Ok(vm
            .ctx
            .new_tuple(vec![result.unwrap_or_else(|| vm.ctx.none()), stats.into()]))
    }
}
