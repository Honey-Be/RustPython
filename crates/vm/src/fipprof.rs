//! Dynamic fip profiler (fip-beam research, idea A5).
//!
//! Counts Python object allocations and frees on each thread and, while a thread profiles,
//! records for every code object how many objects each call allocated and freed (callees
//! included). A call that frees at least as many objects as it allocates is space neutral, the
//! dynamic counterpart of a `fip` function; a call that allocates nothing is allocation free.
//!
//! The counters run only while some thread profiles (one relaxed load per allocation and
//! free otherwise). Calls are seen through the tracing hooks: profiling turns `use_tracing`
//! on, and the `call`/`return` events (also fired for generator resumes and yields, and for
//! returns by exception) push and pop a per-thread stack. Nothing here allocates Python
//! objects, so the profiler does not disturb what it measures.

use crate::builtins::PyCode;
use crate::{Py, PyRef};
use core::cell::{Cell, RefCell};
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::collections::{HashMap, HashSet};

/// Threads that are profiling; the counters run while this is above zero.
static PROFILING_THREADS: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static FREES: Cell<u64> = const { Cell::new(0) };
    static STATE: RefCell<Option<Profile>> = const { RefCell::new(None) };
}

/// Per code object totals.
pub struct Entry {
    pub code: PyRef<PyCode>,
    pub calls: u64,
    pub allocs: u64,
    pub frees: u64,
    /// calls that allocated nothing
    pub alloc_free_calls: u64,
    /// calls whose frees were at least their allocations
    pub neutral_calls: u64,
    /// calls that kept at most one new object (a fresh result, as a fip function may return)
    pub result_only_calls: u64,
    pub min_net: i64,
    pub max_net: i64,
}

struct Profile {
    /// every code object, or only the watched ones
    all: bool,
    watched: HashSet<usize>,
    /// (code address, allocations and frees at entry)
    stack: Vec<(usize, u64, u64)>,
    table: HashMap<usize, Entry>,
}

#[inline(always)]
pub fn on_alloc() {
    if PROFILING_THREADS.load(Relaxed) != 0 {
        ALLOCS.with(|c| c.set(c.get() + 1));
    }
}

#[inline(always)]
pub fn on_free() {
    if PROFILING_THREADS.load(Relaxed) != 0 {
        FREES.with(|c| c.set(c.get() + 1));
    }
}

/// (allocations, frees) counted on this thread so far.
#[must_use]
pub fn counters() -> (u64, u64) {
    (ALLOCS.with(Cell::get), FREES.with(Cell::get))
}

/// Whether this thread profiles (keeps `use_tracing` on).
#[must_use]
pub fn thread_active() -> bool {
    STATE.with(|s| s.borrow().is_some())
}

/// Start profiling this thread. `all`: every code object; otherwise only watched ones.
pub fn start(all: bool) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        match s.as_mut() {
            Some(p) => p.all |= all,
            None => {
                PROFILING_THREADS.fetch_add(1, Relaxed);
                *s = Some(Profile {
                    all,
                    watched: HashSet::new(),
                    stack: Vec::new(),
                    table: HashMap::new(),
                });
            }
        }
    });
}

/// Record calls of `code` even when not profiling every code object; starts profiling.
pub fn watch(code: &Py<PyCode>) {
    start(false);
    STATE.with(|s| {
        if let Some(p) = s.borrow_mut().as_mut() {
            p.watched.insert(code as *const Py<PyCode> as usize);
        }
    });
}

/// Stop profiling this thread and return what was recorded.
pub fn stop() -> Vec<Entry> {
    let p = STATE.with(|s| s.borrow_mut().take());
    match p {
        Some(p) => {
            PROFILING_THREADS.fetch_sub(1, Relaxed);
            p.table.into_values().collect()
        }
        None => Vec::new(),
    }
}

/// A snapshot of what was recorded so far, without stopping.
#[must_use]
pub fn snapshot() -> Vec<Entry> {
    STATE.with(|s| {
        s.borrow().as_ref().map_or_else(Vec::new, |p| {
            p.table
                .values()
                .map(|e| Entry {
                    code: e.code.clone(),
                    ..*e
                })
                .collect()
        })
    })
}

/// A `call` (`true`) or `return` (`false`) event of the current frame.
pub(crate) fn event(call: bool) {
    // SAFETY: synchronous inspection of the current thread's active chain.
    let frame =
        unsafe { crate::frame::first_complete_iframe(crate::vm::thread::get_current_frame()) };
    if frame.is_null() {
        return;
    }
    // SAFETY: the frame is alive on this thread's chain for the duration of the event.
    let code: &Py<PyCode> = unsafe { (*frame).code() };
    let addr = code as *const Py<PyCode> as usize;
    let (a, f) = counters();
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let Some(p) = s.as_mut() else { return };
        if call {
            if p.all || p.watched.contains(&addr) {
                p.stack.push((addr, a, f));
            }
            return;
        }
        // pop to the matching entry (a missed return event must not shift every later one)
        let Some(i) = p.stack.iter().rposition(|e| e.0 == addr) else {
            return;
        };
        let (_, a0, f0) = p.stack[i];
        p.stack.truncate(i);
        let (da, df) = (a - a0, f - f0);
        let net = da as i64 - df as i64;
        let e = p.table.entry(addr).or_insert_with(|| Entry {
            code: code.to_owned(),
            calls: 0,
            allocs: 0,
            frees: 0,
            alloc_free_calls: 0,
            neutral_calls: 0,
            result_only_calls: 0,
            min_net: i64::MAX,
            max_net: i64::MIN,
        });
        e.calls += 1;
        e.allocs += da;
        e.frees += df;
        e.alloc_free_calls += u64::from(da == 0);
        e.neutral_calls += u64::from(net <= 0);
        e.result_only_calls += u64::from(net <= 1);
        e.min_net = e.min_net.min(net);
        e.max_net = e.max_net.max(net);
    });
}
