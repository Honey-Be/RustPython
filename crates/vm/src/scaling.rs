//! Multi-thread scaling features of the fip-beam research fork, behind one switch.
//!
//! Each feature is on if its own variable `RUSTPYTHON_<NAME>` says `1` (off if `0`);
//! when that is unset, `RUSTPYTHON_SCALING` decides for all of them the same way; when
//! that is unset too, the build decides: on with the `scaling-default` feature (the
//! `fipbeam` build turns it on), off otherwise. Every value is read once, at first use.
//!
//! What each one changes, and what it costs, is in the feature's own documentation:
//! [`GC_NURSERY`], [`DICT_BRAVO`], [`DEFERRED_DEFS`], [`DEFERRED_VALUES`], [`GC_ADAPTIVE`].

/// Per-thread nursery shards in front of gen0 (`gc_state`).
pub const GC_NURSERY: &str = "GC_NURSERY";
/// Reader-biased dict lock for cached global loads (`dict_inner::bravo`).
pub const DICT_BRAVO: &str = "DICT_BRAVO";
/// Deferred reference counting for module- and class-level functions (`frame`).
pub const DEFERRED_DEFS: &str = "DEFERRED_DEFS";
/// Deferred reference counting for values read through cached global loads (`frame`).
pub const DEFERRED_VALUES: &str = "DEFERRED_VALUES";
/// Gen0 threshold that grows after young collections that freed nothing (`gc_state`).
pub const GC_ADAPTIVE: &str = "GC_ADAPTIVE";

/// All of them, in the order `_greenproc.scaling()` reports them.
pub const ALL: [&str; 5] = [
    GC_NURSERY,
    DICT_BRAVO,
    DEFERRED_DEFS,
    DEFERRED_VALUES,
    GC_ADAPTIVE,
];

fn flag(var: &str) -> Option<bool> {
    match rustpython_host_env::os::var_os(var)?.to_str()? {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

/// Whether the feature `name` (one of [`ALL`]) is on. Not cached: call sites keep the answer.
#[must_use]
pub fn enabled(name: &str) -> bool {
    flag(&format!("RUSTPYTHON_{name}"))
        .or_else(|| flag("RUSTPYTHON_SCALING"))
        .unwrap_or(cfg!(feature = "scaling-default"))
}

/// Values that cannot be part of a reference cycle are never tracked by the cycle collector:
/// an exact tuple whose items are all atomic or are themselves exact tuples or frozensets
/// that are not tracked (immutable values built bottom-up, as fip code builds them). Such a
/// tuple is untracked from birth (`builtins::tuple`), and a collection stops tracking the tuples that
/// became acyclic because their items were untracked meanwhile (`gc_state`).
///
/// Its own switch, `RUSTPYTHON_ACYCLIC=1`, off by default and not part of `RUSTPYTHON_SCALING`.
/// Read once.
#[must_use]
pub fn acyclic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("RUSTPYTHON_ACYCLIC").unwrap_or(false))
}

/// Whether `item` can be part of a reference cycle that runs through an immutable container
/// holding it, under the [`acyclic`] rule (or the older atomic-only rule when it is off).
#[must_use]
pub fn may_close_cycle(item: &crate::PyObject) -> bool {
    use crate::{AsObject, class::StaticType};
    if !item.gc_may_have_edges() {
        return false;
    }
    if !acyclic() || item.is_gc_tracked() {
        return true;
    }
    // exact, untracked, immutable: acyclic for its whole lifetime
    let cls = item.class();
    let exact = |t: Option<&crate::builtins::PyTypeRef>| t.is_some_and(|t| cls.is(t));
    !(exact(crate::builtins::PyTuple::static_cell().get())
        || exact(crate::builtins::PyFrozenSet::static_cell().get()))
}

/// Finished generator and coroutine frames are kept per thread and reused by the next
/// generator or coroutine of the same function (fip-beam B6-1): when a frame runs to its end
/// and nothing else refers to it, its cell is the one the next coroutine of that code needs.
///
/// Its own switch, `RUSTPYTHON_CORO_REUSE=1`, off by default and not part of
/// `RUSTPYTHON_SCALING`. Read once.
#[must_use]
pub fn coro_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("RUSTPYTHON_CORO_REUSE").unwrap_or(false))
}

/// Suspended `await` chains are kept as zippers (fip-beam A6-4): when the innermost coroutine
/// of a chain yields, the levels that only pass the value on stay claimed and linked to each
/// other, and the next `send` into the outermost coroutine enters the innermost one directly,
/// in time independent of the chain's depth. Any other use of a level (its own `send`,
/// `throw`, `close`, `cr_await`, a claim from another thread) first turns the chain back into
/// ordinary suspended coroutines. Its own switch, `RUSTPYTHON_AWAIT_ZIPPER=1`, off by default.
/// Not available where threads keep a frame list of their own (non-unix threading builds).
#[must_use]
pub fn await_zipper() -> bool {
    #[cfg(all(not(unix), feature = "threading"))]
    {
        false
    }
    #[cfg(not(all(not(unix), feature = "threading")))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| flag("RUSTPYTHON_AWAIT_ZIPPER").unwrap_or(false))
    }
}

/// The native `_asyncio` Future and Task take their direct paths (fip-beam B6-6): a task step
/// enters the task's context and resumes a builtin coroutine without looking up and calling
/// `Context.run` and `coro.send`, `await` on a native future reads its state without calling
/// `done()` and `result()`, a finished `await` hands its result over without a
/// `StopIteration` object, and a result is moved out of a future nothing else refers to.
/// Its own switch, `RUSTPYTHON_ASYNCIO_FIP=1`, off by default. Read once.
#[must_use]
pub fn asyncio_fip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("RUSTPYTHON_ASYNCIO_FIP").unwrap_or(false))
}

/// Experimental (fip-beam B6-5): how the interpreter recognizes an `await become(func, *args)`
/// object, whose type lives in `_greenproc`: the function and the arguments, or `None` for any
/// other object. Set by `_greenproc` the first time it makes one.
pub type BecomeParts =
    fn(&crate::PyObject) -> Option<(crate::PyObjectRef, Vec<crate::PyObjectRef>)>;

/// See [`BecomeParts`].
pub static BECOME_PARTS: std::sync::OnceLock<BecomeParts> = std::sync::OnceLock::new();
