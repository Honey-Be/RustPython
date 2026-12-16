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
