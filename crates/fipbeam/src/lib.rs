//! Experimental allocator hooks for green processes (see `_greenproc`).
//!
//! With the `fork` feature, [`ForkMi`] is a global allocator on the Honey-Be/mimalloc fork that
//! allocates in the heap set with [`set_current_heap`] (a per-process heap while a process runs on
//! a worker thread), and the heap and batch functions call the fork's extensions. Without the
//! feature every function here is a no-op, so callers do not need to be feature-gated.

#![allow(unsafe_code)]
#![no_std]

extern crate std;

use core::ffi::c_void;

/// An opaque `mi_heap_t*` (null when heaps are not available).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heap(*mut c_void);

// SAFETY: a heap handle is only a pointer; the runtime moves it between threads only together with
// the process that owns it, and the fork's heap functions are thread-safe for that use.
unsafe impl Send for Heap {}
unsafe impl Sync for Heap {}

impl Heap {
    pub const NULL: Self = Self(core::ptr::null_mut());

    #[must_use]
    pub fn is_null(self) -> bool {
        self.0.is_null()
    }
}

/// Whether the fork is linked (heaps and batching do something).
pub const ENABLED: bool = cfg!(feature = "fork");

#[cfg(feature = "fork")]
mod ffi {
    use core::ffi::c_void;
    unsafe extern "C" {
        pub(crate) fn mi_malloc_aligned(size: usize, align: usize) -> *mut c_void;
        pub(crate) fn mi_zalloc_aligned(size: usize, align: usize) -> *mut c_void;
        pub(crate) fn mi_realloc_aligned(p: *mut c_void, size: usize, align: usize) -> *mut c_void;
        pub(crate) fn mi_free(p: *mut c_void);
        pub(crate) fn mi_heap_malloc_aligned(
            h: *mut c_void,
            size: usize,
            align: usize,
        ) -> *mut c_void;
        pub(crate) fn mi_heap_zalloc_aligned(
            h: *mut c_void,
            size: usize,
            align: usize,
        ) -> *mut c_void;
        pub(crate) fn mi_heap_new() -> *mut c_void;
        pub(crate) fn mi_heap_delete(h: *mut c_void);
        pub(crate) fn mi_heap_transfer(dst: *mut c_void, src: *mut c_void) -> bool;
        pub(crate) fn mi_thread_free_batch(enable: bool);
        pub(crate) fn mi_thread_free_flush();
        pub(crate) fn mi_thread_free_batch_pending() -> usize;
        pub(crate) fn mi_thread_free_batch_stats(
            batched: *mut usize,
            pushes: *mut usize,
            bypassed: *mut usize,
        );
    }
}

#[cfg(feature = "fork")]
std::thread_local! {
    static CURRENT_HEAP: core::cell::Cell<*mut c_void> = const { core::cell::Cell::new(core::ptr::null_mut()) };
}

/// Allocate in `heap` on this thread from now on (`Heap::NULL` = the thread's default heap).
#[inline]
pub fn set_current_heap(heap: Heap) {
    #[cfg(feature = "fork")]
    let _ = CURRENT_HEAP.try_with(|c| c.set(heap.0));
    #[cfg(not(feature = "fork"))]
    let _ = heap;
}

/// A new heap (null without the fork).
#[must_use]
pub fn heap_new() -> Heap {
    #[cfg(feature = "fork")]
    return Heap(unsafe { ffi::mi_heap_new() });
    #[cfg(not(feature = "fork"))]
    Heap::NULL
}

/// Delete a heap; its live blocks move to the default heap.
pub fn heap_delete(heap: Heap) {
    #[cfg(feature = "fork")]
    if !heap.is_null() {
        unsafe { ffi::mi_heap_delete(heap.0) }
    }
    #[cfg(not(feature = "fork"))]
    let _ = heap;
}

/// Move all live blocks of `src` into `dst` and keep `src` (empty) for reuse.
#[must_use]
pub fn heap_transfer(dst: Heap, src: Heap) -> bool {
    #[cfg(feature = "fork")]
    if !dst.is_null() && !src.is_null() {
        return unsafe { ffi::mi_heap_transfer(dst.0, src.0) };
    }
    let _ = (dst, src);
    false
}

/// Batch this thread's cross-thread frees (disabling flushes).
pub fn free_batch(enable: bool) {
    #[cfg(feature = "fork")]
    unsafe {
        ffi::mi_thread_free_batch(enable)
    }
    #[cfg(not(feature = "fork"))]
    let _ = enable;
}

/// Push this thread's batched cross-thread frees (cheap when there are none).
#[inline]
pub fn free_flush() {
    #[cfg(feature = "fork")]
    unsafe {
        ffi::mi_thread_free_flush()
    }
}

/// Blocks batched by this thread but not yet pushed.
#[must_use]
pub fn free_pending() -> usize {
    #[cfg(feature = "fork")]
    return unsafe { ffi::mi_thread_free_batch_pending() };
    #[cfg(not(feature = "fork"))]
    0
}

/// (blocks batched, chains pushed, times bypassed) by this thread so far.
#[must_use]
pub fn free_batch_stats() -> (usize, usize, usize) {
    #[cfg(feature = "fork")]
    {
        let (mut b, mut p, mut x) = (0, 0, 0);
        unsafe { ffi::mi_thread_free_batch_stats(&mut b, &mut p, &mut x) };
        (b, p, x)
    }
    #[cfg(not(feature = "fork"))]
    (0, 0, 0)
}

/// Global allocator on the fork that allocates in the thread's current heap.
#[cfg(feature = "fork")]
pub struct ForkMi;

#[cfg(feature = "fork")]
impl ForkMi {
    #[inline]
    fn heap() -> *mut c_void {
        CURRENT_HEAP
            .try_with(core::cell::Cell::get)
            .unwrap_or(core::ptr::null_mut())
    }
}

#[cfg(feature = "fork")]
// SAFETY: forwards to mimalloc, which satisfies the `GlobalAlloc` contract for any size/alignment.
unsafe impl core::alloc::GlobalAlloc for ForkMi {
    #[inline]
    unsafe fn alloc(&self, l: core::alloc::Layout) -> *mut u8 {
        let h = Self::heap();
        unsafe {
            if h.is_null() {
                ffi::mi_malloc_aligned(l.size(), l.align()).cast()
            } else {
                ffi::mi_heap_malloc_aligned(h, l.size(), l.align()).cast()
            }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: core::alloc::Layout) -> *mut u8 {
        let h = Self::heap();
        unsafe {
            if h.is_null() {
                ffi::mi_zalloc_aligned(l.size(), l.align()).cast()
            } else {
                ffi::mi_heap_zalloc_aligned(h, l.size(), l.align()).cast()
            }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, _l: core::alloc::Layout) {
        unsafe { ffi::mi_free(p.cast()) }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: core::alloc::Layout, n: usize) -> *mut u8 {
        // realloc stays in the block's own heap (mimalloc semantics)
        unsafe { ffi::mi_realloc_aligned(p.cast(), n, l.align()).cast() }
    }
}
