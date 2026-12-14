use clumsy_compute::{
    Layout,
    Strided,
    element::{
        offsets,
        offsets_unchecked,
    },
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout as AllocationLayout,
        System,
    },
    cell::Cell,
};
struct Count;
thread_local! {
    static ACTIVE:Cell<bool>=const{Cell::new(false)};
    static ALLOCS:Cell<usize>=const{Cell::new(0)};
}
fn note() {
    if ACTIVE.try_with(|v| v.get()).unwrap_or(false) {
        let _ = ALLOCS.try_with(|v| v.set(v.get() + 1));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: AllocationLayout) -> *mut u8 {
        note();
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: AllocationLayout) -> *mut u8 {
        note();
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: AllocationLayout, n: usize) -> *mut u8 {
        note();
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocationLayout) {
        System.dealloc(p, l)
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
#[test]
fn projection_has_no_allocation_or_metadata_expansion() {
    let dims = [2u32, 3, 5];
    let strides = [30u32, 8, 1];
    let domain = (30, &dims[..], &strides[..]);
    let fixed = Strided::new([2, 3, 5], [0, 0, 1]);
    ALLOCS.with(|v| v.set(0));
    ACTIVE.with(|v| v.set(true));
    for i in 0..30 {
        std::hint::black_box(offsets(i, &domain, |a| [domain.stride(a), fixed.stride(a)]));
        std::hint::black_box(unsafe {
            offsets_unchecked(i, &domain, |a| [domain.stride_unchecked(a), fixed.stride_unchecked(a)])
        });
    }
    ACTIVE.with(|v| v.set(false));
    assert_eq!(ALLOCS.with(|v| v.get()), 0);
}
