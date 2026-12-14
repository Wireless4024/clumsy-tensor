//! Same thread-local counting method as core's allocation tests.
use clumsy_compute::{
    BF16x2,
    Cast,
    F4E2M1FNx2,
    F4E2M1FNx4,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2x2,
    F8E5M2x4,
    F16x2,
    Packed,
};
use std::alloc::{
    GlobalAlloc,
    Layout,
    System,
};
use std::cell::Cell;

struct CountAlloc;
thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}
fn note() {
    if ACTIVE.try_with(|active| active.get()).unwrap_or(false) {
        let _ = COUNT.try_with(|n| n.set(n.get() + 1));
    }
}
unsafe impl GlobalAlloc for CountAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        System.alloc_zeroed(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        System.realloc(ptr, layout, new_size)
    }
}
#[global_allocator]
static ALLOCATOR: CountAlloc = CountAlloc;

#[test]
fn packed_construction_mapping_and_conversion_allocate_nothing() {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|v| v.set(false));
        }
    }
    COUNT.with(|n| n.set(0));
    ACTIVE.with(|v| v.set(true));
    let stop = Stop;
    for i in 0..64 {
        let values = std::hint::black_box([i as f32, -(i as f32), 0.0, 1.5]);
        macro_rules! pair {
            ($ty:ty) => {{
                let pack = [values[0], values[1]].conv::<$ty>();
                let pack = <$ty>::from_lanes(pack.lanes());
                let pack = pack.map_lanes2(pack, |a, _| a).map_lanes(|a| a);
                std::hint::black_box(pack.conv::<[f32; 2]>());
                std::hint::black_box(<$ty>::splat(pack.lanes()[0]));
            }};
        }
        pair!(F16x2);
        pair!(BF16x2);
        pair!(F8E4M3FNx2);
        pair!(F8E5M2x2);
        pair!(F4E2M1FNx2);
        macro_rules! quad {
            ($ty:ty) => {{
                let pack = values.conv::<$ty>();
                let pack = <$ty>::from_lanes(pack.lanes()).map_lanes(|a| a);
                std::hint::black_box(pack.conv::<[f64; 4]>());
            }};
        }
        quad!(F8E4M3FNx4);
        quad!(F8E5M2x4);
        quad!(F4E2M1FNx4);
    }
    drop(stop);
    assert_eq!(COUNT.with(|n| n.get()), 0);
}
