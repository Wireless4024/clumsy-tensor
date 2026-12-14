//! Check the actual narrow arithmetic and CPU executor, not an isolated helper.
use clumsy_compute::{
    BF16,
    Cast,
    Contiguous,
    F8E4M3FN,
    F8E4M3FNx4,
    F8E5M2,
    F16,
    F16x2,
    FusedMulAdd,
    RawTensor,
    Simd128,
    memory::Global,
    ops::Fma,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};
struct Count;
thread_local! {static ACTIVE:Cell<bool>=const{Cell::new(false)};static ALLOCS:Cell<usize>=const{Cell::new(0)};}
fn note() {
    if ACTIVE.try_with(|x| x.get()).unwrap_or(false) {
        let _ = ALLOCS.try_with(|x| x.set(x.get() + 1));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        System.realloc(p, l, n)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
#[test]
fn scalar_packed_packet_and_cascade_fma_allocate_nothing() {
    macro_rules! run {
        ($ty:ty) => {{
            let a = [<$ty>::from_f32(2.0); 97];
            let b = [<$ty>::from_f32(3.0); 97];
            let c = [<$ty>::from_f32(0.5); 97];
            let mut out = [<$ty>::from_bits(0); 97];
            ALLOCS.with(|x| x.set(0));
            ACTIVE.with(|x| x.set(true));
            unsafe {
                let layout = Contiguous::new(97);
                RawTensor::new(Global::from(&a), layout).map3(
                    &RawTensor::new(Global::from(&b), layout),
                    &RawTensor::new(Global::from(&c), layout),
                    &RawTensor::new(Global::from(&mut out), layout),
                    &Fma::default(),
                );
            }
            std::hint::black_box(out);
            ACTIVE.with(|x| x.set(false));
            assert_eq!(ALLOCS.with(|x| x.get()), 0);
        }};
    }
    run!(F16);
    run!(BF16);
    run!(F8E4M3FN);
    run!(F8E5M2);
    let a = F16x2::from_lanes([2.0f32.conv(), 3.0f32.conv()]);
    let b = F8E4M3FNx4::from_lanes([2.0f32.conv(); 4]);
    ALLOCS.with(|x| x.set(0));
    ACTIVE.with(|x| x.set(true));
    std::hint::black_box(a.mul_add(a, a));
    std::hint::black_box(b.mul_add(b, b));
    let x = Simd128::splat(b);
    std::hint::black_box(x.mul_add(x, x));
    ACTIVE.with(|x| x.set(false));
    assert_eq!(ALLOCS.with(|x| x.get()), 0);
}
