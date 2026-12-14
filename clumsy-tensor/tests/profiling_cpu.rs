//! CPU range checks in a dedicated test target: the allocation counter is process-wide.
use clumsy_tensor::{
    Tensor,
    profiling,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

struct Counting;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, bytes: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(pointer, layout, bytes) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[clumsy_compute_macros::test]
async fn cpu_ranges_preserve_values_unwinding_and_allocation_counts() {
    profiling::range(c"test.warmup", 0, || {});
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for i in 0..1000 {
        assert_eq!(profiling::range(c"test.allocation", i, || std::hint::black_box(i)), i);
    }
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    assert_eq!(allocations, 0, "warmed ranges must not allocate through Rust");

    let result = profiling::range(c"test.outer", 42, || profiling::range(c"test.inner", 7, || 42));
    assert_eq!(result, 42);
    let early: Result<(), u8> = profiling::range(c"test.early_return", 0, || Err(1));
    assert_eq!(early, Err(1));
    assert!(
        std::panic::catch_unwind(|| profiling::range(c"test.unwind", 0, || panic!("intentional profiling unwind")))
            .is_err()
    );
    profiling::range(c"test.after_unwind", 0, || {});

    let a = Tensor::from_slice(&[1f32, 2., 3.], &[3]).unwrap();
    let b = Tensor::from_slice(&[10f32], &[]).unwrap();
    let sum = a.add(&b).await.unwrap();
    assert_eq!(sum.as_slice::<f32>().unwrap(), &[11., 12., 13.]);
    let difference = a.map_binary(&b, &clumsy_compute::ops::Sub).await.unwrap();
    assert_eq!(difference.as_slice::<f32>().unwrap(), &[-9., -8., -7.]);
    assert_eq!(
        a.to_device(&clumsy_tensor::Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        &[1., 2., 3.]
    );
    let wrong_dtype = Tensor::from_slice(&[1u8], &[]).unwrap();
    assert!(a.add(&wrong_dtype).await.is_err());
    assert_eq!(a.add(&b).await.unwrap().as_slice::<f32>().unwrap(), &[11., 12., 13.]);
    println!("PROFILING_CPU_PASS warmed_ranges=1000 rust_allocations={allocations}");
}
