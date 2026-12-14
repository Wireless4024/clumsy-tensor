//! Header/adapter allocations, not timing. Inputs and vector capacity are retained.
use clumsy_nn::*;
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
    hint::black_box,
};
struct Count;
thread_local! { static ACTIVE: Cell<bool> = const { Cell::new(false) }; static COUNTS: Cell<[usize; 2]> = const { Cell::new([0; 2]) }; }
fn note(index: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|counts| {
            let mut n = counts.get();
            n[index] += 1;
            counts.set(n);
        });
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(0);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        note(0);
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        note(1);
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
async fn measured(work: impl AsyncFnOnce()) -> [usize; 2] {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|value| value.set(false));
        }
    }
    COUNTS.with(|value| value.set([0; 2]));
    ACTIVE.with(|value| value.set(true));
    let stop = Stop;
    work().await;
    drop(stop);
    COUNTS.with(Cell::get)
}
struct Identity;
#[module]
impl ModuleImpl for Identity {
    async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> {
        Ok(xs.clone())
    }
}
struct Pair;
#[module]
impl ModuleImpl for Pair {
    async fn forward_impl(&self, [xs, ys]: &[Tensor; 2]) -> Result<[Tensor; 2]> {
        Ok([xs.clone(), ys.clone()])
    }
}
#[clumsy_compute_macros::test]
async fn typed_forward_and_warmed_erasure_allocate_no_adapter_buffers() -> Result<()> {
    let one = [Tensor::from_slice(&[7u32], &[])?];
    let pair = [one[0].clone(), Tensor::from_slice(&[9u32], &[])?];
    assert_eq!(
        measured(async || for _ in 0..1000 {
            black_box(Identity.forward_single(&one[0]).await.unwrap());
        })
        .await,
        [0, 0]
    );
    assert_eq!(
        measured(async || for _ in 0..1000 {
            black_box(Pair.forward(&pair).await.unwrap());
        })
        .await,
        [0, 0]
    );
    let dynamic = DynModule::new(Pair);
    let mut out = Vec::with_capacity(2);
    dynamic.forward_into(&pair, &mut out, false).await?;
    assert_eq!(
        measured(async || for _ in 0..1000 {
            dynamic.forward_into(&pair, &mut out, false).await.unwrap();
            black_box(out.len());
        })
        .await,
        [1000, 1000]
    ); // One owned future per erased call; no argument/output buffers.
    assert!(out[0].shares_storage(&pair[0]));
    assert!(out[1].shares_storage(&pair[1]));
    println!("MODULE_ALLOCATIONS_PASS typed_tensor=0 typed_array=0 erased_future=1 iterations=1000");
    Ok(())
}
