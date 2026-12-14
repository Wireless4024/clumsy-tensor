use clumsy_tensor::operation::{
    self as api,
    Forward,
    ForwardContext,
    Operation,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};

struct Counter;
thread_local! {static ACTIVE:Cell<bool>=const {Cell::new(false)};static COUNTS:Cell<[usize;2]>=const {Cell::new([0;2])};}
fn note(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|v| {
            let [n, b] = v.get();
            v.set([n + 1, b + bytes]);
        });
    }
}
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(n);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Counter = Counter;
async fn measured<T>(work: impl AsyncFnOnce() -> T) -> (T, [usize; 2]) {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|v| v.set(false));
        }
    }
    COUNTS.with(|v| v.set([0; 2]));
    ACTIVE.with(|v| v.set(true));
    let stop = Stop;
    let value = work().await;
    drop(stop);
    (value, COUNTS.with(Cell::get))
}
struct Identity {
    saves: usize,
}
impl Operation for Identity {
    const KEY: &'static str = "test.producer-allocation";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl Vjp<1, 1> for Identity {}
impl TensorOperation<1, 1> for Identity {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        Ok([OutputSpec {
            value: x.clone(),
            cotangent: g.clone(),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(x.clone(), |s| {
            for _ in 0..self.saves {
                drop(s.input(0)?);
            }
            Ok(self)
        })
    }
}
#[clumsy_compute_macros::test]
async fn production_inference_and_save_inventory_costs_are_separate() -> Result<()> {
    let x = [Tensor::from_slice(&[2f32; 17], &[17])?];
    drop(api::invoke(Identity { saves: 3 }, &x).await?);
    let (without_saves, baseline) = measured(async || api::invoke(Identity { saves: 0 }, &x).await.unwrap()).await;
    let (inference, count) = measured(async || api::invoke(Identity { saves: 3 }, &x).await.unwrap()).await;
    // Task-local no_grad scopes allocate; inactive saves must not add to that cost.
    assert!(!without_saves.requires_grad());
    assert!(!inference.requires_grad());
    assert_eq!(count, baseline);
    println!("PRODUCER_INFERENCE allocations={} bytes={}", count[0], count[1]);
    let x = [x[0].with_grad()?];
    let mut counts = Vec::new();
    for saves in 0..=3 {
        drop(api::invoke(Identity { saves }, &x).await?);
        let (value, count) = measured(async || api::invoke(Identity { saves }, &x).await.unwrap()).await;
        assert!(value.requires_grad());
        assert!(value.shares_storage(&x[0]));
        assert_ne!(value.id(), x[0].id());
        println!(
            "PRODUCER_RECORD saves={saves} allocations={} bytes={}",
            count[0], count[1]
        );
        counts.push(count);
        drop(value);
    }
    assert_eq!(
        counts[1][0] - counts[0][0],
        2,
        "first managed save adds marker and inventory, not per-save boxes"
    );
    assert_eq!(counts[1], counts[2]);
    assert_eq!(counts[2], counts[3]);
    Ok(())
}
