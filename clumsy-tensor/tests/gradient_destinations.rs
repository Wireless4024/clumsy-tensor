//! Destination reuse counts actual payload allocations, not only leaf addresses.
//! The allocator follows tests/allocations.rs; graph/hash-table allocations are
//! counted separately from the exact N-element numerical allocation size.
use clumsy_compute::ops::{
    UAdd,
    UMul,
    UPowi,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    GradStore,
    Result,
    Tensor,
    TensorError,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};

struct CountAlloc;
thread_local! {
    static ACTIVE:Cell<bool>=const{Cell::new(false)};
    static PAYLOAD_BYTES:Cell<usize>=const{Cell::new(0)};
    static COUNTS:Cell<[usize;2]>=const{Cell::new([0;2])};
}
fn note(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|n| {
            let mut counts = n.get();
            counts[0] += 1;
            if bytes == PAYLOAD_BYTES.with(Cell::get) {
                counts[1] += 1;
            }
            n.set(counts);
        });
    }
}
unsafe impl GlobalAlloc for CountAlloc {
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
static ALLOCATOR: CountAlloc = CountAlloc;
async fn measured(bytes: usize, work: impl AsyncFnOnce()) -> [usize; 2] {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|s| s.set(false));
        }
    }
    COUNTS.with(|s| s.set([0; 2]));
    PAYLOAD_BYTES.with(|s| s.set(bytes));
    ACTIVE.with(|s| s.set(true));
    let stop = Stop;
    work().await;
    drop(stop);
    COUNTS.with(Cell::get)
}

#[clumsy_compute_macros::test]
async fn direct_leaf_backward_allocates_one_payload_once_and_none_on_reuse() {
    const N: usize = 65_537;
    let x = Tensor::from_vec(vec![2f32; N], &[N]).unwrap().with_grad().unwrap();
    let y = x.apply(UPowi(3)).await.unwrap();
    let seed = Tensor::from_vec(vec![1f32; N], &[N]).unwrap();
    let mut store = GradStore::new();
    let cold = measured(N * 4, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
    let address = store.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap().as_ptr();
    store.reset();
    let warm = measured(N * 4, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
    let add = measured(N * 4, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap(), [24f32; N]);
    assert_eq!(
        address,
        store.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap().as_ptr()
    );
    assert_eq!(cold[1], 1, "only the persistent gradient payload");
    assert_eq!(warm[1], 0, "overwrite must not allocate a contribution or seed copy");
    assert_eq!(add[1], 0, "accumulation must be fused into the existing destination");
    println!("GRAD_PAYLOAD_ALLOCATIONS cold={cold:?} overwrite={warm:?} add={add:?}");
}

#[clumsy_compute_macros::test]
async fn bf16_direct_leaf_reuses_its_declared_gradient_payload() -> Result<()> {
    const N: usize = 65_537;
    for (dtype, bytes) in [(DType::BF16, N * 2), (DType::F32, N * 4)] {
        let x = Tensor::from_vec(vec![BF16::ONE; N], &[N])?.with_grad_dtype(dtype)?;
        let y = x.mul_scalar(BF16::from_f32(0.75)).await?;
        let seed = Tensor::from_vec(vec![1f32; N], &[N])?.to_dtype(dtype).await?;
        let mut store = GradStore::new();
        let cold = measured(bytes, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
        let alias = store.get(&x)?.unwrap().clone();
        store.reset();
        let overwrite = measured(bytes, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
        let add = measured(bytes, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
        assert_eq!(cold[1], 1, "only the persistent {dtype:?} destination");
        assert_eq!(overwrite[1], 0, "no {dtype:?} overwrite contribution");
        assert_eq!(add[1], 0, "no {dtype:?} Add contribution");
        assert!(destination_values(&alias).await?.iter().all(|&v| v == 1.5));
        println!("BF16_GRAD_PAYLOADS dtype={dtype:?} cold={cold:?} overwrite={overwrite:?} add={add:?}");
    }
    Ok(())
}

fn declared(value: f32, dtype: DType) -> f32 {
    if dtype == DType::BF16 {
        BF16::from_f32(value).to_f32()
    } else {
        value
    }
}

async fn destination_values(value: &Tensor) -> Result<Box<[f32]>> {
    let host = value.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    Ok(host.as_slice::<f32>()?.to_vec().into_boxed_slice())
}

async fn destination_seed(value: f32, width: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(&vec![value; 19 * width], &[19, width], device)
        .await?
        .to_dtype(dtype)
        .await?
        .narrow(0, 1, 17)?
        .permute(&[1, 0])
}

#[clumsy_compute_macros::test]
async fn bf16_direct_destinations_preserve_rounding_views_and_aliases() -> Result<()> {
    let device = Device::from_env()?;
    let factor = BF16::from_f32(1.1);
    for dtype in [DType::BF16, DType::F32] {
        for width in [0, 1, 17] {
            // Nonzero origin, a transposed logical domain, and a non-block-sized tail.
            let x = destination_seed(0.25, width, DType::BF16, &device)
                .await?
                .with_grad_dtype(dtype)?;
            let y = x.mul_scalar(factor).await?;
            let mut store = GradStore::new();
            let mut expected = 0.;
            let mut alias = None;
            for value in [-1., 1.007_812_5, -0.007_812_5, 1.000_013_6, -1.000_013_6] {
                let seed = destination_seed(value, width, dtype, &device).await?;
                let contribution = declared(declared(value, dtype) * factor.to_f32(), dtype);
                expected = declared(expected + contribution, dtype);
                store.accumulate(&y, Some(&seed)).await?;
                let retained = alias.get_or_insert_with(|| store.get(&x).unwrap().unwrap().clone());
                assert_eq!(retained.dtype(), dtype);
                for actual in destination_values(retained).await? {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "{dtype:?}, width={width}, seed={value}"
                    );
                }
            }
            let alias = alias.unwrap();
            // Reusing the retained destination as the seed must snapshot it before writing.
            store.reset();
            store.accumulate(&y, Some(&alias)).await?;
            expected = declared(expected * factor.to_f32(), dtype);
            assert!(
                destination_values(&alias)
                    .await?
                    .iter()
                    .all(|v| v.to_bits() == expected.to_bits())
            );
            assert!(
                backward(&y, Some(&alias), BackwardMode::Recorded).await.is_err(),
                "BF16 unary remains terminal-only"
            );
            if dtype == DType::BF16 {
                let saved_view = alias.reshape(&[width, 17])?;
                let aliased_forward = x.mul(&saved_view).await?;
                let seed = destination_seed(1., width, dtype, &device).await?;
                let error = store.accumulate(&aliased_forward, Some(&seed)).await.unwrap_err();
                assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
                assert!(
                    destination_values(&alias)
                        .await?
                        .iter()
                        .all(|v| v.to_bits() == expected.to_bits())
                );
            }
            store.reset();
            let nan = destination_seed(f32::NAN, width, dtype, &device).await?;
            store.accumulate(&y, Some(&nan)).await?;
            assert!(destination_values(&alias).await?.iter().all(|v| v.is_nan()));
            store.reset();
            let negative_zero = destination_seed(-0., width, dtype, &device).await?;
            store.accumulate(&y, Some(&negative_zero)).await?;
            assert!(
                destination_values(&alias)
                    .await?
                    .iter()
                    .all(|v| v.to_bits() == (-0f32).to_bits())
            );
        }
    }
    println!("BF16_DESTINATION_CONTRACTS device={device:?}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn captured_backward_rejects_before_allocating_an_implicit_seed() {
    let x = Tensor::from_slice(&[2f32; 17], &[17]).unwrap().with_grad().unwrap();
    let seed = Tensor::from_slice(&[1f32; 17], &[17]).unwrap();
    for method in 0..6 {
        let mut store = GradStore::new();
        let captured = clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("x", &x)?;
            let count = measured(size_of::<f32>(), async || {
                let result = match method {
                    0 => backward(&x, None, BackwardMode::Detached).await.map(|_| ()),
                    1 => backward(&x, None, BackwardMode::Recorded).await.map(|_| ()),
                    2 => backward(&x, Some(&seed), BackwardMode::Detached).await.map(|_| ()),
                    3 => backward(&x, Some(&seed), BackwardMode::Recorded).await.map(|_| ()),
                    4 => store.accumulate(&x, None).await,
                    _ => store.accumulate(&x, Some(&seed)).await,
                };
                assert!(result.is_err());
            })
            .await;
            assert_eq!(
                count[1], 0,
                "captured backward must reject before constructing its seed"
            );
            Ok(x.clone())
        })
        .await;
        assert!(captured.is_err(), "caught rejection must still poison the capture");
        assert!(store.is_empty().unwrap());
    }
    assert_eq!(
        backward(&x, None, BackwardMode::Detached)
            .await
            .unwrap()
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        [1.; 17]
    );
}

#[clumsy_compute_macros::test]
async fn an_intermediate_needs_one_buffer_not_a_buffer_per_contribution() {
    const N: usize = 65_537;
    let x = Tensor::from_vec(vec![2f32; N], &[N]).unwrap().with_grad().unwrap();
    let middle = x.apply(UMul(3f32)).await.unwrap();
    let y = middle
        .apply(UPowi(3))
        .await
        .unwrap()
        .add(&middle.apply(UMul(2f32)).await.unwrap())
        .await
        .unwrap();
    let seed = Tensor::from_vec(vec![1f32; N], &[N]).unwrap();
    let mut store = GradStore::new();
    store.accumulate(&y, Some(&seed)).await.unwrap();
    store.reset();
    let warm = measured(N * 4, async || store.accumulate(&y, Some(&seed)).await.unwrap()).await;
    assert_eq!(
        warm[1], 3,
        "two Add outputs and one shared intermediate; no local-rule temporaries"
    );
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap(), [330f32; N]);
}

#[clumsy_compute_macros::test]
async fn overwrite_does_not_read_stale_nan_or_erase_signed_zero() {
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let y = x.apply(UAdd(1f64)).await.unwrap();
    let mut store = GradStore::new();
    let nan = Tensor::from_slice(&[f64::NAN; 17], &[17]).unwrap();
    store.accumulate(&y, Some(&nan)).await.unwrap();
    let alias = store.get(&x).unwrap().unwrap().clone();
    let minus_zero = Tensor::from_slice(&[-0f64; 17], &[17]).unwrap();
    store.reset();
    store.accumulate(&y, Some(&minus_zero)).await.unwrap();
    assert!(
        alias
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .all(|v| v.to_bits() == (-0f64).to_bits())
    );
    let one = Tensor::from_slice(&[1f64; 17], &[17]).unwrap();
    store.accumulate(&y, Some(&one)).await.unwrap();
    assert_eq!(alias.as_slice::<f64>().unwrap(), [1f64; 17]);
}

#[clumsy_compute_macros::test]
async fn held_gradient_slice_blocks_reuse_and_the_inactive_slot_stays_absent() {
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let y = x.apply(UPowi(3)).await.unwrap();
    let mut store = backward(&y, None, BackwardMode::Detached).await.unwrap();
    let alias = store.get(&x).unwrap().unwrap().clone();
    let read = alias.as_slice::<f64>().unwrap();
    store.reset();
    assert_eq!(
        store
            .accumulate(&y, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::StorageBorrow)
    );
    assert!(store.get(&x).unwrap().is_none());
    assert_eq!(read, [12f64; 17]);
    drop(read);
    store.accumulate(&y, None).await.unwrap();
    assert_eq!(alias.as_slice::<f64>().unwrap(), [12f64; 17]);
}

#[clumsy_compute_macros::test]
async fn a_reused_gradient_can_be_an_incoming_seed_without_changing_it_mid_traversal() {
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let y = x.apply(UMul(3f64)).await.unwrap();
    let mut store = backward(&y, None, BackwardMode::Detached).await.unwrap();
    let seed = store.get(&x).unwrap().unwrap().clone();
    store.reset();
    store.accumulate(&y, Some(&seed)).await.unwrap();
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), [9f64; 17]);
    // Two branches must both read the original 9-valued cotangent, not updates.
    let root = x
        .apply(UMul(2f64))
        .await
        .unwrap()
        .add(&x.apply(UMul(3f64)).await.unwrap())
        .await
        .unwrap();
    store.accumulate(&root, Some(&seed)).await.unwrap();
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), [54f64; 17]);
}

#[clumsy_compute_macros::test]
async fn retained_gradients_aliasing_saved_forward_values_fail_before_writing() {
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let mut store = backward(&x.apply(UMul(3f64)).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    let saved = store.get(&x).unwrap().unwrap().clone();
    let root = x
        .mul(&saved)
        .await
        .unwrap()
        .add(&x.apply(UMul(2f64)).await.unwrap())
        .await
        .unwrap();
    let error = store.accumulate(&root, None).await.unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
    assert_eq!(saved.as_slice::<f64>().unwrap(), [3f64; 17]);
    // Explicitly copying the saved constant makes destination reuse independent.
    let root = x
        .mul(&saved.copy().await.unwrap())
        .await
        .unwrap()
        .add(&x.apply(UMul(2f64)).await.unwrap())
        .await
        .unwrap();
    store.reset();
    store.accumulate(&root, None).await.unwrap();
    assert_eq!(saved.as_slice::<f64>().unwrap(), [5f64; 17]);
}

#[clumsy_compute_macros::test]
async fn a_saved_view_of_a_gradient_is_an_alias_even_with_a_distinct_tensor_header() {
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let mut store = backward(&x.apply(UMul(3f64)).await.unwrap(), None, BackwardMode::Detached)
        .await
        .unwrap();
    let saved = store.get(&x).unwrap().unwrap().reshape(&[1, 17]).unwrap();
    let root = x.mul(&saved).await.unwrap();
    assert_eq!(
        store
            .accumulate(&root, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::AliasedMutation)
    );
    assert_eq!(saved.as_slice::<f64>().unwrap(), [3f64; 17]);
}

#[clumsy_compute_macros::test]
async fn root_leaf_and_mixed_unary_binary_edges_are_not_accumulated_twice() {
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let mut store = GradStore::new();
    store.accumulate(&x, None).await.unwrap();
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), [1f64; 17]);
    let root = x
        .apply(UMul(3f64))
        .await
        .unwrap()
        .add(&x)
        .await
        .unwrap()
        .add(&x.mul(&x).await.unwrap())
        .await
        .unwrap();
    store.reset();
    store.accumulate(&root, None).await.unwrap();
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), [8f64; 17]);
    store.accumulate(&root, None).await.unwrap();
    assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f64>().unwrap(), [16f64; 17]);
}

#[clumsy_compute_macros::test]
async fn partial_custom_rule_failure_does_not_publish_an_inactive_buffer() {
    use clumsy_compute::ops::{
        UnaryBackward,
        UnaryOp,
    };
    use std::{
        panic::{
            AssertUnwindSafe,
            catch_unwind,
        },
        rc::Rc,
    };
    struct Fails {
        calls: Rc<Cell<usize>>,
        fail: Rc<Cell<bool>>,
    }
    impl UnaryOp<f64> for Fails {
        type Output = f64;
        fn scalar(&self, x: f64) -> f64 {
            x * 2.0
        }
    }
    impl UnaryBackward<f64> for Fails {
        type InputGrad = f64;
        type OutputGrad = f64;
        fn backward(&self, _: f64, _: f64, g: f64) -> f64 {
            let calls = self.calls.get() + 1;
            self.calls.set(calls);
            assert!(!self.fail.get() || calls != 3, "intentional partial backward failure");
            2.0 * g
        }
    }
    let calls = Rc::new(Cell::new(0));
    let fail = Rc::new(Cell::new(true));
    let x = Tensor::from_slice(&[2f64; 17], &[17]).unwrap().with_grad().unwrap();
    let root = x
        .apply(Fails {
            calls: calls.clone(),
            fail: fail.clone(),
        })
        .await
        .unwrap();
    let mut store = GradStore::new();
    assert!(
        catch_unwind(AssertUnwindSafe(|| clumsy_runtime::block_on(
            store.accumulate(&root, None)
        )))
        .is_err()
    );
    assert!(store.get(&x).is_err());
    fail.set(false);
    assert!(store.accumulate(&root, None).await.is_err());
    store.reset();
    store.accumulate(&root, None).await.unwrap();
    let alias = store.get(&x).unwrap().unwrap().clone();
    let pointer = alias.as_slice::<f64>().unwrap().as_ptr();
    store.reset();
    fail.set(true);
    calls.set(0);
    assert!(
        catch_unwind(AssertUnwindSafe(|| clumsy_runtime::block_on(
            store.accumulate(&root, None)
        )))
        .is_err()
    );
    assert!(store.get(&x).is_err());
    fail.set(false);
    assert!(store.accumulate(&root, None).await.is_err());
    store.reset();
    store.accumulate(&root, None).await.unwrap();
    assert_eq!(alias.as_slice::<f64>().unwrap(), [2f64; 17]);
    assert_eq!(pointer, alias.as_slice::<f64>().unwrap().as_ptr());
    assert!(x.add(&x).await.unwrap().requires_grad());
}
