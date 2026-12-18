//! One per-thread policy; the two tests still serialize their allocation-count windows.
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    TensorMut,
    transfer::{
        self,
        auto_transfer_enabled,
        auto_transfer_scope,
        set_auto_transfer,
    },
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
    sync::Mutex,
};
static POLICY: Mutex<()> = Mutex::new(());
struct Count;
thread_local! {static ACTIVE:Cell<bool>=const{Cell::new(false)};static ALLOCS:Cell<usize>=const{Cell::new(0)};}
fn allocation() {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|n| n.set(n.get() + 1));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        allocation();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        allocation();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        allocation();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
async fn counted(f: impl AsyncFnOnce()) -> usize {
    // Instrumentation only. There is no scoped production transfer-policy guard.
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|v| v.set(false));
        }
    }
    ALLOCS.with(|n| n.set(0));
    ACTIVE.with(|v| v.set(true));
    let stop = Stop;
    f().await;
    drop(stop);
    ALLOCS.with(Cell::get)
}
#[clumsy_compute_macros::test]
#[allow(clippy::await_holding_lock)] // Keep the two transfer tests from interleaving their allocation-count windows.
async fn thread_permission_and_same_owner_fast_path() -> Result<()> {
    let _lock = POLICY.lock().unwrap();
    assert!(!auto_transfer_enabled());
    set_auto_transfer(true);
    // The permission is thread-local: another thread starts disabled regardless.
    assert!(auto_transfer_enabled());
    assert!(!std::thread::spawn(auto_transfer_enabled).join().unwrap());
    {
        let _permit = auto_transfer_scope(false);
        assert!(!auto_transfer_enabled());
    }
    assert!(auto_transfer_enabled(), "the scope guard restores the previous setting");
    set_auto_transfer(false);
    assert!(!auto_transfer_enabled());
    let inputs = [Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?];
    let warm = inputs[0].add(&inputs[0]).await?;
    drop(warm);
    assert_eq!(
        counted(async || for _ in 0..100 {
            let prepared = transfer::prepare_inputs(&inputs, &Device::Cpu).await.unwrap();
            assert_eq!(prepared.transferred_bytes(), 0);
            assert_eq!(prepared.as_ref().as_ptr(), inputs.as_ptr());
            assert!(
                inputs[0]
                    .to_device(&Device::Cpu)
                    .await
                    .unwrap()
                    .shares_storage(&inputs[0])
            );
        })
        .await,
        0
    );
    {
        let tracked = inputs[0].with_grad()?;
        assert_eq!(
            counted(async || for _ in 0..100 {
                let same = tracked.to_device(&Device::Cpu).await.unwrap();
                assert_eq!(same.id(), tracked.id());
            })
            .await,
            0,
            "same-owner tracked transfer must not allocate a producer"
        );
    }
    let work = async || {
        for _ in 0..100 {
            std::hint::black_box(inputs[0].add(&inputs[0]).await.unwrap());
        }
    };
    let strict = counted(work).await;
    set_auto_transfer(true);
    assert_eq!(counted(work).await, strict);
    let mut target = TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?;
    let alias = target.to_tensor();
    target.set(&alias).await?;
    target.add_assign(&alias).await?;
    assert_eq!(alias.as_slice::<f32>()?, [2., 4., 6., 8.]);
    assert!(target.set(&alias.permute(&[1, 0])?).await.is_err());
    assert_eq!(alias.as_slice::<f32>()?, [2., 4., 6., 8.]);
    set_auto_transfer(false);
    println!(
        "TRANSFER_FAST_PATH_PASS: thread-local permission, zero prepare allocations, unchanged arithmetic allocations, exact alias writes"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn check(value: &Tensor, expected: &[f32]) -> Result<()> {
    assert_eq!(value.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native GPU devices and qualified arity/data/NN images"]
#[allow(clippy::await_holding_lock)] // Separate test-thread runtimes serialize their allocation-count windows.
async fn native_transfer_contract() -> Result<()> {
    use clumsy_tensor::{
        DType,
        DynLayout,
        TensorError,
    };
    let _lock = POLICY.lock().unwrap();
    assert!(!auto_transfer_enabled());
    let mut owners = vec![Device::Cpu];
    #[cfg(feature = "cuda")]
    {
        owners.push(Device::cuda(0)?);
        owners.push(Device::cuda(0)?);
    }
    #[cfg(feature = "hip")]
    {
        owners.push(Device::hip(0)?);
        owners.push(Device::hip(0)?);
    }
    let mut pairs = 0;
    for target in &owners {
        for origin in &owners {
            if target.same_device(origin) {
                continue;
            }
            pairs += 1;
            let left = Tensor::from_slice_on(&[10f32, 20., 30., 40.], &[2, 2], target).await?;
            let right = Tensor::from_slice_on(&[1f32, 2.], &[2], origin).await?;
            assert_eq!(
                left.sub(&right).await.unwrap_err().downcast_ref::<TensorError>(),
                Some(&TensorError::BackendMismatch)
            );
            let mut destination = TensorMut::from_slice_on(&[7f32, 8.], &[2], target).await?;
            assert_eq!(
                destination.set(&right).await.unwrap_err().downcast_ref::<TensorError>(),
                Some(&TensorError::BackendMismatch)
            );
            // Explicit preparation must work while the thread's permission is off.
            let prepared = transfer::prepare_inputs(std::slice::from_ref(&right), target).await?;
            assert_eq!(prepared.transferred_bytes(), 8);
            check(&prepared.as_ref()[0], &[1., 2.]).await?;
            set_auto_transfer(true);
            let result = left.sub(&right).await?;
            assert!(result.device().same_device(&target.as_ref()));
            check(&result, &[9., 18., 29., 38.]).await?;
            check(&left, &[10., 20., 30., 40.]).await?;
            check(&right, &[1., 2.]).await?;
            check(
                &left.div_custom(&right, clumsy_compute::ops::Policy::Full).await?,
                &[10., 10., 30., 20.],
            )
            .await?;
            assert!(left.map_binary(&right, &()).await.is_err());
            let matrix = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], origin).await?;
            let result = left.matmul(&matrix, None).await?;
            assert!(result.device().same_device(&target.as_ref()));
            check(&result, &[70., 100., 150., 220.]).await?;
            // K=0 still has six outputs to initialize; it is not empty work.
            let zero_left = Tensor::from_slice_on::<f32>(&[], &[2, 0], target).await?;
            let zero_right = Tensor::from_slice_on::<f32>(&[], &[0, 3], origin).await?;
            let zero_encoded = clumsy_tensor::quantized::with_fp8_scale(
                &Tensor::from_slice::<clumsy_tensor::F8E4M3FN>(&[], &[0, 3])?,
                1.,
            )
            .await?
            .to_device(origin)
            .await?;
            for right in [&zero_right, &zero_encoded] {
                let output = zero_left.matmul(right, None).await?;
                check(&output, &[0.; 6]).await?;
                assert!(output.device().same_device(&target.as_ref()));
            }
            let alias = destination.to_tensor();
            destination.set(&right).await?;
            destination.add_assign(&right).await?;
            assert!(destination.shares_storage(&alias));
            assert!(destination.device().same_device(&target.as_ref()));
            check(&alias, &[2., 4.]).await?;
            check(&right, &[1., 2.]).await?;
            assert!(destination.set(&matrix).await.is_err());
            check(&alias, &[2., 4.]).await?;
            let wrong = Tensor::from_slice_on(&[1f64, 2.], &[2], origin).await?;
            assert!(left.add(&wrong).await.is_err());
            assert!(destination.set(&wrong).await.is_err());
            check(&alias, &[2., 4.]).await?;
            let parent = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 88.], &[6], origin).await?;
            let view = parent.view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?;
            let prepared = transfer::prepare_inputs(std::slice::from_ref(&view), target).await?;
            assert_eq!(prepared.transferred_bytes(), 24);
            assert_eq!(prepared.as_ref()[0].layout(), view.layout());
            assert_eq!(prepared.as_ref()[0].start_offset(), 1);
            check(&left.sub(&view).await?, &[9., 17., 28., 36.]).await?;
            check(&parent, &[99., 1., 2., 3., 4., 88.]).await?;
            let empty = Tensor::from_slice_on::<f32>(&[], &[0, 2], target).await?;
            assert_eq!(empty.add(&right).await?.numel(), 0);
            // Mutation must be seen by the next transfer: no stale replica cache.
            let mut mutable = TensorMut::from_slice_on(&[1f32, 2.], &[2], origin).await?;
            check(&left.sub(mutable.as_tensor()).await?, &[9., 18., 29., 38.]).await?;
            mutable.fill(3f32).await?;
            check(&left.sub(mutable.as_tensor()).await?, &[7., 17., 27., 37.]).await?;
            {
                let tracked = right.clone().with_grad()?;
                let result = left.add(&tracked).await?;
                let gradients = backward(&result, None, BackwardMode::Detached).await?;
                check(gradients.get(&tracked)?.unwrap(), &[2., 2.]).await?;
                destination.set(&tracked).await?;
                check(&destination, &[1., 2.]).await?;
                let tracked_left = left.clone().with_grad()?;
                check(
                    backward(&tracked_left.add(&right).await?, None, BackwardMode::Detached)
                        .await?
                        .get(&tracked_left)?
                        .unwrap(),
                    &[1.; 4],
                )
                .await?;
                check(
                    &clumsy_tensor::no_grad(async { left.sub(&tracked).await }).await?,
                    &[9., 18., 29., 38.],
                )
                .await?;
            }
            assert!(
                clumsy_tensor::capture::with_capture(async { left.add(&right).await })
                    .await
                    .is_err()
            );
            // Preserve encoded bytes, transpose and per-view decode policy during movement.
            let stored = clumsy_tensor::quantized::with_fp8_scale(
                &Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::ONE; 64], &[2, 32], origin).await?,
                1.,
            )
            .await?
            .with_dequant_dtype(DType::BF16)?;
            let before = clumsy_tensor::quantized::encoded_bytes(&stored).await?;
            let weight = stored.permute(&[1, 0])?;
            let activation = Tensor::from_slice_on(&[0.25f32; 32], &[1, 32], target).await?;
            let output = activation.matmul(&weight, None).await?;
            check(&output, &[8., 8.]).await?;
            assert!(output.device().same_device(&target.as_ref()));
            assert_eq!(weight.dtype(), DType::BF16);
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&stored).await?, before);
            set_auto_transfer(false);
            assert!(left.sub(&right).await.is_err());
        }
    }
    println!(
        "AUTO_TRANSFER_NATIVE_PASS pairs={pairs}: CPU/CUDA/HIP and distinct same-GPU owners, operand order, views, encoded weights, destination identity, mutation freshness, strict/capture guards and transfer gradients"
    );
    Ok(())
}
