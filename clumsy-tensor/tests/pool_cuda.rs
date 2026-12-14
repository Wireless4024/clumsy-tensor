#![cfg(feature = "cuda")]
//! Real allocation owners, native fill/copy kernels, and stream-ordered reuse.
use clumsy_kernels::{
    Modules,
    data::arguments::{
        FillArgs,
        StoredWord,
    },
};
use clumsy_tensor::{
    CudaDevice,
    Device,
    DeviceRef,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    TensorPool,
};

fn filled<T: TensorElement + StoredWord>(
    pool: &TensorPool,
    device: &CudaDevice,
    modules: &mut Modules<clumsy_gpu_driver::Cuda>,
    n: usize,
    value: T,
) -> Result<(Tensor, u64)> {
    let mut block = pool.acquire(n * size_of::<T>(), DeviceRef::Cuda(device))?;
    let pointer;
    {
        let (address, _guard) = block.cuda_mut()?.write();
        pointer = address;
        let args = FillArgs::new(address as *mut T, n, value);
        unsafe {
            if args.len != 0 {
                modules.launch(&clumsy_kernels::DATA, device.stream(), &args.kernel(), &args, &())?;
            }
        }
    }
    let storage = unsafe { block.into_storage::<T>()? };
    Ok((Tensor::from_storage(storage, DynLayout::contiguous(&[n])?, 0)?, pointer))
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn same_stream_reuse_preserves_ordering_across_dtypes_without_host_waits() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let mut modules = Modules::new(device.context().clone())?;
    let pool = TensorPool::new(1 << 20);
    let n = 65_536;
    let mut original = None;
    for i in 0..30 {
        // The independent copy is enqueued before source drop. Reusing its source
        // for the next fill must not change the already-enqueued read.
        let (tensor, address) = filled(&pool, &device, &mut modules, n, i as f32 + 0.25)?;
        if let Some(expected) = original {
            assert_eq!(address, expected);
        } else {
            original = Some(address);
        }
        let snapshot = tensor.copy().await?;
        drop(tensor);
        let (integers, next) = filled(&pool, &device, &mut modules, n, 0x12345678u32)?;
        assert_eq!(address, next);
        drop(integers);
        let values = snapshot.to_device(&Device::Cpu).await?;
        assert!(values.as_slice::<f32>()?.iter().all(|&x| x == i as f32 + 0.25));
    }
    assert_eq!(pool.stats().misses, 1);
    assert_eq!(pool.stats().hits, 59);
    assert_eq!(pool.stats().cached_blocks, 1);
    pool.clear();
    device.synchronize().await?;
    println!("CUDA_POOL_ORDERING_PASS fills=60 copies=30 comparisons={}", n * 30);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn live_aliases_owners_capture_and_alignment_have_explicit_boundaries() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let other = CudaDevice::new(0)?;
    let mut modules = Modules::new(device.context().clone())?;
    let pool = TensorPool::new(4096);
    let (first, address) = filled(&pool, &device, &mut modules, 64, 3f64)?;
    let view = first.reshape(&[8, 8])?;
    drop(first);
    assert_eq!(pool.stats().cached_blocks, 0);
    let second = pool.acquire(512, DeviceRef::Cuda(&device))?;
    assert_ne!(second.cuda()?.read().0, address);
    drop(second);
    let before = pool.stats();
    let alien = pool.acquire(512, DeviceRef::Cuda(&other))?;
    assert_eq!(
        pool.stats().hits,
        before.hits,
        "same ordinal is not the same execution owner"
    );
    assert!(alien.device().same_device(&DeviceRef::Cuda(&other)));
    drop(alien);
    let cpu = pool.acquire(512, DeviceRef::Cpu)?;
    drop(cpu);
    let warm = pool.stats();
    for _ in 0..16 {
        let a = pool.acquire(512, DeviceRef::Cuda(&device))?;
        let b = pool.acquire(512, DeviceRef::Cuda(&other))?;
        let c = pool.acquire(512, DeviceRef::Cpu)?;
        assert!(a.device().same_device(&DeviceRef::Cuda(&device)));
        assert!(b.device().same_device(&DeviceRef::Cuda(&other)));
        assert!(c.device().same_device(&DeviceRef::Cpu));
    }
    assert_eq!(pool.stats().misses, warm.misses);
    assert_eq!(pool.stats().hits, warm.hits + 48);
    let block = pool.acquire(512, DeviceRef::Cuda(&device))?;
    assert_eq!(block.alignment(), 256);
    drop(block);
    let empty = pool.acquire(0, DeviceRef::Cuda(&device))?;
    assert_eq!(empty.cuda()?.read().0, 0);
    drop(empty);
    use clumsy_kernels::cuda::sys;
    device
        .stream()
        .begin_capture(sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let attempted = pool.acquire(512, DeviceRef::Cuda(&device));
    let capture = device.stream().end_capture();
    assert!(attempted.is_err());
    drop(capture?);
    pool.clear();
    assert_eq!(pool.stats().cached_blocks, 0);
    assert!(
        view.to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?
            .iter()
            .all(|&v| v == 3.)
    );
    drop(view);
    assert_eq!(pool.stats().cached_blocks, 1);
    let (live, _) = filled(&pool, &device, &mut modules, 128, 7u32)?;
    drop(pool);
    assert!(
        live.to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?
            .iter()
            .all(|&v| v == 7)
    );
    drop(live);
    device.synchronize().await?;
    other.synchronize().await?;
    Ok(())
}
