#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::{
    DType,
    Device,
    PinnedTensor,
    Result,
    StorageFormat,
    Tensor,
    TensorMut,
    TensorPool,
};

#[clumsy_compute_macros::test]
#[ignore = "requires a selected native device"]
async fn immutable_snapshot_queues_exact_uploads_into_reused_storage() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    let mut source = TensorMut::full(3f32, &[4], &Device::Cpu).await?;
    let pinned = PinnedTensor::from_tensor(source.as_tensor(), &device).await?;
    source.fill(9f32).await?;
    let pool = TensorPool::new(16);
    for _ in 0..3 {
        let uploaded = pool.load_pinned(&pinned, 16)?;
        let output = uploaded.affine(2f32, 1f32).await?;
        assert_eq!(&*output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, &[7f32; 4]);
        drop(uploaded);
        while !pinned.is_unique() {
            clumsy_runtime::yield_now().await;
        }
    }
    assert!(pool.stats().hits >= 2);
    // Backing whose upload is still queued is ordered on its stream, and waits for the next
    // tensor as soon as its own is dropped.
    let queued = pool.load_pinned(&pinned, 16)?;
    let idle = pool.stats().cached_blocks;
    drop(queued);
    assert_eq!(pool.stats().cached_blocks, idle + 1);
    while !pinned.is_unique() {
        clumsy_runtime::yield_now().await;
    }
    assert_eq!(&*source.as_tensor().as_slice::<f32>()?, &[9f32; 4]);
    let empty = PinnedTensor::from_tensor(&Tensor::from_slice::<f32>(&[], &[0])?, &device).await?;
    assert_eq!(empty.to_device()?.numel(), 0);
    assert!(PinnedTensor::from_le_bytes(&[0; 3], StorageFormat::Dense(DType::F32), &[1], &device).is_err());
    assert!(
        PinnedTensor::from_tensor(source.as_tensor(), &Device::Cpu)
            .await
            .is_err()
    );
    Ok(())
}
