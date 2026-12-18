//! Reinitialization reuses exact backing without retaining old dtype or values.
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    StorageFormat,
    TensorPool,
};
async fn imports(device: Device) -> Result<()> {
    let pool = TensorPool::new(72);
    let first = pool
        .load_bytes(&[255; 72], StorageFormat::Dense(DType::U8), &[72], &device, 72)
        .await?;
    assert!(first.is_storage_unique());
    let clone = first.clone();
    assert!(!first.is_storage_unique());
    drop(clone);
    let view = first.view(DynLayout::contiguous(&[36])?, 0)?;
    assert!(!first.is_storage_unique());
    drop(view);
    assert!(first.is_storage_unique());
    drop(first);
    assert_eq!(pool.stats().cached_bytes, 72);
    let mut encoded = [0u8; 72];
    encoded[..4].copy_from_slice(&2f32.to_le_bytes());
    encoded[16..].fill(clumsy_tensor::F8E4M3FN::ONE.to_bits());
    let value = pool
        .load_bytes(
            &encoded,
            StorageFormat::Encoded(clumsy_tensor::QuantizedFormat::ScaledF8E4M3FN),
            &[2, 28],
            &device,
            72,
        )
        .await?;
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, encoded);
    assert_eq!(pool.stats().hits, 1);
    drop(value);
    let before = pool.stats();
    let mut invalid = encoded;
    invalid[..4].fill(0); // A zero FP8 decode scale is invalid.
    assert!(
        pool.load_bytes(
            &invalid,
            StorageFormat::Encoded(clumsy_tensor::QuantizedFormat::ScaledF8E4M3FN),
            &[2, 28],
            &device,
            72
        )
        .await
        .is_err()
    );
    assert!(
        pool.load_bytes(&[255; 72], StorageFormat::Dense(DType::F4E2M1FN), &[72], &device, 72)
            .await
            .is_err()
    );
    assert_eq!(pool.stats(), before);
    assert!(
        pool.load_bytes(&[1; 72], StorageFormat::Dense(DType::U8), &[72], &device, 67)
            .await
            .is_err()
    );
    assert_eq!(pool.stats(), before);
    pool.clear();
    assert_eq!(pool.stats().cached_bytes, 0);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_pooled_dense_and_encoded_imports() -> Result<()> {
    imports(Device::Cpu).await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP byte owners, no numerical kernel images"]
async fn native_pooled_dense_and_encoded_imports() -> Result<()> {
    imports(Device::cuda_with_images(0, Vec::new())?).await?;
    imports(Device::hip_with_images(0, Vec::new())?).await
}
