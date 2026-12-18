use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    Cast,
    DType,
    Device,
    F8E4M3FN,
    F16,
    Result,
    Tensor,
    TensorError,
};

async fn reference(device: &Device) -> Result<()> {
    let host = async |tensor: Tensor| tensor.detach().to_device(&Device::Cpu).await;
    let values = [1.5f32, -2.25, 300., -5., 65504., 1e-3];
    let input = Tensor::from_slice_on(&values, &[2, 3], device).await?;
    let half = input.to_dtype(DType::F16).await?;
    assert_eq!(half.dtype(), DType::F16);
    assert!(half.layout().dims().eq([2, 3]));
    assert!(half.device().same_device(&input.device()));
    assert_eq!(
        host(half.to_dtype(DType::F32).await?).await?.as_slice::<f32>()?,
        values.map(|v| v.conv::<F16>().to_f32())
    );
    assert_eq!(
        host(input.to_dtype(DType::BF16).await?).await?.as_slice::<BF16>()?,
        values.map(|v| v.conv::<BF16>())
    );
    assert_eq!(
        host(input.to_dtype(DType::F8E4M3FN).await?)
            .await?
            .as_slice::<F8E4M3FN>()?,
        values.map(|v| v.conv::<F8E4M3FN>())
    );
    // Primitive casts follow Rust `as`: float to integer saturates and truncates.
    assert_eq!(
        host(input.to_dtype(DType::U8).await?).await?.as_slice::<u8>()?,
        [1, 0, 255, 0, 255, 0]
    );
    assert_eq!(
        host(input.to_dtype(DType::I64).await?).await?.as_slice::<i64>()?,
        [1, -2, 300, -5, 65504, 0]
    );
    assert_eq!(
        host(input.to_dtype(DType::F64).await?).await?.as_slice::<f64>()?,
        values.map(f64::from)
    );
    let integers = Tensor::from_slice_on(&[0u8, 7, 200, 255], &[4], device).await?;
    assert_eq!(
        host(integers.to_dtype(DType::F32).await?).await?.as_slice::<f32>()?,
        [0., 7., 200., 255.]
    );
    assert_eq!(
        host(integers.to_dtype(DType::I8).await?).await?.as_slice::<i8>()?,
        [0, 7, -56, -1]
    );
    assert_eq!(
        host(integers.to_dtype(DType::F16).await?).await?.as_slice::<F16>()?,
        [0u8, 7, 200, 255].map(|v| v.conv::<F16>())
    );
    // A strided view converts in logical order through the external layout.
    let transposed = input.permute(&[1, 0])?;
    assert_eq!(
        host(transposed.to_dtype(DType::F64).await?).await?.as_slice::<f64>()?,
        [1.5, -5., -2.25, 65504., 300., 1e-3f32 as f64]
    );
    assert!(input.to_dtype(DType::F32).await?.shares_storage(&input));
    let empty = Tensor::from_slice_on::<f32>(&[], &[0, 3], device)
        .await?
        .to_dtype(DType::U8)
        .await?;
    assert_eq!(empty.dtype(), DType::U8);
    assert_eq!(empty.numel(), 0);
    let widened = Tensor::from_slice_on(&[1i64 << 40, -3], &[2], device)
        .await?
        .to_dtype(DType::F32)
        .await?;
    assert_eq!(host(widened).await?.as_slice::<f32>()?, [(1i64 << 40) as f32, -3.]);
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn cpu_casts_follow_compute_conversions() -> Result<()> {
    reference(&Device::Cpu).await?;
    let bytes = Tensor::from_slice(&[1u8, 2], &[2])?;
    assert_eq!(
        bytes
            .to_dtype(DType::F8E8M0FNU)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::UnsupportedCast {
            from: DType::U8,
            to: DType::F8E8M0FNU
        })
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_real_cast_preserves_gradient_but_integer_cast_is_not_an_ste() -> Result<()> {
    let input = Tensor::from_slice(&[1f32, 2.], &[2])?.with_grad()?;
    assert_eq!(
        backward(&input.to_dtype(DType::F64).await?, None, BackwardMode::Detached)
            .await?
            .get(&input)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [1., 1.]
    );
    assert_eq!(
        input
            .to_dtype(DType::U32)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::BackwardNotSupported { operation: "to_dtype" })
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP data family"]
async fn hip_casts_follow_compute_conversions() -> Result<()> {
    reference(&Device::hip(0)?).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA data family"]
async fn cuda_casts_follow_compute_conversions() -> Result<()> {
    reference(&Device::cuda(0)?).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA data family"]
async fn cuda_casts_reuse_layouts_without_reusing_values() -> Result<()> {
    let data = core::array::from_fn::<_, 16, _>(|i| (i as f32).conv::<BF16>());
    let device = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    let input = Tensor::from_slice_on(&data, &[4, 2, 2], &device).await?;
    // Equal shapes, two stride patterns, then the first pattern at a different origin.
    for (start, axes, expected) in [
        (0, [0, 2, 1], [0, 2, 1, 3, 4, 6, 5, 7]),
        (0, [1, 0, 2], [0, 1, 4, 5, 2, 3, 6, 7]),
        (2, [0, 2, 1], [8, 10, 9, 11, 12, 14, 13, 15]),
    ] {
        let view = input.narrow(0, start, 2)?.permute(&axes)?;
        let result = view.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        assert_eq!(result.as_slice::<f32>()?, expected.map(|i| i as f32));
    }
    Ok(())
}
