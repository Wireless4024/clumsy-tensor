use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
    TensorError,
};

async fn reference(device: &Device) -> Result<()> {
    let host = async |tensor: Tensor| tensor.detach().to_device(&Device::Cpu).await;
    let same = |actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(a == b || a.is_nan() && b.is_nan(), "{a} != {b}");
        }
    };
    let a = Tensor::from_slice_on(&[1f32, 5., -2., f32::NAN, 0., 7.], &[2, 3], device).await?;
    let b = Tensor::from_slice_on(&[3f32, 5., -4., 1., f32::NAN, 7.], &[2, 3], device).await?;
    // Either NaN operand propagates, in both operand orders.
    same(
        &host(a.maximum(&b).await?).await?.as_slice::<f32>()?,
        &[3., 5., -2., f32::NAN, f32::NAN, 7.],
    );
    same(
        &host(a.minimum(&b).await?).await?.as_slice::<f32>()?,
        &[1., 5., -4., f32::NAN, f32::NAN, 7.],
    );
    let nan = Tensor::from_slice_on(&[f32::NAN], &[1], device).await?;
    assert!(host(nan.maximum(&nan).await?).await?.as_slice::<f32>()?[0].is_nan());
    let equal = a.eq(&b).await?;
    assert_eq!(equal.dtype(), DType::U8);
    assert!(equal.layout().dims().eq([2, 3]));
    assert_eq!(host(equal).await?.as_slice::<u8>()?, [0, 1, 0, 0, 0, 1]);
    assert_eq!(host(a.ne(&b).await?).await?.as_slice::<u8>()?, [1, 0, 1, 1, 1, 0]);
    assert_eq!(host(a.lt(&b).await?).await?.as_slice::<u8>()?, [1, 0, 0, 0, 0, 0]);
    assert_eq!(host(a.le(&b).await?).await?.as_slice::<u8>()?, [1, 1, 0, 0, 0, 1]);
    assert_eq!(host(a.gt(&b).await?).await?.as_slice::<u8>()?, [0, 0, 1, 0, 0, 0]);
    assert_eq!(host(a.ge(&b).await?).await?.as_slice::<u8>()?, [0, 1, 1, 0, 0, 1]);
    // Right-aligned broadcasting and a strided left operand.
    let row = Tensor::from_slice_on(&[2f32, 5., 0.], &[3], device).await?;
    assert_eq!(host(a.gt(&row).await?).await?.as_slice::<u8>()?, [0, 0, 0, 0, 0, 1]);
    same(
        &host(
            a.permute(&[1, 0])?
                .maximum(&Tensor::from_slice_on(&[4f32, 4.], &[2], device).await?)
                .await?,
        )
        .await?
        .as_slice::<f32>()?,
        &[4., f32::NAN, 5., 4., 4., 7.],
    );
    let x = Tensor::from_slice_on(&[1u32, 9, 4], &[3], device).await?;
    let y = Tensor::from_slice_on(&[3u32, 2, 4], &[3], device).await?;
    assert_eq!(host(x.maximum(&y).await?).await?.as_slice::<u32>()?, [3, 9, 4]);
    assert_eq!(host(x.minimum(&y).await?).await?.as_slice::<u32>()?, [1, 2, 4]);
    assert_eq!(host(x.le(&y).await?).await?.as_slice::<u8>()?, [1, 0, 1]);
    let wide = Tensor::from_slice_on(&[-1i64, 1 << 40], &[2], device).await?;
    let other = Tensor::from_slice_on(&[0i64, 1 << 40], &[2], device).await?;
    assert_eq!(
        host(wide.minimum(&other).await?).await?.as_slice::<i64>()?,
        [-1, 1 << 40]
    );
    assert_eq!(host(wide.ge(&other).await?).await?.as_slice::<u8>()?, [0, 1]);
    let half = Tensor::from_slice_on(&[1f32, 2., f32::NAN], &[3], device)
        .await?
        .to_dtype(DType::F16)
        .await?;
    let other = Tensor::from_slice_on(&[1f32, 3., 4.], &[3], device)
        .await?
        .to_dtype(DType::F16)
        .await?;
    assert_eq!(host(half.lt(&other).await?).await?.as_slice::<u8>()?, [0, 1, 0]);
    same(
        &host(half.maximum(&other).await?.to_dtype(DType::F32).await?)
            .await?
            .as_slice::<f32>()?,
        &[1., 3., f32::NAN],
    );
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn cpu_comparisons_and_extremes() -> Result<()> {
    reference(&Device::Cpu).await?;
    let a = Tensor::from_slice(&[1f32, 2.], &[2])?;
    let b = Tensor::from_slice(&[1u32, 2], &[2])?;
    assert!(matches!(
        a.eq(&b).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_extremes_preserve_selected_value_gradients() -> Result<()> {
    let a = Tensor::from_slice(&[1f32, 2., f32::NAN, 4., 2.], &[5])?.with_grad()?;
    let b = Tensor::from_slice(&[3f32, 0., 1., f32::NAN, 2.], &[5])?.with_grad()?;
    let gradients = backward(&a.maximum(&b).await?, None, BackwardMode::Detached).await?;
    assert_eq!(
        gradients.get(&a).unwrap().unwrap().as_slice::<f32>()?,
        [0., 1., 1., 1., 0.5]
    );
    assert_eq!(
        gradients.get(&b).unwrap().unwrap().as_slice::<f32>()?,
        [1., 0., 1., 1., 0.5]
    );
    assert!(!a.eq(&b).await?.requires_grad());
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP arity family"]
async fn hip_comparisons_and_extremes() -> Result<()> {
    reference(&Device::hip(0)?).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA arity family"]
async fn cuda_comparisons_and_extremes() -> Result<()> {
    reference(&Device::cuda(0)?).await
}
