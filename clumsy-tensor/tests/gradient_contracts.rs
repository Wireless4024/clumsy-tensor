use clumsy_compute::ops::{
    UAdd,
    UnaryBackward,
    UnaryOp,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    DType,
    DTypeCapabilities,
    Device,
    DynLayout,
    F16,
    GradStore,
    GradientSpec,
    Result,
    Tensor,
    TensorError,
};

struct WideCube;
impl UnaryOp<f32> for WideCube {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        x * x * x
    }
}
impl UnaryBackward<f32> for WideCube {
    type InputGrad = f64;
    type OutputGrad = f64;
    fn backward(&self, x: f32, _: f32, g: f64) -> f64 {
        3. * f64::from(x) * f64::from(x) * g
    }
}
struct DifferentOutput;
impl UnaryOp<f32> for DifferentOutput {
    type Output = f64;
    fn scalar(&self, x: f32) -> f64 {
        f64::from(x) * 2.
    }
}
impl UnaryBackward<f32> for DifferentOutput {
    type InputGrad = f64;
    type OutputGrad = f32;
    fn backward(&self, _: f32, _: f64, g: f32) -> f64 {
        2. * f64::from(g)
    }
}

#[clumsy_compute_macros::test]
async fn actual_tensor_backward_uses_operation_cotangents_not_primal_bytes() -> Result<()> {
    let x = Tensor::from_slice(&[99f32, -2., 1., 3., 99.], &[5])?
        .view(DynLayout::strided(&[3], &[1])?, 1)?
        .with_grad_dtype(DType::F64)?;
    let y = x.apply(WideCube).await?;
    assert_eq!(y.dtype(), DType::F32);
    assert_eq!(y.gradient_spec().unwrap().dtype(), DType::F64);
    let seed = Tensor::from_slice(&[1e-50f64], &[])?.broadcast_as(&[3])?;
    let mut gradients = GradStore::new();
    gradients.accumulate(&y, Some(&seed)).await?;
    let dx = gradients.get(&x)?.unwrap();
    assert_eq!(dx.storage().num_bytes(), 3 * size_of::<f64>());
    assert_eq!(dx.as_slice::<f64>()?, [12e-50, 3e-50, 27e-50]);
    let pointer = dx.as_slice::<f64>()?.as_ptr();
    gradients.reset();
    gradients.accumulate(&y, None).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, [12., 3., 27.]);
    assert_eq!(pointer, gradients.get(&x)?.unwrap().as_slice::<f64>()?.as_ptr());
    assert_eq!(
        backward(&y.sum(.., false).await?, None, BackwardMode::Detached)
            .await?
            .get(&x)?
            .unwrap()
            .as_slice::<f64>()?,
        [12., 3., 27.]
    );
    // Views preserve the producer's chosen gradient type. A true cast has its
    // own output contract and maps the cotangent back to the original input.
    let a = y
        .reshape(&[1, 3])?
        .broadcast_as(&[2, 3])?
        .permute(&[1, 0])?
        .copy()
        .await?
        .to_dtype(DType::F64)
        .await?;
    let b = x
        .apply(WideCube)
        .await?
        .to_dtype(DType::F64)
        .await?
        .reshape(&[3, 1])?
        .broadcast_as(&[3, 2])?;
    for root in [a.add(&b).await?, b.add(&a).await?] {
        let result = backward(&root, None, BackwardMode::Detached).await?;
        assert_eq!(result.get(&x)?.unwrap().as_slice::<f64>()?, [48., 12., 108.]);
    }
    let different = x.apply(DifferentOutput).await?;
    assert_eq!(different.dtype(), DType::F64);
    assert_eq!(different.gradient_spec().unwrap().dtype(), DType::F32);
    assert_eq!(
        backward(&different, None, BackwardMode::Detached)
            .await?
            .get(&x)?
            .unwrap()
            .as_slice::<f64>()?,
        [2.; 3]
    );
    assert!(x.apply(UAdd(1f32)).await.is_err());
    assert!(
        backward(
            &x.apply(WideCube).await?,
            Some(&Tensor::from_slice(&[1f32; 3], &[3])?),
            BackwardMode::Detached
        )
        .await
        .is_err()
    );
    assert!(x.with_grad_dtype(DType::F32).is_err());
    assert_eq!(x.with_grad()?.id(), x.id());
    assert_ne!(x.detach().with_grad()?.id(), x.id());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn leaf_conventions_are_metadata_not_general_narrow_training() -> Result<()> {
    let narrow = Tensor::from_slice(&[F16::from_f32(2.)], &[1])?.with_grad()?;
    assert_eq!(narrow.gradient_spec().unwrap().dtype(), DType::F32);
    assert_eq!(
        backward(&narrow, None, BackwardMode::Detached)
            .await?
            .get(&narrow)?
            .unwrap()
            .as_slice::<f32>()?,
        [1.]
    );
    assert_eq!(
        backward(
            &narrow.to_dtype(DType::F32).await?.sqr().await?.sum(.., false).await?,
            None,
            BackwardMode::Detached
        )
        .await?
        .get(&narrow)?
        .unwrap()
        .as_slice::<f32>()?,
        [4.]
    );
    let tiny = Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::from_f32(2.)], &[1])?.with_grad()?;
    assert_eq!(tiny.gradient_spec().unwrap().dtype(), DType::F32);
    assert_eq!(
        backward(&tiny.reshape(&[])?, None, BackwardMode::Detached)
            .await?
            .get(&tiny)?
            .unwrap()
            .as_slice::<f32>()?,
        [1.]
    );
    assert!(Tensor::from_slice(&[1u8], &[])?.with_grad_dtype(DType::F32).is_err());
    assert!(narrow.with_grad_dtype(DType::F16).is_err());
    let empty = Tensor::from_slice::<f32>(&[], &[2, 0, 3])?.with_grad_dtype(DType::F64)?;
    let y = empty.apply(WideCube).await?;
    assert_eq!(
        backward(&y, None, BackwardMode::Detached)
            .await?
            .get(&empty)?
            .unwrap()
            .numel(),
        0
    );
    // A physically tiny broadcast may have an unallocatable gradient domain.
    let x = Tensor::from_slice(&[1f32], &[])?.with_grad_dtype(DType::F64)?;
    assert!(x.broadcast_as(&[isize::MAX as usize / 8 + 1]).is_err());
    let spec = GradientSpec::dense::<f64>(&[2], Device::Cpu)?;
    assert!(spec.validate(&Tensor::from_slice(&[1f32; 2], &[2])?).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dense_capabilities_follow_the_view_not_the_backing() -> Result<()> {
    let bits = Tensor::from_slice(&[2f32.to_bits()], &[])?;
    let value = bits.reinterpret(DType::F32)?;
    assert_eq!(bits.format().default_gradient_dtype(), None);
    assert_eq!(value.format().default_gradient_dtype(), Some(DType::F32));
    assert!(value.format().supports_optimizer_dtype(DType::F64));
    assert!(bits.with_grad().is_err());
    assert_eq!(value.with_grad()?.gradient_spec().unwrap().dtype(), DType::F32);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn graph_backward_records_inside_no_grad_and_preflight_preserves_window() -> Result<()> {
    let x = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
    let y = x.mul(&x).await?;
    // A live zero must neither disappear nor become an implicit one.
    let seed = Tensor::from_slice(&[0f64], &[])?.with_grad()?;
    let first = clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await }).await?;
    let second = backward(first.get(&x)?.unwrap(), None, BackwardMode::Detached).await?;
    assert_eq!(second.get(&x)?.unwrap().as_slice::<f64>()?, [0.]);
    assert_eq!(second.get(&seed)?.unwrap().as_slice::<f64>()?, [4.]);
    let mut store = backward(&y, None, BackwardMode::Detached).await?;
    let before = to_le_bytes(store.get(&x)?.unwrap()).await?;
    let error = store
        .accumulate(&y, Some(&Tensor::from_slice(&[1f32], &[])?))
        .await
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
    assert_eq!(to_le_bytes(store.get(&x)?.unwrap()).await?, before);
    store.check_valid()?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_contract(device: Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &device)
        .await?
        .with_grad_dtype(DType::F64)?;
    let y = x
        .permute(&[1, 0])?
        .copy()
        .await?
        .reshape(&[4])?
        .to_dtype(DType::F64)
        .await?
        .sum(.., false)
        .await?;
    let mut store = backward(&y, None, BackwardMode::Detached).await?;
    let first = store.get(&x)?.unwrap().clone();
    assert_eq!(first.dtype(), DType::F64);
    assert!(first.device().same_device(&device.as_ref()));
    assert_eq!(first.to_device(&Device::Cpu).await?.as_slice::<f64>()?, [1.; 4]);
    store.reset();
    store.accumulate(&y, None).await?;
    store.accumulate(&y, None).await?;
    assert!(first.shares_storage(store.get(&x)?.unwrap()));
    assert_eq!(first.to_device(&Device::Cpu).await?.as_slice::<f64>()?, [2.; 4]);
    let bad = Tensor::from_slice_on(&[1f32], &[], &device).await?;
    assert!(store.accumulate(&y, Some(&bad)).await.is_err());
    store.check_valid()?;
    // A legacy F32 native arithmetic rule must not silently accept F64 cotangents.
    assert!(x.exp().await.is_err());
    device.synchronize().await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires the existing CUDA data/reduction images"]
async fn cuda_cotangent_contracts() -> Result<()> {
    native_contract(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires the existing HIP data/reduction images"]
async fn hip_cotangent_contracts() -> Result<()> {
    native_contract(Device::hip(0)?).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners, intentionally no kernel images"]
async fn empty_native_gradient_domains_need_no_numerical_image() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], &device)
            .await?
            .with_grad_dtype(DType::F64)?;
        let seed = Tensor::from_slice_on::<f64>(&[], &[2, 0, 3], &device).await?;
        let mut store = backward(&x, Some(&seed), BackwardMode::Detached).await?;
        store.reset();
        store.accumulate(&x, Some(&seed)).await?;
        assert_eq!(store.get(&x)?.unwrap().numel(), 0);
        assert_eq!(store.get(&x)?.unwrap().dtype(), DType::F64);
    }
    Ok(())
}
