//! Exact row copies with the existing data family, including strided storage.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
};
async fn exercise(device: Device) -> Result<()> {
    let parent = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 5., 6., 88.], &[8], &device).await?;
    let input = parent.view(DynLayout::strided(&[3, 2], &[1, 3])?, 1)?;
    let packed = shape::gather_rows(&input, &[2, 0, 2]).await?;
    assert_eq!(
        packed.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [3., 6., 1., 4., 3., 6.]
    );
    assert_eq!(packed.storage().num_bytes(), 24);
    assert_eq!(packed.start_offset(), 0);
    assert!(!packed.shares_storage(&input));
    let mut output = TensorMut::full(9f32, &[3, 2], &device).await?;
    let alias = output.to_tensor();
    output.set_rows(&[1, 0, 1], &packed).await?;
    assert_eq!(
        alias.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 4., 3., 6., 9., 9.]
    );
    let before = to_le_bytes(&alias).await?;
    assert!(output.set_rows(&[0, 1, 3], &packed).await.is_err());
    assert_eq!(to_le_bytes(&alias).await?, before);
    assert!(output.set_rows(&[0, 1, 2], &alias).await.is_err());
    assert!(shape::gather_rows(&input, &[3]).await.is_err());
    assert!(shape::gather_rows(&parent, &[0]).await.is_err());
    assert_eq!(shape::gather_rows(&input, &[]).await?.numel(), 0);
    let zero = Tensor::from_slice_on::<f32>(&[], &[3, 0], &device).await?;
    assert_eq!(
        shape::gather_rows(&zero, &[2, 1])
            .await?
            .layout()
            .dims()
            .collect::<Vec<_>>(),
        [2, 0]
    );
    assert_eq!(
        parent.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [99., 1., 2., 3., 4., 5., 6., 88.]
    );
    {
        let tracked = input.with_grad()?;
        let gradients = backward(
            &shape::gather_rows(&tracked, &[2, 0, 2]).await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
        assert_eq!(
            gradients
                .get(&tracked)?
                .unwrap()
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [1., 1., 0., 0., 2., 2.]
        );
        assert!(output.set_rows(&[0, 1, 2], &packed.with_grad()?).await.is_err());
    }
    {
        assert!(
            clumsy_tensor::capture::with_capture(async { shape::gather_rows(&input, &[0]).await })
                .await
                .is_err()
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_rows() -> Result<()> {
    exercise(Device::Cpu).await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP and data kernels"]
async fn native_rows() -> Result<()> {
    exercise(Device::cuda(0)?).await?;
    exercise(Device::hip(0)?).await
}
