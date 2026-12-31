use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorError,
};

async fn rectangular(device: &Device) -> Result<()> {
    let a = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], device).await?;
    let b = Tensor::from_slice_on(&[7f32, 8., 9., 10., 11., 12.], &[3, 2], device).await?;
    let y = a.matmul(&b, None).await?;
    assert!(y.layout().dims().eq([2, 2]));
    assert!(!y.shares_storage(&a));
    assert_eq!(
        y.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [58., 64., 139., 154.]
    );
    // Rectangular F64 case with a closed-form sum, independent of kernel indexing.
    let av: Vec<f64> = (1..=15).map(f64::from).collect();
    let bv: Vec<f64> = (0..5)
        .flat_map(|k| (0..7).map(move |j| f64::from(2 * k + j + 1)))
        .collect();
    let a = Tensor::from_slice_on(&av, &[3, 5], device).await?;
    let b = Tensor::from_slice_on(&bv, &[5, 7], device).await?;
    let expected: Vec<f64> = (0..3)
        .flat_map(|i| {
            (0..7).map(move |j| {
                let c = f64::from(5 * i + 1);
                let d = f64::from(j + 1);
                20. * c + 5. * c * d + 60. + 10. * d
            })
        })
        .collect();
    assert_eq!(
        a.matmul(&b, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?,
        expected
    );
    Ok(())
}

async fn strided_and_batched(device: &Device) -> Result<()> {
    let mut av = vec![99f32; 14];
    let mut bv = vec![99f32; 16];
    for (i, p) in [1, 3, 5, 8, 10, 12].into_iter().enumerate() {
        av[p] = (i + 1) as f32;
    }
    for (i, p) in [2, 4, 7, 9, 12, 14].into_iter().enumerate() {
        bv[p] = (i + 7) as f32;
    }
    let a = Tensor::from_slice_on(&av, &[14], device)
        .await?
        .view(DynLayout::strided(&[2, 3], &[7, 2])?, 1)?;
    let b = Tensor::from_slice_on(&bv, &[16], device)
        .await?
        .view(DynLayout::strided(&[3, 2], &[5, 2])?, 2)?;
    assert_eq!(
        a.matmul(&b, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [58., 64., 139., 154.]
    );
    let at = Tensor::from_slice_on(&[1f32, 4., 2., 5., 3., 6.], &[3, 2], device)
        .await?
        .permute(&[1, 0])?;
    let bt = Tensor::from_slice_on(&[7f32, 9., 11., 8., 10., 12.], &[2, 3], device)
        .await?
        .permute(&[1, 0])?;
    assert_eq!(
        at.matmul(&bt, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [58., 64., 139., 154.]
    );
    let repeated = Tensor::from_slice_on(&[2f32], &[1], device)
        .await?
        .view(DynLayout::strided(&[2, 3], &[0, 0])?, 0)?;
    assert_eq!(
        repeated
            .matmul(&bt, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [54., 60., 54., 60.]
    );
    let av: Vec<f32> = [1f32, 2.]
        .into_iter()
        .flat_map(|scale| [1., 2., 3., 4., 5., 6.].map(|x| x * scale))
        .collect();
    let bv: Vec<f32> = [1f32, 2., 3., 4.]
        .into_iter()
        .flat_map(|scale| [7., 8., 9., 10., 11., 12.].map(|x| x * scale))
        .collect();
    let expected: Vec<f32> = [1f32, 2.]
        .into_iter()
        .flat_map(|a| {
            [1f32, 2., 3., 4.]
                .into_iter()
                .flat_map(move |b| [58., 64., 139., 154.].map(|x| x * a * b))
        })
        .collect();
    for (ashape, bshape, yshape) in [
        (&[2, 1, 2, 3][..], &[1, 4, 3, 2][..], &[2, 4, 2, 2][..]),
        (&[2, 1, 1, 1, 1, 1, 2, 3], &[4, 3, 2], &[2, 1, 1, 1, 1, 4, 2, 2]),
    ] {
        let a = Tensor::from_slice_on(&av, ashape, device).await?;
        let b = Tensor::from_slice_on(&bv, bshape, device).await?;
        let y = a.matmul(&b, None).await?;
        drop(a);
        drop(b);
        assert!(y.layout().dims().eq(yshape.iter().copied()));
        assert_eq!(y.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
    }
    // More output cells than one CUDA block; column structure has a simple oracle.
    let a = Tensor::from_slice_on(&[1f32, 2., 3.], &[1, 3], device).await?;
    let values: Vec<f32> = (0..3).flat_map(|k| (0..513).map(move |j| (k + j) as f32)).collect();
    let b = Tensor::from_slice_on(&values, &[3, 513], device).await?;
    let expected: Vec<f32> = (0..513).map(|j| 6. * j as f32 + 8.).collect();
    assert_eq!(
        a.matmul(&b, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        expected
    );
    Ok(())
}

async fn empty_and_nonfinite(device: &Device) -> Result<()> {
    for (a, b, y) in [
        (&[3, 0][..], &[0, 7][..], &[3, 7][..]),
        (&[0, 3], &[3, 2], &[0, 2]),
        (&[2, 3], &[3, 0], &[2, 0]),
        (&[0, 2, 3], &[1, 3, 4], &[0, 2, 4]),
        #[cfg(target_pointer_width = "64")]
        (&[0, 1 << 32], &[1 << 32, 0], &[0, 0]),
        #[cfg(target_pointer_width = "64")]
        (&[0, 1 << 32, 0], &[0, 0, 1 << 32], &[0, 1 << 32, 1 << 32]),
    ] {
        let av = vec![1f32; a.iter().product()];
        let bv = vec![1f32; b.iter().product()];
        let output = Tensor::from_slice_on(&av, a, device)
            .await?
            .matmul(&Tensor::from_slice_on(&bv, b, device).await?, None)
            .await?;
        assert!(output.layout().dims().eq(y.iter().copied()));
        assert!(
            output
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|x| x.to_bits() == 0)
        );
    }
    let zero = Tensor::from_slice_on(&[0f32], &[1, 1], device).await?;
    let infinity = Tensor::from_slice_on(&[f32::INFINITY], &[1, 1], device).await?;
    assert!(
        zero.matmul(&infinity, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?[0]
            .is_nan()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn reference_cpu_matmul_handles_layouts_batches_and_empty_contractions() -> Result<()> {
    rectangular(&Device::Cpu).await?;
    strided_and_batched(&Device::Cpu).await?;
    empty_and_nonfinite(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn projection_rejects_the_same_invalid_activation_as_apply() -> Result<()> {
    use clumsy_compute::ops::Polygamma;
    use clumsy_tensor::operation::Projection;

    for x in [
        Tensor::from_slice(&[1f32], &[1, 1])?,
        Tensor::from_slice(&[1f64], &[1, 1])?,
    ] {
        let projection = Projection {
            weight: &x,
            bias: None,
            fp8_scale: None,
            bf16_bias_before_rounding: false,
        };
        let ordinary = x.matmul(&x, None).await?.apply(Polygamma(16)).await.unwrap_err();
        let fused = projection.apply(&x, Some(Polygamma(16))).await.unwrap_err();
        assert_eq!(format!("{fused:#}"), format!("{ordinary:#}"));
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn matrix_validation_precedes_execution() -> Result<()> {
    let a = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    assert!(matches!(
        a.matmul(&Tensor::from_slice(&[1f32; 8], &[4, 2])?, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::MatmulInner { .. })
    ));
    assert!(matches!(
        a.matmul(&Tensor::from_slice(&[1f32; 3], &[3])?, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::MatmulRank { .. })
    ));
    assert!(matches!(
        a.matmul(&Tensor::from_slice(&[1f64; 6], &[3, 2])?, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
    let integer = Tensor::from_slice(&[1u32; 4], &[2, 2])?;
    assert!(matches!(
        integer
            .matmul(&integer, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation {
            operation: "matmul",
            ..
        })
    ));
    let a = Tensor::from_slice::<f32>(&[], &[0, 2, 3])?;
    assert!(matches!(
        a.matmul(&Tensor::from_slice(&[1f32; 24], &[2, 3, 4])?, None)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::Broadcast { .. })
    ));
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn reference_cuda_matmul_uses_the_shared_family_and_ordered_lifetimes() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    rectangular(&device).await?;
    strided_and_batched(&device).await?;
    empty_and_nonfinite(&device).await?;
    let cpu = Tensor::from_slice(&[1f32; 4], &[2, 2])?;
    let gpu = cpu.to_device(&device).await?;
    assert_eq!(
        cpu.matmul(&gpu, None).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    assert_eq!(
        gpu.add_same_shape(&gpu)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [2.; 4]
    );
    assert!(
        gpu.add_same_shape(&Tensor::from_slice_on(&[1f32; 2], &[2], &device).await?)
            .await
            .is_err()
    );
    device.synchronize().await?;
    println!("CUDA_MATMUL_PASS f32=true f64=true strided=true batches=true empty_k=true metadata_lifetimes=true");
    Ok(())
}

mod gradients {
    use super::*;
    use clumsy_tensor::GradStore;

    #[clumsy_compute_macros::test]
    async fn rectangular_vjp_handles_noncontiguous_seed_and_frozen_operand() -> Result<()> {
        let a = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?.with_grad()?;
        let b = Tensor::from_slice(&[7f64, 8., 9., 10., 11., 12.], &[3, 2])?.with_grad()?;
        let seed = Tensor::from_slice(&[1f64, 3., 2., 4.], &[2, 2])?.permute(&[1, 0])?;
        let y = a.matmul(&b, None).await?;
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(
            grads.get(&a).unwrap().unwrap().as_slice::<f64>()?,
            [23., 29., 35., 53., 67., 81.]
        );
        assert_eq!(
            grads.get(&b).unwrap().unwrap().as_slice::<f64>()?,
            [13., 18., 17., 24., 21., 30.]
        );
        let only_input = backward(&a.matmul(&b.detach(), None).await?, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(only_input.len().unwrap(), 1);
        assert_eq!(
            only_input.get(&a).unwrap().unwrap().as_slice::<f64>()?,
            [23., 29., 35., 53., 67., 81.]
        );
        let mut persistent = GradStore::new();
        persistent.accumulate(&y, Some(&seed)).await?;
        let backing = persistent.get(&a).unwrap().unwrap().clone();
        persistent.accumulate(&y, Some(&seed)).await?;
        assert_eq!(
            persistent.get(&a).unwrap().unwrap().as_slice::<f64>()?,
            [46., 58., 70., 106., 134., 162.]
        );
        persistent.reset();
        persistent.accumulate(&y, Some(&seed)).await?;
        assert!(persistent.get(&a).unwrap().unwrap().shares_storage(&backing));
        assert_eq!(
            persistent.get(&a).unwrap().unwrap().as_slice::<f64>()?,
            [23., 29., 35., 53., 67., 81.]
        );
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn batch_adjoint_reduces_each_operands_expanded_axes() -> Result<()> {
        let a = Tensor::from_slice(&[1f32; 12], &[2, 1, 2, 3])?.with_grad()?;
        let b = Tensor::from_slice(&[1f32; 24], &[1, 4, 3, 2])?.with_grad()?;
        let grads = backward(&a.matmul(&b, None).await?, None, BackwardMode::Detached).await?;
        assert!(grads.get(&a).unwrap().unwrap().layout().dims().eq([2, 1, 2, 3]));
        assert!(grads.get(&b).unwrap().unwrap().layout().dims().eq([1, 4, 3, 2]));
        assert_eq!(grads.get(&a).unwrap().unwrap().as_slice::<f32>()?, [8.; 12]);
        assert_eq!(grads.get(&b).unwrap().unwrap().as_slice::<f32>()?, [4.; 24]);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn repeated_operand_keeps_both_adjoints_and_higher_order_history() -> Result<()> {
        let x = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?.with_grad()?;
        let first = backward(&x.matmul(&x, None).await?, None, BackwardMode::Recorded).await?;
        let dx = first.get(&x).unwrap().unwrap();
        assert_eq!(dx.as_slice::<f32>()?, [7., 11., 9., 13.]);
        assert_eq!(
            backward(dx, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?,
            [4.; 4]
        );
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn empty_forward_can_have_nonempty_zero_gradients() -> Result<()> {
        for (a, b) in [
            (&[0, 3][..], &[3, 2][..]),
            (&[2, 3], &[3, 0]),
            (&[3, 0], &[0, 2]),
            (&[0, 2, 3], &[1, 3, 2]),
        ] {
            let lhs = Tensor::from_vec(vec![1f32; a.iter().product()], a)?.with_grad()?;
            let rhs = Tensor::from_vec(vec![1f32; b.iter().product()], b)?.with_grad()?;
            let grads = backward(&lhs.matmul(&rhs, None).await?, None, BackwardMode::Detached).await?;
            for input in [&lhs, &rhs] {
                let grad = grads.get(input).unwrap().unwrap();
                assert!(grad.layout().dims().eq(input.layout().dims()));
                assert!(grad.as_slice::<f32>()?.iter().all(|v| *v == 0.));
            }
        }
        Ok(())
    }
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP NN family"]
async fn reference_hip_matmul() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    rectangular(&device).await?;
    strided_and_batched(&device).await?;
    empty_and_nonfinite(&device).await?;
    device.synchronize().await
}
