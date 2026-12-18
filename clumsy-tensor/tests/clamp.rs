use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Clamp,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        ConstantOutputs,
        grad,
        jvp_graph,
        taylor,
        vjp_graph,
    },
};

async fn make(dtype: DType, values: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F64 => Tensor::from_slice_on(values, shape, device).await,
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape, device).await,
        _ => unreachable!(),
    }
}
async fn clamp(input: &Tensor) -> Result<Tensor> {
    match input.dtype() {
        DType::F32 => input.apply(Clamp::new(-1f32, 1f32)?).await,
        DType::F64 => input.apply(Clamp::new(-1f64, 1f64)?).await,
        _ => unreachable!(),
    }
}
async fn values(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}

#[clumsy_compute_macros::test]
async fn values_and_backward_cover_strides_endpoints_nonfinite_and_empty_inputs() -> Result<()> {
    let device = Device::from_env()?;
    let points = [
        f64::NEG_INFINITY,
        -2.0,
        -1.0,
        -0.0,
        0.0,
        0.5,
        1.0,
        2.0,
        f64::INFINITY,
        f64::NAN,
    ];
    let incoming = [
        f64::INFINITY,
        f64::NAN,
        -2.0,
        -0.0,
        0.0,
        3.0,
        5.0,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::NAN,
    ];
    for dtype in [DType::F32, DType::F64] {
        let backing = points.iter().flat_map(|&x| [99.0, x]).collect::<Vec<_>>();
        let source = make(dtype, &backing, &[20], &device).await?;
        let input = source.view(DynLayout::strided(&[10], &[2])?, 1)?.with_grad()?;
        let seed_backing = incoming.iter().flat_map(|&x| [99.0, x, 99.0]).collect::<Vec<_>>();
        let seed = make(dtype, &seed_backing, &[30], &device)
            .await?
            .view(DynLayout::strided(&[10], &[3])?, 1)?;
        let output = clamp(&input).await?;
        let actual = values(&output).await?;
        assert_eq!(&actual[..9], &[-1.0, -1.0, -1.0, -0.0, 0.0, 0.5, 1.0, 1.0, 1.0]);
        assert!(actual[9].is_nan());
        assert_eq!(actual[3].to_bits(), (-0.0f64).to_bits());
        assert_eq!(output.dtype(), dtype);
        assert!(output.device().same_device(&input.device()));
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(
            values(gradients.get(&input)?.unwrap()).await?,
            [0.0, 0.0, -2.0, -0.0, 0.0, 3.0, 5.0, 0.0, 0.0, 0.0]
        );
        let empty = make(dtype, &[], &[2, 0], &device).await?.with_grad()?;
        let output = clamp(&empty).await?;
        assert_eq!(output.layout().dims().collect::<Vec<_>>(), [2, 0]);
        assert_eq!(
            backward(&output, None, BackwardMode::Detached)
                .await?
                .get(&empty)?
                .unwrap()
                .numel(),
            0
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_bounds_reject_even_for_empty_inputs_and_dtype_mismatch_is_explicit() -> Result<()> {
    let input = Tensor::from_slice(&[] as &[f32], &[0])?;
    for (min, max) in [(2f32, 1f32), (f32::NAN, 1.0), (-1.0, f32::NAN)] {
        assert!(Clamp::new(min, max).is_err());
    }
    assert!(input.apply(Clamp::new(-1f64, 1f64)?).await.is_err());
    let input = Tensor::from_slice(&[f32::NEG_INFINITY, -1.0, 0.5, 2.0, f32::INFINITY], &[5])?;
    assert_eq!(
        values(&input.apply(Clamp::new(0.5f32, 0.5f32)?).await?).await?,
        [0.5; 5]
    );
    assert_eq!(
        input
            .apply(Clamp::new(f32::NEG_INFINITY, f32::INFINITY)?)
            .await?
            .to_le_bytes()
            .await?,
        input.to_le_bytes().await?
    );
    let nan = f32::from_bits(0x7fc0_1234);
    let nan = Tensor::from_slice(&[nan], &[1])?;
    assert_eq!(
        nan.apply(Clamp::new(-1f32, 1f32)?).await?.to_le_bytes().await?,
        nan.to_le_bytes().await?
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn retained_vjp_and_jvp_keep_live_zero_seed_history_and_freeze_branch_decisions() -> Result<()> {
    let device = Device::from_env()?;
    let expected = [0.0, 1.0, 1.0, 1.0, 0.0];
    for dtype in [DType::F32, DType::F64] {
        let input = make(dtype, &[-2.0, -1.0, 0.0, 1.0, 2.0], &[5], &device)
            .await?
            .with_grad()?;
        let seed = make(dtype, &[0.0; 5], &[5], &device).await?.with_grad()?;
        let output = clamp(&input).await?;
        let reverse = vjp_graph(&[(&output, &seed)], &[&input], ConstantOutputs::Reject)
            .await?
            .remove(0);
        let forward = jvp_graph(&[&output], &[&input], &[&seed], ConstantOutputs::Reject)
            .await?
            .remove(0);
        for derivative in [reverse, forward] {
            assert!(derivative.requires_grad());
            assert_eq!(derivative.dtype(), dtype);
            assert!(derivative.device().same_device(&input.device()));
            assert_eq!(values(&derivative).await?, [0.0; 5]);
            let second = grad(&derivative.sum(.., false).await?, &[&input, &seed]).await?;
            assert_eq!(values(&second[0]).await?, [0.0; 5]);
            assert_eq!(values(&second[1]).await?, expected);
        }
        assert!(
            taylor(&[&output], &[&input], &[&[&seed]], ConstantOutputs::Reject)
                .await
                .is_err()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn narrow_forward_and_cpu_first_order_gradients_use_typed_bounds() -> Result<()> {
    let device = Device::from_env()?;
    macro_rules! check {
        ($ty:ty) => {{
            let input_values = [-2.0, -1.0, 0.0, 1.0, 2.0].map(<$ty>::from_f32);
            let selected = Tensor::from_slice_on(&input_values, &[5], &device).await?;
            let output = selected
                .apply(Clamp::new(<$ty>::from_f32(-1.0), <$ty>::from_f32(1.0))?)
                .await?;
            assert_eq!(values(&output).await?, [-1.0, -1.0, 0.0, 1.0, 1.0]);
            assert_eq!(output.dtype(), selected.dtype());
            assert!(output.device().same_device(&selected.device()));
            let input = Tensor::from_slice(&[-2.0, -1.0, 0.0, 1.0, 2.0].map(<$ty>::from_f32), &[5])?.with_grad()?;
            let output = input
                .apply(Clamp::new(<$ty>::from_f32(-1.0), <$ty>::from_f32(1.0))?)
                .await?;
            assert_eq!(values(&output).await?, [-1.0, -1.0, 0.0, 1.0, 1.0]);
            let gradient = backward(&output, None, BackwardMode::Detached).await?;
            let gradient = gradient.get(&input)?.unwrap();
            assert_eq!(gradient.dtype(), DType::F32);
            assert_eq!(values(gradient).await?, [0.0, 1.0, 1.0, 1.0, 0.0]);
        }};
    }
    check!(clumsy_compute::F16);
    check!(clumsy_compute::BF16);
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn tensor_bounds_match_endpoint_reversed_and_nan_routing() -> Result<()> {
    let d = Device::from_env()?;
    for dtype in [DType::F32, DType::F64, DType::BF16] {
        // Select a noncontiguous, nonzero-origin column. The bounds broadcast over rows.
        let n = f32::NAN;
        let x = Tensor::from_slice_on(&[8., -2., 8., 0., 8., 2., 8., n], &[4, 2], &d)
            .await?
            .to_dtype(dtype)
            .await?
            .narrow(1, 1, 1)?
            .with_grad()?;
        let lo = Tensor::from_slice_on(&[0., 1., n, 0.], &[1, 4], &d)
            .await?
            .to_dtype(dtype)
            .await?
            .with_grad_dtype(dtype)?;
        let hi = Tensor::from_slice_on(&[0., -1., 1., n], &[1, 4], &d)
            .await?
            .to_dtype(dtype)
            .await?
            .with_grad_dtype(dtype)?;
        let y = x.clamp(&lo, &hi).await?;
        let out = values(&y).await?;
        assert_eq!(out.len(), 16);
        for (i, row) in out.as_chunks::<4>().0.iter().enumerate() {
            if i < 3 {
                assert_eq!(row[..2], [0., -1.]);
            } else {
                assert!(row[..2].iter().all(|v| v.is_nan()));
            }
            assert!(row[2..].iter().all(|v| v.is_nan()));
        }
        let seed = Tensor::from_slice_on(&(1..=16).map(|v| v as f32).collect::<Vec<_>>(), &[4, 4], &d)
            .await?
            .to_dtype(y.gradient_spec().unwrap().dtype())
            .await?;
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(values(grads.get(&x)?.unwrap()).await?, [0., 5., 0., 0.]);
        assert_eq!(values(grads.get(&lo)?.unwrap()).await?, [0.; 4]);
        let g = grads.get(&hi)?.unwrap();
        assert_eq!(g.dtype(), dtype);
        assert_eq!(values(g).await?, [9., 32., 11., 0.]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn tensor_bounds_prepared_forward_preserves_three_origins() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[999f32, -2., 4., 999., 1., 5., 999., -1., 2.], &[3, 3], &device)
        .await?
        .narrow(1, 1, 2)?;
    let min = Tensor::from_slice_on(&[999f32, 0., 1.], &[3], &device)
        .await?
        .narrow(0, 1, 2)?;
    let max = Tensor::from_slice_on(&[999f32, 1., 2., 3.], &[4, 1], &device)
        .await?
        .narrow(0, 1, 3)?;
    assert_eq!(values(&input.clamp(&min, &max).await?).await?, [0., 1., 1., 2., 0., 2.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn rank_zero_tensor_bound_reduces_in_f32_before_rounding() -> Result<()> {
    let d = Device::from_env()?;
    let x = Tensor::from_slice_on(&[-1f32, -2., -3., 0., 1., 2.], &[6], &d)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let lo = Tensor::from_slice_on(&[0f32], &[], &d)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let hi = Tensor::from_slice_on(&[1f32], &[], &d)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let y = x.clamp(&lo, &hi).await?;
    assert_eq!(values(&y).await?, [0., 0., 0., 0., 1., 1.]);
    let seed = Tensor::from_slice_on(&[256f32, 1., -256., f32::NAN, 1., 1.], &[6], &d)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(values(grads.get(&lo)?.unwrap()).await?, [1.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn tensor_bounds_validate_dtype_and_shape_even_for_empty_inputs() -> Result<()> {
    let d = Device::from_env()?;
    let x = Tensor::from_slice_on(&[2f32, -3.], &[2], &d)
        .await?
        .to_dtype(DType::F16)
        .await?;
    let lo = Tensor::from_slice_on(&[1f32, -2.], &[2], &d)
        .await?
        .to_dtype(DType::F16)
        .await?;
    let hi = Tensor::from_slice_on(&[0f32, -1.], &[2], &d)
        .await?
        .to_dtype(DType::F16)
        .await?;
    assert_eq!(values(&x.clamp(&lo, &hi).await?).await?, [0., -2.]);
    let empty = x.narrow(0, 0, 0)?;
    let scalar = lo.narrow(0, 0, 1)?.reshape(&[])?;
    assert_eq!(empty.clamp(&scalar, &scalar).await?.numel(), 0);
    assert!(empty.clamp(&lo, &scalar).await.is_err());
    assert!(empty.clamp(&scalar.to_dtype(DType::F32).await?, &scalar).await.is_err());
    Ok(())
}
