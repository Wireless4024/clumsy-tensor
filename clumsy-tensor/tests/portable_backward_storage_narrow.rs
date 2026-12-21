//! First-order narrow signatures on the selected CPU, CUDA or HIP owner.
use clumsy_compute::ops::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    GradStore,
    Pool2dConfig,
    Result,
    Tensor,
    TensorElement,
};

async fn host(t: &Tensor) -> Result<Tensor> {
    t.detach().to_device(&Device::Cpu).await
}

async fn unary<T, O>(device: &Device, data: [T; 4], op: O) -> Result<()>
where
    T: TensorElement,
    O: UnaryBackward<T, Output = T, InputGrad = f32, OutputGrad = f32> + Copy + 'static,
{
    let x = Tensor::from_slice_on(&data, &[4], device)
        .await?
        .view(DynLayout::strided(&[2], &[2])?, 1)?
        .with_grad()?;
    let y = x.apply(op).await?;
    let seed = Tensor::from_slice_on(&[0., 1.0001f32, 0., -0.375], &[4], device)
        .await?
        .view(DynLayout::strided(&[2], &[2])?, 1)?;
    let saved = host(&y).await?;
    let out = saved.as_slice::<T>()?;
    // Use the actual rounded output, not a second forward at working precision.
    let expected = [
        op.backward(data[1], out[0], 1.0001),
        op.backward(data[3], out[1], -0.375),
    ];
    let mut store = GradStore::new();
    for times in [1., 2.] {
        store.accumulate(&y, Some(&seed)).await?;
        let dx = host(store.get(&x)?.unwrap()).await?;
        for (&actual, want) in dx.as_slice::<f32>()?.iter().zip(expected) {
            let want = want * times;
            assert!(
                (actual - want).abs() <= 3e-6 * want.abs().max(1.),
                "{}: {actual} != {want}",
                std::any::type_name::<O>()
            );
        }
    }
    assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn narrow_unary_exports_use_f32_destinations() -> Result<()> {
    let device = Device::from_env()?;
    macro_rules! check {
        ($ty:ty; $($op:expr),+ $(,)?) => {{
            let data = [0., 0.75, 0., 1.5].map(<$ty>::from_f32);
            $(unary(&device, data, $op).await?;)+
        }};
    }
    macro_rules! powers {
        ($ty:ty) => { check!($ty; Sqr, Cube, UPowf(1.5f32), UPowi(4)) };
    }
    powers!(F8E4M3FN);
    powers!(F8E5M2);
    powers!(F16);
    let p = F16::from_f32(1.25);
    check!(F16; Identity, Neg, Abs, Relu, Sign, Ceil, Floor, Round::default(),
        Sqrt(Policy::Full), Rsqrt(Policy::Full), Recip::default(), Exp, Log,
        Gelu::new(GeluVariant::Full), Sigmoid::new(SigmoidVariant::Native),
        Silu::new(SiluVariant::Accurate), Tanh::new(TanhVariant::Accurate),
        Erf, NormCdf, Elu(1.5f32), Affine { mul: p, add: p }, Clamp::new(F16::ZERO, p)?,
        UAdd(p), USub(p), UMul(p), UDiv(p));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn f16_convolution_and_transpose_keep_both_adjoints_wide() -> Result<()> {
    let device = Device::from_env()?;
    for rank in [3, 4] {
        let input_shape = [1, 1, 1, 3];
        let weight_shape = [1, 1, 1, 2];
        let x = Tensor::from_slice_on(&[1., 2., 3.].map(F16::from_f32), &input_shape[4 - rank..], &device)
            .await?
            .with_grad()?;
        let w = Tensor::from_slice_on(&[2., -1.].map(F16::from_f32), &weight_shape[4 - rank..], &device)
            .await?
            .with_grad()?;
        for transposed in [false, true] {
            let y = match (rank, transposed) {
                (3, false) => spatial::conv1d(&x, &w, Default::default()).await?,
                (3, true) => spatial::conv_transpose1d(&x, &w, Default::default()).await?,
                (_, false) => spatial::conv2d(&x, &w, Default::default()).await?,
                (_, true) => spatial::conv_transpose2d(&x, &w, Default::default()).await?,
            };
            let shape = [1, 1, 1, if transposed { 4 } else { 2 }];
            let g = Tensor::from_slice_on(&[0., 4096f32, 0., 1., 0., -4., 0., 2.], &[8], &device)
                .await?
                .view(DynLayout::strided(&shape[4 - rank..], &[2; 4][4 - rank..])?, 1)?;
            let store = backward(&y, Some(&g), BackwardMode::Detached).await?;
            let (dx, dw) = if transposed {
                ([8191., 6., -10.], [4086., -1.])
            } else {
                ([8192., -4094., -1.], [4098., 8195.])
            };
            assert_eq!(&*host(store.get(&x)?.unwrap()).await?.as_slice::<f32>()?, &dx);
            assert_eq!(&*host(store.get(&w)?.unwrap()).await?.as_slice::<f32>()?, &dw);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn narrow_max_pool_saved_and_replayed_winners() -> Result<()> {
    let device = Device::from_env()?;
    let mut wide = [0.; 257];
    wide[255..].fill(f32::NAN);
    let mut last = [0f32; 257];
    last[256] = 3.;
    for (data, kernel, seed, expected) in [
        (
            &[4., 4., 1., f32::NAN, f32::NAN][..],
            2,
            &[1f32, 2., 4., 8.][..],
            &[1., 2., 0., 4., 8.][..],
        ),
        // Rounding each partial sum to BF16 would lose the middle contribution.
        (&[0., 0., 9., 0., 0.], 3, &[256., 1., -256.], &[0., 0., 1., 0., 0.]),
        (&[0., 0., 9., 0., 0.], 3, &[16777216., 1., -16777216.], &[0.; 5]),
        (&wide, 257, &[3.], &last),
        (&[1., 2.], 1, &[3., 4.], &[3., 4.]),
        (&[1.], 2, &[], &[0.]),
    ] {
        let cfg = Pool2dConfig {
            kernel: [1, kernel],
            stride: [1, 1],
        };
        let dims = [1, 1, 1, data.len()];
        let s = [1, 1, 1, seed.len()];
        for (ty, grad) in [
            (DType::F16, DType::F32),
            (DType::BF16, DType::F32),
            (DType::BF16, DType::BF16),
        ] {
            let x = Tensor::from_slice_on(data, &dims, &device)
                .await?
                .to_dtype(ty)
                .await?
                .with_grad_dtype(grad)?;
            let y = spatial::max_pool2d(&x, cfg).await?;
            let g = Tensor::from_slice_on(seed, &s, &device).await?.to_dtype(grad).await?;
            let store = backward(&y, Some(&g), BackwardMode::Detached).await?;
            let dx = store.get(&x)?.unwrap();
            assert_eq!(dx.dtype(), grad);
            assert_eq!(
                &*host(dx).await?.to_dtype(DType::F32).await?.as_slice::<f32>()?,
                expected
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn narrow_admission_does_not_silently_change_the_leaf_or_operation() -> Result<()> {
    let device = Device::from_env()?;
    let dims = [1, 1, 2, 2];
    let x = Tensor::from_slice_on(&[F16::ONE; 4], &dims, &device).await?;
    let b = Tensor::from_slice_on(&[BF16::ONE; 4], &dims, &device).await?;
    let cfg = Pool2dConfig {
        kernel: [2; 2],
        stride: [1; 2],
    };
    for v in [&x, &b] {
        assert!(spatial::avg_pool2d(&v.with_grad()?, cfg).await.is_err());
        assert!(spatial::max_pool2d(&v.with_grad_dtype(DType::F64)?, cfg).await.is_err());
    }
    let bad = x.with_grad_dtype(DType::BF16)?;
    assert!(bad.sqr().await.is_err());
    assert!(spatial::conv2d(&x, &bad, Default::default()).await.is_err());
    assert!(spatial::max_pool2d(&bad, cfg).await.is_err());
    Ok(())
}
