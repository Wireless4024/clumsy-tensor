use clumsy_compute::ops::Policy;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    hvp,
    hvp_graph,
    vjp,
};
use clumsy_tensor::operation::{
    fma::Fma,
    invoke,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
};

async fn values<T: TensorElement>(value: &Tensor) -> Result<Vec<T>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<T>()?
        .to_vec())
}
fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}

macro_rules! cases {
    ($name:ident,$ty:ty,$tolerance:expr,$underflow:expr,$overflow:expr) => {
        async fn $name(device: &Device) -> Result<()> {
            let points: [$ty; 16] = [
                -1000.,
                $underflow,
                -90.,
                -3.,
                -1.,
                -0.,
                0.,
                0.125,
                1.,
                3.,
                80.,
                $overflow,
                1000.,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
            ];
            let weights: [$ty; 16] = [
                0.25,
                -0.,
                0.,
                -2.,
                1.5,
                <$ty>::MIN_POSITIVE,
                <$ty>::from_bits(1),
                -<$ty>::from_bits(1),
                <$ty>::MAX,
                -<$ty>::MAX,
                <$ty>::INFINITY,
                <$ty>::NEG_INFINITY,
                <$ty>::NAN,
                1.,
                -1.,
                0.5,
            ];
            let data: Vec<_> = (0..257).flat_map(|i| [99., points[i % 16], 99.]).collect();
            let incoming: Vec<_> = (0..257).flat_map(|i| [99., weights[(i / 16) % 16]]).collect();
            let x = Tensor::from_slice_on(&data, &[data.len()], device)
                .await?
                .view(DynLayout::strided(&[257], &[3])?, 1)?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&incoming, &[incoming.len()], device)
                .await?
                .view(DynLayout::strided(&[257], &[2])?, 1)?
                .with_grad()?;
            let output = x.exp().await?;
            let direct = backward(&output, Some(&seed), BackwardMode::Detached).await?;
            let graph =
                clumsy_tensor::no_grad(async { backward(&output, Some(&seed), BackwardMode::Recorded).await }).await?;
            let actual = graph.get(&x)?.unwrap();
            assert!(actual.requires_grad());
            assert!(actual.device().same_device(&device.as_ref()));
            for (i, (a, b)) in values::<$ty>(actual)
                .await?
                .into_iter()
                .zip(values::<$ty>(direct.get(&x)?.unwrap()).await?)
                .enumerate()
            {
                if b.is_nan() {
                    assert!(a.is_nan(), "Exp parity at {i}");
                } else {
                    assert_eq!(a.to_bits(), b.to_bits(), "Exp parity at {i}: {a} != {b}");
                }
            }

            let data: [$ty; 4] = [-0.75, -0.25, 0.5, 1.];
            let direction: [$ty; 4] = [0.25, -1., 2., 0.5];
            let x = Tensor::from_slice_on(&data, &[4], device).await?.with_grad()?;
            let v = Tensor::from_slice_on(&direction, &[4], device)
                .await?
                .with_grad()?;
            // Drop the loss and its temporary handles before differentiating the HVP.
            let h = {
                let loss = x.sqr().await?.exp().await?.sum(.., false).await?;
                hvp_graph(&loss, &[&x], &[&v]).await?
            };
            let ones = Tensor::from_slice_on(&[1 as $ty; 4], &[4], device).await?;
            let third = vjp(&[(&h[0], &ones)], &[&x, &v], ConstantOutputs::Reject).await?;
            let h = values::<$ty>(&h[0]).await?;
            let dx = values::<$ty>(&third[0]).await?;
            let dv = values::<$ty>(&third[1]).await?;
            for i in 0..4 {
                let x = data[i] as f64;
                let v = direction[i] as f64;
                let y = (x * x).exp();
                close(h[i] as f64, (2. + 4. * x * x) * y * v, $tolerance);
                close(dx[i] as f64, (12. * x + 8. * x * x * x) * y * v, $tolerance);
                close(dv[i] as f64, (2. + 4. * x * x) * y, $tolerance);
            }
            let x = Tensor::from_slice_on(&[0.5 as $ty], &[], device)
                .await?
                .with_grad()?;
            let loss = x.exp().await?;
            let h = hvp_graph(&loss, &[&x], &[&x]).await?;
            close(
                values::<$ty>(&h[0]).await?[0] as f64,
                0.5 * 0.5f64.exp(),
                $tolerance,
            );
            let derivative = backward(&h[0], None, BackwardMode::Detached).await?;
            close(
                values::<$ty>(derivative.get(&x)?.unwrap()).await?[0] as f64,
                1.5 * 0.5f64.exp(),
                $tolerance,
            );
            let empty = Tensor::from_slice_on::<$ty>(&[], &[0], device)
                .await?
                .with_grad()?;
            assert_eq!(
                backward(&empty.exp().await?, None, BackwardMode::Recorded)
                    .await?
                    .get(&empty)?
                    .unwrap()
                    .numel(),
                0
            );
            assert_eq!(
                hvp(&empty.exp().await?.sum(.., false).await?, &[&empty], &[&empty]).await?[0].numel(),
                0
            );
            device.synchronize().await?;
            println!(
                "EXP_GRAPH {device:?}: {}; 257 strided edge pairs, HVP/third, tracked directions and empty domain",
                stringify!($ty)
            );
            Ok(())
        }
    };
}
cases!(f32_cases, f32, 2e-5, -103.5, 88.75);
cases!(f64_cases, f64, 2e-12, -745., 710.);

macro_rules! fma_cases {
    ($name:ident,$ty:ty) => {
        async fn $name(device: &Device) -> Result<()> {
            for policy in [Policy::Full, Policy::Approx] {
                let a = 1 as $ty + <$ty>::EPSILON;
                let b = 1 as $ty - <$ty>::EPSILON;
                let inputs = [
                    Tensor::from_slice_on(&[a], &[], device).await?,
                    Tensor::from_slice_on(&[b], &[], device).await?,
                    Tensor::from_slice_on(&[-1. as $ty], &[], device).await?,
                ];
                let result = invoke(Fma(policy), &inputs).await?;
                assert_eq!(
                    values::<$ty>(&result).await?[0].to_bits(),
                    (-<$ty>::EPSILON * <$ty>::EPSILON).to_bits(),
                    "fused cancellation witness"
                );

                let a = Tensor::from_slice_on(&[99 as $ty, 1., 4., 2., 5., 3., 6.], &[7], device)
                    .await?
                    .view(DynLayout::strided(&[2, 3], &[1, 2])?, 1)?
                    .with_grad()?;
                let b = Tensor::from_slice_on(&[99 as $ty, 0.5, 99., 2., 99., -1.], &[6], device)
                    .await?
                    .view(DynLayout::strided(&[3], &[2])?, 1)?
                    .with_grad()?;
                let c = Tensor::from_slice_on(&[0.25 as $ty], &[], device)
                    .await?
                    .with_grad()?;
                let seed = Tensor::from_slice_on(
                    &[1 as $ty, 99., -2., 99., 3., 99., 4., 99., -5., 99., 6., 99.],
                    &[12],
                    device,
                )
                .await?
                .view(DynLayout::strided(&[2, 3], &[6, 2])?, 0)?
                .with_grad()?;
                let y = invoke(Fma(policy), &[a.clone(), b.clone(), c.clone()]).await?;
                assert_eq!(values::<$ty>(&y).await?, [0.75, 4.25, -2.75, 2.25, 10.25, -5.75]);
                let gradients =
                    clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await }).await?;
                let da = gradients.get(&a)?.unwrap();
                assert_eq!(values::<$ty>(da).await?, [0.5, -4., -3., 2., -10., -6.]);
                assert_eq!(
                    values::<$ty>(gradients.get(&b)?.unwrap()).await?,
                    [17., -29., 45.]
                );
                assert_eq!(values::<$ty>(gradients.get(&c)?.unwrap()).await?, [7.]);
                let second = backward(&da, None, BackwardMode::Detached).await?;
                assert_eq!(values::<$ty>(second.get(&b)?.unwrap()).await?, [5., -7., 9.]);
                assert_eq!(
                    values::<$ty>(second.get(&seed)?.unwrap()).await?,
                    [0.5, 2., -1., 0.5, 2., -1.]
                );

                let x = Tensor::from_slice_on(&[2 as $ty], &[], device)
                    .await?
                    .with_grad()?;
                let y = invoke(Fma(policy), &[x.clone(), x.clone(), x.clone()]).await?;
                assert_eq!(
                    values::<$ty>(
                        backward(&y, None, BackwardMode::Detached)
                            .await?
                            .get(&x)?
                            .unwrap()
                    )
                    .await?,
                    [5.]
                );
                let v = Tensor::from_slice_on(&[3 as $ty], &[], device).await?;
                assert_eq!(values::<$ty>(&hvp(&y, &[&x], &[&v]).await?[0]).await?, [6.]);
            }
            Ok(())
        }
    };
}
fma_cases!(f32_fma, f32);
fma_cases!(f64_fma, f64);

#[clumsy_compute_macros::test]
async fn cpu_f32_exp_graph_and_hvp() -> Result<()> {
    f32_cases(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA artifacts"]
async fn cuda_f32_exp_graph_and_hvp() -> Result<()> {
    f32_cases(&Device::cuda(0)?).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64_exp_graph_and_hvp() -> Result<()> {
    f64_cases(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_real_fma_graph_and_broadcasts() -> Result<()> {
    f32_fma(&Device::Cpu).await?;
    f64_fma(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn exp_graph_keeps_saved_output_and_seed_history() -> Result<()> {
    let x = Tensor::from_slice(&[0f32], &[])?.with_grad()?;
    let seed = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let gradient = backward(&x.exp().await?, Some(&seed), BackwardMode::Recorded)
        .await?
        .get(&x)?
        .unwrap()
        .clone();
    assert_eq!(gradient.as_slice::<f32>()?, [2.]);
    let second = backward(&gradient, None, BackwardMode::Recorded).await?;
    assert_eq!(second.get(&x)?.unwrap().as_slice::<f32>()?, [2.]);
    assert_eq!(second.get(&seed)?.unwrap().as_slice::<f32>()?, [1.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn exp_first_order_keeps_destination_reuse() -> Result<()> {
    let x = Tensor::from_slice(&[-1f32, 0., 1.], &[3])?.with_grad()?;
    let y = x.exp().await?;
    let expected = values::<f32>(&y).await?;
    let mut store = clumsy_tensor::GradStore::new();
    store.accumulate(&y, None).await?;
    let pointer = store.get(&x)?.unwrap().as_slice::<f32>()?.as_ptr();
    store.accumulate(&y, None).await?;
    assert_eq!(
        values::<f32>(store.get(&x)?.unwrap()).await?,
        expected.iter().map(|x| x + x).collect::<Vec<_>>()
    );
    assert_eq!(pointer, store.get(&x)?.unwrap().as_slice::<f32>()?.as_ptr());
    store.reset();
    store.accumulate(&y, None).await?;
    assert_eq!(values::<f32>(store.get(&x)?.unwrap()).await?, expected);
    assert_eq!(pointer, store.get(&x)?.unwrap().as_slice::<f32>()?.as_ptr());
    Ok(())
}

async fn domains(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1.5f32], &[], device).await?;
    {
        let mixed = x.clone().with_grad_dtype(DType::F64)?;
        assert!(invoke(Fma::default(), &[mixed, x.clone(), x.clone()]).await.is_err());
        let d = x.to_dtype(DType::F64).await?;
        assert!(
            invoke(Fma::default(), &[d.clone().with_grad_dtype(DType::F32)?, d.clone(), d])
                .await
                .is_err()
        );
    }
    let narrow = Tensor::from_slice_on(&[clumsy_tensor::F8E4M3FN::from_f32(1.5)], &[], device)
        .await?
        .with_grad()?;
    let y = invoke(Fma::default(), &[narrow.clone(), narrow.clone(), narrow.clone()]).await?;
    assert_eq!(
        values::<f32>(backward(&y, None, BackwardMode::Detached).await?.get(&narrow)?.unwrap()).await?,
        [4.]
    );
    assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
    assert!(
        (async { backward(&narrow.exp().await?, None, BackwardMode::Recorded).await })
            .await
            .is_err()
    );
    let half = Tensor::from_slice_on(&[clumsy_tensor::F16::from_f32(1.)], &[], device).await?;
    assert!(
        invoke(Fma::default(), &[half.clone(), half.clone(), half])
            .await
            .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn fma_and_exp_keep_admitted_domains() -> Result<()> {
    domains(&Device::Cpu).await
}
