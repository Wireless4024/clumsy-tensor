//! Linear spatial maps retain their actual tangent/seed and close under adjoints.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad_graph,
    hvp,
    jvp,
    jvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Patch1dConfig,
    Patch2dConfig,
    Pool2dConfig,
    Result,
    Tensor,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;

#[derive(Clone, Copy, Debug)]
enum Op {
    Unfold1,
    Fold1,
    Unfold2,
    Fold2,
    Average,
    Nearest,
    Bilinear(bool),
}
const OPS: [Op; 8] = [
    Op::Unfold1,
    Op::Fold1,
    Op::Unfold2,
    Op::Fold2,
    Op::Average,
    Op::Nearest,
    Op::Bilinear(false),
    Op::Bilinear(true),
];
fn patch1() -> Patch1dConfig {
    Patch1dConfig {
        kernel: 3,
        stride: 1,
        dilation: 1,
        padding: [1, 1],
    }
}
fn patch2() -> Patch2dConfig {
    Patch2dConfig {
        kernel: [2, 2],
        stride: [1, 1],
        dilation: [1, 1],
        padding: [[1, 0], [0, 1]],
    }
}
fn pool() -> Pool2dConfig {
    Pool2dConfig {
        kernel: [2, 2],
        stride: [1, 1],
    }
}
impl Op {
    fn shape(self) -> Vec<usize> {
        match self {
            Self::Unfold1 => vec![1, 1, 4],
            Self::Fold1 => vec![1, 3, 4],
            Self::Unfold2 => vec![1, 1, 2, 3],
            Self::Fold2 => vec![1, 4, 6],
            _ => vec![1, 1, 2, 3],
        }
    }
    async fn run(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Unfold1 => spatial::unfold1d(x, patch1()).await,
            Self::Fold1 => spatial::fold1d(x, 4, patch1()).await,
            Self::Unfold2 => spatial::unfold2d(x, patch2()).await,
            Self::Fold2 => spatial::fold2d(x, [2, 3], patch2()).await,
            Self::Average => spatial::avg_pool2d(x, pool()).await,
            Self::Nearest => spatial::upsample_nearest2d(x, [3, 5]).await,
            Self::Bilinear(align) => spatial::upsample_bilinear2d(x, [3, 5], align).await,
        }
    }
}
async fn make(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(data, shape, device).await,
        _ => unreachable!(),
    }
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_direct_and_graph_admission() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn admission(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    let mut missing = Vec::new();
    for &dtype in dtypes {
        for op in OPS {
            if !bilinear && matches!(op, Op::Bilinear(_)) {
                continue;
            }
            let shape = op.shape();
            let data = vec![0.25; shape.iter().product()];
            let x = make(dtype, &data, &shape, device).await?.with_grad()?;
            let y = op.run(&x).await?;
            let v = creation::ones_like(&x).await?.with_grad()?;
            let seed = creation::ones_like(&y).await?.with_grad()?;
            assert_eq!(vjp(&[(&y, &seed)], &[&x], REJECT).await?.len(), 1);
            for graph in [false, true] {
                let result = if graph {
                    jvp_graph(&[&y], &[&x], &[&v], REJECT).await
                } else {
                    jvp(&[&y], &[&x], &[&v], REJECT).await
                };
                if let Err(error) = result {
                    missing.push(format!("{dtype:?} {op:?} jvp graph={graph}: {error:#}"));
                }
            }
            match vjp_graph(&[(&y, &seed)], &[&x], REJECT).await {
                Err(error) => missing.push(format!("{dtype:?} {op:?} graph VJP: {error:#}")),
                Ok(adjoint) => {
                    assert!(adjoint[0].requires_grad(), "lost actual seed: {op:?}");
                    for graph in [false, true] {
                        let direction = creation::ones_like(&seed).await?;
                        let result = if graph {
                            jvp_graph(&[&adjoint[0]], &[&seed], &[&direction], REJECT).await
                        } else {
                            jvp(&[&adjoint[0]], &[&seed], &[&direction], REJECT).await
                        };
                        if let Err(error) = result {
                            missing.push(format!("{dtype:?} {op:?} adjoint JVP graph={graph}: {error:#}"));
                        }
                    }
                }
            }
        }
    }
    assert!(
        missing.is_empty(),
        "missing spatial derivative rules ({}): {missing:#?}",
        missing.len()
    );
    Ok(())
}

#[path = "jvp_spatial/oracle.rs"]
mod oracle;
fn selected(bilinear: bool) -> impl Iterator<Item = Op> {
    OPS.into_iter()
        .filter(move |op| bilinear || !matches!(op, Op::Bilinear(_)))
}
async fn values(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn tol(dtype: DType) -> f64 {
    if dtype == DType::F32 { 4e-5 } else { 3e-11 }
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b
                || (a.is_nan() && b.is_nan())
                || (a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance * b.abs().max(1.)),
            "element {i}: {a} != {b}"
        );
    }
}
async fn strided(dtype: DType, data: &[f64], shape: &[usize], device: &Device, step: usize) -> Result<Tensor> {
    let mut backing = vec![99.; 1 + step * data.len()];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + step * i] = v;
    }
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| s * step)
        .collect::<Vec<_>>();
    make(dtype, &backing, &[backing.len()], device).await?.view(
        DynLayout::strided(shape, &strides)?,
        if data.is_empty() { 0 } else { 1 },
    )
}
async fn modes(y: &Tensor, x: &Tensor, v: &Tensor, expected: &[f64]) -> Result<Tensor> {
    let plain = jvp(&[y], &[x], &[v], REJECT).await?.remove(0);
    let graph = clumsy_tensor::no_grad(async { jvp_graph(&[y], &[x], &[v], REJECT).await })
        .await?
        .remove(0);
    assert!(!plain.requires_grad());
    for t in [&plain, &graph] {
        assert_eq!(t.dtype(), y.dtype());
        assert!(t.device().same_device(&y.device()));
        assert!(t.layout().dims().eq(y.layout().dims()));
        close(&values(t).await?, expected, tol(y.dtype()));
    }
    Ok(graph)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
async fn reverse(y: &Tensor, g: &Tensor, x: &Tensor) -> Result<Tensor> {
    Ok(vjp_graph(&[(y, g)], &[x], REJECT).await?.remove(0))
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_sparse_oracles_and_adjoint() -> Result<()> {
    oracles(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn oracles(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    for &dtype in dtypes {
        for op in selected(bilinear) {
            let map = oracle::map(op, dtype);
            let shape = op.shape();
            let data: Vec<_> = (0..map.input).map(|i| (i % 7) as f64 * 0.25 - 0.5).collect();
            let direction: Vec<_> = (0..map.input).map(|i| (i % 5) as f64 * 0.125 - 0.25).collect();
            let x = strided(dtype, &data, &shape, device, 2).await?.with_grad()?;
            let v = strided(dtype, &direction, &shape, device, 3).await?.with_grad()?;
            let y = op.run(&x).await?;
            assert!(y.layout().dims().eq(map.shape.iter().copied()));
            close(&values(&y).await?, &map.apply(&data), tol(dtype));
            let tangent = modes(&y, &x, &v, &map.apply(&direction)).await?;
            assert!(tangent.requires_grad());
            let seed_data: Vec<_> = (0..y.numel()).map(|i| (i % 7) as f64 * 0.125 - 0.375).collect();
            let seed = strided(dtype, &seed_data, &map.shape, device, 4).await?.with_grad()?;
            let adjoint = reverse(&y, &seed, &x).await?;
            assert!(adjoint.requires_grad());
            close(&values(&adjoint).await?, &map.transpose(&seed_data), tol(dtype));
            close(
                &values(&vjp(&[(&y, &seed)], &[&x], REJECT).await?.remove(0)).await?,
                &map.transpose(&seed_data),
                tol(dtype),
            );
            close(
                &[dot(&values(&tangent).await?, &seed_data)],
                &[dot(&direction, &values(&adjoint).await?)],
                tol(dtype),
            );
            let q_data: Vec<_> = (0..y.numel()).map(|i| (i % 3) as f64 - 0.5).collect();
            let q = strided(dtype, &q_data, &map.shape, device, 5).await?.with_grad()?;
            assert!(
                modes(&adjoint, &seed, &q, &map.transpose(&q_data))
                    .await?
                    .requires_grad()
            );
            close(
                &values(&reverse(&adjoint, &v, &seed).await?).await?,
                &map.apply(&direction),
                tol(dtype),
            );
            close(
                &values(&reverse(&tangent, &creation::ones_like(&tangent).await?, &v).await?).await?,
                &map.transpose(&vec![1.; y.numel()]),
                tol(dtype),
            );
            close(
                &values(
                    &vjp(&[(&tangent, &creation::ones_like(&tangent).await?)], &[&x], ALLOW)
                        .await?
                        .remove(0),
                )
                .await?,
                &vec![0.; x.numel()],
                0.,
            );
            let eps = 1. / 64.;
            let hi: Vec<_> = data.iter().zip(&direction).map(|(x, v)| x + eps * v).collect();
            let lo: Vec<_> = data.iter().zip(&direction).map(|(x, v)| x - eps * v).collect();
            let a = values(&op.run(&make(dtype, &hi, &shape, device).await?).await?).await?;
            let b = values(&op.run(&make(dtype, &lo, &shape, device).await?).await?).await?;
            let finite: Vec<_> = a.iter().zip(b).map(|(a, b)| (a - b) / (2. * eps)).collect();
            close(
                &finite,
                &map.apply(&direction),
                if dtype == DType::F32 { 3e-4 } else { 1e-10 },
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_seed_direction_history() -> Result<()> {
    history(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn history(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    for &dtype in dtypes {
        for op in selected(bilinear) {
            let map = oracle::map(op, dtype);
            let shape = op.shape();
            let data: Vec<_> = (0..map.input).map(|i| 0.25 + (i % 4) as f64 * 0.25).collect();
            let x = make(dtype, &data, &shape, device).await?.with_grad()?;
            let y = op.run(&x).await?;
            let c = map.transpose(&vec![1.; y.numel()]);
            let zero = x.sub(&x.detach()).await?;
            let tangent = modes(&y, &x, &zero, &vec![0.; y.numel()]).await?;
            close(
                &values(&reverse(&tangent, &creation::ones_like(&tangent).await?, &x).await?).await?,
                &c,
                tol(dtype),
            );
            let direction = x.sqr().await?;
            let tangent = modes(
                &y,
                &x,
                &direction,
                &map.apply(&data.iter().map(|x| x * x).collect::<Vec<_>>()),
            )
            .await?;
            close(
                &values(&reverse(&tangent, &creation::ones_like(&tangent).await?, &x).await?).await?,
                &data.iter().zip(&c).map(|(x, c)| 2. * x * c).collect::<Vec<_>>(),
                tol(dtype),
            );
            let seed_data: Vec<_> = (0..y.numel()).map(|i| 0.5 + (i % 3) as f64 * 0.25).collect();
            let leaf = make(dtype, &seed_data, &map.shape, device).await?.with_grad()?;
            let adjoint = reverse(&y, &leaf.sqr().await?, &x).await?;
            let ones = creation::ones_like(&x).await?;
            let expected: Vec<_> = seed_data
                .iter()
                .zip(map.apply(&vec![1.; x.numel()]))
                .map(|(s, a)| 2. * s * a)
                .collect();
            close(
                &values(&reverse(&adjoint, &ones, &leaf).await?).await?,
                &expected,
                tol(dtype),
            );
            let dependent = reverse(&y, &y, &x).await?;
            modes(&dependent, &x, &ones, &map.transpose(&map.apply(&vec![1.; x.numel()]))).await?;
            for old in [0., f64::NAN, f64::INFINITY] {
                let seed = make(dtype, &vec![old; y.numel()], &map.shape, device)
                    .await?
                    .with_grad()?;
                let adjoint = reverse(&y, &seed, &x).await?;
                let q = creation::ones_like(&seed).await?.with_grad()?;
                modes(&adjoint, &seed, &q, &c).await?;
            }
            let nonfinite = make(dtype, &vec![f64::NAN; x.numel()], &shape, device)
                .await?
                .with_grad()?;
            modes(
                &op.run(&nonfinite).await?,
                &nonfinite,
                &ones,
                &map.apply(&vec![1.; x.numel()]),
            )
            .await?;
        }
    }
    Ok(())
}
async fn zero_map(x: &Tensor, y: &Tensor) -> Result<()> {
    let v = creation::ones_like(x).await?.with_grad()?;
    let tangent = modes(y, x, &v, &vec![0.; y.numel()]).await?;
    assert!(tangent.requires_grad());
    let seed = make(
        y.dtype(),
        &vec![0.; y.numel()],
        &y.layout().dims().collect::<Vec<_>>(),
        &y.device().to_owned(),
    )
    .await?
    .with_grad()?;
    let adjoint = reverse(y, &seed, x).await?;
    assert!(adjoint.requires_grad());
    close(&values(&adjoint).await?, &vec![0.; x.numel()], 0.);
    let q = creation::ones_like(&seed).await?.with_grad()?;
    assert!(modes(&adjoint, &seed, &q, &vec![0.; x.numel()]).await?.requires_grad());
    close(
        &values(&reverse(&adjoint, &v, &seed).await?).await?,
        &vec![0.; y.numel()],
        0.,
    );
    close(
        &values(&reverse(&tangent, &q, &v).await?).await?,
        &vec![0.; x.numel()],
        0.,
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_empty_and_layout_domains() -> Result<()> {
    domains(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn domains(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    for &dtype in dtypes {
        for op in selected(bilinear) {
            let mut shape = op.shape();
            shape[0] = 0;
            let x = make(dtype, &[], &shape, device).await?.with_grad()?;
            zero_map(&x, &op.run(&x).await?).await?;
        }
        let x = make(dtype, &[1.; 4], &[1, 1, 2, 2], device).await?.with_grad()?;
        zero_map(
            &x,
            &spatial::avg_pool2d(
                &x,
                Pool2dConfig {
                    kernel: [3, 3],
                    stride: [1, 1],
                },
            )
            .await?,
        )
        .await?;
        zero_map(&x, &spatial::upsample_nearest2d(&x, [0, 3]).await?).await?;
        if bilinear {
            for align in [false, true] {
                zero_map(&x, &spatial::upsample_bilinear2d(&x, [0, 3], align).await?).await?;
            }
        }
        let x = make(dtype, &[], &[1, 1, 0], device).await?.with_grad()?;
        zero_map(
            &x,
            &spatial::unfold1d(
                &x,
                Patch1dConfig {
                    padding: [2, 2],
                    ..patch1()
                },
            )
            .await?,
        )
        .await?;
        let x = make(dtype, &[], &[1, 3, 0], device).await?.with_grad()?;
        zero_map(
            &x,
            &spatial::fold1d(
                &x,
                2,
                Patch1dConfig {
                    padding: [0, 0],
                    ..patch1()
                },
            )
            .await?,
        )
        .await?;
        let config = Patch1dConfig {
            kernel: 2,
            stride: 2,
            dilation: 1,
            padding: [0, 0],
        };
        let x = make(dtype, &[1.; 4], &[1, 2, 2], device).await?.with_grad()?;
        let v = make(dtype, &[11., 13., 17., 19.], &[1, 2, 2], device)
            .await?
            .with_grad()?;
        let y = spatial::fold1d(&x, 5, config).await?;
        modes(&y, &x, &v, &[11., 17., 13., 19., 0.]).await?;
        let x = make(dtype, &[1.; 15], &[1, 1, 3, 5], device).await?.with_grad()?;
        let y = spatial::avg_pool2d(
            &x,
            Pool2dConfig {
                kernel: [2, 2],
                stride: [2, 2],
            },
        )
        .await?;
        let seed = make(dtype, &[4., 8.], &[1, 1, 1, 2], device).await?.with_grad()?;
        let adjoint = reverse(&y, &seed, &x).await?;
        close(
            &values(&adjoint).await?,
            &[1., 1., 2., 2., 0., 1., 1., 2., 2., 0., 0., 0., 0., 0., 0.],
            0.,
        );
        let h = make(
            dtype,
            &(1..=15).map(|i| i as f64).collect::<Vec<_>>(),
            &[1, 1, 3, 5],
            device,
        )
        .await?;
        close(&values(&reverse(&adjoint, &h, &seed).await?).await?, &[4., 6.], 0.);
        let x = make(dtype, &[2.], &[1, 1, 1, 1], device).await?.with_grad()?;
        let y = spatial::avg_pool2d(&x.broadcast_as(&[1, 1, 3, 2])?.permute(&[0, 1, 3, 2])?, pool()).await?;
        close(
            &values(&reverse(&y, &creation::ones_like(&y).await?, &x).await?).await?,
            &[2.],
            0.,
        );
        modes(&y, &x, &creation::ones_like(&x).await?, &[1., 1.]).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_endpoint_and_arithmetic() -> Result<()> {
    edges(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn edges(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, &[1.; 4], &[1, 1, 4], device).await?.with_grad()?;
        let y = spatial::unfold1d(&x, patch1()).await?;
        let seed = make(
            dtype,
            &[f64::NAN, 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., f64::INFINITY],
            &[1, 3, 4],
            device,
        )
        .await?
        .with_grad()?;
        close(&values(&reverse(&y, &seed, &x).await?).await?, &[5., 15., 18., 17.], 0.);
        let x = make(dtype, &[1.], &[1, 1, 1, 1], device).await?.with_grad()?;
        let v = make(dtype, &[-0.], &[1, 1, 1, 1], device).await?.with_grad()?;
        let y = spatial::upsample_nearest2d(&x, [1, 3]).await?;
        let t = modes(&y, &x, &v, &[-0.; 3]).await?;
        for value in values(&t).await? {
            assert_eq!(value.to_bits(), (-0f64).to_bits());
        }
        let large = if dtype == DType::F32 {
            2f64.powi(127)
        } else {
            2f64.powi(1023)
        };
        let x = make(dtype, &[1., 2.], &[1, 1, 1, 2], device).await?.with_grad()?;
        let v = make(dtype, &[large, large], &[1, 1, 1, 2], device).await?;
        modes(
            &spatial::avg_pool2d(
                &x,
                Pool2dConfig {
                    kernel: [1, 2],
                    stride: [1, 1],
                },
            )
            .await?,
            &x,
            &v,
            &[f64::INFINITY],
        )
        .await?;
        let x = make(dtype, &[1.; 3], &[1, 1, 1, 3], device).await?.with_grad()?;
        let y = spatial::avg_pool2d(
            &x,
            Pool2dConfig {
                kernel: [1, 2],
                stride: [1, 1],
            },
        )
        .await?;
        let seed = make(dtype, &[large, large], &[1, 1, 1, 2], device).await?.with_grad()?;
        close(
            &values(&reverse(&y, &seed, &x).await?).await?,
            &[large / 2., large, large / 2.],
            0.,
        );
        if !bilinear {
            continue;
        }
        let x = make(dtype, &[1.; 4], &[1, 1, 2, 2], device).await?.with_grad()?;
        let v = make(dtype, &[2., f64::NAN, f64::INFINITY, f64::NAN], &[1, 1, 2, 2], device)
            .await?
            .with_grad()?;
        let y = spatial::upsample_bilinear2d(&x, [1, 1], true).await?;
        modes(&y, &x, &v, &[f64::NAN]).await?;
        let seed = make(dtype, &[f64::NAN], &[1, 1, 1, 1], device).await?.with_grad()?;
        let adjoint = reverse(&y, &seed, &x).await?;
        let actual = values(&adjoint).await?;
        assert!(actual.iter().all(|v| v.is_nan()));
        close(&values(&reverse(&adjoint, &v, &seed).await?).await?, &[f64::NAN], 0.);
        let v = make(dtype, &[2., 6., 10., 14.], &[1, 1, 2, 2], device).await?;
        modes(&spatial::upsample_bilinear2d(&x, [1, 1], false).await?, &x, &v, &[8.]).await?;
        modes(&y, &x, &v, &[2.]).await?;
        for align in [false, true] {
            let x = make(dtype, &[7.], &[1, 1, 1, 1], device).await?.with_grad()?;
            let v = make(dtype, &[3.], &[1, 1, 1, 1], device).await?;
            let y = spatial::upsample_bilinear2d(&x, [2, 3], align).await?;
            modes(&y, &x, &v, &[3.; 6]).await?;
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let adjoint = reverse(&y, &seed, &x).await?;
            close(&values(&adjoint).await?, &[6.], 0.);
            let h = make(dtype, &[2.], &[1, 1, 1, 1], device).await?;
            close(&values(&reverse(&adjoint, &h, &seed).await?).await?, &[2.; 6], 0.);
        }
    }
    Ok(())
}
async fn cubic(x: &Tensor, y: &Tensor, v: &Tensor, c: &[f64], s: f64, r: f64) -> Result<()> {
    let sum = y.sum(.., false).await?;
    let loss = sum.sqr().await?.mul(&sum).await?;
    let mut derivative = grad_graph(&loss, &[x]).await?.remove(0);
    for factor in [3. * s * s, 6. * s * r, 6. * r * r, 0.] {
        close(
            &values(&derivative).await?,
            &c.iter().map(|c| c * factor).collect::<Vec<_>>(),
            tol(x.dtype()) * 8.,
        );
        derivative = jvp_graph(&[&derivative], &[x], &[v], ALLOW).await?.remove(0);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_composed_hvp_and_fourth() -> Result<()> {
    composition(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn composition(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    for &dtype in dtypes {
        for op in selected(bilinear) {
            let map = oracle::map(op, dtype);
            let data: Vec<_> = (0..map.input).map(|i| 0.25 + (i % 5) as f64 * 0.125).collect();
            let direction: Vec<_> = (0..map.input).map(|i| 0.125 + (i % 3) as f64 * 0.125).collect();
            let x = make(dtype, &data, &op.shape(), device).await?.with_grad()?;
            let v = make(dtype, &direction, &op.shape(), device).await?;
            let y = op.run(&x).await?;
            let c = map.transpose(&vec![1.; y.numel()]);
            cubic(
                &x,
                &y,
                &v,
                &c,
                map.apply(&data).iter().sum(),
                map.apply(&direction).iter().sum(),
            )
            .await?;
            let half = make(dtype, &[0.5], &[], device).await?;
            let loss = y.sqr().await?.sum(.., false).await?.mul(&half).await?;
            close(
                &values(&hvp(&loss, &[&x], &[&v]).await?.remove(0)).await?,
                &map.transpose(&map.apply(&direction)),
                tol(dtype) * 4.,
            );
        }
        let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[1, 1, 2, 3], device)
            .await?
            .with_grad()?;
        let v = creation::ones_like(&x).await?;
        let mut y = spatial::upsample_nearest2d(
            &spatial::avg_pool2d(
                &spatial::fold2d(&spatial::unfold2d(&x, patch2()).await?, [2, 3], patch2()).await?,
                pool(),
            )
            .await?,
            [2, 4],
        )
        .await?;
        let (c, s, r) = if bilinear {
            y = spatial::upsample_bilinear2d(&y, [1, 3], false).await?;
            (vec![0.75, 3., 1.5, 0.375, 1.5, 0.75], 24.75, 7.875)
        } else {
            (vec![2., 8., 4., 1., 4., 2.], 66., 21.)
        };
        cubic(&x, &y, &v, &c, s, r).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_spatial_policy_and_boundaries() -> Result<()> {
    boundaries(&Device::Cpu, &[DType::F32, DType::F64], true).await
}
async fn boundaries(device: &Device, dtypes: &[DType], bilinear: bool) -> Result<()> {
    let wide = matches!(device, Device::Cpu);
    for &dtype in dtypes {
        for op in selected(bilinear) {
            let shape = op.shape();
            let data = vec![1.; shape.iter().product()];
            let x = make(dtype, &data, &shape, device).await?.with_grad()?;
            let y = op.run(&x).await?;
            let v = creation::ones_like(&x).await?;
            let wrong = v.contiguous().await?.reshape(&[v.numel()])?;
            assert!(jvp_graph(&[&y], &[&x], &[&wrong], REJECT).await.is_err());
            if !matches!(device, Device::Cpu) {
                let foreign = make(dtype, &data, &shape, &Device::Cpu).await?;
                assert!(jvp(&[&y], &[&x], &[&foreign], REJECT).await.is_err());
            }
            if wide {
                let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
                let wrong = make(other, &data, &shape, device).await?;
                assert!(jvp(&[&y], &[&x], &[&wrong], REJECT).await.is_err());
            }
            {
                assert!(
                    clumsy_tensor::capture::with_capture(async { jvp_graph(&[&y], &[&x], &[&v], REJECT).await })
                        .await
                        .is_err()
                );
            }
        }
    }
    for empty in [false, true] {
        let shape = if empty { [0, 1, 2, 3] } else { [1, 1, 2, 3] };
        let data = vec![1.; shape.iter().product()];
        let x = make(DType::F32, &data, &shape, device).await?.with_grad()?;
        let y = spatial::avg_pool2d(&x, pool()).await?;
        if wide {
            let mixed = make(DType::F32, &data, &shape, device)
                .await?
                .with_grad_dtype(DType::F64)?;
            assert!(spatial::avg_pool2d(&mixed, pool()).await.is_err());
            assert!(spatial::upsample_nearest2d(&mixed, [3, 5]).await.is_err());
            assert!(spatial::unfold2d(&mixed, patch2()).await.is_err());
            let seed = make(
                DType::F32,
                &vec![1.; y.numel()],
                &y.layout().dims().collect::<Vec<_>>(),
                device,
            )
            .await?
            .with_grad_dtype(DType::F64)?;
            assert!(backward(&y, Some(&seed), BackwardMode::Detached).await.is_ok());
            assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
            let ordinary = creation::ones_like(&y).await?.with_grad()?;
            let adjoint = reverse(&y, &ordinary, &x).await?;
            let mixed = make(DType::F32, &data, &shape, device)
                .await?
                .with_grad_dtype(DType::F64)?;
            assert!(backward(&adjoint, Some(&mixed), BackwardMode::Detached).await.is_ok());
            assert!(backward(&adjoint, Some(&mixed), BackwardMode::Recorded).await.is_err());
            let y = spatial::upsample_nearest2d(&x, [3, 5]).await?;
            let seed = make(
                DType::F32,
                &vec![1.; y.numel()],
                &y.layout().dims().collect::<Vec<_>>(),
                device,
            )
            .await?
            .with_grad_dtype(DType::F64)?;
            assert!(backward(&y, Some(&seed), BackwardMode::Detached).await.is_ok());
            assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
            let ordinary = creation::ones_like(&y).await?.with_grad()?;
            let adjoint = reverse(&y, &ordinary, &x).await?;
            assert!(backward(&adjoint, Some(&mixed), BackwardMode::Detached).await.is_ok());
            assert!(backward(&adjoint, Some(&mixed), BackwardMode::Recorded).await.is_err());
        } else {
            assert!(x.detach().with_grad_dtype(DType::F64).is_err());
            assert!(spatial::upsample_bilinear2d(&x, [3, 5], false).await.is_err());
            assert!(spatial::upsample_bilinear2d(&x, [3, 5], true).await.is_err());
        }
    }
    let x = make(DType::F32, &[1.; 6], &[1, 1, 2, 3], device).await?.with_grad()?;
    let other = x.detach().with_grad()?;
    let y = spatial::max_pool2d(&x, pool()).await?;
    for (input, value) in [(&x, 1.), (&other, 0.)] {
        for graph in [false, true] {
            let result = if graph {
                jvp_graph(&[&y], &[input], &[&creation::ones_like(input).await?], ALLOW).await
            } else {
                jvp(&[&y], &[input], &[&creation::ones_like(input).await?], ALLOW).await
            };
            close(&values(&result?.remove(0)).await?, &vec![value; y.numel()], 0.);
        }
    }
    close(
        &values(&reverse(&y, &creation::ones_like(&y).await?, &x).await?).await?,
        &[1., 1., 0., 0., 0., 0.],
        0.,
    );
    let half = x.detach().to_dtype(DType::F16).await?.with_grad()?;
    assert!(spatial::avg_pool2d(&half, pool()).await.is_err());
    assert!(spatial::upsample_nearest2d(&half, [3, 5]).await.is_err());
    assert!(spatial::unfold2d(&half, patch2()).await.is_err());
    assert!(
        clumsy_tensor::no_grad(async { spatial::avg_pool2d(&half, pool()).await })
            .await
            .is_ok()
    );
    Ok(())
}
