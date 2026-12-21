//! Bilinear convolution and both adjoints close under graph VJP and direct JVP.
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
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
    ConvTranspose2dConfig,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
#[derive(Clone, Copy, Debug)]
enum Operation {
    Conv1,
    Conv2,
    Transpose1,
    Transpose2,
}
const OPERATIONS: [Operation; 4] = [
    Operation::Conv1,
    Operation::Conv2,
    Operation::Transpose1,
    Operation::Transpose2,
];
impl Operation {
    fn shape(self) -> Vec<usize> {
        vec![
            1;
            match self {
                Self::Conv1 | Self::Transpose1 => 3,
                _ => 4,
            }
        ]
    }
    async fn run(self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        match self {
            Self::Conv1 => spatial::conv1d(x, w, Conv1dConfig::default()).await,
            Self::Conv2 => spatial::conv2d(x, w, Conv2dConfig::default()).await,
            Self::Transpose1 => spatial::conv_transpose1d(x, w, ConvTranspose1dConfig::default()).await,
            Self::Transpose2 => spatial::conv_transpose2d(x, w, ConvTranspose2dConfig::default()).await,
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
#[clumsy_compute_macros::test]
async fn cpu_convolution_direct_and_graph_admission() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut missing = Vec::new();
    for op in OPERATIONS {
        for &dtype in dtypes {
            let shape = op.shape();
            let x = make(dtype, &[2.], &shape, device).await?.with_grad()?;
            let w = make(dtype, &[3.], &shape, device).await?.with_grad()?;
            let dx = make(dtype, &[5.], &shape, device).await?.with_grad()?;
            let dw = make(dtype, &[7.], &shape, device).await?.with_grad()?;
            let y = op.run(&x, &w).await?;
            let seed = make(dtype, &[11.], &shape, device).await?.with_grad()?;
            let first = vjp(&[(&y, &seed)], &[&x, &w], REJECT).await?;
            assert_eq!(values(&first[0]).await?, [33.]);
            assert_eq!(values(&first[1]).await?, [22.]);
            for graph in [false, true] {
                let result = if graph {
                    jvp_graph(&[&y], &[&x, &w], &[&dx, &dw], REJECT).await
                } else {
                    jvp(&[&y], &[&x, &w], &[&dx, &dw], REJECT).await
                };
                match result {
                    Err(e) => missing.push(format!("{op:?} {dtype:?} jvp graph={graph}: {e:#}")),
                    Ok(t) => {
                        assert_eq!(values(&t[0]).await?, [29.]);
                        assert_eq!(t[0].requires_grad(), graph);
                        if graph {
                            let g = vjp_graph(&[(&t[0], &seed)], &[&x, &w, &dx, &dw], REJECT).await?;
                            for (t, want) in g.iter().zip([77., 55., 33., 22.]) {
                                assert_eq!(values(t).await?, [want]);
                            }
                        }
                    }
                }
            }
            match vjp_graph(&[(&y, &seed)], &[&x, &w], REJECT).await {
                Err(e) => missing.push(format!("{op:?} {dtype:?} graph VJP: {e:#}")),
                Ok(g) => {
                    for (t, want) in g.iter().zip([33., 22.]) {
                        assert!(t.requires_grad());
                        assert_eq!(values(t).await?, [want]);
                    }
                    let q = make(dtype, &[13.], &shape, device).await?.with_grad()?;
                    for graph in [false, true] {
                        let a = if graph {
                            jvp_graph(&[&g[0]], &[&w, &seed], &[&dw, &q], REJECT).await
                        } else {
                            jvp(&[&g[0]], &[&w, &seed], &[&dw, &q], REJECT).await
                        }?;
                        let b = if graph {
                            jvp_graph(&[&g[1]], &[&x, &seed], &[&dx, &q], REJECT).await
                        } else {
                            jvp(&[&g[1]], &[&x, &seed], &[&dx, &q], REJECT).await
                        }?;
                        assert_eq!(values(&a[0]).await?, [116.]);
                        assert_eq!(values(&b[0]).await?, [81.]);
                    }
                }
            }
        }
    }
    assert!(
        missing.is_empty(),
        "missing convolution derivative rules ({}): {missing:#?}",
        missing.len()
    );
    Ok(())
}

#[path = "jvp_convolution/oracle.rs"]
mod oracle;
fn tol(dtype: DType) -> f64 {
    if dtype == DType::F32 { 4e-5 } else { 4e-11 }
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
fn data(count: usize, phase: usize) -> Vec<f64> {
    (0..count)
        .map(|i| (((i * 7 + phase) % 17) as f64 - 8.) * 0.125)
        .collect()
}
fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}
fn scale(a: &[f64], v: f64) -> Vec<f64> {
    a.iter().map(|a| a * v).collect()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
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
async fn modes(y: &Tensor, inputs: &[&Tensor], directions: &[&Tensor], expected: &[f64]) -> Result<Tensor> {
    let plain = jvp(&[y], inputs, directions, REJECT).await?.remove(0);
    let graph = clumsy_tensor::no_grad(async { jvp_graph(&[y], inputs, directions, REJECT).await })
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
#[clumsy_compute_macros::test]
async fn cpu_convolution_geometry_oracles_and_closure() -> Result<()> {
    oracles(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn oracles(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for c in oracle::cases() {
            let sx = c.dims(c.x);
            let sw = c.dims(c.w);
            let sy = c.dims(c.output());
            let a = data(sx.iter().product(), 1);
            let b = data(sw.iter().product(), 3);
            let u = data(a.len(), 5);
            let v = data(b.len(), 7);
            let g = data(sy.iter().product(), 9);
            let q = data(g.len(), 11);
            let x = strided(dtype, &a, &sx, device, 2).await?.with_grad()?;
            let w = strided(dtype, &b, &sw, device, 3).await?.with_grad()?;
            let dx = strided(dtype, &u, &sx, device, 4).await?.with_grad()?;
            let dw = strided(dtype, &v, &sw, device, 5).await?.with_grad()?;
            let seed = strided(dtype, &g, &sy, device, 6).await?.with_grad()?;
            let ds = strided(dtype, &q, &sy, device, 7).await?.with_grad()?;
            let y = c.run(&x, &w).await?;
            let want = c.forward(&a, &b);
            assert!(y.layout().dims().eq(sy.iter().copied()));
            close(&values(&y).await?, &want, tol(dtype));
            let tx = c.forward(&u, &b);
            let tw = c.forward(&a, &v);
            let tangent = add(&tx, &tw);
            assert!(modes(&y, &[&x, &w], &[&dx, &dw], &tangent).await?.requires_grad());
            modes(&y, &[&x], &[&dx], &tx).await?;
            modes(&y, &[&w], &[&dw], &tw).await?;
            let expected = c.adjoints(&a, &b, &g);
            let gradients = vjp_graph(&[(&y, &seed)], &[&x, &w], REJECT).await?;
            let plain = vjp(&[(&y, &seed)], &[&x, &w], REJECT).await?;
            for (i, want) in [&expected.0, &expected.1].into_iter().enumerate() {
                assert!(gradients[i].requires_grad());
                close(&values(&gradients[i]).await?, want, tol(dtype));
                close(&values(&plain[i]).await?, want, tol(dtype));
            }
            close(
                &[dot(&tangent, &g)],
                &[dot(&u, &expected.0) + dot(&v, &expected.1)],
                tol(dtype),
            );
            let da = add(&c.adjoints(&a, &v, &g).0, &c.adjoints(&a, &b, &q).0);
            let db = add(&c.adjoints(&u, &b, &g).1, &c.adjoints(&a, &b, &q).1);
            assert!(
                modes(&gradients[0], &[&w, &seed], &[&dw, &ds], &da)
                    .await?
                    .requires_grad()
            );
            assert!(
                modes(&gradients[1], &[&x, &seed], &[&dx, &ds], &db)
                    .await?
                    .requires_grad()
            );
            let ar = vjp_graph(&[(&gradients[0], &dx)], &[&w, &seed], REJECT).await?;
            let br = vjp_graph(&[(&gradients[1], &dw)], &[&x, &seed], REJECT).await?;
            close(&values(&ar[0]).await?, &c.adjoints(&u, &b, &g).1, tol(dtype));
            close(&values(&ar[1]).await?, &tx, tol(dtype));
            close(&values(&br[0]).await?, &c.adjoints(&a, &v, &g).0, tol(dtype));
            close(&values(&br[1]).await?, &tw, tol(dtype));
            let loss = y.sqr().await?.sum(.., false).await?;
            let gg = grad_graph(&loss, &[&x, &w]).await?;
            let h = hvp(&loss, &[&x, &w], &[&dx, &dw]).await?;
            let forward = jvp_graph(&[&gg[0], &gg[1]], &[&x, &w], &[&dx, &dw], REJECT).await?;
            let hx = scale(&add(&c.adjoints(&a, &v, &want).0, &c.adjoints(&a, &b, &tangent).0), 2.);
            let hw = scale(&add(&c.adjoints(&u, &b, &want).1, &c.adjoints(&a, &b, &tangent).1), 2.);
            for (i, want) in [&hx, &hw].into_iter().enumerate() {
                close(&values(&h[i]).await?, want, tol(dtype));
                close(&values(&forward[i]).await?, want, tol(dtype));
            }
            let eps = 1. / 64.;
            let hi = c
                .run(
                    &make(dtype, &add(&a, &scale(&u, eps)), &sx, device).await?,
                    &make(dtype, &add(&b, &scale(&v, eps)), &sw, device).await?,
                )
                .await?;
            let lo = c
                .run(
                    &make(dtype, &add(&a, &scale(&u, -eps)), &sx, device).await?,
                    &make(dtype, &add(&b, &scale(&v, -eps)), &sw, device).await?,
                )
                .await?;
            close(
                &values(&hi)
                    .await?
                    .iter()
                    .zip(values(&lo).await?)
                    .map(|(a, b)| (a - b) / (2. * eps))
                    .collect::<Vec<_>>(),
                &tangent,
                tol(dtype),
            );
            // The opposite role may be frozen, while seed history remains differentiable.
            for (yf, leaf, dir, want) in [
                (c.run(&x, &w.detach()).await?, &x, &dx, &tx),
                (c.run(&x.detach(), &w).await?, &w, &dw, &tw),
            ] {
                modes(&yf, &[leaf], &[dir], want).await?;
                let adj = vjp_graph(&[(&yf, &seed)], &[leaf], REJECT).await?.remove(0);
                assert!(adj.requires_grad());
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_convolution_actual_history_and_identity() -> Result<()> {
    history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn history(device: &Device, dtypes: &[DType]) -> Result<()> {
    for op in OPERATIONS {
        for &dtype in dtypes {
            let shape = op.shape();
            let x = make(dtype, &[2.], &shape, device).await?.with_grad()?;
            let w = make(dtype, &[3.], &shape, device).await?.with_grad()?;
            let y = op.run(&x, &w).await?;
            let t = modes(&y, &[&x, &w], &[&x.sqr().await?, &w.cube().await?], &[66.]).await?;
            let g = vjp_graph(&[(&t, &creation::ones_like(&t).await?)], &[&x, &w], REJECT).await?;
            close(&values(&g[0]).await?, &[39.], 0.);
            close(&values(&g[1]).await?, &[58.], 0.);
            let zero = modes(
                &y,
                &[&x, &w],
                &[&x.sub(&x.detach()).await?, &w.sub(&w.detach()).await?],
                &[0.],
            )
            .await?;
            let g = vjp_graph(&[(&zero, &creation::ones_like(&zero).await?)], &[&x, &w], REJECT).await?;
            close(&values(&g[0]).await?, &[3.], 0.);
            close(&values(&g[1]).await?, &[2.], 0.);
            let leaf = make(dtype, &[5.], &shape, device).await?.with_grad()?;
            let g = vjp_graph(&[(&y, &leaf.sqr().await?)], &[&x, &w], REJECT).await?;
            for (value, want) in g.iter().zip([30., 20.]) {
                close(
                    &values(
                        &vjp_graph(&[(value, &creation::ones_like(value).await?)], &[&leaf], REJECT)
                            .await?
                            .remove(0),
                    )
                    .await?,
                    &[want],
                    0.,
                );
            }
            let dependent = vjp_graph(&[(&y, &y.sqr().await?)], &[&x, &w], REJECT).await?;
            let dx = make(dtype, &[5.], &shape, device).await?;
            let dw = make(dtype, &[7.], &shape, device).await?;
            modes(&dependent[0], &[&x, &w], &[&dx, &dw], &[1296.]).await?;
            modes(&dependent[1], &[&x, &w], &[&dx, &dw], &[876.]).await?;
            for (yf, leaf, expected) in [
                (op.run(&x, &w.detach()).await?, &x, 3.),
                (op.run(&x.detach(), &w).await?, &w, 2.),
            ] {
                let seed = creation::ones_like(&yf).await?.with_grad()?;
                let a = vjp_graph(&[(&yf, &seed)], &[leaf], REJECT).await?.remove(0);
                assert!(
                    !modes(&a, &[&seed], &[&creation::ones_like(&seed).await?], &[expected])
                        .await?
                        .requires_grad(),
                    "geometry output must not create a false edge"
                );
            }
            let repeated = op.run(&x, &x).await?;
            modes(&repeated, &[&x], &[&dx], &[20.]).await?;
            let g = grad_graph(&repeated.sum(.., false).await?, &[&x]).await?.remove(0);
            modes(&g, &[&x], &[&dx], &[10.]).await?;
            let alias = x.detach().with_grad()?;
            assert!(x.shares_storage(&alias));
            let separate = op.run(&x, &alias).await?;
            modes(&separate, &[&x], &[&dx], &[10.]).await?;
            let g = vjp_graph(
                &[(&separate, &creation::ones_like(&separate).await?)],
                &[&x, &alias],
                REJECT,
            )
            .await?;
            for t in g {
                close(&values(&t).await?, &[2.], 0.);
            }
            close(
                &values(
                    &vjp(
                        &[(&g_for_x(op, &x, &w).await?, &creation::ones_like(&x).await?)],
                        &[&x],
                        ALLOW,
                    )
                    .await?
                    .remove(0),
                )
                .await?,
                &[0.],
                0.,
            );
        }
    }
    Ok(())
}
async fn g_for_x(op: Operation, x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let y = op.run(x, w).await?;
    Ok(vjp_graph(&[(&y, &creation::ones_like(&y).await?)], &[x], REJECT)
        .await?
        .remove(0))
}
#[clumsy_compute_macros::test]
async fn cpu_convolution_absence_nonfinite_and_order() -> Result<()> {
    edges(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn edges(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for op in OPERATIONS {
            let shape = op.shape();
            let finite = make(dtype, &[3.], &shape, device).await?.with_grad()?;
            let direction = make(dtype, &[2.], &shape, device).await?.with_grad()?;
            for old in [0., f64::NAN, f64::INFINITY] {
                let x = make(dtype, &[old], &shape, device).await?.with_grad()?;
                modes(&op.run(&x, &finite).await?, &[&x], &[&direction], &[6.]).await?;
                modes(&op.run(&finite, &x).await?, &[&x], &[&direction], &[6.]).await?;
                let y = op.run(&finite, &finite).await?;
                let seed = make(dtype, &[old], &shape, device).await?.with_grad()?;
                let a = vjp_graph(&[(&y, &seed)], &[&finite], REJECT).await?.remove(0);
                modes(&a, &[&seed], &[&direction], &[12.]).await?;
                // Separate roles expose each private orientation, even when its old output is NaN.
                let w = finite.detach().with_grad()?;
                let y = op.run(&finite, &w).await?;
                let g = vjp_graph(&[(&y, &seed)], &[&finite, &w], REJECT).await?;
                for t in g {
                    modes(&t, &[&seed], &[&direction], &[6.]).await?;
                }
            }
            let nan = make(dtype, &[f64::NAN], &shape, device).await?.with_grad()?;
            let y = op.run(&finite, &nan).await?;
            let zero = make(dtype, &[0.], &shape, device).await?.with_grad()?;
            modes(&y, &[&finite], &[&zero], &[f64::NAN]).await?;
            // Stored zeros participate in multiplication; absent padding does not.
            let mut sx = shape.clone();
            let mut sw = shape.clone();
            *sx.last_mut().unwrap() = 1;
            *sw.last_mut().unwrap() = 3;
            let x = make(dtype, &[2.], &sx, device).await?.with_grad()?;
            let w = make(dtype, &[f64::NAN, 3., f64::INFINITY], &sw, device)
                .await?
                .with_grad()?;
            let y = match op {
                Operation::Conv1 => {
                    spatial::conv1d(
                        &x,
                        &w,
                        Conv1dConfig {
                            padding: Conv1dPadding::Explicit([1, 1]),
                            ..Default::default()
                        },
                    )
                    .await
                }
                Operation::Conv2 => {
                    spatial::conv2d(
                        &x,
                        &w,
                        Conv2dConfig {
                            padding: [[0, 0], [1, 1]],
                            ..Default::default()
                        },
                    )
                    .await
                }
                Operation::Transpose1 => {
                    spatial::conv_transpose1d(
                        &x,
                        &w,
                        ConvTranspose1dConfig {
                            padding: [1, 1],
                            ..Default::default()
                        },
                    )
                    .await
                }
                Operation::Transpose2 => {
                    spatial::conv_transpose2d(
                        &x,
                        &w,
                        ConvTranspose2dConfig {
                            padding: [[0, 0], [1, 1]],
                            ..Default::default()
                        },
                    )
                    .await
                }
            }?;
            modes(&y, &[&x], &[&creation::ones_like(&x).await?], &[3.]).await?;
        }
        let high = if dtype == DType::F32 {
            2f64.powi(30)
        } else {
            2f64.powi(60)
        };
        let x = make(dtype, &[1.; 3], &[1, 1, 3], device).await?.with_grad()?;
        let w = make(dtype, &[high, -high, 1.], &[1, 1, 3], device).await?.with_grad()?;
        modes(
            &spatial::conv1d(&x, &w, Default::default()).await?,
            &[&x],
            &[&creation::ones_like(&x).await?],
            &[1.],
        )
        .await?;
        let x = make(dtype, &[1.], &[1, 1, 1], device).await?.with_grad()?;
        let y = spatial::conv_transpose1d(&x, &w, Default::default()).await?;
        let g = creation::ones_like(&y).await?.with_grad()?;
        let a = vjp_graph(&[(&y, &g)], &[&x], REJECT).await?.remove(0);
        close(&values(&a).await?, &[1.], 0.);
        modes(&a, &[&g], &[&creation::ones_like(&g).await?], &[1.]).await?;
        let x = make(dtype, &[1.; 3], &[1, 1, 3], device).await?.with_grad()?;
        let w = make(dtype, &[1.], &[1, 1, 1], device).await?.with_grad()?;
        let y = spatial::conv1d(&x, &w, Default::default()).await?;
        let g = make(dtype, &[high, -high, 1.], &[1, 1, 3], device).await?.with_grad()?;
        let b = vjp_graph(&[(&y, &g)], &[&w], REJECT).await?.remove(0);
        close(&values(&b).await?, &[1.], 0.);
        modes(&b, &[&g], &[&g], &[1.]).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_convolution_empty_and_layout_domains() -> Result<()> {
    domains(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn domains(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for op in OPERATIONS {
            let one = matches!(op, Operation::Conv1 | Operation::Transpose1);
            let transposed = matches!(op, Operation::Transpose1 | Operation::Transpose2);
            let base = oracle::Case {
                op,
                x: [1, 2, if one { 1 } else { 3 }, 3],
                w: [2, 2, 1, 2],
                stride: [1, 1],
                dilation: [1, 1],
                padding: [[0, 0], [0, 0]],
                groups: 1,
                output_padding: [0, 0],
                causal: false,
            };
            let mut empty = Vec::new();
            let mut c = base.clone();
            c.x[0] = 0;
            empty.push(c);
            let mut c = base.clone();
            c.x[1] = 0;
            if transposed {
                c.w[0] = 0;
            } else {
                c.w[1] = 0;
            }
            empty.push(c);
            let mut c = base.clone();
            if transposed {
                c.w[1] = 0;
            } else {
                c.w[0] = 0;
            }
            empty.push(c);
            let mut c = base.clone();
            c.x[3] = 0;
            c.padding[1] = [2, 2];
            empty.push(c);
            let mut c = base.clone();
            if transposed {
                c.padding[1] = [20, 20];
            } else {
                c.w[3] = 7;
            }
            empty.push(c);
            for c in empty {
                let sx = c.dims(c.x);
                let sw = c.dims(c.w);
                let sy = c.dims(c.output());
                let x = make(dtype, &vec![1.; sx.iter().product()], &sx, device)
                    .await?
                    .with_grad()?;
                let w = make(dtype, &vec![1.; sw.iter().product()], &sw, device)
                    .await?
                    .with_grad()?;
                let y = c.run(&x, &w).await?;
                assert!(y.layout().dims().eq(sy));
                close(&values(&y).await?, &vec![0.; y.numel()], 0.);
                let dx = creation::ones_like(&x).await?.with_grad()?;
                let dw = creation::ones_like(&w).await?.with_grad()?;
                let g = creation::ones_like(&y).await?.with_grad()?;
                let t = modes(&y, &[&x, &w], &[&dx, &dw], &vec![0.; y.numel()]).await?;
                assert!(t.requires_grad());
                let a = vjp_graph(&[(&y, &g)], &[&x, &w], REJECT).await?;
                for (index, leaf, opposite, direction) in [(0, &x, &w, &dw), (1, &w, &x, &dx)] {
                    assert!(a[index].requires_grad());
                    close(&values(&a[index]).await?, &vec![0.; leaf.numel()], 0.);
                    assert!(
                        modes(
                            &a[index],
                            &[opposite, &g],
                            &[direction, &creation::ones_like(&g).await?.with_grad()?],
                            &vec![0.; leaf.numel()]
                        )
                        .await?
                        .requires_grad()
                    );
                    let reversed = vjp_graph(
                        &[(&a[index], &creation::ones_like(leaf).await?)],
                        &[opposite, &g],
                        REJECT,
                    )
                    .await?;
                    close(&values(&reversed[0]).await?, &vec![0.; opposite.numel()], 0.);
                    close(&values(&reversed[1]).await?, &vec![0.; g.numel()], 0.);
                }
                let rt = vjp_graph(&[(&t, &g)], &[&dx, &dw], REJECT).await?;
                close(&values(&rt[0]).await?, &vec![0.; x.numel()], 0.);
                close(&values(&rt[1]).await?, &vec![0.; w.numel()], 0.);
            }
            // Both targets are broadcasts of real leaves; semantic view history remains active.
            let shape = op.shape();
            let leaf = make(dtype, &[2.], &shape, device).await?.with_grad()?;
            let weight = make(dtype, &[3.], &shape, device).await?.with_grad()?;
            let mut full = shape.clone();
            *full.last_mut().unwrap() = 3;
            let x = leaf.broadcast_as(&full)?;
            let w = weight.broadcast_as(&full)?;
            let y = op.run(&x, &w).await?;
            let factor = if transposed { 9. } else { 3. };
            let g = grad_graph(&y.sum(.., false).await?, &[&leaf, &weight]).await?;
            close(&values(&g[0]).await?, &[3. * factor], 0.);
            close(&values(&g[1]).await?, &[2. * factor], 0.);
            let dy = modes(
                &y,
                &[&leaf, &weight],
                &[&creation::ones_like(&leaf).await?, &creation::ones_like(&weight).await?],
                &scale(&values(&y).await?, 5. / 6.),
            )
            .await?;
            assert!(dy.requires_grad());
            if !one {
                let x = make(dtype, &data(12, 1), &[1, 1, 3, 4], device).await?.with_grad()?;
                let w = make(dtype, &data(4, 3), &[1, 1, 2, 2], device).await?.with_grad()?;
                let y = op.run(&x.permute(&[0, 1, 3, 2])?, &w.permute(&[0, 1, 3, 2])?).await?;
                let tangent = jvp_graph(
                    &[&y],
                    &[&x, &w],
                    &[&creation::ones_like(&x).await?, &creation::ones_like(&w).await?],
                    REJECT,
                )
                .await?
                .remove(0);
                let g = vjp_graph(&[(&y, &creation::ones_like(&y).await?)], &[&x, &w], REJECT).await?;
                close(
                    &[values(&tangent).await?.iter().sum()],
                    &[values(&g[0]).await?.iter().sum::<f64>() + values(&g[1]).await?.iter().sum::<f64>()],
                    tol(dtype),
                );
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_convolution_nonlinear_composition_and_fourth() -> Result<()> {
    composition(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn composition(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for op in OPERATIONS {
            let shape = op.shape();
            let x = make(dtype, &[2.], &shape, device).await?.with_grad()?;
            let w = make(dtype, &[3.], &shape, device).await?.with_grad()?;
            let y = op.run(&x.sqr().await?, &w.sqr().await?).await?;
            let loss = y.sum(.., false).await?;
            let g = grad_graph(&loss, &[&x, &w]).await?;
            close(&values(&g[0]).await?, &[36.], 0.);
            close(&values(&g[1]).await?, &[24.], 0.);
            let dx = make(dtype, &[5.], &shape, device).await?;
            let dw = make(dtype, &[7.], &shape, device).await?;
            let h = hvp(&loss, &[&x, &w], &[&dx, &dw]).await?;
            close(&values(&h[0]).await?, &[258.], 0.);
            close(&values(&h[1]).await?, &[176.], 0.);
            let second = vjp_graph(&[(&g[0], &creation::ones_like(&x).await?)], &[&x], REJECT)
                .await?
                .remove(0);
            let third = vjp_graph(&[(&second, &creation::ones_like(&second).await?)], &[&w], REJECT)
                .await?
                .remove(0);
            let fourth = vjp_graph(&[(&third, &creation::ones_like(&third).await?)], &[&w], REJECT)
                .await?
                .remove(0);
            close(&values(&fourth).await?, &[4.], 0.);
            close(
                &values(
                    &vjp(&[(&fourth, &creation::ones_like(&fourth).await?)], &[&x, &w], ALLOW)
                        .await?
                        .remove(0),
                )
                .await?,
                &[0.],
                0.,
            );
        }
        let x = make(dtype, &data(9, 1), &[1, 1, 3, 3], device).await?.with_grad()?;
        let w = make(dtype, &[0.5, -0.25, 0.75, 0.125], &[1, 1, 2, 2], device)
            .await?
            .with_grad()?;
        let config = clumsy_tensor::Pool2dConfig {
            kernel: [2, 2],
            stride: [1, 1],
        };
        let model = async |x: &Tensor, w: &Tensor| -> Result<Tensor> {
            spatial::avg_pool2d(
                &spatial::upsample_nearest2d(&spatial::conv2d(&x.sqr().await?, w, Default::default()).await?, [3, 3])
                    .await?,
                config,
            )
            .await?
            .sqr()
            .await?
            .sum(.., false)
            .await
        };
        let loss = model(&x, &w).await?;
        let dx = creation::ones_like(&x).await?;
        let dw = creation::ones_like(&w).await?;
        let h = hvp(&loss, &[&x, &w], &[&dx, &dw]).await?;
        let g = grad_graph(&loss, &[&x, &w]).await?;
        let forward = jvp_graph(&[&g[0], &g[1]], &[&x, &w], &[&dx, &dw], REJECT).await?;
        for i in 0..2 {
            close(&values(&forward[i]).await?, &values(&h[i]).await?, tol(dtype));
        }
        let eps = if dtype == DType::F32 { 1. / 64. } else { 1e-4 };
        let finite = async |step: f64| -> Result<f64> {
            let a = make(
                dtype,
                &add(&values(&x).await?, &vec![step; x.numel()]),
                &[1, 1, 3, 3],
                device,
            )
            .await?;
            let b = make(
                dtype,
                &add(&values(&w).await?, &vec![step; w.numel()]),
                &[1, 1, 2, 2],
                device,
            )
            .await?;
            Ok(values(&model(&a, &b).await?).await?[0])
        };
        let second = (finite(eps).await? - 2. * finite(0.).await? + finite(-eps).await?) / (eps * eps);
        close(
            &[second],
            &[values(&h[0]).await?.iter().sum::<f64>() + values(&h[1]).await?.iter().sum::<f64>()],
            if dtype == DType::F32 { 0.01 } else { 1e-5 },
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_convolution_policy_boundaries() -> Result<()> {
    boundaries(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn boundaries(device: &Device, dtypes: &[DType]) -> Result<()> {
    let wide = matches!(device, Device::Cpu);
    for op in OPERATIONS {
        for &dtype in dtypes {
            for empty in [false, true] {
                let mut shape = op.shape();
                if empty {
                    shape[0] = 0;
                }
                let x = make(dtype, &vec![2.; shape.iter().product()], &shape, device)
                    .await?
                    .with_grad()?;
                let w = make(dtype, &[3.], &op.shape(), device).await?.with_grad()?;
                let y = op.run(&x, &w).await?;
                let dx = creation::ones_like(&x).await?;
                let dw = creation::ones_like(&w).await?;
                let seed = creation::ones_like(&y).await?.with_grad()?;
                let g = vjp_graph(&[(&y, &seed)], &[&x, &w], REJECT).await?;
                let t = jvp_graph(&[&y], &[&x, &w], &[&dx, &dw], REJECT).await?.remove(0);
                let wrong_shape = make(dtype, &[1., 2.], &[2], device).await?;
                assert!(jvp(&[&y], &[&x], &[&wrong_shape], REJECT).await.is_err());
                assert!(
                    backward(&g[0], Some(&wrong_shape), BackwardMode::Recorded)
                        .await
                        .is_err()
                );
                assert!(
                    backward(&g[1], Some(&wrong_shape), BackwardMode::Recorded)
                        .await
                        .is_err()
                );
                if !matches!(device, Device::Cpu) {
                    let foreign = make(dtype, &vec![1.; x.numel()], &shape, &Device::Cpu).await?;
                    assert!(jvp(&[&y], &[&x], &[&foreign], REJECT).await.is_err());
                    assert!(backward(&g[0], Some(&foreign), BackwardMode::Recorded).await.is_err());
                    assert!(op.run(&x, &w.detach().to_device(&Device::Cpu).await?).await.is_err());
                    assert!(
                        x.to_device(&Device::Cpu).await.is_err(),
                        "tracked native transfer is outside this chunk"
                    );
                }
                if wide {
                    let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
                    let wrong = x.detach().to_dtype(other).await?;
                    assert!(jvp_graph(&[&y], &[&x], &[&wrong], REJECT).await.is_err());
                    let mixed = x.detach().with_grad_dtype(other)?;
                    let mixed_weight = w.detach().with_grad_dtype(other)?;
                    assert!(op.run(&mixed, &w.detach()).await.is_err());
                    assert!(op.run(&x.detach(), &mixed_weight).await.is_err());
                    for output in [&y, &t, &g[0], &g[1]] {
                        let seed = creation::ones_like(output).await?.with_grad_dtype(other)?;
                        assert!(
                            backward(output, Some(&seed), BackwardMode::Detached).await.is_ok(),
                            "unused terminal seed history remains accepted"
                        );
                        assert!(
                            backward(output, Some(&seed), BackwardMode::Recorded).await.is_err(),
                            "actual graph seed history must be validated"
                        );
                    }
                } else {
                    assert!(x.detach().with_grad_dtype(DType::F64).is_err());
                }
                let alias = x.detach().with_grad()?;
                close(
                    &values(
                        &jvp_graph(&[&y], &[&alias], &[&creation::ones_like(&alias).await?], ALLOW)
                            .await?
                            .remove(0),
                    )
                    .await?,
                    &vec![0.; y.numel()],
                    0.,
                );
                {
                    assert!(
                        clumsy_tensor::capture::with_capture(async { jvp_graph(&[&y], &[&x], &[&dx], REJECT).await })
                            .await
                            .is_err()
                    );
                }
            }
        }
    }
    let x = make(DType::F32, &[2.], &[1, 1, 1], device).await?;
    let w = make(DType::F32, &[3.], &[1, 1, 1], device).await?;
    let half = x.to_dtype(DType::F16).await?.with_grad()?;
    let wh = w.to_dtype(DType::F16).await?;
    let y = spatial::conv1d(&half, &wh, Default::default()).await?;
    assert_eq!(y.gradient_spec().unwrap().dtype(), DType::F32);
    assert!(jvp(&[&y], &[&half], &[&x], REJECT).await.is_err());
    assert!(backward(&y, Some(&x), BackwardMode::Recorded).await.is_err());
    assert!(
        clumsy_tensor::no_grad(async { spatial::conv1d(&half, &wh, Default::default()).await })
            .await
            .is_ok()
    );
    assert!(
        spatial::conv1d(
            &x,
            &w,
            Conv1dConfig {
                groups: 0,
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    assert!(
        spatial::conv_transpose1d(
            &x,
            &w,
            ConvTranspose1dConfig {
                output_padding: 1,
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    Ok(())
}
