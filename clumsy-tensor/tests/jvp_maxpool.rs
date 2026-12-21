//! Fixed forward-winner max-pool maps retain actual seed and direction history.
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
    Pool2dConfig,
    Result,
    Tensor,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
fn pool() -> Pool2dConfig {
    Pool2dConfig {
        kernel: [2, 2],
        stride: [1, 1],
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
async fn cpu_maxpool_direct_and_graph_admission() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut missing = Vec::new();
    for &dtype in dtypes {
        let x = make(dtype, &[2., 2., -1., 0., 3., 3.], &[1, 1, 2, 3], device)
            .await?
            .with_grad()?;
        let y = spatial::max_pool2d(&x, pool()).await?;
        let v = make(dtype, &[1., 2., 3., 4., 5., 6.], &[1, 1, 2, 3], device)
            .await?
            .with_grad()?;
        let seed = make(dtype, &[7., 11.], &[1, 1, 1, 2], device).await?.with_grad()?;
        assert_eq!(
            values(&vjp(&[(&y, &seed)], &[&x], REJECT).await?.remove(0)).await?,
            [0., 0., 0., 0., 18., 0.]
        );
        for graph in [false, true] {
            let result = if graph {
                jvp_graph(&[&y], &[&x], &[&v], REJECT).await
            } else {
                jvp(&[&y], &[&x], &[&v], REJECT).await
            };
            match result {
                Err(e) => missing.push(format!("{dtype:?} jvp graph={graph}: {e:#}")),
                Ok(t) => {
                    assert_eq!(values(&t[0]).await?, [5., 5.]);
                    if graph {
                        assert!(t[0].requires_grad());
                        assert_eq!(
                            values(&vjp_graph(&[(&t[0], &seed)], &[&v], REJECT).await?.remove(0)).await?,
                            [0., 0., 0., 0., 18., 0.]
                        );
                    }
                }
            }
        }
        match vjp_graph(&[(&y, &seed)], &[&x], REJECT).await {
            Err(e) => missing.push(format!("{dtype:?} graph VJP: {e:#}")),
            Ok(g) => {
                assert!(g[0].requires_grad());
                assert_eq!(values(&g[0]).await?, [0., 0., 0., 0., 18., 0.]);
                let q = creation::ones_like(&seed).await?.with_grad()?;
                assert_eq!(
                    values(&jvp_graph(&[&g[0]], &[&seed], &[&q], REJECT).await?.remove(0)).await?,
                    [0., 0., 0., 0., 2., 0.]
                );
            }
        }
    }
    assert!(
        missing.is_empty(),
        "missing max-pool derivative rules ({}): {missing:#?}",
        missing.len()
    );
    Ok(())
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
async fn reverse(y: &Tensor, g: &Tensor, x: &Tensor) -> Result<Tensor> {
    Ok(vjp_graph(&[(y, g)], &[x], REJECT).await?.remove(0))
}
fn select(winners: &[usize], value: &[f64]) -> Vec<f64> {
    winners.iter().map(|&i| value[i]).collect()
}
fn scatter(dtype: DType, winners: &[usize], value: &[f64], count: usize) -> Vec<f64> {
    assert_eq!(winners.len(), value.len());
    let mut out = vec![0.; count];
    for (&i, &v) in winners.iter().zip(value) {
        out[i] = if dtype == DType::F32 {
            (out[i] as f32 + v as f32) as f64
        } else {
            out[i] + v
        };
    }
    out
}
// Independent logical-window oracle; no production geometry or Tensor map.
fn winners(data: &[f64], shape: [usize; 4], config: Pool2dConfig) -> (Vec<usize>, [usize; 4]) {
    let [n, c, h, w] = shape;
    let [kh, kw] = config.kernel;
    let [sh, sw] = config.stride;
    let oh = if h < kh { 0 } else { (h - kh) / sh + 1 };
    let ow = if w < kw { 0 } else { (w - kw) / sw + 1 };
    let mut indices = Vec::new();
    for b in 0..n {
        for channel in 0..c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut chosen = ((b * c + channel) * h + oy * sh) * w + ox * sw;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let at = ((b * c + channel) * h + oy * sh + ky) * w + ox * sw + kx;
                            if data[at] > data[chosen] || data[at].is_nan() {
                                chosen = at;
                            }
                        }
                    }
                    indices.push(chosen);
                }
            }
        }
    }
    (indices, [n, c, oh, ow])
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
#[clumsy_compute_macros::test]
async fn cpu_maxpool_independent_oracles_and_adjoint() -> Result<()> {
    oracles(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn oracles(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for (shape, config) in [
            (
                [2, 2, 3, 5],
                Pool2dConfig {
                    kernel: [2, 3],
                    stride: [1, 2],
                },
            ),
            (
                [1, 1, 4, 7],
                Pool2dConfig {
                    kernel: [1, 2],
                    stride: [2, 3],
                },
            ),
        ] {
            let data: Vec<_> = (0..shape.iter().product())
                .map(|i| ((i * 17) % 67) as f64 * 0.25)
                .collect();
            let direction: Vec<_> = (0..data.len()).map(|i| (i % 5) as f64 * 0.125 - 0.25).collect();
            let (indices, outshape) = winners(&data, shape, config);
            let x = strided(dtype, &data, &shape, device, 2).await?.with_grad()?;
            let v = strided(dtype, &direction, &shape, device, 3).await?.with_grad()?;
            let y = spatial::max_pool2d(&x, config).await?;
            assert!(y.layout().dims().eq(outshape));
            close(&values(&y).await?, &select(&indices, &data), 0.);
            let t = modes(&y, &x, &v, &select(&indices, &direction)).await?;
            assert!(t.requires_grad());
            let seed_data: Vec<_> = (0..indices.len()).map(|i| (i % 7) as f64 * 0.125 - 0.375).collect();
            let seed = strided(dtype, &seed_data, &outshape, device, 4).await?.with_grad()?;
            let adjoint = reverse(&y, &seed, &x).await?;
            let expected = scatter(dtype, &indices, &seed_data, data.len());
            assert!(adjoint.requires_grad());
            close(&values(&adjoint).await?, &expected, 0.);
            close(
                &values(&vjp(&[(&y, &seed)], &[&x], REJECT).await?.remove(0)).await?,
                &expected,
                0.,
            );
            close(
                &[dot(&values(&t).await?, &seed_data)],
                &[dot(&direction, &expected)],
                tol(dtype),
            );
            let q_data: Vec<_> = (0..indices.len()).map(|i| (i % 3) as f64 - 0.5).collect();
            let q = strided(dtype, &q_data, &outshape, device, 5).await?.with_grad()?;
            assert!(
                modes(&adjoint, &seed, &q, &scatter(dtype, &indices, &q_data, data.len()))
                    .await?
                    .requires_grad()
            );
            let h = creation::ones_like(&v).await?.with_grad()?;
            assert!(modes(&t, &v, &h, &vec![1.; indices.len()]).await?.requires_grad());
            close(
                &values(&reverse(&adjoint, &v, &seed).await?).await?,
                &select(&indices, &direction),
                0.,
            );
            close(&values(&reverse(&t, &seed, &v).await?).await?, &expected, 0.);
            close(
                &values(&vjp(&[(&t, &seed)], &[&x], ALLOW).await?.remove(0)).await?,
                &vec![0.; data.len()],
                0.,
            );
            let eps = 1. / 64.;
            let hi: Vec<_> = data.iter().zip(&direction).map(|(x, v)| x + eps * v).collect();
            let lo: Vec<_> = data.iter().zip(&direction).map(|(x, v)| x - eps * v).collect();
            let a = values(&spatial::max_pool2d(&make(dtype, &hi, &shape, device).await?, config).await?).await?;
            let b = values(&spatial::max_pool2d(&make(dtype, &lo, &shape, device).await?, config).await?).await?;
            close(
                &a.iter().zip(b).map(|(a, b)| (a - b) / (2. * eps)).collect::<Vec<_>>(),
                &select(&indices, &direction),
                tol(dtype),
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_maxpool_winner_and_order() -> Result<()> {
    edges(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA pooling exports"]
async fn cuda_maxpool_winner_and_order() -> Result<()> {
    edges(
        &clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?,
        &[DType::F32, DType::F64],
    )
    .await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP pooling exports"]
async fn hip_maxpool_winner_and_order() -> Result<()> {
    edges(
        &clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?,
        &[DType::F32, DType::F64],
    )
    .await
}
async fn edges(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        // The last offset fits in one byte at 16×16 but not at 1×257.
        for [h, w] in [[1, 1], [16, 16], [1, 257]] {
            let mut data = vec![0.; h * w];
            data[h * w - 1] = 7.;
            let x = make(dtype, &data, &[1, 1, h, w], device).await?.with_grad()?;
            let y = spatial::max_pool2d(&x, Pool2dConfig::new([h, w])).await?;
            close(&values(&y).await?, &[7.], 0.);
            let seed = make(dtype, &[7.], &[1, 1, 1, 1], device).await?;
            close(
                &values(&vjp(&[(&y, &seed)], &[&x], REJECT).await?.remove(0)).await?,
                &data,
                0.,
            );
        }
        for (data, winner) in [
            ([2., 2., 1., 2.], 0),
            ([-0., 0., -1., -2.], 0),
            ([0., -0., -1., -2.], 0),
            ([f64::NAN; 4], 3),
            ([f64::NAN, -1., -2., -1.], 0),
            ([f64::NAN, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NAN], 3),
            ([1., f64::NAN, 2., 3.], 1),
            ([f64::NEG_INFINITY; 4], 0),
            ([1., f64::INFINITY, 2., f64::INFINITY], 1),
        ] {
            let x = make(dtype, &data, &[1, 1, 2, 2], device).await?.with_grad()?;
            let y = spatial::max_pool2d(&x, pool()).await?;
            close(&values(&y).await?, &[data[winner]], 0.);
            let seed = make(dtype, &[7.], &[1, 1, 1, 1], device).await?.with_grad()?;
            let mut expected = vec![0.; 4];
            expected[winner] = 7.;
            close(
                &values(&vjp(&[(&y, &seed)], &[&x], REJECT).await?.remove(0)).await?,
                &expected,
                0.,
            );
            close(&values(&reverse(&y, &seed, &x).await?).await?, &expected, 0.);
            let direction = [2., 7., 11., 13.];
            let v = make(dtype, &direction, &[1, 1, 2, 2], device).await?.with_grad()?;
            modes(&y, &x, &v, &[direction[winner]]).await?;
            let mut exceptional = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
            exceptional[winner] = -0.;
            let v = make(dtype, &exceptional, &[1, 1, 2, 2], device).await?.with_grad()?;
            let t = modes(&y, &x, &v, &[-0.]).await?;
            assert!(
                values(&t).await?[0].is_sign_negative(),
                "selected negative zero is a copy"
            );
            let nan = make(dtype, &[f64::NAN], &[1, 1, 1, 1], device).await?.with_grad()?;
            let mut want = vec![0.; 4];
            want[winner] = f64::NAN;
            close(&values(&reverse(&y, &nan, &x).await?).await?, &want, 0.);
        }
        let config = Pool2dConfig {
            kernel: [1, 3],
            stride: [1, 1],
        };
        let x = make(dtype, &[0., 0., 9., 0., 0.], &[1, 1, 1, 5], device)
            .await?
            .with_grad()?;
        let y = spatial::max_pool2d(&x, config).await?;
        let v = make(dtype, &[100., 200., 3., 400., 500.], &[1, 1, 1, 5], device)
            .await?
            .with_grad()?;
        modes(&y, &x, &v, &[3.; 3]).await?;
        let high = if dtype == DType::F32 {
            2f64.powi(30)
        } else {
            2f64.powi(60)
        };
        let seed = make(dtype, &[high, -high, 1.], &[1, 1, 1, 3], device)
            .await?
            .with_grad()?;
        let g = reverse(&y, &seed, &x).await?;
        close(&values(&g).await?, &[0., 0., 1., 0., 0.], 0.);
        close(
            &values(&vjp(&[(&y, &seed)], &[&x], REJECT).await?.remove(0)).await?,
            &[0., 0., 1., 0., 0.],
            0.,
        );
        modes(&g, &seed, &seed, &[0., 0., 1., 0., 0.]).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_maxpool_seed_direction_history() -> Result<()> {
    history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn history(device: &Device, dtypes: &[DType]) -> Result<()> {
    let config = Pool2dConfig {
        kernel: [1, 2],
        stride: [1, 1],
    };
    for &dtype in dtypes {
        let x = make(dtype, &[1., 3., 2.], &[1, 1, 1, 3], device).await?.with_grad()?;
        let y = spatial::max_pool2d(&x, config).await?;
        let zero = x.sub(&x.detach()).await?;
        let t = modes(&y, &x, &zero, &[0.; 2]).await?;
        close(
            &values(&reverse(&t, &creation::ones_like(&t).await?, &x).await?).await?,
            &[0., 2., 0.],
            0.,
        );
        let t = modes(&y, &x, &x.sqr().await?, &[9.; 2]).await?;
        close(
            &values(&reverse(&t, &creation::ones_like(&t).await?, &x).await?).await?,
            &[0., 12., 0.],
            0.,
        );
        let constant = creation::ones_like(&x).await?;
        assert!(!modes(&y, &x, &constant, &[1.; 2]).await?.requires_grad());
        let leaf = make(dtype, &[2., 5.], &[1, 1, 1, 2], device).await?.with_grad()?;
        let g = reverse(&y, &leaf.sqr().await?, &x).await?;
        close(&values(&g).await?, &[0., 29., 0.], 0.);
        let h = make(dtype, &[7., 11., 13.], &[1, 1, 1, 3], device).await?;
        close(&values(&reverse(&g, &h, &leaf).await?).await?, &[44., 110.], 0.);
        let v = make(dtype, &[5., 7., 11.], &[1, 1, 1, 3], device).await?;
        let dependent = reverse(&y, &y.sqr().await?, &x).await?;
        modes(&dependent, &x, &v, &[0., 84., 0.]).await?;
        for old in [0., f64::NAN, f64::INFINITY] {
            let seed = make(dtype, &[old; 2], &[1, 1, 1, 2], device).await?.with_grad()?;
            let g = reverse(&y, &seed, &x).await?;
            let q = make(dtype, &[2., 3.], &[1, 1, 1, 2], device).await?.with_grad()?;
            let t = modes(&g, &seed, &q, &[0., 5., 0.]).await?;
            close(&values(&reverse(&t, &h, &q).await?).await?, &[11.; 2], 0.);
        }
        let v = make(dtype, &[2., 5., 7.], &[1, 1, 1, 3], device).await?.with_grad()?;
        let seed = make(dtype, &[3., 11.], &[1, 1, 1, 2], device).await?.with_grad()?;
        let pv = jvp_graph(&[&y], &[&x], &[&v.sqr().await?], REJECT).await?.remove(0);
        let loss = seed.sqr().await?.mul(&pv).await?.sum(.., false).await?;
        let gradients = grad_graph(&loss, &[&v, &seed]).await?;
        let q = make(dtype, &[2., 3.], &[1, 1, 1, 2], device).await?;
        let h = make(dtype, &[7., 13., 17.], &[1, 1, 1, 3], device).await?;
        let a = values(&jvp_graph(&[&gradients[0]], &[&seed], &[&q], REJECT).await?.remove(0)).await?;
        let b = values(&jvp_graph(&[&gradients[1]], &[&v], &[&h], REJECT).await?.remove(0)).await?;
        close(&a, &[0., 780., 0.], 0.);
        close(&b, &[780., 2860.], 0.);
        close(&[dot(&a, &[7., 13., 17.]), dot(&b, &[2., 3.])], &[10140.; 2], 0.);
    }
    Ok(())
}
async fn zero_map(x: &Tensor, y: &Tensor) -> Result<()> {
    let v = creation::ones_like(x).await?.with_grad()?;
    let t = modes(y, x, &v, &vec![0.; y.numel()]).await?;
    assert!(t.requires_grad());
    let seed = creation::ones_like(y).await?.with_grad()?;
    let g = reverse(y, &seed, x).await?;
    assert!(g.requires_grad());
    close(&values(&g).await?, &vec![0.; x.numel()], 0.);
    let q = creation::ones_like(&seed).await?.with_grad()?;
    assert!(modes(&g, &seed, &q, &vec![0.; x.numel()]).await?.requires_grad());
    close(&values(&reverse(&g, &v, &seed).await?).await?, &vec![0.; y.numel()], 0.);
    close(&values(&reverse(&t, &q, &v).await?).await?, &vec![0.; x.numel()], 0.);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_maxpool_empty_and_layout_domains() -> Result<()> {
    domains(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn domains(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for shape in [[0, 2, 3, 5], [2, 0, 3, 5], [1, 2, 0, 5], [1, 2, 3, 0]] {
            let x = make(dtype, &[], &shape, device).await?.with_grad()?;
            zero_map(&x, &spatial::max_pool2d(&x, pool()).await?).await?;
        }
        let x = make(dtype, &[1.; 4], &[1, 1, 2, 2], device).await?.with_grad()?;
        zero_map(
            &x,
            &spatial::max_pool2d(
                &x,
                Pool2dConfig {
                    kernel: [3, 3],
                    stride: [1, 1],
                },
            )
            .await?,
        )
        .await?;
        let x = make(dtype, &[2., 4., 9., 7.], &[1, 1, 2, 2], device)
            .await?
            .permute(&[0, 1, 3, 2])?
            .with_grad()?;
        let v = strided(dtype, &[11., 13., 17., 19.], &[1, 1, 2, 2], device, 3)
            .await?
            .with_grad()?;
        modes(&spatial::max_pool2d(&x, pool()).await?, &x, &v, &[13.]).await?;
        let x = make(dtype, &[2.], &[1; 4], device)
            .await?
            .broadcast_as(&[1, 1, 4, 3])?
            .with_grad()?;
        let v = strided(
            dtype,
            &(1..=12).map(f64::from).collect::<Vec<_>>(),
            &[1, 1, 4, 3],
            device,
            2,
        )
        .await?
        .with_grad()?;
        let y = spatial::max_pool2d(&x, pool()).await?;
        let t = modes(&y, &x, &v, &[1., 2., 4., 5., 7., 8.]).await?;
        close(
            &values(&reverse(&t, &creation::ones_like(&t).await?, &v).await?).await?,
            &[1., 1., 0., 1., 1., 0., 1., 1., 0., 0., 0., 0.],
            0.,
        );
        let leaf = make(dtype, &[2.], &[1; 4], device).await?.with_grad()?;
        let y = spatial::max_pool2d(&leaf.broadcast_as(&[1, 1, 3, 4])?.permute(&[0, 1, 3, 2])?, pool()).await?;
        close(
            &values(&reverse(&y, &creation::ones_like(&y).await?, &leaf).await?).await?,
            &[6.],
            0.,
        );
        modes(&y, &leaf, &creation::ones_like(&leaf).await?, &[1.; 6]).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_maxpool_composed_hvp_and_fourth() -> Result<()> {
    composition(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn composition(device: &Device, dtypes: &[DType]) -> Result<()> {
    let config = Pool2dConfig {
        kernel: [1, 2],
        stride: [1, 1],
    };
    for &dtype in dtypes {
        let x = make(dtype, &[1., 3., 2.], &[1, 1, 1, 3], device).await?.with_grad()?;
        let v = make(dtype, &[5., 7., 11.], &[1, 1, 1, 3], device).await?;
        let y = spatial::max_pool2d(&x, config).await?;
        let sum = y.sum(.., false).await?;
        let loss = sum.sqr().await?.mul(&sum).await?;
        let mut derivative = grad_graph(&loss, &[&x]).await?.remove(0);
        for want in [216., 1008., 2352., 0.] {
            close(&values(&derivative).await?, &[0., want, 0.], tol(dtype));
            derivative = jvp_graph(&[&derivative], &[&x], &[&v], ALLOW).await?.remove(0);
        }
        let half = make(dtype, &[0.5], &[], device).await?;
        let loss = y.sqr().await?.sum(.., false).await?.mul(&half).await?;
        close(
            &values(&hvp(&loss, &[&x], &[&v]).await?.remove(0)).await?,
            &[0., 14., 0.],
            tol(dtype),
        );
        let loss = spatial::max_pool2d(&x.sqr().await?, config)
            .await?
            .sum(.., false)
            .await?;
        close(
            &values(&grad_graph(&loss, &[&x]).await?.remove(0)).await?,
            &[0., 12., 0.],
            0.,
        );
        close(
            &values(&hvp(&loss, &[&x], &[&v]).await?.remove(0)).await?,
            &[0., 28., 0.],
            tol(dtype),
        );
        let z = spatial::avg_pool2d(&spatial::upsample_nearest2d(&y, [2, 4]).await?, pool()).await?;
        let loss = z.sqr().await?.sum(.., false).await?.mul(&half).await?;
        close(
            &values(&hvp(&loss, &[&x], &[&v]).await?.remove(0)).await?,
            &[0., 21., 0.],
            tol(dtype),
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_maxpool_policy_and_boundaries() -> Result<()> {
    boundaries(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn boundaries(device: &Device, dtypes: &[DType]) -> Result<()> {
    let wide = matches!(device, Device::Cpu);
    for &dtype in dtypes {
        for empty in [false, true] {
            let shape = if empty { [0, 1, 2, 3] } else { [1, 1, 2, 3] };
            let data = vec![1.; shape.iter().product()];
            let x = make(dtype, &data, &shape, device).await?.with_grad()?;
            let y = spatial::max_pool2d(&x, pool()).await?;
            let v = creation::ones_like(&x).await?.with_grad()?;
            let wrong = v.contiguous().await?.reshape(&[v.numel()])?;
            assert!(jvp_graph(&[&y], &[&x], &[&wrong], REJECT).await.is_err());
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let g = reverse(&y, &seed, &x).await?;
            let t = jvp_graph(&[&y], &[&x], &[&v], REJECT).await?.remove(0);
            if !matches!(device, Device::Cpu) {
                let foreign = make(dtype, &data, &shape, &Device::Cpu).await?;
                assert!(jvp(&[&y], &[&x], &[&foreign], REJECT).await.is_err());
                assert!(backward(&g, Some(&foreign), BackwardMode::Recorded).await.is_err());
            }
            if wide {
                let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
                let wrong = make(other, &data, &shape, device).await?;
                assert!(jvp(&[&y], &[&x], &[&wrong], REJECT).await.is_err());
                assert!(backward(&g, Some(&wrong), BackwardMode::Recorded).await.is_err());
                let mixed = make(dtype, &data, &shape, device).await?.with_grad_dtype(other)?;
                assert!(spatial::max_pool2d(&mixed, pool()).await.is_err());
                let mixed_seed = make(
                    dtype,
                    &vec![1.; y.numel()],
                    &y.layout().dims().collect::<Vec<_>>(),
                    device,
                )
                .await?
                .with_grad_dtype(other)?;
                for value in [&y, &t] {
                    assert!(backward(value, Some(&mixed_seed), BackwardMode::Detached).await.is_ok());
                    assert!(
                        backward(value, Some(&mixed_seed), BackwardMode::Recorded)
                            .await
                            .is_err()
                    );
                }
                assert!(backward(&g, Some(&mixed), BackwardMode::Detached).await.is_ok());
                assert!(backward(&g, Some(&mixed), BackwardMode::Recorded).await.is_err());
            } else {
                assert!(x.detach().with_grad_dtype(DType::F64).is_err());
            }
            let other = x.detach().with_grad()?;
            close(
                &values(
                    &jvp_graph(&[&y], &[&other], &[&creation::ones_like(&other).await?], ALLOW)
                        .await?
                        .remove(0),
                )
                .await?,
                &vec![0.; y.numel()],
                0.,
            );
            {
                assert!(
                    clumsy_tensor::capture::with_capture(async { jvp_graph(&[&y], &[&x], &[&v], REJECT).await })
                        .await
                        .is_err()
                );
            }
        }
    }
    let x = make(DType::F32, &[1.; 6], &[1, 1, 2, 3], device).await?;
    let half = x.to_dtype(DType::F16).await?.with_grad()?;
    let y = spatial::max_pool2d(&half, pool()).await?;
    assert_eq!(y.gradient_spec().unwrap().dtype(), DType::F32);
    assert!(jvp(&[&y], &[&half], &[&x], REJECT).await.is_err());
    let seed = make(DType::F32, &[1.; 2], &[1, 1, 1, 2], device).await?;
    assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
    assert!(
        clumsy_tensor::no_grad(async { spatial::max_pool2d(&half, pool()).await })
            .await
            .is_ok()
    );
    for config in [
        Pool2dConfig {
            kernel: [0, 2],
            stride: [1, 1],
        },
        Pool2dConfig {
            kernel: [2, 2],
            stride: [0, 1],
        },
    ] {
        assert!(spatial::max_pool2d(&x, config).await.is_err());
    }
    let x = x.with_grad()?;
    let w = make(DType::F32, &[1.; 2], &[1, 1, 1, 2], device).await?;
    let y = spatial::conv2d(&x, &w, Default::default()).await?;
    close(
        &values(
            &jvp_graph(&[&y], &[&x], &[&creation::ones_like(&x).await?], REJECT)
                .await?
                .remove(0),
        )
        .await?,
        &[2.; 4],
        0.,
    );
    let g = backward(&y, Some(&creation::ones_like(&y).await?), BackwardMode::Recorded).await?;
    close(&values(g.get(&x)?.unwrap()).await?, &[1., 2., 1., 1., 2., 1.], 0.);
    Ok(())
}
