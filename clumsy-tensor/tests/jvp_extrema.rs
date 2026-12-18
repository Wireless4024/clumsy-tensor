use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp_graph,
    jvp,
    jvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
    TensorError,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

async fn make(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(data, shape, device).await,
        _ => unreachable!(),
    }
}
fn wide(device: &Device) -> bool {
    matches!(device, Device::Cpu)
}
#[clumsy_compute_macros::test]
async fn cpu_cast_extrema_direct_and_graph_admission() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut failures = Vec::new();
    for &dtype in dtypes {
        let x = make(dtype, &[1., 2., 2., -1., 3., 0.], &[2, 3], device)
            .await?
            .with_grad()?;
        let rhs = make(dtype, &[1., 1., 4.], &[3], device).await?.with_grad()?;
        let direction = creation::ones_like(&x).await?;
        for (name, y) in [
            ("maximum", x.maximum(&rhs).await?),
            ("minimum", x.minimum(&rhs).await?),
            ("max_to", reduction::max_to_shape(&x, &[2, 1]).await?),
            ("min_to", reduction::min_to_shape(&x, &[2, 1]).await?),
            ("max_all", x.max(.., false).await?),
            ("min_all", x.min(.., false).await?),
        ] {
            let seed = creation::ones_like(&y).await?.with_grad()?;
            for (mode, result) in [
                ("jvp", jvp(&[&y], &[&x], &[&direction], REJECT).await),
                ("jvp_graph", jvp_graph(&[&y], &[&x], &[&direction], REJECT).await),
                ("vjp_graph", vjp_graph(&[(&y, &seed)], &[&x], REJECT).await),
            ] {
                if let Err(error) = result {
                    failures.push(format!("{dtype:?} {name}/{mode}: {error:#}"));
                }
            }
        }
    }
    if wide(device) {
        for (from, to) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
            let x = make(from, &[0.5, -1., 2.], &[3], device).await?.with_grad()?;
            let y = x.to_dtype(to).await?;
            let direction = creation::ones_like(&x).await?;
            let seed = creation::ones_like(&y).await?.with_grad()?;
            for (mode, result) in [
                ("jvp", jvp(&[&y], &[&x], &[&direction], REJECT).await),
                ("jvp_graph", jvp_graph(&[&y], &[&x], &[&direction], REJECT).await),
                ("vjp_graph", vjp_graph(&[(&y, &seed)], &[&x], REJECT).await),
            ] {
                if let Err(error) = result {
                    failures.push(format!("cast {from:?}->{to:?}/{mode}: {error:#}"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "missing cast/extrema derivative rules ({}): {failures:#?}",
        failures.len()
    );
    Ok(())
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
fn tol(dtype: DType) -> f64 {
    if dtype == DType::F32 { 3e-5 } else { 3e-12 }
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
fn rounded(value: f64, dtype: DType) -> f64 {
    if dtype == DType::F32 {
        (value as f32) as f64
    } else {
        value
    }
}
async fn strided(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * 2 + 1];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + 2 * i] = v;
    }
    let mut stride = 2;
    let mut strides = Vec::new();
    for dim in shape.iter().rev() {
        strides.push(stride);
        stride *= dim;
    }
    strides.reverse();
    make(dtype, &backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(shape, &strides)?, 1)
}
async fn modes(y: &Tensor, inputs: &[&Tensor], directions: &[&Tensor], expected: &[f64]) -> Result<Tensor> {
    let plain = jvp(&[y], inputs, directions, REJECT).await?.remove(0);
    let graph = clumsy_tensor::no_grad(async { jvp_graph(&[y], inputs, directions, REJECT).await })
        .await?
        .remove(0);
    assert!(!plain.requires_grad());
    for actual in [&plain, &graph] {
        assert_eq!(actual.dtype(), y.dtype());
        assert!(actual.device().same_device(&y.device()));
        assert!(actual.layout().dims().eq(y.layout().dims()));
        close(&values(actual).await?, expected, tol(y.dtype()));
    }
    Ok(graph)
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[clumsy_compute_macros::test]
async fn cpu_real_cast_actual_seeds_directions_and_rounding() -> Result<()> {
    casts(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn casts(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = strided(dtype, &[1., 2.], &[2], device).await?.with_grad()?;
        let identity = x.to_dtype(dtype).await?;
        assert_eq!(identity.id(), x.id());
        assert!(identity.shares_storage(&x));
        assert_eq!(identity.start_offset(), x.start_offset());
    }
    if !wide(device) {
        return Ok(());
    }
    for (from, to) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
        let data = [-0.5, 1.25, 2., -3.];
        let direction = [0.5, -1., 2., 0.25];
        let x = strided(from, &data, &[2, 2], device).await?.with_grad()?;
        let v = strided(from, &direction, &[2, 2], device).await?.with_grad()?;
        let y = x.to_dtype(to).await?;
        let tangent = modes(&y, &[&x], &[&v], &direction).await?;
        close(
            &values(&grad(&tangent.sum(.., false).await?, &[&v]).await?.remove(0)).await?,
            &[1.; 4],
            0.,
        );
        for old in [0., f64::NAN, f64::INFINITY] {
            let seed = make(to, &[old; 4], &[2, 2], device).await?.with_grad()?;
            let g = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
            let ds = strided(to, &direction, &[2, 2], device).await?.with_grad()?;
            let tangent = modes(&g, &[&seed], &[&ds], &direction).await?;
            close(
                &values(&grad(&tangent.sum(.., false).await?, &[&ds]).await?.remove(0)).await?,
                &[1.; 4],
                0.,
            );
        }
        let dependent = modes(&y, &[&x], &[&x.mul(&x).await?], &data.map(|x| x * x)).await?;
        close(
            &values(&grad(&dependent.sum(.., false).await?, &[&x]).await?.remove(0)).await?,
            &data.map(|x| 2. * x),
            0.,
        );
        let loss = y.mul(&y).await?.mul(&y).await?.sum(.., false).await?;
        let gradients = grad_graph(&loss, &[&x]).await?;
        let expected: Vec<_> = data.iter().zip(direction).map(|(x, v)| 6. * x * v).collect();
        close(
            &values(&jvp_graph(&[&gradients[0]], &[&x], &[&v], REJECT).await?.remove(0)).await?,
            &expected,
            0.,
        );
        close(
            &values(&hvp_graph(&loss, &[&x], &[&v]).await?.remove(0)).await?,
            &expected,
            0.,
        );
        let seeded = vjp_graph(&[(&y, &y.mul(&y).await?)], &[&x], REJECT).await?.remove(0);
        close(
            &values(&grad(&seeded.sum(.., false).await?, &[&x]).await?.remove(0)).await?,
            &data.map(|x| 2. * x),
            0.,
        );
        let zero = x.sub(&x.detach()).await?;
        let actual_zero = modes(&y, &[&x], &[&zero], &[0.; 4]).await?;
        close(
            &values(&grad(&actual_zero.sum(.., false).await?, &[&x]).await?.remove(0)).await?,
            &[1.; 4],
            0.,
        );
        let edge = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.,
            0.,
            2f64.powi(-149),
            1. + 2f64.powi(-25),
            1e40,
        ];
        let primal = make(from, &[f64::NAN; 8], &[8], device).await?.with_grad()?;
        let direction = strided(from, &edge, &[8], device).await?.with_grad()?;
        let expected = edge.map(|v| rounded(rounded(v, from), to));
        let tangent = modes(&primal.to_dtype(to).await?, &[&primal], &[&direction], &expected).await?;
        if matches!(device, Device::Cpu) {
            assert_eq!(values(&tangent).await?[3].to_bits(), (-0f64).to_bits());
        }
        let empty = make(from, &[], &[2, 0, 3], device).await?.with_grad()?;
        let empty_v = creation::ones_like(&empty).await?.with_grad()?;
        assert_eq!(
            modes(&empty.to_dtype(to).await?, &[&empty], &[&empty_v], &[])
                .await?
                .numel(),
            0
        );
    }
    Ok(())
}

fn binary_weights(a: f64, b: f64, maximum: bool) -> (f64, f64) {
    if a.is_nan() || b.is_nan() {
        return (1., 1.);
    }
    let y = if maximum { a.max(b) } else { a.min(b) };
    let left = if a == y { 1. } else { 0. };
    let right = if b == y { 1. } else { 0. };
    let count = left + right;
    if count == 0. {
        (0., 0.)
    } else {
        (left / count, right / count)
    }
}
#[clumsy_compute_macros::test]
async fn cpu_binary_extrema_broadcast_ties_and_adjoint() -> Result<()> {
    binary(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn binary(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for maximum in [false, true] {
            let a = [1., 3., -2., 4., 2., 0.];
            let b = [1., 2., -2.];
            let da = [0.25, -2., 3., 1.5, -0.5, 2.];
            let db = [2., -1., 0.5];
            let x = strided(dtype, &a, &[2, 3], device).await?.with_grad()?;
            let z = make(dtype, &b, &[3], device).await?.with_grad()?;
            let v = strided(dtype, &da, &[2, 3], device).await?.with_grad()?;
            let w = strided(dtype, &db, &[3], device).await?.with_grad()?;
            let apply = async |a: &Tensor, b: &Tensor| {
                if maximum {
                    a.maximum(b).await
                } else {
                    a.minimum(b).await
                }
            };
            let y = apply(&x, &z).await?;
            let weights: Vec<_> = a
                .iter()
                .enumerate()
                .map(|(i, &a)| binary_weights(a, b[i % 3], maximum))
                .collect();
            let seed_data = [0.5, 1., -0.5, 2., 3., -2.];
            let seed = strided(dtype, &seed_data, &[2, 3], device).await?.with_grad()?;
            for selected in 0..3 {
                let (inputs, dirs) = match selected {
                    0 => (vec![&x], vec![&v]),
                    1 => (vec![&z], vec![&w]),
                    _ => (vec![&x, &z], vec![&v, &w]),
                };
                let expected: Vec<_> = weights
                    .iter()
                    .enumerate()
                    .map(|(i, &(ca, cb))| {
                        if selected == 0 {
                            ca * da[i]
                        } else if selected == 1 {
                            cb * db[i % 3]
                        } else {
                            ca * da[i] + cb * db[i % 3]
                        }
                    })
                    .collect();
                let tangent = modes(&y, &inputs, &dirs, &expected).await?;
                let g = vjp(&[(&y, &seed)], &inputs, REJECT).await?;
                let mut products = Vec::with_capacity(g.len());
                for (g, v) in g.iter().zip(&dirs) {
                    products.push(dot(&values(g).await?, &values(v).await?));
                }
                let rhs = products.iter().sum();
                close(&[dot(&values(&tangent).await?, &seed_data)], &[rhs], tol(dtype));
            }
            let tangent = modes(
                &y,
                &[&x, &z],
                &[&v, &w],
                &weights
                    .iter()
                    .enumerate()
                    .map(|(i, &(ca, cb))| ca * da[i] + cb * db[i % 3])
                    .collect::<Vec<_>>(),
            )
            .await?;
            let history = grad(&tangent.sum(.., false).await?, &[&v, &w]).await?;
            close(
                &values(&history[0]).await?,
                &weights.iter().map(|x| x.0).collect::<Vec<_>>(),
                0.,
            );
            let right: Vec<_> = (0..3).map(|j| weights[j].1 + weights[j + 3].1).collect();
            close(&values(&history[1]).await?, &right, 0.);
            modes(
                &apply(&x, &z.detach()).await?,
                &[&x],
                &[&v],
                &weights.iter().enumerate().map(|(i, w)| w.0 * da[i]).collect::<Vec<_>>(),
            )
            .await?;
            modes(&apply(&x, &x).await?, &[&x], &[&v], &da).await?;
            let alias = x.detach().with_grad()?;
            assert!(alias.shares_storage(&x));
            assert_ne!(alias.id(), x.id());
            modes(&apply(&x, &alias).await?, &[&x], &[&v], &da.map(|v| v / 2.)).await?;
        }
    }
    Ok(())
}

fn bucket(mut index: usize, shape: &[usize], target: &[usize]) -> usize {
    let pad = shape.len() - target.len();
    let mut out = 0;
    let mut stride = 1;
    for axis in (0..shape.len()).rev() {
        let coordinate = index % shape[axis];
        index /= shape[axis];
        if axis >= pad {
            let dim = target[axis - pad];
            if dim != 1 {
                out += coordinate * stride;
            }
            stride *= dim;
        }
    }
    out
}
fn reduction_reference(
    data: &[f64],
    direction: &[f64],
    shape: &[usize],
    target: &[usize],
    maximum: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut output = vec![if maximum { f64::NEG_INFINITY } else { f64::INFINITY }; target.iter().product()];
    for (i, &v) in data.iter().enumerate() {
        let at = bucket(i, shape, target);
        if v.is_nan() || if maximum { v > output[at] } else { v < output[at] } {
            output[at] = v;
        }
    }
    let mut counts = vec![0usize; output.len()];
    for (i, &v) in data.iter().enumerate() {
        let at = bucket(i, shape, target);
        if v == output[at] {
            counts[at] += 1;
        }
    }
    let weights: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let at = bucket(i, shape, target);
            (1. / counts[at] as f64) * if v == output[at] { 1. } else { 0. }
        })
        .collect();
    let mut tangent = vec![0.; output.len()];
    for (i, &v) in direction.iter().enumerate() {
        let at = bucket(i, shape, target);
        let value = if data[i] == output[at] { v } else { 0. };
        if shape == target {
            tangent[at] = value;
        } else {
            tangent[at] += value;
        }
    }
    if !data.is_empty() {
        for (value, count) in tangent.iter_mut().zip(counts) {
            *value /= count as f64;
        }
    }
    (output, tangent, weights)
}
async fn reduction_case(x: &Tensor, direction: &Tensor, target: &[usize], maximum: bool) -> Result<()> {
    let shape: Vec<_> = x.layout().dims().collect();
    let (expected, tangent, weights) =
        reduction_reference(&values(x).await?, &values(direction).await?, &shape, target, maximum);
    let y = if maximum {
        reduction::max_to_shape(x, target).await?
    } else {
        reduction::min_to_shape(x, target).await?
    };
    close(&values(&y).await?, &expected, 0.);
    let actual = modes(&y, &[x], &[direction], &tangent).await?;
    let seed_data: Vec<_> = (0..y.numel()).map(|i| (i % 5) as f64 - 1.5).collect();
    let seed = make(x.dtype(), &seed_data, target, &x.device().to_owned())
        .await?
        .with_grad()?;
    let want: Vec<_> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| w * seed_data[bucket(i, &shape, target)])
        .collect();
    for g in [
        vjp(&[(&y, &seed)], &[x], REJECT).await?.remove(0),
        vjp_graph(&[(&y, &seed)], &[x], REJECT).await?.remove(0),
    ] {
        close(&values(&g).await?, &want, tol(x.dtype()));
    }
    if direction.requires_grad() {
        let history = vjp(&[(&actual, &creation::ones_like(&actual).await?)], &[direction], REJECT)
            .await?
            .remove(0);
        let expected: Vec<_> = weights.iter().map(|&w| if w.is_nan() { 0. } else { w }).collect();
        close(&values(&history).await?, &expected, tol(x.dtype()));
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_reduction_extrema_logical_buckets_and_views() -> Result<()> {
    reductions(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn cuda_reduction_extrema_reference_edges_and_history() -> Result<()> {
    let device = Device::cuda(0)?;
    reductions(&device, &[DType::F32, DType::F64]).await?;
    edges(&device, &[DType::F32, DType::F64]).await?;
    history(&device, &[DType::F32, DType::F64]).await?;
    device.synchronize().await
}
async fn reductions(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for maximum in [false, true] {
            let x = strided(dtype, &[1., 3., 3., -2., 3., -2.], &[2, 3], device)
                .await?
                .with_grad()?;
            let v = strided(dtype, &[0.5, -1., 2., 1.5, -0.25, 3.], &[2, 3], device)
                .await?
                .with_grad()?;
            for target in [vec![], vec![2, 1], vec![1, 3], vec![3], vec![2, 3]] {
                reduction_case(&x, &v, &target, maximum).await?;
            }
            let x = x.detach().permute(&[1, 0])?.with_grad()?;
            let v = v.detach().permute(&[1, 0])?.with_grad()?;
            reduction_case(&x, &v, &[3, 1], maximum).await?;
            let x = make(dtype, &[1., 3., 3.], &[1, 3], device)
                .await?
                .broadcast_as(&[2, 3])?
                .with_grad()?;
            let v = make(dtype, &[2., -1., 0.5], &[1, 3], device)
                .await?
                .broadcast_as(&[2, 3])?
                .with_grad()?;
            reduction_case(&x, &v, &[1, 3], maximum).await?;
            let x = x
                .detach()
                .contiguous()
                .await?
                .reshape(&[1, 1, 2, 1, 1, 1, 3])?
                .with_grad()?;
            let v = make(dtype, &[1., 2., 3., 4., 5., 6.], &[1, 1, 2, 1, 1, 1, 3], device)
                .await?
                .with_grad()?;
            reduction_case(&x, &v, &[1, 1, 1, 1, 1, 1, 3], maximum).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_nonfinite_losers_empty_buckets_and_signed_zero() -> Result<()> {
    edges(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn edges(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for maximum in [false, true] {
            let a = [2., -0., f64::NAN, 3., f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 5.];
            let b = [2., 0., 4., f64::NAN, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.];
            let da = [2., -0., f64::NAN, 4., f64::NAN, 6., -8., f64::NAN];
            let db = [-4., 0., 3., f64::NAN, f64::NAN, 2., 4., 2.];
            let x = make(dtype, &a, &[8], device).await?.with_grad()?;
            let z = make(dtype, &b, &[8], device).await?.with_grad()?;
            let v = strided(dtype, &da, &[8], device).await?.with_grad()?;
            let w = make(dtype, &db, &[8], device).await?.with_grad()?;
            let y = if maximum {
                x.maximum(&z).await?
            } else {
                x.minimum(&z).await?
            };
            let factors: Vec<_> = (0..8)
                .map(|i| {
                    if a[i] == b[i] {
                        0.5
                    } else if if maximum { a[i] > b[i] } else { a[i] < b[i] } {
                        1.
                    } else {
                        0.
                    }
                })
                .collect();
            let expected: Vec<_> = (0..8).map(|i| db[i] + factors[i] * (da[i] - db[i])).collect();
            let tangent = modes(&y, &[&x, &z], &[&v, &w], &expected).await?;
            close(
                &values(&grad(&tangent.sum(.., false).await?, &[&v]).await?.remove(0)).await?,
                &factors,
                0.,
            );
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let g = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
            let c: Vec<_> = (0..8).map(|i| binary_weights(a[i], b[i], maximum).0).collect();
            close(
                &values(&grad(&g.sum(.., false).await?, &[&seed]).await?.remove(0)).await?,
                &c,
                0.,
            );
            for data in [
                [2., 2., -1., f64::NAN, 3., 3.],
                [f64::NAN; 6],
                [
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                    f64::NAN,
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NAN,
                ],
                [-0., 0., 1., 0., -0., -1.],
            ] {
                let x = make(dtype, &data, &[2, 3], device).await?.with_grad()?;
                let v = strided(dtype, &[1., 3., f64::NAN, f64::INFINITY, 2., -4.], &[2, 3], device)
                    .await?
                    .with_grad()?;
                reduction_case(&x, &v, &[2, 1], maximum).await?;
                reduction_case(&x, &v, &[2, 3], maximum).await?;
            }
            for (shape, target) in [
                (vec![2, 0, 3], vec![2, 1, 3]),
                (vec![0, 3], vec![0, 1]),
                (vec![0], vec![]),
            ] {
                let x = make(dtype, &[], &shape, device).await?.with_grad()?;
                let v = creation::ones_like(&x).await?.with_grad()?;
                reduction_case(&x, &v, &target, maximum).await?;
            }
            let x = make(dtype, &[1.], &[], device).await?.with_grad()?;
            let v = make(dtype, &[-0.], &[], device).await?.with_grad()?;
            let y = if maximum {
                x.max(.., false).await?
            } else {
                x.min(.., false).await?
            };
            let actual = modes(&y, &[&x], &[&v], &[-0.]).await?;
            if matches!(device, Device::Cpu) {
                assert_eq!(values(&actual).await?[0].to_bits(), (-0f64).to_bits());
            }
            let huge = if dtype == DType::F32 {
                2f64.powi(127)
            } else {
                2f64.powi(1023)
            };
            let x = make(dtype, &[1., 1.], &[2], device).await?.with_grad()?;
            let v = make(dtype, &[huge; 2], &[2], device).await?;
            let y = if maximum {
                x.max(.., false).await?
            } else {
                x.min(.., false).await?
            };
            modes(&y, &[&x], &[&v], &[f64::INFINITY]).await?;
            let y = if maximum {
                x.maximum(&x).await?
            } else {
                x.minimum(&x).await?
            };
            modes(&y, &[&x], &[&v], &[huge; 2]).await?;
            let empty = make(dtype, &[], &[2, 0], device).await?.with_grad()?;
            let y = if maximum {
                reduction::max_to_shape(&empty, &[2, 1]).await?
            } else {
                reduction::min_to_shape(&empty, &[2, 1]).await?
            };
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let g = vjp_graph(&[(&y, &seed)], &[&empty], REJECT).await?.remove(0);
            close(
                &values(&grad(&g.sum(.., false).await?, &[&seed]).await?.remove(0)).await?,
                &[0.; 2],
                0.,
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fixed_decisions_seed_history_and_numerical_zeros() -> Result<()> {
    history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn history(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for maximum in [false, true] {
            let x = make(dtype, &[1., 3., 3.], &[3], device).await?.with_grad()?;
            let y = if maximum {
                x.max(.., false).await?
            } else {
                x.min(.., false).await?
            };
            let c = if maximum { [0., 0.5, 0.5] } else { [1., 0., 0.] };
            for old in [0., f64::NAN, f64::INFINITY] {
                let seed = make(dtype, &[old], &[], device).await?.with_grad()?;
                let ds = make(dtype, &[2.], &[], device).await?.with_grad()?;
                let g = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
                let tangent = modes(&g, &[&seed], &[&ds], &c.map(|c| 2. * c)).await?;
                close(
                    &values(&grad(&tangent.sum(.., false).await?, &[&ds]).await?.remove(0)).await?,
                    &[1.],
                    0.,
                );
                modes(&g, &[&x], &[&creation::ones_like(&x).await?], &[0.; 3]).await?;
            }
            let zero = x.sub(&x.detach()).await?;
            let tangent = modes(&y, &[&x], &[&zero], &[0.]).await?;
            close(&values(&grad(&tangent, &[&x]).await?.remove(0)).await?, &c, 0.);
            let frozen = x.detach();
            let binary = if maximum {
                x.maximum(&frozen).await?
            } else {
                x.minimum(&frozen).await?
            };
            let tangent = modes(&binary, &[&x], &[&zero], &[0.; 3]).await?;
            close(
                &values(&grad(&tangent.sum(.., false).await?, &[&x]).await?.remove(0)).await?,
                &[0.5; 3],
                0.,
            );
            let seed = make(dtype, &[f64::NAN; 3], &[3], device).await?.with_grad()?;
            let g = vjp_graph(&[(&binary, &seed)], &[&x], REJECT).await?.remove(0);
            modes(&g, &[&seed], &[&creation::ones_like(&x).await?], &[0.5; 3]).await?;
            let constant = jvp_graph(&[&y], &[&x], &[&creation::ones_like(&x).await?], REJECT)
                .await?
                .remove(0);
            assert!(!constant.requires_grad());
            let next = jvp_graph(
                &[&constant],
                &[&x],
                &[&creation::ones_like(&x).await?],
                ConstantOutputs::Allow,
            )
            .await?
            .remove(0);
            close(&values(&next).await?, &[0.], 0.);
            let x = make(dtype, &[2., 2., if maximum { 1. } else { 3. }], &[3], device)
                .await?
                .with_grad()?;
            let v = make(dtype, &[3., 5., f64::NAN], &[3], device).await?;
            let y = if maximum {
                x.max(.., false).await?
            } else {
                x.min(.., false).await?
            };
            let mut current = grad_graph(&y.mul(&y).await?.mul(&y).await?, &[&x]).await?.remove(0);
            close(&values(&current).await?, &[6., 6., 0.], 0.);
            for expected in [[24., 24., 0.], [48., 48., 0.], [0.; 3]] {
                current = jvp_graph(&[&current], &[&x], &[&v], ConstantOutputs::Allow)
                    .await?
                    .remove(0);
                close(&values(&current).await?, &expected, 0.);
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_extrema_cast_composition_hvp_and_fourth_order() -> Result<()> {
    composition(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn composition(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let to = if wide(device) {
            if dtype == DType::F32 { DType::F64 } else { DType::F32 }
        } else {
            dtype
        };
        let data = [1., 4., 2., 3., 5., 6.];
        let direction = [0.5, -1., 2., 0.25, -0.5, 1.];
        let model = async |x: &Tensor| -> Result<Tensor> {
            let y = x.to_dtype(to).await?;
            let floor = make(to, &[0.], &[], device).await?;
            let ceiling = make(to, &[10.], &[], device).await?;
            let rows = reduction::max_to_shape(&y.maximum(&floor).await?.minimum(&ceiling).await?, &[2, 1]).await?;
            let selected = rows.min(.., false).await?;
            selected.mul(&selected).await?.mul(&selected).await
        };
        let x = make(dtype, &data, &[2, 3], device).await?.with_grad()?;
        let v = strided(dtype, &direction, &[2, 3], device).await?;
        let loss = model(&x).await?;
        let gradients = grad_graph(&loss, &[&x]).await?;
        let forward = jvp_graph(&[&gradients[0]], &[&x], &[&v], REJECT).await?.remove(0);
        let reverse = hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
        close(&values(&gradients[0]).await?, &[0., 48., 0., 0., 0., 0.], 0.);
        close(&values(&forward).await?, &[0., -24., 0., 0., 0., 0.], 0.);
        close(&values(&reverse).await?, &values(&forward).await?, 0.);
        let mut current = loss;
        for expected in [-48., 24., -6., 0.] {
            current = jvp_graph(&[&current], &[&x], &[&v], ConstantOutputs::Allow)
                .await?
                .remove(0);
            close(&values(&current).await?, &[expected], tol(to));
        }
        // Exact dyadic steps keep winners fixed and cast values representable.
        let h = 1. / 256.;
        let mut shifted = Vec::new();
        for sign in [-1., 1.] {
            let data: Vec<_> = data.iter().zip(direction).map(|(a, d)| a + sign * h * d).collect();
            let x = make(dtype, &data, &[2, 3], device).await?.with_grad()?;
            shifted.push(values(&grad(&model(&x).await?, &[&x]).await?.remove(0)).await?);
        }
        close(
            &values(&forward).await?,
            &shifted[0]
                .iter()
                .zip(&shifted[1])
                .map(|(a, b)| (b - a) / (2. * h))
                .collect::<Vec<_>>(),
            tol(dtype),
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_cast_policy_and_transform_boundaries() -> Result<()> {
    boundaries(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn boundaries(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, &[1., 2.], &[2], device).await?.with_grad()?;
        let v = creation::ones_like(&x).await?;
        let y = x.max(.., false).await?;
        assert!(
            jvp(&[&y], &[&x], &[&v.contiguous().await?.reshape(&[1, 2])?], REJECT)
                .await
                .is_err()
        );
        for target in [DType::F16, DType::BF16, DType::U32] {
            let cast = x.to_dtype(target).await;
            if dtype == DType::F32 && target == DType::BF16 {
                // The one narrowing tracked cast with a first-order rule.
                assert!(cast?.requires_grad());
            } else {
                assert!(cast.is_err(), "{dtype:?} to {target:?}");
            }
        }
        assert!(!x.eq(&x).await?.requires_grad());
        assert!(!x.argmin(0).await?.requires_grad());
        assert!(!x.argmax(0).await?.requires_grad());
        {
            assert!(
                clumsy_tensor::capture::with_capture(async { jvp_graph(&[&y], &[&x], &[&v], REJECT).await })
                    .await
                    .is_err()
            );
        }
        if !matches!(device, Device::Cpu) {
            let host = v.detach().to_device(&Device::Cpu).await?;
            assert!(matches!(
                jvp(&[&y], &[&x], &[&host], REJECT)
                    .await
                    .unwrap_err()
                    .downcast_ref::<TensorError>(),
                Some(TensorError::BackendMismatch)
            ));
        }
        assert!(
            x.maximum(&x).await?.requires_grad(),
            "failed requests restore recording"
        );
    }
    let narrow = Tensor::from_slice_on(&[F16::from_f32(2.)], &[1], device)
        .await?
        .with_grad()?;
    let widened = narrow.to_dtype(DType::F32).await?;
    close(
        &values(
            backward(&widened, None, BackwardMode::Detached)
                .await?
                .get(&narrow)?
                .unwrap(),
        )
        .await?,
        &[1.],
        0.,
    );
    assert!(matches!(
        backward(&widened, None, BackwardMode::Recorded)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::HigherOrderNotSupported { .. })
    ));
    if wide(device) {
        let mixed = make(DType::F32, &[2.], &[1], device)
            .await?
            .with_grad_dtype(DType::F64)?;
        let y = mixed.to_dtype(DType::F64).await?;
        let seed = make(DType::F64, &[1e-50], &[1], device).await?;
        close(
            &values(
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&mixed)?
                    .unwrap(),
            )
            .await?,
            &[1e-50],
            0.,
        );
        assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
        assert!(
            jvp(&[&y], &[&mixed], &[&creation::ones_like(&mixed).await?], REJECT)
                .await
                .is_err()
        );
        for (from, to) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
            for empty in [false, true] {
                let data = if empty { &[][..] } else { &[2.][..] };
                let shape = [data.len()];
                let x = make(from, data, &shape, device).await?.with_grad()?;
                let y = x.to_dtype(to).await?;
                let seed = make(to, data, &shape, device).await?.with_grad_dtype(from)?;
                backward(&y, Some(&seed), BackwardMode::Detached).await?;
                assert!(matches!(
                    backward(&y, Some(&seed), BackwardMode::Recorded)
                        .await
                        .unwrap_err()
                        .downcast_ref::<TensorError>(),
                    Some(TensorError::UnsupportedGradient { .. })
                ));
            }
        }
    } else {
        for data in [&[][..], &[2.][..]] {
            let x = make(DType::F32, data, &[data.len()], device).await?.with_grad()?;
            assert!(x.to_dtype(DType::F64).await.is_err());
            assert!(x.detach().with_grad_dtype(DType::F64).is_err());
        }
    }
    Ok(())
}
