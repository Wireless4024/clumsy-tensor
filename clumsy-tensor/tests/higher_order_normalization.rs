use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp_graph,
    vjp,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

#[derive(Clone, Copy, Debug)]
enum Rule {
    Softmax,
    Layer,
    Rms,
}
impl Rule {
    async fn apply(self, x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
        match self {
            Self::Softmax => x.softmax(-1).await,
            Self::Layer => layer_norm(x, w, b, eps).await,
            Self::Rms => rms_norm(x, w, eps).await,
        }
    }
    fn inputs<'a>(self, x: &'a Tensor, w: &'a Tensor, b: &'a Tensor) -> Vec<&'a Tensor> {
        match self {
            Self::Softmax => vec![x],
            Self::Layer => vec![x, w, b],
            Self::Rms => vec![x, w],
        }
    }
}
async fn make(dtype: DType, values: &[f64], dims: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|v| *v as f32).collect::<Vec<_>>(), dims, device).await,
        DType::F64 => Tensor::from_slice_on(values, dims, device).await,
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
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "element {i}: {a} != {b}");
    }
}
fn tolerance(dtype: DType) -> f64 {
    if dtype == DType::F32 { 5e-5 } else { 8e-12 }
}
fn rounded(dtype: DType, value: f64) -> f64 {
    if dtype == DType::F32 {
        value as f32 as f64
    } else {
        value
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
async fn parity(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(
        actual.layout().dims().collect::<Vec<_>>(),
        expected.layout().dims().collect::<Vec<_>>()
    );
    let actual_values = values(actual).await?;
    let expected_values = values(expected).await?;
    assert_eq!(actual_values.len(), expected_values.len());
    let native = !matches!(actual.device(), clumsy_tensor::DeviceRef::Cpu);
    for (i, (a, b)) in actual_values.into_iter().zip(expected_values).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "NaN class at {i}: {a}");
        } else if native && b == 0. {
            assert_eq!(a, 0., "zero class at {i}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "VJP bits at {i}: {a} != {b}");
        }
    }
    Ok(())
}
async fn strided(dtype: DType, data: &[f64], rows: usize, cols: usize, device: &Device) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * 2 + 1];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + 2 * i] = v;
    }
    make(dtype, &backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(&[rows, cols], &[cols * 2, 2])?, 1)
}
#[clumsy_compute_macros::test]
async fn family_graph_admission() -> Result<()> {
    let mut failures = Vec::new();
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[0.25, -0.5, 1.25], &[1, 3], &Device::Cpu)
            .await?
            .with_grad()?;
        let w = make(dtype, &[1., 0.75, -0.5], &[3], &Device::Cpu).await?.with_grad()?;
        let b = make(dtype, &[0.1, -0.2, 0.3], &[3], &Device::Cpu).await?.with_grad()?;
        for rule in [Rule::Softmax, Rule::Layer, Rule::Rms] {
            if let Err(error) = backward(&rule.apply(&x, &w, &b, 0.03).await?, None, BackwardMode::Recorded).await {
                failures.push(format!("{rule:?}/{dtype:?}: {error:#}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "missing row graph capability:\n{}",
        failures.join("\n")
    );
    Ok(())
}
async fn first_order_contract(device: &Device, dtype: DType) -> Result<()> {
    let small = if dtype == DType::F32 {
        f32::from_bits(1) as f64
    } else {
        f64::from_bits(1)
    };
    let max = if dtype == DType::F32 { f32::MAX as f64 } else { f64::MAX };
    let xdata = [
        -2.,
        0.25,
        1.5,
        0.,
        -0.,
        0.,
        2.,
        2.,
        2.,
        f64::INFINITY,
        1.,
        2.,
        f64::NEG_INFINITY,
        1.,
        2.,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.,
        1.,
        max,
        1.,
        -max,
        small,
        -small,
        0.,
    ];
    let gdata = [
        0.5,
        -1.,
        2.,
        0.,
        -0.,
        1.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.,
        0.,
        1.,
        -1.,
        0.5,
        -1.,
        2.,
        1.,
        2.,
        3.,
        1.,
        0.,
        -1.,
        1.,
        0.,
        1.,
        small,
        -small,
        0.,
    ];
    let w = make(dtype, &[1.5, -0.75, 2.], &[3], device).await?.with_grad()?;
    let b = make(dtype, &[0.1, -0.2, 0.3], &[3], device).await?.with_grad()?;
    for rows in [2, 9] {
        let x = strided(dtype, &xdata[..rows * 3], rows, 3, device).await?.with_grad()?;
        let seed = strided(dtype, &gdata[..rows * 3], rows, 3, device).await?.with_grad()?;
        for rule in [Rule::Softmax, Rule::Layer, Rule::Rms] {
            for eps in [0.03, 0.25] {
                let y = rule.apply(&x, &w, &b, eps).await?;
                let direct = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                let graph =
                    clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await }).await?;
                for input in rule.inputs(&x, &w, &b) {
                    parity(graph.get(input)?.unwrap(), direct.get(input)?.unwrap()).await?;
                }
                println!(
                    "NORM_PARITY {dtype:?} {rule:?} rows={rows} eps={eps}: strides, actual seed, finite bits and exceptional classes"
                );
            }
        }
    }
    Ok(())
}

// Independent calculus oracle: a projector and powers of the denominator.
// It deliberately does not call the production row recipes or Tensor formulas.
struct NormReference {
    gradient: [Vec<f64>; 3],
    hessian: [Vec<f64>; 3],
    seed: Vec<f64>,
}
#[allow(clippy::too_many_arguments)] // Keep the independent oracle's primal, seed and direction inputs explicit.
fn norm_reference(
    layer: bool,
    x: &[f64],
    w: &[f64],
    g: &[f64],
    v: &[f64],
    z: &[f64],
    bias_v: &[f64],
    eps: f64,
) -> NormReference {
    let n = w.len();
    let count = n as f64;
    let mut result = NormReference {
        gradient: [vec![0.; x.len()], vec![0.; n], vec![0.; n]],
        hessian: [vec![0.; x.len()], vec![0.; n], vec![0.; n]],
        seed: vec![0.; x.len()],
    };
    for row in 0..x.len() / n {
        let at = row * n;
        let xs = &x[at..at + n];
        let vs = &v[at..at + n];
        let gs = &g[at..at + n];
        let mean = if layer { xs.iter().sum::<f64>() / count } else { 0. };
        let vmean = if layer { vs.iter().sum::<f64>() / count } else { 0. };
        let c: Vec<_> = xs.iter().map(|x| x - mean).collect();
        let u: Vec<_> = vs.iter().map(|v| v - vmean).collect();
        let a: Vec<_> = gs.iter().zip(w).map(|(g, w)| g * w).collect();
        let az: Vec<_> = gs.iter().zip(z).map(|(g, z)| g * z).collect();
        let amean = if layer { a.iter().sum::<f64>() / count } else { 0. };
        let zmean = if layer { az.iter().sum::<f64>() / count } else { 0. };
        let r = (dot(&c, &c) / count + eps).sqrt();
        let r3 = r * r * r;
        let r5 = r3 * r * r;
        let s = dot(&c, &a);
        let t = dot(&c, &u);
        let ua = dot(&u, &a);
        let sz = dot(&c, &az);
        for i in 0..n {
            let q = a[i] - amean;
            let jac = u[i] / r - c[i] * t / (count * r3);
            result.gradient[0][at + i] = q / r - c[i] * s / (count * r3);
            result.gradient[1][i] += gs[i] * c[i] / r;
            if layer {
                result.gradient[2][i] += gs[i];
            }
            result.hessian[0][at + i] = -(q * t + u[i] * s + c[i] * ua) / (count * r3)
                + 3. * c[i] * s * t / (count * count * r5)
                + (az[i] - zmean) / r
                - c[i] * sz / (count * r3);
            result.hessian[1][i] += gs[i] * jac;
            result.seed[at + i] = w[i] * jac + z[i] * c[i] / r + if layer { bias_v[i] } else { 0. };
        }
    }
    result
}
async fn normalization_calculus(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2.];
    let weights = [1.5, -0.75, 2.];
    let incoming = [0.5, -1., 2., -0.75, 1.25, -0.5];
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5];
    let wz = [-0.25, 0.5, 1.];
    let bz = [1., 2., -1.];
    let x = make(dtype, &data, &[2, 3], device).await?.with_grad()?;
    let w = make(dtype, &weights, &[3], device).await?.with_grad()?;
    let b = make(dtype, &[0.1, -0.2, 0.3], &[3], device).await?.with_grad()?;
    let g = make(dtype, &incoming, &[2, 3], device).await?.with_grad()?;
    let v = make(dtype, &direction, &[2, 3], device).await?.with_grad()?;
    let z = make(dtype, &wz, &[3], device).await?.with_grad()?;
    let bv = make(dtype, &bz, &[3], device).await?.with_grad()?;
    for rule in [Rule::Layer, Rule::Rms] {
        for eps in [0.03, 0.25] {
            let layer = matches!(rule, Rule::Layer);
            let inputs = rule.inputs(&x, &w, &b);
            let dirs = rule.inputs(&v, &z, &bv);
            let oracle = norm_reference(
                layer,
                &data,
                &weights,
                &incoming,
                &direction,
                &wz,
                &bz,
                rounded(dtype, eps),
            );
            let loss = rule.apply(&x, &w, &b, eps).await?.mul(&g).await?.sum(.., false).await?;
            let first = grad_graph(&loss, &inputs).await?;
            let h = hvp_graph(&loss, &inputs, &dirs).await?;
            for i in 0..inputs.len() {
                close(&values(&first[i]).await?, &oracle.gradient[i], tol);
                close(&values(&h[i]).await?, &oracle.hessian[i], tol);
            }
            let roots = first.iter().zip(dirs.iter().copied()).collect::<Vec<_>>();
            let seed = vjp(&roots, &[&g], ConstantOutputs::Allow).await?;
            close(&values(&seed[0]).await?, &oracle.seed, tol);
            // The recorded HVP retains independent direction leaves.
            let udata = [-0.5, 1., 0.25, 1.5, -0.25, 0.75];
            let uz = [0.75, -0.5, 0.25];
            let ub = [-0.5, 0.25, 1.];
            let ux = make(dtype, &udata, &[2, 3], device).await?;
            let uw = make(dtype, &uz, &[3], device).await?;
            let ubt = make(dtype, &ub, &[3], device).await?;
            let us = rule.inputs(&ux, &uw, &ubt);
            let roots = h.iter().zip(us.iter().copied()).collect::<Vec<_>>();
            let dh = vjp(&roots, &dirs, ConstantOutputs::Allow).await?;
            let other = norm_reference(layer, &data, &weights, &incoming, &udata, &uz, &ub, rounded(dtype, eps));
            for i in 0..dirs.len() {
                close(&values(&dh[i]).await?, &other.hessian[i], tol * 2.);
            }
            let mut left = 0.;
            let mut right = 0.;
            for i in 0..inputs.len() {
                left += dot(&oracle.hessian[i], &values(us[i]).await?);
                right += dot(&other.hessian[i], &values(dirs[i]).await?);
            }
            close(&[left], &[right], tol);
            // Isolate both off-diagonal blocks; a missing block cannot hide in a sum.
            let cross_x = vjp(&[(&first[1], &z)], &[&x], ConstantOutputs::Allow).await?;
            let cross_w = vjp(&[(&first[0], &v)], &[&w], ConstantOutputs::Allow).await?;
            let only_z = norm_reference(
                layer,
                &data,
                &weights,
                &incoming,
                &[0.; 6],
                &wz,
                &[0.; 3],
                rounded(dtype, eps),
            );
            let only_v = norm_reference(
                layer,
                &data,
                &weights,
                &incoming,
                &direction,
                &[0.; 3],
                &[0.; 3],
                rounded(dtype, eps),
            );
            close(&values(&cross_x[0]).await?, &only_z.hessian[0], tol);
            close(&values(&cross_w[0]).await?, &only_v.hessian[1], tol);
            println!(
                "NORM_ANALYTIC {dtype:?} {rule:?} eps={eps}: joint Hessian, both cross blocks, seed and direction history"
            );
        }
    }
    Ok(())
}
fn softmax_reference(x: &[f64], g: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<_> = x.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    let p: Vec<_> = e.iter().map(|e| e / sum).collect();
    let m = dot(&p, g);
    let mu = dot(&p, v);
    let a: Vec<_> = v.iter().map(|v| v - mu).collect();
    let variance = dot(&p, &a.iter().map(|a| a * a).collect::<Vec<_>>());
    let third_moment = dot(&p, &a.iter().map(|a| a * a * a).collect::<Vec<_>>());
    let q: Vec<_> = p.iter().zip(g).map(|(p, g)| p * (g - m)).collect();
    let k = dot(&q, &a);
    let h: Vec<_> = (0..x.len()).map(|i| p[i] * ((g[i] - m) * a[i] - k)).collect();
    let jv: Vec<_> = (0..x.len()).map(|i| p[i] * a[i]).collect();
    let third = (0..x.len())
        .map(|i| p[i] * g[i] * (a[i] * a[i] * a[i] - 3. * a[i] * variance - third_moment))
        .sum();
    (q, h, jv, third)
}
async fn softmax_calculus(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let gdata = [1., 2., -1.];
    let vdata = [1., -2., 0.5];
    let udata = [0.25, 1., -0.5];
    for data in [[0., 0., 0.], [-0.75, 0.25, 1.5]] {
        let x = make(dtype, &data, &[3], device).await?.with_grad()?;
        let g = make(dtype, &gdata, &[3], device).await?.with_grad()?;
        let v = make(dtype, &vdata, &[3], device).await?.with_grad()?;
        let u = make(dtype, &udata, &[3], device).await?;
        let y = x.softmax(-1).await?;
        let first = backward(&y, Some(&g), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        let h = hvp_graph(&y.mul(&g).await?.sum(.., false).await?, &[&x], &[&v]).await?;
        let (q, hv, jv, third) = softmax_reference(&data, &gdata, &vdata);
        close(&values(&first).await?, &q, tol);
        close(&values(&h[0]).await?, &hv, tol);
        close(
            &values(&vjp(&[(&first, &v)], &[&g], ConstantOutputs::Allow).await?[0]).await?,
            &jv,
            tol,
        );
        let hu = softmax_reference(&data, &gdata, &udata).1;
        close(
            &values(&vjp(&[(&h[0], &u)], &[&v], ConstantOutputs::Allow).await?[0]).await?,
            &hu,
            tol,
        );
        let third_gradient = grad(&h[0].mul(&v).await?.sum(.., false).await?, &[&x]).await?;
        close(&[dot(&values(&third_gradient[0]).await?, &vdata)], &[third], tol * 2.);
        close(
            &[values(&first).await?.iter().sum(), values(&h[0]).await?.iter().sum()],
            &[0., 0.],
            tol,
        );
        if data == [0.; 3] {
            let dependent = backward(&y, Some(&x.add(&g.detach()).await?), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            let next = vjp(&[(&dependent, &v)], &[&x], ConstantOutputs::Allow).await?;
            close(
                &values(&next[0]).await?,
                &hv.iter().zip(jv).map(|(h, j)| h + j).collect::<Vec<_>>(),
                tol,
            );
            close(&values(&h[0]).await?, &[13. / 27., -25. / 54., -1. / 54.], tol);
        }
    }
    println!("NORM_SOFTMAX {dtype:?}: independent Hessian, third derivative and seed/direction history");
    Ok(())
}
async fn softmax_taylor(device: &Device, dtype: DType) -> Result<()> {
    use clumsy_tensor::autograd::{
        taylor,
        taylor_graph,
    };
    let x = make(dtype, &[1000., 1000.], &[1, 2], device).await?.with_grad()?;
    let v = make(dtype, &[1., 0.], &[1, 2], device).await?.with_grad()?;
    let zero = make(dtype, &[0.; 2], &[1, 2], device).await?.with_grad()?;
    let coefficients = [&v, &zero, &zero, &zero, &zero];
    let y = x.softmax(-1).await?;
    let expected = [
        [0.5, 0.5],
        [0.25, -0.25],
        [0., 0.],
        [-1. / 48., 1. / 48.],
        [0., 0.],
        [1. / 480., -1. / 480.],
    ];
    let retained = taylor_graph(&[&y], &[&x], &[&coefficients], ConstantOutputs::Reject).await?;
    let plain = taylor(&[&y], &[&x], &[&coefficients], ConstantOutputs::Reject).await?;
    for k in 0..=5 {
        close(&values(&retained[k][0]).await?, &expected[k], tolerance(dtype));
        close(&values(&plain[k][0]).await?, &expected[k], tolerance(dtype));
        assert!(!plain[k][0].requires_grad());
    }
    let selected = retained[2][0].mul(&v.detach()).await?.sum(.., false).await?;
    let history = grad(&selected, &[&x, &zero]).await?;
    close(&values(&history[0]).await?, &[-1. / 16., 1. / 16.], tolerance(dtype));
    close(&values(&history[1]).await?, &[0.25, -0.25], tolerance(dtype));
    Ok(())
}
async fn zero_variance_third(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let w = make(dtype, &[1.5, -0.75, 2.], &[3], device).await?;
    let b = make(dtype, &[0.; 3], &[3], device).await?;
    let g = make(dtype, &[1., -2., 0.5], &[3], device).await?;
    let v = make(dtype, &[1., -2., 1.], &[3], device).await?;
    for rule in [Rule::Layer, Rule::Rms] {
        let data = if matches!(rule, Rule::Layer) { [2.; 3] } else { [0.; 3] };
        let x = make(dtype, &data, &[3], device).await?.with_grad()?;
        let loss = rule
            .apply(&x, &w, &b, 0.25)
            .await?
            .mul(&g)
            .await?
            .sum(.., false)
            .await?;
        let first = grad_graph(&loss, &[&x]).await?;
        let h = hvp_graph(&loss, &[&x], &[&v]).await?;
        assert!(h[0].requires_grad(), "a value-zero Hessian still has history");
        let third = grad(&h[0].mul(&v).await?.sum(.., false).await?, &[&x]).await?;
        close(
            &[
                dot(&values(&first[0]).await?, &[1., -2., 1.]),
                dot(&values(&h[0]).await?, &[1., -2., 1.]),
                dot(&values(&third[0]).await?, &[1., -2., 1.]),
            ],
            &[-1., 0., 24.],
            tol,
        );
    }
    println!("NORM_ZERO_VARIANCE {dtype:?}: directional derivatives [-1, 0, 24]");
    Ok(())
}
async fn shapes_and_isolation(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    for dims in [[0, 3], [2, 0], [0, 0]] {
        for rule in [Rule::Softmax, Rule::Layer, Rule::Rms] {
            let x = make(dtype, &[], &dims, device).await?.with_grad()?;
            let cols = dims[1];
            let w = make(dtype, &vec![1.; cols], &[cols], device).await?.with_grad()?;
            let b = make(dtype, &vec![0.; cols], &[cols], device).await?.with_grad()?;
            let inputs = rule.inputs(&x, &w, &b);
            let first = grad_graph(&rule.apply(&x, &w, &b, 0.25).await?.sum(.., false).await?, &inputs).await?;
            for (value, input) in first.iter().zip(&inputs) {
                assert_eq!(
                    value.layout().dims().collect::<Vec<_>>(),
                    input.layout().dims().collect::<Vec<_>>()
                );
                assert!(values(value).await?.iter().all(|v| *v == 0.));
            }
            let mut ones = Vec::with_capacity(first.len());
            for value in &first {
                ones.push(creation::ones_like(value).await?);
            }
            let roots = first.iter().zip(&ones).collect::<Vec<_>>();
            for value in vjp(&roots, &inputs, ConstantOutputs::Allow).await? {
                assert!(values(&value).await?.iter().all(|v| *v == 0.));
            }
        }
    }
    let x = make(dtype, &[2., -1.], &[2, 1], device).await?.with_grad()?;
    let w = make(dtype, &[1.5], &[1], device).await?.with_grad()?;
    let b = make(dtype, &[0.5], &[1], device).await?.with_grad()?;
    let g = make(dtype, &[0.75, -1.25], &[2, 1], device).await?.with_grad()?;
    let first = backward(&layer_norm(&x, &w, &b, 0.25).await?, Some(&g), BackwardMode::Recorded).await?;
    close(&values(first.get(&x)?.unwrap()).await?, &[0., 0.], tol);
    close(&values(first.get(&w)?.unwrap()).await?, &[0.], tol);
    close(&values(first.get(&b)?.unwrap()).await?, &[-0.5], tol);
    let dg = vjp(
        &[(first.get(&b)?.unwrap(), &creation::ones_like(&b).await?)],
        &[&g],
        ConstantOutputs::Allow,
    )
    .await?;
    close(&values(&dg[0]).await?, &[1., 1.], tol);
    for rule in [Rule::Layer, Rule::Rms] {
        let x = make(dtype, &[0.25, -0.5, 1.25], &[1, 3], device).await?;
        let w = make(dtype, &[f64::NAN; 3], &[3], device).await?.with_grad()?;
        let b = make(dtype, &[0.; 3], &[3], device).await?;
        let seed = make(dtype, &[0.5, -1., 2.], &[1, 3], device).await?.with_grad()?;
        let y = rule.apply(&x, &w, &b, 0.03).await?;
        let first = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
        let got = first.get(&w)?.unwrap();
        assert!(values(got).await?.iter().all(|v| v.is_finite()));
        parity(
            got,
            backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&w)?
                .unwrap(),
        )
        .await?;
        let x = make(dtype, &[2.; 3], &[1, 3], device).await?.with_grad()?;
        let w = make(dtype, &[1.; 3], &[3], device).await?.with_grad()?;
        for eps in [0., -8., f64::INFINITY, f64::NAN] {
            let y = rule.apply(&x, &w, &b, eps).await?;
            let a = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
            let expected = backward(&y, Some(&seed), BackwardMode::Detached).await?;
            for input in [&x, &w] {
                parity(a.get(input)?.unwrap(), expected.get(input)?.unwrap()).await?;
            }
        }
    }
    let invalid = make(dtype, &[f64::NAN; 6], &[2, 3], device).await?;
    let w = make(dtype, &[f64::NAN; 3], &[3], device).await?;
    let b = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
    let seed = make(dtype, &[1., 2., 3., -0.5, 0.25, -1.], &[2, 3], device)
        .await?
        .with_grad()?;
    let first = backward(
        &layer_norm(&invalid, &w, &b, f64::NAN).await?,
        Some(&seed),
        BackwardMode::Recorded,
    )
    .await?;
    close(&values(first.get(&b)?.unwrap()).await?, &[0.5, 2.25, 2.], tol);
    let next = vjp(
        &[(first.get(&b)?.unwrap(), &creation::ones_like(&b).await?)],
        &[&seed],
        ConstantOutputs::Allow,
    )
    .await?;
    close(&values(&next[0]).await?, &[1.; 6], tol);
    println!("NORM_SHAPES {dtype:?}: empty extents, one column, parameter isolation and singular classes");
    Ok(())
}
async fn views_and_broadcast(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let backing = [0.25, -1.5, -0.5, 0.75, 1.25, 2.];
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2.];
    let root = make(dtype, &backing, &[3, 2], device).await?.with_grad()?;
    let x = root.permute(&[1, 0])?;
    let weight = make(dtype, &[1.5], &[], device).await?.with_grad()?;
    let w = weight.broadcast_as(&[3])?;
    let bias = make(dtype, &[0.25], &[], device).await?.with_grad()?;
    let b = bias.broadcast_as(&[3])?;
    let incoming = [0.5, -1., 2., -0.75, 1.25, -0.5];
    let seed = strided(dtype, &incoming, 2, 3, device).await?.with_grad()?;
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5];
    let root_v = make(dtype, &[0.25, 0.75, -0.5, -1., 1.5, 0.5], &[3, 2], device).await?;
    let wv = make(dtype, &[0.5], &[], device).await?;
    let bv = make(dtype, &[-0.25], &[], device).await?;
    for rule in [Rule::Layer, Rule::Rms] {
        let inputs = rule.inputs(&root, &weight, &bias);
        let dirs = rule.inputs(&root_v, &wv, &bv);
        let loss = rule
            .apply(&x, &w, &b, 0.03)
            .await?
            .mul(&seed)
            .await?
            .sum(.., false)
            .await?;
        let first = grad_graph(&loss, &inputs).await?;
        let h = hvp_graph(&loss, &inputs, &dirs).await?;
        let oracle = norm_reference(
            matches!(rule, Rule::Layer),
            &data,
            &[1.5; 3],
            &incoming,
            &direction,
            &[0.5; 3],
            &[-0.25; 3],
            rounded(dtype, 0.03),
        );
        for (got, want) in [(&first, &oracle.gradient), (&h, &oracle.hessian)] {
            let transposed = [want[0][0], want[0][3], want[0][1], want[0][4], want[0][2], want[0][5]];
            close(&values(&got[0]).await?, &transposed, tol);
            close(&values(&got[1]).await?, &[want[1].iter().sum()], tol);
            if matches!(rule, Rule::Layer) {
                close(&values(&got[2]).await?, &[want[2].iter().sum()], tol);
            }
        }
    }
    println!("NORM_VIEWS {dtype:?}: transposed primal, strided seed and scalar broadcast parameters");
    Ok(())
}
macro_rules! host {
    ($name:ident,$body:ident) => {
        #[clumsy_compute_macros::test]
        async fn $name() -> Result<()> {
            for dtype in [DType::F32, DType::F64] {
                $body(&Device::Cpu, dtype).await?;
            }
            Ok(())
        }
    };
}
host!(cpu_first_order_contract, first_order_contract);
host!(cpu_normalization_calculus, normalization_calculus);
host!(cpu_softmax_calculus, softmax_calculus);
host!(cpu_softmax_taylor, softmax_taylor);
host!(cpu_zero_variance_third, zero_variance_third);
host!(cpu_shapes_and_isolation, shapes_and_isolation);
host!(cpu_views_and_broadcast, views_and_broadcast);

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA reduction and arithmetic artifacts"]
async fn cuda_row_derivatives() -> Result<()> {
    let device = Device::cuda(0)?;
    for dtype in [DType::F32, DType::F64] {
        first_order_contract(&device, dtype).await?;
        normalization_calculus(&device, dtype).await?;
        softmax_calculus(&device, dtype).await?;
    }
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP reduction and arithmetic artifacts"]
async fn hip_row_derivatives() -> Result<()> {
    let device = Device::hip(0)?;
    for dtype in [DType::F32, DType::F64] {
        first_order_contract(&device, dtype).await?;
        normalization_calculus(&device, dtype).await?;
        softmax_calculus(&device, dtype).await?;
    }
    Ok(())
}
