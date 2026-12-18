use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad_graph,
    hvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

async fn make(dtype: DType, values: &[f64], dims: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|v| *v as f32).collect::<Vec<_>>(), dims, device).await,
        DType::F64 => Tensor::from_slice_on(values, dims, device).await,
        _ => unreachable!(),
    }
}
#[clumsy_compute_macros::test]
async fn family_graph_admission() -> Result<()> {
    let mut failures = Vec::new();
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[0.25, -0.5, 1.25], &[1, 3], &Device::Cpu)
            .await?
            .with_grad()?;
        let labels = Tensor::from_slice(&[1u32], &[1])?;
        let divided = match dtype {
            DType::F32 => x.div_scalar(3f32).await?,
            DType::F64 => x.div_scalar(3f64).await?,
            _ => unreachable!(),
        };
        for (name, y) in [
            ("UDiv", divided),
            ("class loss", cross_entropy(&x, &labels, -1, Reduction::None).await?),
            ("mean loss", cross_entropy(&x, &labels, -1, Reduction::Mean).await?),
        ] {
            if let Err(error) = backward(&y, None, BackwardMode::Recorded).await {
                failures.push(format!("{name}/{dtype:?}: {error:#}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "missing loss graph capability:\n{}",
        failures.join("\n")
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
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "element {i}: {a} != {b}");
    }
}
fn tolerance(dtype: DType) -> f64 {
    if dtype == DType::F32 { 6e-5 } else { 1e-11 }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
async fn parity(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(
        actual.layout().dims().collect::<Vec<_>>(),
        expected.layout().dims().collect::<Vec<_>>()
    );
    let a = values(actual).await?;
    let b = values(expected).await?;
    assert_eq!(a.len(), b.len());
    let native = !matches!(actual.device(), clumsy_tensor::DeviceRef::Cpu);
    for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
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
async fn strided(dtype: DType, data: &[f64], dims: &[usize], device: &Device) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * 2 + 1];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + 2 * i] = v;
    }
    let mut strides = vec![0; dims.len()];
    let mut stride = 2;
    for (&dim, s) in dims.iter().zip(&mut strides).rev() {
        *s = stride;
        stride *= dim;
    }
    make(dtype, &backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(dims, &strides)?, 1)
}
#[derive(Clone, Copy, Debug)]
enum Label {
    U8,
    U16,
    U32,
    I64,
}
const LABELS: [Label; 4] = [Label::U8, Label::U16, Label::U32, Label::I64];
async fn labels(kind: Label, data: &[i64], dims: &[usize], device: &Device) -> Result<Tensor> {
    macro_rules! run {
        ($ty:ty) => {
            Tensor::from_slice_on(&data.iter().map(|v| *v as $ty).collect::<Vec<_>>(), dims, device).await
        };
    }
    match kind {
        Label::U8 => run!(u8),
        Label::U16 => run!(u16),
        Label::U32 => run!(u32),
        Label::I64 => run!(i64),
    }
}
async fn divide(input: &Tensor, denominator: f64) -> Result<Tensor> {
    match input.dtype() {
        DType::F32 => input.div_scalar(denominator as f32).await,
        DType::F64 => input.div_scalar(denominator).await,
        _ => unreachable!(),
    }
}
async fn first_order_contract(device: &Device, dtype: DType) -> Result<()> {
    let small = if dtype == DType::F32 {
        f32::from_bits(1) as f64
    } else {
        f64::from_bits(1)
    };
    let max = if dtype == DType::F32 { f32::MAX as f64 } else { f64::MAX };
    let data = [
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
    let incoming = [0.75, -1.25, 0., 1., f64::INFINITY, -0., f64::NAN, 1., small];
    let x = strided(dtype, &data, &[9, 3], device).await?.with_grad()?;
    let g = strided(dtype, &incoming, &[9], device).await?.with_grad()?;
    for kind in LABELS {
        let target = labels(kind, &[0, 1, 2, 0, 1, 2, 0, 1, 2], &[9], device).await?;
        let y = cross_entropy(&x, &target, -1, Reduction::None).await?;
        let direct = backward(&y, Some(&g), BackwardMode::Detached).await?;
        let graph = clumsy_tensor::no_grad(async { backward(&y, Some(&g), BackwardMode::Recorded).await }).await?;
        parity(graph.get(&x)?.unwrap(), direct.get(&x)?.unwrap()).await?;
        assert!(graph.get(&x)?.unwrap().requires_grad());
        println!("LOSS_PARITY {dtype:?} {kind:?}: strides, actual seed, finite bits and exceptional classes");
    }
    Ok(())
}
// Independent probability-moment oracle, without production VJP helpers.
struct Row {
    q: Vec<f64>,
    hv: Vec<f64>,
    third: Vec<f64>,
}
fn reference(x: &[f64], target: usize, v: &[f64]) -> Row {
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<_> = x.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    let p: Vec<_> = e.iter().map(|e| e / sum).collect();
    let mean = dot(&p, v);
    let centered: Vec<_> = v.iter().map(|v| v - mean).collect();
    let variance = dot(&p, &centered.iter().map(|v| v * v).collect::<Vec<_>>());
    Row {
        q: p.iter()
            .enumerate()
            .map(|(i, p)| p - if i == target { 1. } else { 0. })
            .collect(),
        hv: p.iter().zip(&centered).map(|(p, v)| p * v).collect(),
        third: p.iter().zip(&centered).map(|(p, v)| p * (v * v - variance)).collect(),
    }
}
async fn row_calculus(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let direction = [1., -2., 1.];
    let other = [0.25, 1., -0.5];
    for data in [[0.; 3], [-0.75, 0.25, 1.5]] {
        for (at, kind) in LABELS.into_iter().enumerate() {
            let target = at % 3;
            let expected = reference(&data, target, &direction);
            let x = make(dtype, &data, &[3], device).await?.with_grad()?;
            let g = make(dtype, &[0.75], &[], device).await?.with_grad()?;
            let v = make(dtype, &direction, &[3], device).await?.with_grad()?;
            let u = make(dtype, &other, &[3], device).await?;
            let y = cross_entropy(
                &x,
                &labels(kind, &[target as i64], &[], device).await?,
                -1,
                Reduction::None,
            )
            .await?;
            let first = backward(&y, Some(&g), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            let h = vjp_graph(&[(&first, &v)], &[&x], ConstantOutputs::Allow)
                .await?
                .remove(0);
            close(
                &values(&first).await?,
                &expected.q.iter().map(|q| 0.75 * q).collect::<Vec<_>>(),
                tol,
            );
            close(
                &values(&h).await?,
                &expected.hv.iter().map(|v| 0.75 * v).collect::<Vec<_>>(),
                tol,
            );
            let third = vjp(&[(&h, &v)], &[&x], ConstantOutputs::Allow).await?;
            close(
                &values(&third[0]).await?,
                &expected.third.iter().map(|v| 0.75 * v).collect::<Vec<_>>(),
                tol * 2.,
            );
            let dh = vjp(&[(&h, &u)], &[&v, &g], ConstantOutputs::Allow).await?;
            let hu = reference(&data, target, &other).hv;
            close(
                &values(&dh[0]).await?,
                &hu.iter().map(|v| 0.75 * v).collect::<Vec<_>>(),
                tol,
            );
            close(&values(&dh[1]).await?, &[dot(&other, &expected.hv)], tol);
            close(
                &[values(&first).await?.iter().sum(), values(&h).await?.iter().sum()],
                &[0., 0.],
                tol,
            );
            if data == [0.; 3] && target == 1 {
                close(
                    &[
                        dot(&values(&first).await?, &direction) / 0.75,
                        dot(&values(&h).await?, &direction) / 0.75,
                        dot(&values(&third[0]).await?, &direction) / 0.75,
                    ],
                    &[2., 2., -2.],
                    tol * 2.,
                );
            }
        }
    }
    println!(
        "LOSS_CALCULUS {dtype:?}: four labels, Hessian, third vector, seed/direction history and [2,2,-2] witness"
    );
    Ok(())
}
async fn seed_history(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let data = [-0.75, 0.25, 1.5];
    let direction = [1., -2., 1.];
    let x = make(dtype, &data, &[3], device).await?.with_grad()?;
    let v = make(dtype, &direction, &[3], device).await?.with_grad()?;
    let target = labels(Label::U32, &[1], &[], device).await?;
    let y = cross_entropy(&x, &target, -1, Reduction::None).await?;
    let expected = reference(&data, 1, &direction);
    for seed in [0.75, 0., f64::NAN, f64::INFINITY] {
        let g = make(dtype, &[seed], &[], device).await?.with_grad()?;
        let first = backward(&y, Some(&g), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        let ds = vjp_graph(&[(&first, &v)], &[&g], ConstantOutputs::Allow)
            .await?
            .remove(0);
        close(&values(&ds).await?, &[dot(&expected.q, &direction)], tol);
        assert!(ds.requires_grad());
        let cross = vjp(
            &[(&ds, &creation::ones_like(&ds).await?)],
            &[&x, &v],
            ConstantOutputs::Allow,
        )
        .await?;
        close(&values(&cross[0]).await?, &expected.hv, tol);
        close(&values(&cross[1]).await?, &expected.q, tol);
    }
    for data in [[0.; 3], data] {
        let x = make(dtype, &data, &[3], device).await?.with_grad()?;
        let g = x
            .sum(.., false)
            .await?
            .add(&make(dtype, &[2.], &[], device).await?)
            .await?;
        let first = backward(
            &cross_entropy(&x, &target, -1, Reduction::None).await?,
            Some(&g),
            BackwardMode::Recorded,
        )
        .await?
        .get(&x)?
        .unwrap()
        .clone();
        let derivative = vjp(&[(&first, &v)], &[&x], ConstantOutputs::Allow).await?;
        let row = reference(&data, 1, &direction);
        let seed = data.iter().sum::<f64>() + 2.;
        let cross = dot(&row.q, &direction);
        close(
            &values(&derivative[0]).await?,
            &row.hv.iter().map(|h| seed * h + cross).collect::<Vec<_>>(),
            tol,
        );
        if data == [0.; 3] {
            close(&values(&derivative[0]).await?, &[8. / 3., 2. / 3., 8. / 3.], tol);
        }
    }
    // A zero-valued input-dependent direction must retain its later chain term.
    let x = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
    let h = hvp_graph(&cross_entropy(&x, &target, -1, Reduction::None).await?, &[&x], &[&x])
        .await?
        .remove(0);
    close(&values(&h).await?, &[0.; 3], tol);
    assert!(h.requires_grad());
    close(
        &values(&vjp(&[(&h, &v)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
        &reference(&[0.; 3], 1, &direction).hv,
        tol,
    );
    println!("LOSS_SEED {dtype:?}: zero/nonfinite seed isolation, recursive cross terms and dependent seed/direction");
    Ok(())
}
struct Model {
    gradient: [Vec<f64>; 3],
    hessian: [Vec<f64>; 3],
    loss: f64,
}
fn model_reference(a: &[f64], w: &[f64], b: &[f64], targets: &[usize], da: &[f64], dw: &[f64], db: &[f64]) -> Model {
    let n = targets.len() as f64;
    let cols = w.len();
    let mut out = Model {
        gradient: [vec![0.; a.len()], vec![0.; cols], vec![0.; cols]],
        hessian: [vec![0.; a.len()], vec![0.; cols], vec![0.; cols]],
        loss: 0.,
    };
    for (row, &target) in targets.iter().enumerate() {
        let z: Vec<_> = (0..cols).map(|j| a[row * cols + j] * w[j] + b[j]).collect();
        let dz: Vec<_> = (0..cols)
            .map(|j| da[row * cols + j] * w[j] + a[row * cols + j] * dw[j] + db[j])
            .collect();
        let reference = reference(&z, target, &dz);
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        out.loss += ((max - z[target]) + z.iter().map(|z| (z - max).exp()).sum::<f64>().ln()) / n;
        for j in 0..cols {
            let k = row * cols + j;
            let q = reference.q[j];
            let dq = reference.hv[j];
            out.gradient[0][k] = q * w[j] / n;
            out.gradient[1][j] += q * a[k] / n;
            out.gradient[2][j] += q / n;
            out.hessian[0][k] = (dq * w[j] + q * dw[j]) / n;
            out.hessian[1][j] += (dq * a[k] + q * da[k]) / n;
            out.hessian[2][j] += dq / n;
        }
    }
    out
}
async fn joint_model(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2., 1., -0.25, -0.75];
    let weights = [1.5, -0.75, 2.];
    let biases = [0.125, -0.25, 0.5];
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5, -0.25, 0.75, 1.];
    let wd = [-0.25, 0.5, 1.];
    let bd = [1., 2., -1.];
    let targets = [0, 2, 1];
    let a = make(dtype, &data, &[3, 3], device).await?.with_grad()?;
    let w = make(dtype, &weights, &[3], device).await?.with_grad()?;
    let b = make(dtype, &biases, &[3], device).await?.with_grad()?;
    let da = make(dtype, &direction, &[3, 3], device).await?.with_grad()?;
    let dw = make(dtype, &wd, &[3], device).await?.with_grad()?;
    let db = make(dtype, &bd, &[3], device).await?.with_grad()?;
    let input = [&a, &w, &b];
    let dirs = [&da, &dw, &db];
    let loss = cross_entropy(
        &a.mul(&w).await?.add(&b).await?,
        &labels(Label::U16, &[0, 2, 1], &[3], device).await?,
        -1,
        Reduction::Mean,
    )
    .await?;
    let expected = model_reference(&data, &weights, &biases, &targets, &direction, &wd, &bd);
    close(&values(&loss).await?, &[expected.loss], tol);
    let first = grad_graph(&loss, &input).await?;
    let h = hvp_graph(&loss, &input, &dirs).await?;
    for i in 0..3 {
        close(&values(&first[i]).await?, &expected.gradient[i], tol);
        close(&values(&h[i]).await?, &expected.hessian[i], tol * 2.);
    }
    let cross_a = vjp(&[(&first[1], &dw)], &[&a], ConstantOutputs::Allow).await?;
    let cross_w = vjp(&[(&first[0], &da)], &[&w], ConstantOutputs::Allow).await?;
    let only_w = model_reference(&data, &weights, &biases, &targets, &[0.; 9], &wd, &[0.; 3]);
    let only_a = model_reference(&data, &weights, &biases, &targets, &direction, &[0.; 3], &[0.; 3]);
    close(&values(&cross_a[0]).await?, &only_w.hessian[0], tol);
    close(&values(&cross_w[0]).await?, &only_a.hessian[1], tol);
    close(
        &[dot(&direction, &only_w.hessian[0])],
        &[dot(&wd, &only_a.hessian[1])],
        tol,
    );
    println!("LOSS_MODEL {dtype:?}: three-row mean, joint parameter Hessian and both input/weight cross blocks");
    Ok(())
}
async fn division_contract(device: &Device, dtype: DType) -> Result<()> {
    let small = if dtype == DType::F32 {
        f32::from_bits(1) as f64
    } else {
        f64::from_bits(1)
    };
    let max = if dtype == DType::F32 { f32::MAX as f64 } else { f64::MAX };
    let data = [1., -2., 0., -0., f64::INFINITY, f64::NEG_INFINITY, f64::NAN, small];
    let incoming = [10., -10., 0., -0., 1., f64::INFINITY, f64::NAN, -small];
    let x = strided(dtype, &data, &[8], device).await?.with_grad()?;
    let seed = strided(dtype, &incoming, &[8], device).await?.with_grad()?;
    for denominator in [
        3.,
        -3.,
        1.,
        -1.,
        0.,
        -0.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        small,
        max,
    ] {
        let y = divide(&x, denominator).await?;
        let direct = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        let graph = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
        parity(graph.get(&x)?.unwrap(), direct.get(&x)?.unwrap()).await?;
        if denominator == 3. && matches!(device, Device::Cpu) {
            let got = values(graph.get(&x)?.unwrap()).await?[0];
            if dtype == DType::F32 {
                assert_eq!((got as f32).to_bits(), (10f32 / 3f32).to_bits());
                assert_ne!((got as f32).to_bits(), (10f32 * (1f32 / 3f32)).to_bits());
            } else {
                assert_eq!(got.to_bits(), (10f64 / 3f64).to_bits());
                assert_ne!(got.to_bits(), (10f64 * (1f64 / 3f64)).to_bits());
            }
        }
    }
    let v = make(dtype, &[1., -2., 3., -4., 5., -6., 7., -8.], &[8], device).await?;
    let first = backward(&divide(&x, 3.).await?, Some(&seed), BackwardMode::Recorded)
        .await?
        .get(&x)?
        .unwrap()
        .clone();
    close(
        &values(&vjp(&[(&first, &v)], &[&seed], ConstantOutputs::Allow).await?[0]).await?,
        &values(&divide(&v, 3.).await?).await?,
        tolerance(dtype),
    );
    let constant = backward(&divide(&x, 3.).await?, None, BackwardMode::Recorded)
        .await?
        .get(&x)?
        .unwrap()
        .clone();
    assert!(!constant.requires_grad());
    let zero = vjp_graph(&[(&constant, &v)], &[&x], ConstantOutputs::Allow)
        .await?
        .remove(0);
    close(&values(&zero).await?, &[0.; 8], 0.);
    close(
        &values(&vjp(&[(&zero, &v)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
        &[0.; 8],
        0.,
    );
    let data = [1.25, -0.5, 2.];
    let direction = [0.5, -1., 0.25];
    let x = make(dtype, &data, &[3], device).await?.with_grad()?;
    let v = make(dtype, &direction, &[3], device).await?;
    let divided = divide(&x, 3.).await?;
    let loss = divided.mul(&divided).await?.mul(&divided).await?.sum(.., false).await?;
    let first = grad_graph(&loss, &[&x]).await?;
    let h = hvp_graph(&loss, &[&x], &[&v]).await?;
    close(
        &values(&first[0]).await?,
        &data.iter().map(|x| x * x / 9.).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    close(
        &values(&h[0]).await?,
        &data
            .iter()
            .zip(direction)
            .map(|(x, v)| 2. * x * v / 9.)
            .collect::<Vec<_>>(),
        tolerance(dtype),
    );
    let third = vjp(&[(&h[0], &v)], &[&x], ConstantOutputs::Allow).await?;
    close(
        &values(&third[0]).await?,
        &direction.iter().map(|v| 2. * v * v / 9.).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    println!(
        "LOSS_UDIV {dtype:?}: full-division bits, 11 divisor cases, independent seed, structural zeros and cubic third"
    );
    Ok(())
}
async fn views_and_broadcast(device: &Device, dtype: DType) -> Result<()> {
    let tol = tolerance(dtype);
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2., 1., -0.25, -0.75, 0.5, 1.5, -1.];
    let incoming = [0.5, -1., 0.75, 1.25];
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5, -0.25, 0.75, 1., 1.5, -0.75, 0.25];
    let transpose = |x: &[f64]| {
        (0..3)
            .flat_map(|j| (0..4).map(move |r| x[r * 3 + j]))
            .collect::<Vec<_>>()
    };
    let root = make(dtype, &transpose(&data), &[3, 2, 2], device).await?.with_grad()?;
    let x = root.permute(&[1, 2, 0])?;
    let seed = strided(dtype, &incoming, &[2, 2], device).await?.with_grad()?;
    let target = labels(Label::I64, &[99, 0, 99, 1, 99, 2, 99, 0, 99], &[9], device)
        .await?
        .view(DynLayout::strided(&[2, 2], &[4, 2])?, 1)?;
    let y = cross_entropy(&x, &target, -1, Reduction::None).await?;
    let first = backward(&y, Some(&seed), BackwardMode::Recorded)
        .await?
        .get(&root)?
        .unwrap()
        .clone();
    parity(
        &first,
        backward(&y, Some(&seed), BackwardMode::Detached)
            .await?
            .get(&root)?
            .unwrap(),
    )
    .await?;
    let v = make(dtype, &transpose(&direction), &[3, 2, 2], device).await?;
    let h = vjp(&[(&first, &v)], &[&root, &seed], ConstantOutputs::Allow).await?;
    let mut q = Vec::new();
    let mut hv = Vec::new();
    let mut ds = Vec::new();
    for r in 0..4 {
        let row = reference(&data[r * 3..r * 3 + 3], [0, 1, 2, 0][r], &direction[r * 3..r * 3 + 3]);
        q.extend(row.q.iter().map(|q| q * incoming[r]));
        hv.extend(row.hv.iter().map(|h| h * incoming[r]));
        ds.push(dot(&row.q, &direction[r * 3..r * 3 + 3]));
    }
    close(&values(&first).await?, &transpose(&q), tol);
    close(&values(&h[0]).await?, &transpose(&hv), tol);
    close(&values(&h[1]).await?, &ds, tol);
    let x = make(dtype, &data[..3], &[1, 3], device).await?.with_grad()?;
    let expanded = x.broadcast_as(&[2, 3])?;
    let seed = make(dtype, &[0.5, 1.25], &[2], device).await?;
    let v = make(dtype, &direction[..3], &[1, 3], device).await?;
    let first = backward(
        &cross_entropy(
            &expanded,
            &labels(Label::U8, &[0, 2], &[2], device).await?,
            -1,
            Reduction::None,
        )
        .await?,
        Some(&seed),
        BackwardMode::Recorded,
    )
    .await?
    .get(&x)?
    .unwrap()
    .clone();
    let a = reference(&data[..3], 0, &direction[..3]);
    let b = reference(&data[..3], 2, &direction[..3]);
    close(
        &values(&first).await?,
        &(0..3).map(|j| 0.5 * a.q[j] + 1.25 * b.q[j]).collect::<Vec<_>>(),
        tol,
    );
    close(
        &values(&vjp(&[(&first, &v)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
        &a.hv.iter().map(|h| 1.75 * h).collect::<Vec<_>>(),
        tol,
    );
    println!(
        "LOSS_VIEWS {dtype:?}: rank-three transposed logits, strided labels/seeds, root adjoints and broadcast accumulation"
    );
    Ok(())
}
async fn shapes_and_validation(device: &Device, dtype: DType) -> Result<()> {
    for dims in [vec![0, 3], vec![0, 0], vec![2, 0, 3]] {
        let x = make(dtype, &[], &dims, device).await?.with_grad()?;
        let target = labels(Label::U32, &[], &dims[..dims.len() - 1], device).await?;
        let rows = cross_entropy(&x, &target, -1, Reduction::None).await?;
        assert_eq!(rows.numel(), 0);
        let mean = cross_entropy(&x, &target, -1, Reduction::Mean).await?;
        assert!(values(&mean).await?[0].is_nan());
        let first = grad_graph(&mean, &[&x]).await?.remove(0);
        let second = vjp_graph(
            &[(&first, &creation::ones_like(&first).await?)],
            &[&x],
            ConstantOutputs::Allow,
        )
        .await?
        .remove(0);
        let third = vjp(
            &[(&second, &creation::ones_like(&second).await?)],
            &[&x],
            ConstantOutputs::Allow,
        )
        .await?
        .remove(0);
        for value in [first, second, third] {
            assert_eq!(value.dtype(), dtype);
            assert_eq!(value.layout().dims().collect::<Vec<_>>(), dims);
            assert!(values(&value).await?.is_empty());
        }
    }
    let x = make(dtype, &[2., -1.], &[2, 1], device).await?.with_grad()?;
    let target = labels(Label::U16, &[0, 0], &[2], device).await?;
    let g = make(dtype, &[0.75, -1.25], &[2], device).await?.with_grad()?;
    let v = creation::ones_like(&x).await?;
    let first = backward(
        &cross_entropy(&x, &target, -1, Reduction::None).await?,
        Some(&g),
        BackwardMode::Recorded,
    )
    .await?
    .get(&x)?
    .unwrap()
    .clone();
    let second = vjp_graph(&[(&first, &v)], &[&x], ConstantOutputs::Allow)
        .await?
        .remove(0);
    let third = vjp(&[(&second, &v)], &[&x], ConstantOutputs::Allow).await?.remove(0);
    for value in [first, second, third] {
        close(&values(&value).await?, &[0.; 2], tolerance(dtype));
    }
    let x = make(dtype, &[0.; 6], &[2, 3], device).await?.with_grad()?;
    for kind in LABELS {
        let error = cross_entropy(&x, &labels(kind, &[0, 3], &[2], device).await?, -1, Reduction::None)
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("row 1"), "{kind:?}: {error:#}");
        // The label dtype's maximum masks its row: zero loss rather than an error.
        let maximum = match kind {
            Label::U8 => u8::MAX as i64,
            Label::U16 => u16::MAX as i64,
            Label::U32 => u32::MAX as i64,
            Label::I64 => i64::MAX,
        };
        let masked = cross_entropy(
            &x,
            &labels(kind, &[0, maximum], &[2], device).await?,
            -1,
            Reduction::None,
        )
        .await?;
        close(&values(&masked).await?, &[3f64.ln(), 0.], tolerance(dtype));
    }
    assert!(
        cross_entropy(
            &x,
            &labels(Label::I64, &[0, -1], &[2], device).await?,
            -1,
            Reduction::None
        )
        .await
        .is_err()
    );
    assert!(
        cross_entropy(&x, &labels(Label::U8, &[0], &[1], device).await?, -1, Reduction::None)
            .await
            .is_err()
    );
    assert!(
        cross_entropy(&x, &make(dtype, &[0., 1.], &[2], device).await?, -1, Reduction::None)
            .await
            .is_err()
    );
    assert!(
        cross_entropy(
            &make(dtype, &[], &[2, 0], device).await?,
            &labels(Label::U8, &[0, 0], &[2], device).await?,
            -1,
            Reduction::None
        )
        .await
        .is_err()
    );
    assert!(
        cross_entropy(
            &make(dtype, &[], &[0], device).await?,
            &labels(Label::U8, &[0], &[], device).await?,
            -1,
            Reduction::None
        )
        .await
        .is_err()
    );
    println!(
        "LOSS_SHAPES {dtype:?}: empty mean/continued gradients, one class, all label validators and rejected shapes"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_seed_admission() -> Result<()> {
    let mut failures = Vec::new();
    for dtype in [DType::F32, DType::F64] {
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        let x = make(dtype, &[1.25, -0.5, 0.75], &[1, 3], &Device::Cpu)
            .await?
            .with_grad()?;
        let seed = make(dtype, &[0.75], &[1], &Device::Cpu).await?.with_grad_dtype(other)?;
        let y = cross_entropy(
            &x,
            &labels(Label::U32, &[1], &[1], &Device::Cpu).await?,
            -1,
            Reduction::None,
        )
        .await?;
        // Terminal backward consumes cotangent values without following their tape.
        parity(
            backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap(),
            backward(&y, Some(&seed.detach()), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap(),
        )
        .await?;
        match clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await }).await {
            Ok(_) => failures.push(format!("{dtype:?} seed with {other:?} cotangent was admitted")),
            Err(error) => assert!(
                error.chain().any(|cause| matches!(
                    cause.downcast_ref::<clumsy_tensor::TensorError>(),
                    Some(clumsy_tensor::TensorError::UnsupportedGradient { .. })
                )),
                "{error:#}"
            ),
        }
    }
    assert!(
        failures.is_empty(),
        "invalid tracked seed admission:\n{}",
        failures.join("\n")
    );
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
host!(cpu_row_calculus, row_calculus);
host!(cpu_seed_history, seed_history);
host!(cpu_joint_model, joint_model);
host!(cpu_division_contract, division_contract);
host!(cpu_views_and_broadcast, views_and_broadcast);
host!(cpu_shapes_and_validation, shapes_and_validation);

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA reduction and arithmetic artifacts"]
async fn cuda_row_derivatives() -> Result<()> {
    let device = Device::cuda(0)?;
    for dtype in [DType::F32, DType::F64] {
        first_order_contract(&device, dtype).await?;
        row_calculus(&device, dtype).await?;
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
        row_calculus(&device, dtype).await?;
    }
    Ok(())
}
