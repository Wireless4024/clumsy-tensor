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
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::{
    DType,
    Device,
    DropoutReplay,
    DynLayout,
    Result,
    Rng,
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
        let x = make(dtype, &[0.25, -0.5, 1.25], &[3], &Device::Cpu)
            .await?
            .with_grad()?;
        for p in [0., 0.3, 1.] {
            let y = DropoutReplay::new(73, 0, 3, p)?.apply(&x).await?;
            if let Err(error) = backward(&y, None, BackwardMode::Recorded).await {
                failures.push(format!("dropout/{dtype:?}/p={p}: {error:#}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "missing dropout graph capability:\n{}",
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
fn metadata(value: &Tensor, reference: &Tensor) {
    assert_eq!(value.dtype(), reference.dtype());
    assert!(value.layout().dims().eq(reference.layout().dims()));
    assert!(value.device().same_device(&reference.device()));
}
async fn parity(actual: &Tensor, expected: &Tensor) -> Result<()> {
    metadata(actual, expected);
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
// The mask oracle uses the qualified integer generator, independently comparing
// word/2^32 with p. Analytic derivatives below do not call production VJP helpers.
fn kept(replay: DropoutReplay, i: usize) -> bool {
    let word = clumsy_compute::rng::block(replay.seed(), replay.stream(), i as u64 / 4)[i % 4];
    word as f64 / 4_294_967_296. >= replay.probability()
}
fn coefficients(dtype: DType, replay: DropoutReplay) -> Vec<f64> {
    let scale = if replay.probability() == 1. {
        0.
    } else {
        1. / (1. - replay.probability())
    };
    let scale = if dtype == DType::F32 {
        scale as f32 as f64
    } else {
        scale
    };
    (0..replay.len())
        .map(|i| if kept(replay, i) { scale } else { 0. })
        .collect()
}
fn reference_replay(dtype: DType, replay: DropoutReplay, input: &[f64]) -> Vec<f64> {
    assert_eq!(input.len(), replay.len());
    let scale = 1. / (1. - replay.probability());
    input
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if !kept(replay, i) {
                0.
            } else if replay.probability() == 0. {
                x
            } else if dtype == DType::F32 {
                ((x as f32) * (scale as f32)) as f64
            } else {
                x * scale
            }
        })
        .collect()
}
async fn replay_contract(device: &Device, dtype: DType) -> Result<()> {
    let small = if dtype == DType::F32 {
        f32::MIN_POSITIVE as f64
    } else {
        f64::MIN_POSITIVE
    };
    let data = [
        -2.,
        0.25,
        f64::NAN,
        0.,
        -0.,
        f64::INFINITY,
        f64::NEG_INFINITY,
        small,
        -small,
        1.,
        -1.,
        0.5,
        2.,
        f64::NAN,
        f64::INFINITY,
        -0.,
        3.,
    ];
    let incoming = [
        f64::NAN,
        1.,
        f64::INFINITY,
        -0.,
        0.,
        -1.,
        f64::NEG_INFINITY,
        small,
        -small,
        2.,
        -2.,
        f64::NAN,
        f64::INFINITY,
        0.5,
        -0.,
        1.25,
        -3.,
    ];
    let x = make(dtype, &data, &[17], device).await?.with_grad()?;
    let seed = make(dtype, &incoming, &[17], device).await?.with_grad()?;
    for p in [0., 0.3, 0.5, 1. - 2f64.powi(-40), 1.] {
        let replay = DropoutReplay::new(0x12345678_9abcdef0, 0xfedcba98_76543210, 17, p)?;
        let y = replay.apply(&x).await?;
        let direct = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        let first = clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        assert!(first.requires_grad());
        parity(&first, direct.get(&x)?.unwrap()).await?;
        let expected = make(dtype, &reference_replay(dtype, replay, &incoming), &[17], device).await?;
        parity(&first, &expected).await?;
        parity(
            &first,
            backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap(),
        )
        .await?;
        let actual = values(&first).await?;
        for (i, value) in actual.into_iter().enumerate() {
            if !kept(replay, i) {
                assert_eq!(value.to_bits(), 0, "discarded +0 at {i}");
            }
        }
        if p == 0. {
            assert_eq!(y.id(), x.id());
            assert!(y.shares_storage(&x));
        }
        if p == 1. {
            assert_eq!(to_le_bytes(&y).await?, vec![0; 17 * dtype.size_in_bytes()]);
        }
    }
    // Even an interior p whose integer threshold is all-drop reserves a stream.
    let rng = Rng::new(73);
    let (all, replay) = rng.dropout(&x, 1. - 2f64.powi(-40)).await?;
    assert_eq!(rng.position(), 1);
    assert_eq!(to_le_bytes(&all).await?, vec![0; 17 * dtype.size_in_bytes()]);
    backward(&all, Some(&seed), BackwardMode::Recorded).await?;
    replay.apply(&seed).await?;
    assert_eq!(rng.position(), 1);
    println!("DROPOUT_REPLAY {dtype:?}: exact owner VJP parity, high words, endpoints and discarded nonfinite +0");
    Ok(())
}
async fn linear_seed_history(device: &Device, dtype: DType) -> Result<()> {
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2., 1., -0.25, -0.75, 0.5, 1.5, -1.];
    let direction = [1., -2., 0.5, 0.25, -0.75, 1.5, 2., -1., 0.75, -0.5, 0.25, 1.];
    let other = [-0.5, 0.25, 1., 2., -1., 0.75, -0.25, 0.5, 1.5, 1., -2., 0.25];
    let x = make(dtype, &data, &[3, 4], device).await?.with_grad()?;
    let v = make(dtype, &direction, &[3, 4], device).await?.with_grad()?;
    let u = make(dtype, &other, &[3, 4], device).await?;
    let rng = Rng::new(0x12345678_9abcdef0);
    let shared = rng.clone();
    let (_, earlier) = shared.dropout(&x.detach(), 0.3).await?;
    let (y, replay) = rng.dropout(&x, 0.3).await?;
    assert_eq!(earlier.stream(), 0);
    assert_eq!(replay.stream(), 1);
    let (_, later) = shared.dropout(&x.detach(), 0.3).await?;
    assert_eq!(later.stream(), 2);
    assert_eq!(rng.position(), 3);
    let saved = replay;
    let c = coefficients(dtype, replay);
    assert!(c.contains(&0.) && c.iter().any(|c| *c != 0.));
    for seed_value in [0.75, 0., f64::NAN, f64::INFINITY] {
        let seed = make(dtype, &[seed_value; 12], &[3, 4], device).await?.with_grad()?;
        let first = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        let mut next = vjp_graph(&[(&first, &v)], &[&seed, &x], ConstantOutputs::Allow).await?;
        let dx = next.pop().unwrap();
        let ds = next.pop().unwrap();
        close(&values(&dx).await?, &[0.; 12], 0.);
        assert!(ds.requires_grad());
        close(
            &values(&ds).await?,
            &(0..12).map(|i| c[i] * direction[i]).collect::<Vec<_>>(),
            tolerance(dtype),
        );
        let again = vjp(&[(&ds, &u)], &[&v, &seed, &x], ConstantOutputs::Allow).await?;
        close(
            &values(&again[0]).await?,
            &(0..12).map(|i| c[i] * other[i]).collect::<Vec<_>>(),
            tolerance(dtype),
        );
        for zero in &again[1..] {
            close(&values(zero).await?, &[0.; 12], 0.);
        }
        assert_eq!(rng.position(), 3);
        assert_eq!(replay, saved);
    }
    let seed = x.mul(&x).await?;
    let first = backward(&y, Some(&seed), BackwardMode::Recorded)
        .await?
        .get(&x)?
        .unwrap()
        .clone();
    close(
        &values(&first).await?,
        &(0..12).map(|i| c[i] * data[i] * data[i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    let second = vjp_graph(&[(&first, &v)], &[&x], ConstantOutputs::Allow)
        .await?
        .remove(0);
    close(
        &values(&second).await?,
        &(0..12).map(|i| 2. * c[i] * data[i] * direction[i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    let third = vjp(&[(&second, &u)], &[&x], ConstantOutputs::Allow).await?.remove(0);
    close(
        &values(&third).await?,
        &(0..12).map(|i| 2. * c[i] * direction[i] * other[i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    parity(&replay.apply(&x).await?, &y).await?;
    assert_eq!(rng.position(), 3);
    assert_eq!(shared.position(), 3);
    println!(
        "DROPOUT_SEED {dtype:?}: recursive independent/nonfinite/dependent seeds, saved stream 1 after advancement to 3"
    );
    Ok(())
}
async fn polynomial_composition(device: &Device, dtype: DType) -> Result<()> {
    let data = [1.25, -0.5, 2., 0.75, -1., 0.25, 1.5];
    let direction = [0.5, -1., 0.25, 1.5, -0.75, 2., -0.25];
    let x = make(dtype, &data, &[7], device).await?.with_grad()?;
    let v = make(dtype, &direction, &[7], device).await?.with_grad()?;
    let rng = Rng::new(73);
    let (y, replay) = rng.dropout(&x, 0.3).await?;
    let c = coefficients(dtype, replay);
    assert!(c.contains(&0.) && c.iter().any(|c| *c != 0.));
    let constant = backward(&y, None, BackwardMode::Recorded)
        .await?
        .get(&x)?
        .unwrap()
        .clone();
    assert!(!constant.requires_grad());
    assert!(vjp(&[(&constant, &v)], &[&x], ConstantOutputs::Reject).await.is_err());
    let zero = vjp_graph(&[(&constant, &v)], &[&x], ConstantOutputs::Allow)
        .await?
        .remove(0);
    close(&values(&zero).await?, &[0.; 7], 0.);
    close(
        &values(&vjp(&[(&zero, &v)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
        &[0.; 7],
        0.,
    );
    let loss = y.mul(&y).await?.mul(&y).await?.sum(.., false).await?;
    let first = grad_graph(&loss, &[&x]).await?.remove(0);
    let h = hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
    let third = vjp_graph(&[(&h, &v)], &[&x], ConstantOutputs::Allow).await?.remove(0);
    close(
        &values(&first).await?,
        &(0..7)
            .map(|i| 3. * c[i].powi(3) * data[i] * data[i])
            .collect::<Vec<_>>(),
        tolerance(dtype),
    );
    close(
        &values(&h).await?,
        &(0..7)
            .map(|i| 6. * c[i].powi(3) * data[i] * direction[i])
            .collect::<Vec<_>>(),
        tolerance(dtype),
    );
    close(
        &values(&third).await?,
        &(0..7)
            .map(|i| 6. * c[i].powi(3) * direction[i] * direction[i])
            .collect::<Vec<_>>(),
        tolerance(dtype),
    );
    close(
        &values(&vjp(&[(&third, &v)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
        &[0.; 7],
        0.,
    );
    // A value-zero HVP must retain an input-dependent direction's next chain term.
    let origin = make(dtype, &[0.; 7], &[7], device).await?.with_grad()?;
    let dropped = replay.apply(&origin).await?;
    let square = dropped.mul(&dropped).await?.sum(.., false).await?;
    let h = hvp_graph(&square, &[&origin], &[&origin]).await?.remove(0);
    close(&values(&h).await?, &[0.; 7], 0.);
    assert!(h.requires_grad());
    let continued = vjp(&[(&h, &v)], &[&origin], ConstantOutputs::Allow).await?.remove(0);
    close(
        &values(&continued).await?,
        &(0..7).map(|i| 2. * c[i] * c[i] * direction[i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    assert_eq!(rng.position(), 1);
    println!(
        "DROPOUT_CALCULUS {dtype:?}: structural zero, cubic Hessian/third/fourth and value-zero direction history"
    );
    Ok(())
}
struct Model {
    gradient: [Vec<f64>; 3],
    hessian: [Vec<f64>; 3],
    loss: f64,
}
#[allow(clippy::too_many_arguments)] // Keep the independent oracle's primal, mask, labels and directions explicit.
fn model_reference(
    a: &[f64],
    w: &[f64],
    b: &[f64],
    c: &[f64],
    targets: &[usize],
    da: &[f64],
    dw: &[f64],
    db: &[f64],
) -> Model {
    let n = targets.len() as f64;
    let cols = w.len();
    let mut out = Model {
        gradient: [vec![0.; a.len()], vec![0.; cols], vec![0.; cols]],
        hessian: [vec![0.; a.len()], vec![0.; cols], vec![0.; cols]],
        loss: 0.,
    };
    for (row, &target) in targets.iter().enumerate() {
        let z: Vec<_> = (0..cols)
            .map(|j| c[row * cols + j] * a[row * cols + j] * w[j] + b[j])
            .collect();
        let dz: Vec<_> = (0..cols)
            .map(|j| c[row * cols + j] * (da[row * cols + j] * w[j] + a[row * cols + j] * dw[j]) + db[j])
            .collect();
        let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<_> = z.iter().map(|z| (z - max).exp()).collect();
        let total: f64 = e.iter().sum();
        let p: Vec<_> = e.iter().map(|e| e / total).collect();
        let mean = dot(&p, &dz);
        out.loss += ((max - z[target]) + total.ln()) / n;
        for j in 0..cols {
            let k = row * cols + j;
            let q = p[j] - if j == target { 1. } else { 0. };
            let dq = p[j] * (dz[j] - mean);
            out.gradient[0][k] = c[k] * q * w[j] / n;
            out.gradient[1][j] += c[k] * q * a[k] / n;
            out.gradient[2][j] += q / n;
            out.hessian[0][k] = c[k] * (dq * w[j] + q * dw[j]) / n;
            out.hessian[1][j] += c[k] * (dq * a[k] + q * da[k]) / n;
            out.hessian[2][j] += dq / n;
        }
    }
    out
}
async fn joint_class_loss(device: &Device, dtype: DType) -> Result<()> {
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2., 1., -0.25, -0.75];
    let weights = [1.5, -0.75, 2.];
    let biases = [0.125, -0.25, 0.5];
    let targets = [0, 2, 1];
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5, -0.25, 0.75, 1.];
    let wd = [-0.25, 0.5, 1.];
    let bd = [1., 2., -1.];
    let a = make(dtype, &data, &[3, 3], device).await?.with_grad()?;
    let w = make(dtype, &weights, &[3], device).await?.with_grad()?;
    let b = make(dtype, &biases, &[3], device).await?.with_grad()?;
    let da = make(dtype, &direction, &[3, 3], device).await?.with_grad()?;
    let dw = make(dtype, &wd, &[3], device).await?.with_grad()?;
    let db = make(dtype, &bd, &[3], device).await?.with_grad()?;
    let input = [&a, &w, &b];
    let dirs = [&da, &dw, &db];
    let rng = Rng::new(73);
    let (dropped, replay) = rng.dropout(&a, 0.3).await?;
    let c = coefficients(dtype, replay);
    assert!(c.contains(&0.) && c.iter().any(|c| *c != 0.));
    let labels = Tensor::from_slice_on(&[0u32, 2, 1], &[3], device).await?;
    let loss = cross_entropy(&dropped.mul(&w).await?.add(&b).await?, &labels, -1, Reduction::Mean).await?;
    let expected = model_reference(&data, &weights, &biases, &c, &targets, &direction, &wd, &bd);
    let first = grad_graph(&loss, &input).await?;
    let h = hvp_graph(&loss, &input, &dirs).await?;
    close(&values(&loss).await?, &[expected.loss], tolerance(dtype));
    for i in 0..3 {
        metadata(&first[i], input[i]);
        metadata(&h[i], input[i]);
        close(&values(&first[i]).await?, &expected.gradient[i], tolerance(dtype));
        close(&values(&h[i]).await?, &expected.hessian[i], tolerance(dtype) * 2.);
    }
    let cross_a = vjp(&[(&first[1], &dw)], &[&a], ConstantOutputs::Allow).await?;
    let cross_w = vjp(&[(&first[0], &da)], &[&w], ConstantOutputs::Allow).await?;
    let only_w = model_reference(&data, &weights, &biases, &c, &targets, &[0.; 9], &wd, &[0.; 3]);
    let only_a = model_reference(&data, &weights, &biases, &c, &targets, &direction, &[0.; 3], &[0.; 3]);
    close(&values(&cross_a[0]).await?, &only_w.hessian[0], tolerance(dtype));
    close(&values(&cross_w[0]).await?, &only_a.hessian[1], tolerance(dtype));
    close(
        &[dot(&direction, &only_w.hessian[0])],
        &[dot(&wd, &only_a.hessian[1])],
        tolerance(dtype),
    );
    // Joint HVP direction history has the same symmetric Hessian action.
    let history = vjp(
        &[(&h[0], &da), (&h[1], &dw), (&h[2], &db)],
        &dirs,
        ConstantOutputs::Allow,
    )
    .await?;
    for i in 0..3 {
        close(&values(&history[i]).await?, &expected.hessian[i], tolerance(dtype) * 2.);
    }
    assert_eq!(rng.position(), 1);
    println!("DROPOUT_MODEL {dtype:?}: three-row mean CE, all joint blocks, both mixed blocks and direction histories");
    Ok(())
}
async fn normalized_loss(device: &Device, dtype: DType) -> Result<()> {
    let x = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
    let weight = make(dtype, &[1.; 3], &[3], device).await?;
    let bias = make(dtype, &[0.; 3], &[3], device).await?;
    let direction = [1., -2., 1.];
    let v = make(dtype, &direction, &[3], device).await?;
    let normalized = clumsy_tensor::operation::normalization::layer_norm(&x, &weight, &bias, 1.).await?;
    let rng = Rng::new(0);
    let (dropped, replay) = rng.dropout(&normalized, 0.5).await?;
    let c = coefficients(dtype, replay);
    assert_eq!(c, [0., 2., 2.]);
    let loss = cross_entropy(
        &dropped,
        &Tensor::from_slice_on(&[1u32], &[], device).await?,
        -1,
        Reduction::None,
    )
    .await?;
    let first = grad_graph(&loss, &[&x]).await?.remove(0);
    let h = hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
    let third = vjp(&[(&h, &v)], &[&x], ConstantOutputs::Allow).await?.remove(0);
    // LN(t*v)=t*v/sqrt(1+2*t^2). CE at zero has uniform probabilities.
    let a: Vec<_> = (0..3).map(|i| c[i] * direction[i]).collect();
    let mean = a.iter().sum::<f64>() / 3.;
    let first_ref = mean - a[1];
    let second_ref = a.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / 3.;
    let third_ref = a.iter().map(|a| (a - mean).powi(3)).sum::<f64>() / 3. - 6. * first_ref;
    close(
        &[first_ref, second_ref, third_ref],
        &[10. / 3., 56. / 9., -700. / 27.],
        1e-14,
    );
    let got = [
        dot(&values(&first).await?, &direction),
        dot(&values(&h).await?, &direction),
        dot(&values(&third).await?, &direction),
    ];
    close(&got, &[first_ref, second_ref, third_ref], tolerance(dtype) * 2.);
    assert_eq!(rng.position(), 1);
    println!("DROPOUT_NORMALIZED {dtype:?}: LayerNorm/dropout/CE directional first, second, third {got:?}");
    Ok(())
}
async fn views_and_empty(device: &Device, dtype: DType) -> Result<()> {
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2., 1., -0.25, -0.75, 0.5, 1.5, -1.];
    let incoming = [0.5, -1., 0.75, 1.25, 2., -0.25, 0.5, 1., -1.5, 0.25, 0.75, -2.];
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5, -0.25, 0.75, 1., 1.5, -0.75, 0.25];
    let root = make(dtype, &data, &[3, 4], device).await?.with_grad()?;
    let x = root.permute(&[1, 0])?;
    let seed_root = make(dtype, &incoming, &[3, 4], device).await?.with_grad()?;
    let seed = seed_root.permute(&[1, 0])?;
    let v = make(dtype, &direction, &[3, 4], device).await?.with_grad()?;
    let rng = Rng::new(73);
    let (y, replay) = rng.dropout(&x, 0.3).await?;
    let c = coefficients(dtype, replay);
    let map = |i: usize| (i % 4) * 3 + i / 4;
    let first = backward(&y, Some(&seed), BackwardMode::Recorded)
        .await?
        .get(&root)?
        .unwrap()
        .clone();
    metadata(&first, &root);
    parity(
        &first,
        backward(&y, Some(&seed), BackwardMode::Detached)
            .await?
            .get(&root)?
            .unwrap(),
    )
    .await?;
    close(
        &values(&first).await?,
        &(0..12).map(|i| c[map(i)] * incoming[i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    let ds = vjp_graph(&[(&first, &v)], &[&seed_root], ConstantOutputs::Allow)
        .await?
        .remove(0);
    close(
        &values(&ds).await?,
        &(0..12).map(|i| c[map(i)] * direction[i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    let third = vjp(
        &[(&ds, &creation::ones_like(&root).await?)],
        &[&v],
        ConstantOutputs::Allow,
    )
    .await?
    .remove(0);
    close(
        &values(&third).await?,
        &(0..12).map(|i| c[map(i)]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    // Projecting a stride-two seed at a nonzero origin must preserve its history.
    let g = make(dtype, &[99., 0.5, 99., -1., 99., 0.75, 99., 1.25, 99.], &[9], device)
        .await?
        .view(DynLayout::strided(&[2, 2], &[4, 2])?, 1)?
        .with_grad()?;
    let z = make(dtype, &[1., 2., 3., 4.], &[2, 2], device).await?.with_grad()?;
    let replay = DropoutReplay::new(73, 9, 4, 0.3)?;
    let c2 = coefficients(dtype, replay);
    let first = backward(&replay.apply(&z).await?, Some(&g), BackwardMode::Recorded)
        .await?
        .get(&z)?
        .unwrap()
        .clone();
    let ds = vjp(
        &[(&first, &creation::ones_like(&z).await?)],
        &[&g],
        ConstantOutputs::Allow,
    )
    .await?
    .remove(0);
    close(&values(&ds).await?, &c2, tolerance(dtype));
    metadata(&ds, &g);
    // Broadcast accumulation needs the squared replay coefficient in the Hessian.
    let a = make(dtype, &[0.5, -1., 1.5], &[3], device).await?.with_grad()?;
    let v = make(dtype, &[0.25, 0.5, -1.], &[3], device).await?.with_grad()?;
    let expanded = a.broadcast_as(&[4, 3])?;
    let (dropped, replay) = rng.dropout(&expanded, 0.5).await?;
    let c = coefficients(dtype, replay);
    let mut sums = [0.; 3];
    for i in 0..12 {
        sums[i % 3] += c[i] * c[i];
    }
    let loss = dropped.mul(&dropped).await?.sum(.., false).await?;
    let first = grad_graph(&loss, &[&a]).await?.remove(0);
    let h = hvp_graph(&loss, &[&a], &[&v]).await?.remove(0);
    close(
        &values(&first).await?,
        &(0..3).map(|i| 2. * sums[i] * [0.5, -1., 1.5][i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    close(
        &values(&h).await?,
        &(0..3).map(|i| 2. * sums[i] * [0.25, 0.5, -1.][i]).collect::<Vec<_>>(),
        tolerance(dtype),
    );
    close(
        &values(&vjp(&[(&h, &creation::ones_like(&a).await?)], &[&v], ConstantOutputs::Allow).await?[0]).await?,
        &sums.map(|s| 2. * s),
        tolerance(dtype),
    );
    assert_eq!(rng.position(), 2);
    let empty_rng = Rng::new(73);
    for dims in [vec![0, 3], vec![2, 0, 3]] {
        for p in [0., 0.3, 1.] {
            let x = make(dtype, &[], &dims, device).await?.with_grad()?;
            let (y, replay) = empty_rng.dropout(&x, p).await?;
            let first = grad_graph(&y.sum(.., false).await?, &[&x]).await?.remove(0);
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
                metadata(&value, &x);
                assert!(values(&value).await?.is_empty());
            }
            assert!(replay.is_empty());
            assert_eq!(empty_rng.position(), 0);
        }
    }
    println!(
        "DROPOUT_VIEWS {dtype:?}: primal/seed permutations, offset seed, broadcast Hessian and empty continuation"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_admission_boundaries() -> Result<()> {
    let device = &Device::Cpu;
    for dtype in [DType::F32, DType::F64] {
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        let mixed = make(dtype, &[1., 2., 3.], &[3], device).await?.with_grad_dtype(other)?;
        let rng = Rng::new(73);
        for p in [0.3, 1.] {
            assert!(rng.dropout(&mixed, p).await.is_err());
            assert_eq!(rng.position(), 0);
        }
        let identity = rng.dropout(&mixed, 0.).await?.0;
        assert_eq!(identity.id(), mixed.id());
        assert!(identity.shares_storage(&mixed));
        let x = make(dtype, &[1., 2., 3.], &[3], device).await?.with_grad()?;
        let seed = make(dtype, &[0.5, -1., 0.75], &[3], device)
            .await?
            .with_grad_dtype(other)?;
        for p in [0.3, 1.] {
            let (y, _) = rng.dropout(&x, p).await?;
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
            let error = clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                .await
                .unwrap_err();
            assert!(
                error.chain().any(|cause| matches!(
                    cause.downcast_ref::<clumsy_tensor::TensorError>(),
                    Some(clumsy_tensor::TensorError::UnsupportedGradient { .. })
                )),
                "{error:#}"
            );
            assert_eq!(rng.position(), 1);
        }
    }
    let seed = make(DType::F32, &[0.5, -1., 0.75], &[3], device).await?.with_grad()?;
    for dtype in [DType::F16, DType::BF16] {
        let x = make(DType::F32, &[1., 2., 3.], &[3], device)
            .await?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        let rng = Rng::new(73);
        for p in [0.3, 1.] {
            let (y, replay) = rng.dropout(&x, p).await?;
            let direct = backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            assert_eq!(direct.dtype(), DType::F32);
            parity(&direct, &replay.apply(&seed.detach()).await?).await?;
            let error = backward(&y, Some(&seed), BackwardMode::Recorded).await.unwrap_err();
            assert!(format!("{error:#}").contains("dropout"));
            assert_eq!(rng.position(), 1);
        }
        let identity = rng.dropout(&x, 0.).await?.0;
        assert_eq!(identity.id(), x.id());
        backward(&identity, Some(&seed), BackwardMode::Recorded).await?;
    }
    println!(
        "DROPOUT_ADMISSION: matching F32/F64 only; mixed seeds rejected, narrow first-order and p=0 identities retained"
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
host!(cpu_replay_contract, replay_contract);
host!(cpu_linear_seed_history, linear_seed_history);
host!(cpu_polynomial_composition, polynomial_composition);
host!(cpu_joint_class_loss, joint_class_loss);
host!(cpu_normalized_loss, normalized_loss);
host!(cpu_views_and_empty, views_and_empty);
