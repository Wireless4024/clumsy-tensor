use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
#[path = "common/unsupported.rs"]
mod unsupported;
use clumsy_compute::ops::{
    Cos,
    Erf,
    Exp,
    Fma,
    Gelu,
    GeluVariant,
    Log,
    NormCdf,
    Policy,
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Sin,
    Sqrt,
    Tanh,
    TanhVariant,
    UPowi,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp,
    jacfwd,
    jacrev,
    jvp,
    jvp_graph,
    vjp,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorError,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;

async fn make(dtype: DType, device: &Device, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(values, shape, device).await,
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
async fn strided(dtype: DType, device: &Device, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    let backing = values.iter().flat_map(|&x| [99., x, 99.]).collect::<Vec<_>>();
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| 3 * s)
        .collect::<Vec<_>>();
    make(dtype, device, &backing, &[backing.len()]).await?.view(
        DynLayout::strided(shape, &strides)?,
        if backing.is_empty() { 0 } else { 1 },
    )
}
fn close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol * b.abs().max(1.),
            "index {i}: {a} != {b}, tolerance {tol}"
        );
    }
}
fn tolerance(dtype: DType) -> f64 {
    if dtype == DType::F64 { 2e-10 } else { 3e-5 }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

async fn model(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    reduction::sum_to_shape(
        &x.matmul(w, None)
            .await?
            .add(b)
            .await?
            .apply(Silu::new(SiluVariant::Accurate))
            .await?
            .sqr()
            .await?,
        &[1, 2],
    )
    .await
}
fn model_reference(x: &[f64], w: &[f64], b: &[f64], dx: &[f64], dw: &[f64], db: &[f64]) -> ([f64; 2], [f64; 2]) {
    let mut y = [0.; 2];
    let mut dy = [0.; 2];
    for row in 0..4 {
        for col in 0..2 {
            let mut z = b[col];
            let mut dz = db[col];
            for k in 0..3 {
                z += x[row * 3 + k] * w[k * 2 + col];
                dz += dx[row * 3 + k] * w[k * 2 + col] + x[row * 3 + k] * dw[k * 2 + col];
            }
            let s = 1. / (1. + (-z).exp());
            let h = z * s;
            y[col] += h * h;
            dy[col] += 2. * h * (s + z * s * (1. - s)) * dz;
        }
    }
    (y, dy)
}
async fn model_case(dtype: DType, device: &Device) -> Result<()> {
    let x0 = (0..12).map(|i| (i as f64 - 5.) / 16.).collect::<Vec<_>>();
    let w0 = [0.5, -0.25, 0.75, 0.125, -0.5, 0.25];
    let b0 = [0.125, -0.25];
    let dx0 = (0..12).map(|i| ((i % 5) as f64 - 2.) / 8.).collect::<Vec<_>>();
    let dw0 = [0.25, 0.125, -0.5, 0.25, 0.5, -0.125];
    let db0 = [0.25, -0.5];
    let x = strided(dtype, device, &x0, &[2, 2, 3]).await?.with_grad()?;
    let w = strided(dtype, device, &w0, &[1, 3, 2]).await?.with_grad()?;
    let b = make(dtype, device, &b0, &[2]).await?.with_grad()?;
    let dx = strided(dtype, device, &dx0, &[2, 2, 3]).await?.with_grad()?;
    let dw = make(dtype, device, &dw0, &[1, 3, 2]).await?.with_grad()?;
    let db = make(dtype, device, &db0, &[2]).await?.with_grad()?;
    let inputs = [&x, &w, &b];
    let directions = [&dx, &dw, &db];
    let y = model(&x, &w, &b).await?;
    let actual = jvp(&[&y], &inputs, &directions, REJECT).await?.remove(0);
    assert!(!actual.requires_grad());
    let recorded = clumsy_tensor::no_grad(async { jvp_graph(&[&y], &inputs, &directions, REJECT).await })
        .await?
        .remove(0);
    assert!(recorded.requires_grad());
    let (expected, derivative) = model_reference(&x0, &w0, &b0, &dx0, &dw0, &db0);
    close(&values(&y).await?, &expected, tolerance(dtype));
    close(&values(&actual).await?, &derivative, tolerance(dtype));
    close(&values(&recorded).await?, &derivative, tolerance(dtype));
    let epsilon = if dtype == DType::F64 { 1e-5 } else { 1e-3 };
    let displaced = async |sign: f64| {
        clumsy_tensor::no_grad(async {
            let scale = make(dtype, device, &[sign * epsilon], &[]).await?;
            model(
                &x.add(&dx.mul(&scale).await?).await?,
                &w.add(&dw.mul(&scale).await?).await?,
                &b.add(&db.mul(&scale).await?).await?,
            )
            .await
        })
        .await
    };
    let plus = values(&displaced(1.).await?).await?;
    let minus = values(&displaced(-1.).await?).await?;
    let finite = plus
        .iter()
        .zip(minus)
        .map(|(a, b)| (a - b) / (2. * epsilon))
        .collect::<Vec<_>>();
    close(
        &values(&actual).await?,
        &finite,
        if dtype == DType::F64 { 1e-8 } else { 4e-4 },
    );
    let seed = make(dtype, device, &[0.75, -1.25], &[1, 2]).await?;
    let reverse = vjp(&[(&y, &seed)], &inputs, REJECT).await?;
    let mut rhs = 0.;
    for (g, v) in reverse.iter().zip(directions) {
        rhs += dot(&values(g).await?, &values(v).await?);
    }
    close(
        &[dot(&values(&actual).await?, &[0.75, -1.25])],
        &[rhs],
        tolerance(dtype),
    );
    let loss = y.sum(.., false).await?;
    let gradient = grad_graph(&loss, &inputs).await?;
    let forward = jvp_graph(&gradient.iter().collect::<Vec<_>>(), &inputs, &directions, ALLOW).await?;
    let reverse = hvp(&loss, &inputs, &directions).await?;
    for (a, b) in forward.iter().zip(&reverse) {
        close(&values(a).await?, &values(b).await?, tolerance(dtype) * 4.);
    }
    close(&values(&x).await?, &x0, 0.);
    close(&values(&w).await?, &w0, 0.);
    close(&values(&dx).await?, &dx0, 0.);
    Ok(())
}

async fn history_case(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[-0.75, 0., 2.], &[3]).await?.with_grad()?;
    let v = make(dtype, device, &[0.5, -1., 0.], &[3]).await?.with_grad()?;
    let y = x.cube().await?;
    let tangent = jvp_graph(&[&y], &[&x], &[&v], REJECT).await?.remove(0);
    close(&values(&tangent).await?, &[0.84375, 0., 0.], 0.);
    let next = vjp(&[(&tangent, &creation::ones_like(&tangent).await?)], &[&x, &v], REJECT).await?;
    close(&values(&next[0]).await?, &[-2.25, 0., 0.], 0.);
    close(&values(&next[1]).await?, &[1.6875, 0., 12.], 0.);
    let dependent = x.sqr().await?;
    let product = jvp_graph(&[&y], &[&x], &[&dependent], REJECT).await?.remove(0);
    close(&values(&product).await?, &[0.94921875, 0., 48.], 0.);
    let total = grad(&product.sum(.., false).await?, &[&x]).await?;
    close(&values(&total[0]).await?, &[-5.0625, 0., 96.], 0.);
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let one = creation::ones_like(&x).await?;
    let mut output = x.sqr().await?.sqr().await?;
    for expected in [32., 48., 48., 24., 0., 0.] {
        output = jvp_graph(&[&output], &[&x], &[&one], ALLOW).await?.remove(0);
        close(&values(&output).await?, &[expected], 0.);
    }
    assert!(!output.requires_grad());
    assert!(jvp(&[&output], &[&x], &[&one], REJECT).await.is_err());
    Ok(())
}

async fn arithmetic_case(dtype: DType, device: &Device) -> Result<()> {
    let a = make(dtype, device, &[2., 3.], &[2, 1]).await?.with_grad()?;
    let b = make(dtype, device, &[4., 5., 8.], &[1, 3]).await?.with_grad()?;
    let da = make(dtype, device, &[0.5, -1.], &[2, 1]).await?;
    let db = make(dtype, device, &[1., -0.5, 2.], &[1, 3]).await?;
    for op in 0..4 {
        for selected in 0..3 {
            let y = match op {
                0 => a.add(&b).await?,
                1 => a.sub(&b).await?,
                2 => a.mul(&b).await?,
                _ => a.div_custom(&b, Policy::Approx).await?,
            };
            let (inputs, directions) = match selected {
                0 => (vec![&a], vec![&da]),
                1 => (vec![&b], vec![&db]),
                _ => (vec![&a, &b], vec![&da, &db]),
            };
            let actual = jvp_graph(&[&y], &inputs, &directions, REJECT).await?.remove(0);
            let mut expected = Vec::new();
            for (x, dx) in [2., 3.].into_iter().zip([0.5, -1.]) {
                for (z, dz) in [4., 5., 8.].into_iter().zip([1., -0.5, 2.]) {
                    let dx = if selected == 1 { 0. } else { dx };
                    let dz = if selected == 0 { 0. } else { dz };
                    expected.push(match op {
                        0 => dx + dz,
                        1 => dx - dz,
                        2 => dx * z + x * dz,
                        _ => dx / z - dz * x / (z * z),
                    });
                }
            }
            close(&values(&actual).await?, &expected, tolerance(dtype));
        }
    }
    let c = make(dtype, device, &[0.25], &[]).await?.with_grad()?;
    let dc = make(dtype, device, &[0.5], &[]).await?;
    let y = clumsy_tensor::operation::invoke(Fma(Policy::Full), &[a.clone(), b.clone(), c.clone()]).await?;
    let actual = jvp_graph(&[&y], &[&a, &b, &c], &[&da, &db, &dc], REJECT)
        .await?
        .remove(0);
    close(&values(&actual).await?, &[4.5, 2., 8.5, -0.5, -6., -1.5], 0.);
    let one = jvp(&[&y], &[&c], &[&dc], REJECT).await?.remove(0);
    close(&values(&one).await?, &[0.5; 6], 0.);
    let mask = Tensor::from_slice_on(&[1u8, 0, 1], &[1, 3], device).await?;
    let frozen = make(dtype, device, &[4.; 6], &[2, 3]).await?;
    let y = mask.where_cond(&a, &frozen).await?;
    let result = jvp(&[&y], &[&a], &[&da], REJECT).await?.remove(0);
    close(&values(&result).await?, &[0.5, 0., 0.5, -1., 0., -1.], 0.);
    Ok(())
}

async fn shapes_case(dtype: DType, device: &Device) -> Result<()> {
    let data = (0..257).map(|i| (i % 7) as f64 / 4.).collect::<Vec<_>>();
    let weights = (0..257).map(|i| (i % 5) as f64 - 2.).collect::<Vec<_>>();
    let x = strided(dtype, device, &data, &[257]).await?.with_grad()?;
    let v = strided(dtype, device, &weights, &[257]).await?.with_grad()?;
    let y = reduction::sum_to_shape(
        &x.contiguous()
            .await?
            .reshape(&[1, 257])?
            .broadcast_as(&[3, 257])?
            .permute(&[1, 0])?
            .copy()
            .await?,
        &[1, 3],
    )
    .await?;
    let outputs = jvp_graph(&[&y, &x, &y], &[&x], &[&v], REJECT).await?;
    close(&values(&outputs[0]).await?, &[weights.iter().sum::<f64>(); 3], 0.);
    close(&values(&outputs[1]).await?, &weights, 0.);
    close(&values(&outputs[2]).await?, &values(&outputs[0]).await?, 0.);
    let z = x.detach().with_grad()?;
    assert!(x.shares_storage(&z));
    assert_ne!(x.id(), z.id());
    let result = jvp(&[&x.mul(&z).await?], &[&z], &[&v], REJECT).await?.remove(0);
    close(
        &values(&result).await?,
        &data.iter().zip(&weights).map(|(a, b)| a * b).collect::<Vec<_>>(),
        0.,
    );
    let bad = make(dtype, device, &[-1.], &[]).await?.with_grad()?;
    let bad_log = bad.apply(Log).await?;
    let structural = jvp_graph(&[&bad_log], &[&x], &[&v], REJECT).await?.remove(0);
    close(&values(&structural).await?, &[0.], 0.);
    assert!(!structural.requires_grad());
    let zero = make(dtype, device, &[0.], &[]).await?.with_grad()?;
    assert!(values(&jvp(&[&bad_log], &[&bad], &[&zero], REJECT).await?[0]).await?[0].is_nan());
    let empty = make(dtype, device, &[], &[0, 3]).await?.with_grad()?;
    let direction = creation::ones_like(&empty).await?;
    let y = empty.sqr().await?;
    let result = jvp_graph(&[&y, &y.sum(.., false).await?], &[&empty], &[&direction], REJECT).await?;
    assert_eq!(result[0].numel(), 0);
    close(&values(&result[1]).await?, &[0.], 0.);
    let left = make(dtype, device, &[], &[2, 0]).await?.with_grad()?;
    let right = make(dtype, device, &[], &[0, 3]).await?.with_grad()?;
    let output = left.matmul(&right, None).await?;
    let a = creation::ones_like(&left).await?;
    let b = creation::ones_like(&right).await?;
    close(
        &values(&jvp(&[&output], &[&left, &right], &[&a, &b], REJECT).await?[0]).await?,
        &[0.; 6],
        0.,
    );
    let rank7 = x.contiguous().await?.reshape(&[1, 1, 1, 1, 1, 1, 257])?.copy().await?;
    close(
        &values(&jvp(&[&rank7], &[&x], &[&v], REJECT).await?[0]).await?,
        &weights,
        0.,
    );
    Ok(())
}

async fn unary_case(dtype: DType, device: &Device) -> Result<()> {
    let x = strided(dtype, device, &[0.25, 0.5, 1.5], &[3]).await?.with_grad()?;
    let v = strided(dtype, device, &[0.5, -1., 2.], &[3]).await?.with_grad()?;
    for kind in 0..13 {
        let apply = async |x: &Tensor| match kind {
            0 => x.apply(Exp).await,
            1 => x.apply(Log).await,
            2 => x.apply(Sqrt(Policy::Approx)).await,
            3 => x.apply(Sin).await,
            4 => x.apply(Cos).await,
            5 => x.apply(Sigmoid::new(SigmoidVariant::Accurate)).await,
            6 => x.apply(Silu::new(SiluVariant::Accurate)).await,
            7 => x.apply(Tanh::new(TanhVariant::Accurate)).await,
            8 => x.apply(Gelu::new(GeluVariant::Tanh)).await,
            9 => x.apply(NormCdf).await,
            10 => x.apply(Erf).await,
            11 => x.apply(UPowi(5)).await,
            _ => x.neg().await,
        };
        let output = apply(&x).await?;
        let direct = jvp(&[&output], &[&x], &[&v], REJECT).await?.remove(0);
        let reverse = vjp(&[(&output, &v)], &[&x], REJECT).await?.remove(0);
        close(&values(&direct).await?, &values(&reverse).await?, tolerance(dtype));
        let graph = jvp_graph(&[&output], &[&x], &[&v], REJECT).await?.remove(0);
        let dependence = grad(&graph.sum(.., false).await?, &[&v]).await?.remove(0);
        let expected = vjp(&[(&output, &creation::ones_like(&output).await?)], &[&x], REJECT)
            .await?
            .remove(0);
        close(&values(&dependence).await?, &values(&expected).await?, tolerance(dtype));
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_model_directional_difference_adjoint_and_hvp() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        model_case(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_direction_history_and_repeated_orders() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        history_case(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_arithmetic_broadcast_fma_and_selection() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        arithmetic_case(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_shapes_aliases_and_structural_zeros() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        shapes_case(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_shared_unary_recipes() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        unary_case(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn validation_and_failure_restore_recording() -> Result<()> {
    let x = make(DType::F64, &Device::Cpu, &[2.], &[]).await?.with_grad()?;
    let v = creation::ones_like(&x).await?;
    let y = x.sqr().await?;
    // A value selected as its own input is an independent variable: its tangent is the direction.
    assert_eq!(values(&jvp(&[&y], &[&y], &[&v], REJECT).await?[0]).await?, [1.]);
    for result in [
        jvp(&[], &[&x], &[&v], REJECT).await,
        jvp(&[&y], &[], &[], REJECT).await,
        jvp(&[&y], &[&x, &x], &[&v, &v], REJECT).await,
        jvp(&[&y], &[&x], &[], REJECT).await,
        jvp(&[&y.detach()], &[&x], &[&v], REJECT).await,
        jvp(&[&y], &[&x], &[&v.to_dtype(DType::F32).await?], REJECT).await,
        jvp(&[&y], &[&x], &[&v.reshape(&[1])?], REJECT).await,
    ] {
        assert!(result.is_err());
    }
    let bad_direction = Tensor::from_slice(&[1f32], &[])?.with_grad_dtype(DType::F64)?;
    let f32 = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    assert!(
        jvp(&[&f32.sqr().await?], &[&f32], &[&bad_direction], REJECT)
            .await
            .is_err()
    );
    let unsupported = unsupported::terminal_only(&x).await?;
    for graph in [false, true] {
        let request = async {
            if graph {
                jvp_graph(&[&unsupported], &[&x], &[&v], ALLOW).await
            } else {
                jvp(&[&unsupported], &[&x], &[&v], ALLOW).await
            }
        };
        let error = clumsy_tensor::no_grad(request).await.unwrap_err();
        assert!(matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::JvpNotSupported { .. })
        ));
        assert!(x.sqr().await?.requires_grad());
    }
    let other = x.detach().with_grad()?;
    assert!(
        jvp(&[&unsupported], &[&other], &[&v], REJECT).await.is_err(),
        "unsupported structural-zero branch must reject"
    );
    let constant = jvp_graph(&[&y.detach()], &[&x], &[&v], ALLOW).await?.remove(0);
    close(&values(&constant).await?, &[0.], 0.);
    {
        assert!(
            clumsy_tensor::capture::with_capture(async { jvp(&[&y], &[&x], &[&v], REJECT).await })
                .await
                .is_err()
        );
    }
    Ok(())
}

#[path = "jvp/custom.rs"]
mod custom;

#[clumsy_compute_macros::test]
async fn nonleaf_inputs_are_independent_variables() -> Result<()> {
    let device = Device::Cpu;
    let dtype = DType::F64;
    let w = make(dtype, &device, &[0.5, -0.25], &[2]).await?.with_grad()?;
    // x has no JVP rule of its own; as a selected input its producer is never visited.
    let x = unsupported::terminal_only(&w).await?;
    let d = make(dtype, &device, &[1., 2.], &[2]).await?;
    let y = x.exp().await?;
    let expected = [0.5f64.exp(), (-0.25f64).exp() * 2.];
    close(
        &values(&jvp(&[&y], &[&x], &[&d], REJECT).await?[0]).await?,
        &expected,
        1e-12,
    );
    assert!(
        jvp(&[&y], &[&w], &[&d], REJECT).await.is_err(),
        "the producer is on the active path from w"
    );
    assert!(
        jvp(&[&y], &[&w, &x], &[&d, &d], REJECT).await.is_err(),
        "x is computed from w"
    );
    // Graph mode keeps x's history, so a later gradient runs through x = w.
    let tangent = jvp_graph(&[&y], &[&x], &[&d], REJECT).await?;
    close(
        &values(&grad(&tangent[0].sum(.., false).await?, &[&w]).await?[0]).await?,
        &expected,
        1e-12,
    );
    // Dense Jacobians of a nonleaf input: diag(exp(x)) by either sweep direction.
    let diagonal = [0.5f64.exp(), 0., 0., (-0.25f64).exp()];
    close(
        &values(&jacfwd(&[&y], &[&x], REJECT).await?[0][0]).await?,
        &diagonal,
        1e-12,
    );
    close(
        &values(&jacrev(&[&y], &[&x], REJECT).await?[0][0]).await?,
        &diagonal,
        1e-12,
    );
    Ok(())
}
