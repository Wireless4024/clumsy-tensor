use clumsy_compute::ops::UMul;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad_graph,
    hvp_graph,
    vjp,
};
use clumsy_tensor::{
    Result,
    Tensor,
};

const X: [[f64; 3]; 2] = [[-0.4, 0.7, 1.1], [0.3, -0.2, 0.6]];
const Y: [f64; 2] = [0.25, -0.4];
const P: [f64; 11] = [0.2, -0.1, 0.35, 0.4, -0.2, 0.15, 0.1, -0.05, 0.6, -0.3, 0.2];
const V: [f64; 11] = [0.03, -0.07, 0.05, -0.02, 0.09, 0.01, -0.04, 0.08, 0.06, -0.05, 0.02];
const W: [f64; 11] = [-0.02, 0.03, -0.04, 0.05, 0.01, -0.06, 0.02, 0.04, -0.03, 0.07, -0.05];

fn parameters(values: &[f64; 11], tracked: bool) -> Result<[Tensor; 4]> {
    let values = [
        Tensor::from_slice(&values[..6], &[3, 2])?,
        Tensor::from_slice(&values[6..8], &[2])?,
        Tensor::from_slice(&values[8..10], &[2, 1])?,
        Tensor::from_slice(&values[10..], &[])?,
    ];
    if tracked {
        let [a, b, c, d] = values;
        Ok([a.with_grad()?, b.with_grad()?, c.with_grad()?, d.with_grad()?])
    } else {
        Ok(values)
    }
}
async fn model(p: &[Tensor; 4]) -> Result<Tensor> {
    let x = Tensor::from_slice(&X.concat(), &[2, 3])?;
    let y = Tensor::from_slice(&Y, &[2, 1])?;
    x.matmul(&p[0], None)
        .await?
        .add(&p[1])
        .await?
        .sqr()
        .await?
        .matmul(&p[2], None)
        .await?
        .add(&p[3])
        .await?
        .sub(&y)
        .await?
        .sqr()
        .await?
        .sum(.., false)
        .await?
        .apply(UMul(0.5f64))
        .await
}
async fn flattened(values: &[Tensor]) -> Result<Vec<f64>> {
    let mut result = Vec::new();
    for value in values {
        result.extend_from_slice(&value.contiguous().await?.as_slice::<f64>()?);
    }
    Ok(result)
}
fn assert_near(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.),
            "coordinate {i}: {a} != {b}"
        );
    }
}
// Independent analytic derivatives of the two-sample polynomial, with no Tensor
// operations, VJP recipes, AD helper or runtime matrix multiplication.
fn reference(p: &[f64; 11], v: &[f64; 11]) -> (f64, [f64; 11], [f64; 11]) {
    let mut loss = 0.;
    let mut gradient = [0.; 11];
    let mut hessian_vector = [0.; 11];
    for (x, y) in X.iter().zip(Y) {
        let mut a = [0.; 2];
        let mut da = [0.; 2];
        for j in 0..2 {
            a[j] = p[6 + j];
            da[j] = v[6 + j];
            for i in 0..3 {
                a[j] += x[i] * p[2 * i + j];
                da[j] += x[i] * v[2 * i + j];
            }
        }
        let mut prediction = p[10];
        let mut change = v[10];
        for j in 0..2 {
            prediction += a[j] * a[j] * p[8 + j];
            change += 2. * a[j] * da[j] * p[8 + j] + a[j] * a[j] * v[8 + j];
        }
        let r = prediction - y;
        loss += 0.5 * r * r;
        gradient[10] += r;
        hessian_vector[10] += change;
        for j in 0..2 {
            gradient[8 + j] += r * a[j] * a[j];
            hessian_vector[8 + j] += change * a[j] * a[j] + 2. * r * a[j] * da[j];
            let g = 2. * r * a[j] * p[8 + j];
            let h = 2. * (change * a[j] * p[8 + j] + r * da[j] * p[8 + j] + r * a[j] * v[8 + j]);
            gradient[6 + j] += g;
            hessian_vector[6 + j] += h;
            for i in 0..3 {
                gradient[2 * i + j] += g * x[i];
                hessian_vector[2 * i + j] += h * x[i];
            }
        }
    }
    (loss, gradient, hessian_vector)
}
fn shifted(p: &[f64; 11], direction: &[f64; 11], step: f64) -> [f64; 11] {
    core::array::from_fn(|i| p[i] + step * direction[i])
}

#[clumsy_compute_macros::test]
async fn small_model_joint_hvp_and_third_contraction_match_independent_references() -> Result<()> {
    let parameters = parameters(&P, true)?;
    let directions = crate::parameters(&V, false)?;
    let other = crate::parameters(&W, false)?;
    let inputs: Vec<_> = parameters.iter().collect();
    let direction_refs: Vec<_> = directions.iter().collect();
    let loss = model(&parameters).await?;
    let (expected_loss, expected_gradient, expected_hvp) = reference(&P, &V);
    assert_near(loss.as_slice::<f64>()?.as_ref(), &[expected_loss], 1e-13);
    let gradient = grad_graph(&loss, &inputs).await?;
    assert_near(&flattened(&gradient).await?, &expected_gradient, 1e-12);
    let h = hvp_graph(&loss, &inputs, &direction_refs).await?;
    let actual_hvp = flattened(&h).await?;
    assert_near(&actual_hvp, &expected_hvp, 1e-12);

    let mut errors = Vec::new();
    for step in [1e-3, 1e-4, 1e-5] {
        let plus = reference(&shifted(&P, &V, step), &V).1;
        let minus = reference(&shifted(&P, &V, -step), &V).1;
        let numeric: Vec<_> = plus.iter().zip(minus).map(|(a, b)| (a - b) / (2. * step)).collect();
        errors.push(
            numeric
                .iter()
                .zip(expected_hvp)
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max),
        );
        assert_near(&actual_hvp, &numeric, 5e-7);
    }
    assert!(
        errors.iter().copied().fold(f64::INFINITY, f64::min) < 1e-8,
        "HVP step bracket: {errors:?}"
    );

    let seeded: Vec<_> = h.iter().zip(other.iter()).collect();
    let third = vjp(&seeded, &inputs, ConstantOutputs::Allow).await?;
    let third = flattened(&third).await?;
    let step = 1e-4;
    let plus = reference(&shifted(&P, &W, step), &V).2;
    let minus = reference(&shifted(&P, &W, -step), &V).2;
    let numeric: Vec<_> = plus.iter().zip(minus).map(|(a, b)| (a - b) / (2. * step)).collect();
    assert!(numeric.iter().any(|value| value.abs() > 1e-8));
    assert_near(&third, &numeric, 2e-8);
    Ok(())
}
