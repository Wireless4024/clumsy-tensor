#[path = "common/unsupported.rs"]
mod unsupported;
use clumsy_compute::ops::UMul;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp,
    hvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::{
    Result,
    Tensor,
    TensorError,
};

fn scalar(value: f64) -> Result<Tensor> {
    Tensor::from_slice(&[value], &[])
}
fn value(tensor: &Tensor) -> Result<f64> {
    Ok(tensor.as_slice::<f64>()?[0])
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11 * expected.abs().max(1.),
        "{actual} != {expected}"
    );
}

#[clumsy_compute_macros::test]
async fn quartic_composes_through_constant_and_zero_derivatives() -> Result<()> {
    let x = scalar(2.)?.with_grad()?;
    let loss = x.sqr().await?.sqr().await?;
    let mut result = grad_graph(&loss, &[&x]).await?.remove(0);
    assert_eq!(value(&result)?, 32.);
    let one = scalar(1.)?;
    for expected in [48., 48., 24., 0., 0.] {
        result = vjp_graph(&[(&result, &one)], &[&x], ConstantOutputs::Allow)
            .await?
            .remove(0);
        assert_eq!(value(&result)?, expected);
    }
    assert!(!result.requires_grad());
    assert!(
        vjp_graph(&[(&result, &one)], &[&x], ConstantOutputs::Reject)
            .await
            .is_err()
    );
    let first = grad(&loss, &[&x]).await?;
    assert_eq!(value(&first[0])?, 32.);
    assert!(!first[0].requires_grad());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn joint_hvp_retains_cross_parameter_blocks_and_direction_graphs() -> Result<()> {
    let a = scalar(2.)?.with_grad()?;
    let b = scalar(3.)?.with_grad()?;
    let u = scalar(5.)?.with_grad()?;
    let w = scalar(-7.)?.with_grad()?;
    let loss = a.mul(&b).await?;
    let h = hvp_graph(&loss, &[&a, &b], &[&u, &w]).await?;
    assert_eq!(value(&h[0])?, -7.);
    assert_eq!(value(&h[1])?, 5.);
    let derivatives = grad_graph(&h[0], &[&u, &w]).await?;
    assert_eq!(value(&derivatives[0])?, 0.);
    assert_eq!(value(&derivatives[1])?, 1.);
    let detached = hvp(&loss, &[&a, &b], &[&u, &w]).await?;
    assert_eq!(value(&detached[0])?, -7.);
    assert_eq!(value(&detached[1])?, 5.);
    assert!(!detached[0].requires_grad() && !detached[1].requires_grad());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hvp_seeds_are_fixed_now_and_differentiable_later() -> Result<()> {
    let x = scalar(2.)?.with_grad()?;
    let direction = scalar(3.)?.with_grad()?;
    let loss = x.cube().await?.apply(UMul(1f64 / 3.)).await?;
    let independent = clumsy_tensor::no_grad(async { hvp_graph(&loss, &[&x], &[&direction]).await }).await?;
    close(value(&independent[0])?, 12.);
    let next = grad_graph(&independent[0], &[&x, &direction]).await?;
    close(value(&next[0])?, 6.);
    close(value(&next[1])?, 4.);
    let dependent = hvp_graph(&loss, &[&x], &[&x]).await?;
    close(value(&dependent[0])?, 8.);
    let total = grad(&dependent[0], &[&x]).await?;
    close(value(&total[0])?, 8.);
    let g = grad_graph(&loss, &[&x]).await?;
    let naive = grad(&g[0].mul(&x).await?, &[&x]).await?;
    close(value(&naive[0])?, 12.);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disconnected_coordinates_and_repeated_roots_have_explicit_semantics() -> Result<()> {
    let x = scalar(2.)?.with_grad()?;
    let z = x.detach().with_grad()?;
    assert!(x.shares_storage(&z));
    assert_ne!(x.id(), z.id());
    let loss = x.sqr().await?;
    let g = grad_graph(&loss, &[&x, &z]).await?;
    assert_eq!(value(&g[0])?, 4.);
    assert_eq!(value(&g[1])?, 0.);
    let direction = scalar(3.)?;
    let unused = scalar(99.)?;
    let h = hvp(&loss, &[&x, &z], &[&direction, &unused]).await?;
    assert_eq!(value(&h[0])?, 6.);
    assert_eq!(value(&h[1])?, 0.);
    let two = scalar(2.)?;
    let three = scalar(3.)?;
    let sum = vjp(&[(&loss, &two), (&loss, &three)], &[&x], ConstantOutputs::Reject).await?;
    assert_eq!(value(&sum[0])?, 20.);
    let constant = scalar(24.)?;
    assert_eq!(
        value(&vjp_graph(&[(&constant, &two)], &[&x], ConstantOutputs::Allow).await?[0])?,
        0.
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn functional_requests_reject_invalid_or_unsupported_domains() -> Result<()> {
    let x = scalar(2.)?.with_grad()?;
    let loss = x.sqr().await?;
    let direction = scalar(1.)?;
    assert!(grad(&loss, &[]).await.is_err());
    assert!(grad(&loss, &[&x, &x]).await.is_err());
    // A value selected as its own input is an independent variable with unit derivative.
    close(value(&grad(&loss, &[&loss]).await?[0])?, 1.);
    assert!(grad(&scalar(24.)?, &[&x]).await.is_err());
    assert!(hvp(&loss, &[&x], &[]).await.is_err());
    assert!(hvp(&loss, &[&x], &[&Tensor::from_slice(&[1f32], &[])?]).await.is_err());
    assert!(hvp(&loss, &[&x], &[&Tensor::from_slice(&[1f64], &[1])?]).await.is_err());
    let vector = Tensor::from_slice(&[1f64, 2.], &[2])?.with_grad()?;
    assert!(grad(&vector.sqr().await?, &[&vector]).await.is_err());
    let unsupported = unsupported::terminal_only(&x).await?;
    assert!(grad(&unsupported, &[&x]).await.is_ok());
    assert!(matches!(
        grad_graph(&unsupported, &[&x])
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::HigherOrderNotSupported { .. })
    ));
    assert!(
        vjp_graph(&[(&unsupported, &direction)], &[&x], ConstantOutputs::Allow)
            .await
            .is_err()
    );
    let constant = scalar(24.)?;
    assert!(
        vjp_graph(
            &[(&constant, &Tensor::from_slice(&[1f64], &[1])?)],
            &[&x],
            ConstantOutputs::Allow
        )
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn functional_seeds_stay_in_the_declared_same_domain_boundary() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let seed = Tensor::from_slice(&[3f32], &[])?.with_grad_dtype(clumsy_tensor::DType::F64)?;
    let loss = x.identity().await?;
    assert!(
        vjp_graph(&[(&loss, &seed)], &[&x], ConstantOutputs::Reject)
            .await
            .is_err()
    );
    assert!(vjp(&[(&loss, &seed)], &[&x], ConstantOutputs::Reject).await.is_err());
    assert!(hvp_graph(&loss, &[&x], &[&seed]).await.is_err());
    assert!(hvp(&loss, &[&x], &[&seed]).await.is_err());
    let constant = Tensor::from_slice(&[24f32], &[])?;
    assert!(
        vjp_graph(&[(&constant, &seed)], &[&x], ConstantOutputs::Allow)
            .await
            .is_err()
    );
    let detached = seed.detach();
    assert_eq!(
        vjp_graph(&[(&loss, &detached)], &[&x], ConstantOutputs::Reject).await?[0].as_slice::<f32>()?,
        [3.]
    );
    assert_eq!(hvp(&loss, &[&x], &[&detached]).await?[0].as_slice::<f32>()?, [0.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn nonleaf_inputs_are_independent_variables() -> Result<()> {
    let w = scalar(1.5)?.with_grad()?;
    let bias = scalar(0.25)?.with_grad()?;
    let x = w.sqr().await?;
    let loss = x.sqr().await?.add(&bias).await?;
    // d loss / d x = 2 x; the unselected leaf bias stays reachable and is simply not returned.
    let dx = grad(&loss, &[&x]).await?;
    close(value(&dx[0])?, 2. * 2.25);
    assert!(!dx[0].requires_grad());
    // Graph mode keeps x's history, so the next derivative runs through x = w^2.
    let dx = grad_graph(&loss, &[&x]).await?;
    close(value(&grad(&dx[0], &[&w]).await?[0])?, 2. * 2. * 1.5);
    let direction = scalar(3.)?;
    close(value(&hvp(&loss, &[&x], &[&direction]).await?[0])?, 2. * 3.);
    assert!(grad(&loss, &[&w, &x]).await.is_err(), "x is computed from w");
    // A producer without a graph rule is not traversed when its output is the selected input.
    let fixed = unsupported::terminal_only(&w).await?;
    let loss = fixed.sqr().await?;
    close(value(&grad_graph(&loss, &[&fixed]).await?[0])?, 3.);
    assert!(
        grad_graph(&loss, &[&w]).await.is_err(),
        "the producer is on the path from w"
    );
    Ok(())
}
