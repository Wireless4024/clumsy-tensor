use clumsy_compute::ops::{
    BinaryBackward,
    BinaryOp,
    Operation,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self as api,
    pointwise::Binary,
};
use clumsy_tensor::{
    Result,
    Tensor,
};
use {
    clumsy_compute::ops::Fma,
    clumsy_tensor::operation::pointwise::Ternary,
};

struct Owned {
    gain: Box<f64>,
}
impl Operation for Owned {
    const KEY: &'static str = "test.owned-product-plus-left";
    const INPUTS: &'static [&'static str] = &["lhs", "rhs"];
}
impl BinaryOp<f64> for Owned {
    type Output = f64;
    fn scalar(&self, a: f64, b: f64) -> f64 {
        (a * b + a) * self.gain.as_ref()
    }
}
impl BinaryBackward<f64> for Owned {
    type InputGrad = f64;
    type OutputGrad = f64;
    fn backward(&self, a: f64, b: f64, _: f64, g: f64) -> (f64, f64) {
        (g * (b + 1.) * self.gain.as_ref(), g * a * self.gain.as_ref())
    }
}
fn op() -> Binary<f64, Owned> {
    Binary::new(Owned { gain: Box::new(1.) })
}

#[clumsy_compute_macros::test]
async fn same_noncopy_scalar_authoring_works_without_a_tape() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], &[3])?;
    let y = Tensor::from_slice(&[2f64], &[])?;
    let z = api::invoke(op(), &[x, y]).await?;
    assert_eq!(z.as_slice::<f64>()?, [3., 6., 9.]);
    assert!(!z.requires_grad());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn binary_and_ternary_compute_rules_use_shared_graph_and_broadcast_adjoints() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], &[3])?.with_grad()?;
    let y = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
    let gradients = backward(
        &api::invoke(op(), &[x.clone(), y.clone()]).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, [3.; 3]);
    assert_eq!(gradients.get(&y)?.unwrap().as_slice::<f64>()?, [6.]);
    let gradients = backward(
        &api::invoke(op(), &[x.clone(), x.clone()]).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, [3., 5., 7.]);
    let x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?.with_grad()?;
    let b = Tensor::from_slice(&[2f64, 3., 4.], &[3])?.with_grad()?;
    let c = Tensor::from_slice(&[0.5f64], &[])?.with_grad()?;
    let seed = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?;
    let gradients = backward(
        &api::invoke(
            Ternary::<f64, _>::new(Fma::default()),
            &[x.clone(), b.clone(), c.clone()],
        )
        .await?,
        Some(&seed),
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(
        gradients.get(&x)?.unwrap().as_slice::<f64>()?,
        [2., 6., 12., 8., 15., 24.]
    );
    assert_eq!(gradients.get(&b)?.unwrap().as_slice::<f64>()?, [17., 29., 45.]);
    assert_eq!(gradients.get(&c)?.unwrap().as_slice::<f64>()?, [21.]);
    let report = api::gradcheck::check(
        || Ternary::<f64, _>::new(Fma::default()),
        &[x, b, c],
        &[seed],
        Default::default(),
    )
    .await?;
    assert_eq!(report.checked_elements, 10);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn checker_reports_wrong_rules_and_enforces_its_budget() -> Result<()> {
    use api::gradcheck::{
        self,
        Options,
    };
    struct Wrong;
    impl Operation for Wrong {
        const KEY: &'static str = "test.wrong-product";
        const INPUTS: &'static [&'static str] = &["lhs", "rhs"];
    }
    impl BinaryOp<f64> for Wrong {
        type Output = f64;
        fn scalar(&self, a: f64, b: f64) -> f64 {
            a * b
        }
    }
    impl BinaryBackward<f64> for Wrong {
        type InputGrad = f64;
        type OutputGrad = f64;
        fn backward(&self, _: f64, _: f64, _: f64, _: f64) -> (f64, f64) {
            (0., 0.)
        }
    }
    let inputs = [
        Tensor::from_slice(&[2f64, 3.], &[2])?,
        Tensor::from_slice(&[4f64], &[])?,
    ];
    let seed = Tensor::from_slice(&[1f64, 2.], &[2])?;
    let error = gradcheck::check(
        || Binary::<f64, _>::new(Wrong),
        &inputs,
        std::array::from_ref(&seed),
        Options::default(),
    )
    .await
    .unwrap_err();
    let text = format!("{error:#}");
    assert!(text.contains("test.wrong-product") && text.contains("lhs") && text.contains("index 0"));
    let calls = std::cell::Cell::new(0);
    assert!(
        gradcheck::check(
            || {
                calls.set(calls.get() + 1);
                op()
            },
            &inputs,
            std::array::from_ref(&seed),
            Options {
                max_elements: 1,
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    let checked =
        clumsy_tensor::no_grad(async { gradcheck::check(op, &inputs, &[seed], Options::default()).await }).await?;
    assert_eq!(checked.checked_elements, 3);
    assert_eq!(inputs[0].as_slice::<f64>()?, [2., 3.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn checker_rejects_a_finite_step_whose_denominator_overflows() -> Result<()> {
    struct Tiny;
    impl Operation for Tiny {
        const KEY: &'static str = "test.tiny-linear";
        const INPUTS: &'static [&'static str] = &["x", "unused"];
    }
    impl BinaryOp<f64> for Tiny {
        type Output = f64;
        fn scalar(&self, x: f64, _: f64) -> f64 {
            x * 1e-308
        }
    }
    impl BinaryBackward<f64> for Tiny {
        type InputGrad = f64;
        type OutputGrad = f64;
        fn backward(&self, _: f64, _: f64, _: f64, _: f64) -> (f64, f64) {
            (0., 0.)
        }
    }
    let x = Tensor::from_slice(&[0f64], &[])?;
    let seed = Tensor::from_slice(&[1f64], &[])?;
    let calls = std::cell::Cell::new(0);
    let result = api::gradcheck::check(
        || {
            calls.set(calls.get() + 1);
            Binary::<f64, _>::new(Tiny)
        },
        &[x.clone(), x],
        &[seed],
        api::gradcheck::Options {
            epsilon: 1e308,
            absolute_tolerance: 0.,
            relative_tolerance: 0.,
            max_elements: 2,
        },
    )
    .await;
    assert!(
        result.is_err(),
        "overflowing denominator must not turn a nonzero derivative into zero and accept the wrong VJP"
    );
    assert_eq!(
        calls.get(),
        0,
        "invalid step must reject before executing the operation"
    );
    Ok(())
}
