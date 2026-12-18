//! Independent small systems and optimizer contracts for matrix-free CPU solves.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        BinaryOp,
        Mul,
    },
};
use clumsy_tensor::optim::{
    OptimizerElement,
    newton_cg::{
        CgConfig,
        CgTermination,
        CurvatureOperator,
        NewtonCgConfig,
        NewtonCgStatus,
        PreparedCurvature,
        conjugate_gradient,
        gauss_newton_step,
        least_squares_loss as reduce_residuals,
        newton_cg_step,
        newton_cg_step_with_curvature,
    },
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd,
};
use std::{
    cell::Cell,
    rc::Rc,
};

trait TestScalar: OptimizerElement {
    fn integer(value: i32) -> Self;
    fn tolerance() -> Self;
    fn cg_tolerance() -> Self;
}
impl TestScalar for f32 {
    fn integer(value: i32) -> Self {
        value as Self
    }
    fn tolerance() -> Self {
        2e-5
    }
    fn cg_tolerance() -> Self {
        1e-5
    }
}
impl TestScalar for f64 {
    fn integer(value: i32) -> Self {
        Self::from(value)
    }
    fn tolerance() -> Self {
        1e-11
    }
    fn cg_tolerance() -> Self {
        1e-12
    }
}
impl<const N: usize> TestScalar for BigDecimal<N>
where
    BigDecimal<N>: OptimizerElement,
{
    fn integer(value: i32) -> Self {
        Self::from(BigInteger::from(value))
    }
    fn tolerance() -> Self {
        Self::from_parts(BigInteger::ONE, Self::max_precision() as i32 - 6)
    }
    fn cg_tolerance() -> Self {
        Self::from_parts(BigInteger::ONE, Self::max_precision() as i32 - 4)
    }
}
fn tensor<T: TestScalar>(values: &[i32], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_slice(&values.iter().copied().map(T::integer).collect::<Vec<_>>(), shape)
}
fn close<T: TestScalar>(actual: T, expected: T) {
    assert!(actual.finite(), "nonfinite scalar {actual:?}");
    let difference = if actual >= expected {
        actual - expected
    } else {
        expected - actual
    };
    assert!(
        difference <= T::tolerance(),
        "{actual:?} != {expected:?}; error {difference:?}"
    );
}
async fn expect<T: TestScalar>(value: &Tensor, expected: &[T]) -> Result<()> {
    assert_eq!(value.dtype(), T::DTYPE);
    assert!(value.device().same_device(&Device::Cpu.as_ref()));
    let dense = value.detach().contiguous().await?;
    let actual = dense.as_slice::<T>()?;
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        close(actual, expected);
    }
    Ok(())
}
fn cg_config<T: TestScalar>() -> CgConfig<T> {
    CgConfig {
        max_iterations: 8,
        relative_tolerance: T::cg_tolerance(),
        absolute_tolerance: T::ZERO,
    }
}
fn newton_config<T: TestScalar>() -> NewtonCgConfig<T> {
    NewtonCgConfig {
        cg: cg_config(),
        damping: T::ZERO,
        gradient_tolerance: T::ZERO,
        ..Default::default()
    }
}

// A=[[4I,I],[I,3I]] is SPD. Its two distinct eigenvalues give a two-step
// exact-arithmetic CG solve regardless of the number of entries per block.
async fn coupled_operator<T: TestScalar>(p: &[Tensor]) -> Result<Vec<Tensor>>
where
    Mul: BinaryOp<T>,
{
    Ok(vec![
        p[0].mul_scalar(T::integer(4)).await?.add(&p[1]).await?,
        p[0].add(&p[1].mul_scalar(T::integer(3)).await?).await?,
    ])
}
async fn coupled_loss<T: TestScalar>(p: &[Tensor], rhs: &[Tensor]) -> Result<Tensor>
where
    Mul: BinaryOp<T>,
{
    let quadratic = p[0]
        .sqr()
        .await?
        .mul_scalar(T::integer(4))
        .await?
        .add(&p[0].mul(&p[1]).await?.mul_scalar(T::integer(2)).await?)
        .await?
        .add(&p[1].sqr().await?.mul_scalar(T::integer(3)).await?)
        .await?;
    let linear = rhs[0].mul(&p[0]).await?.add(&rhs[1].mul(&p[1]).await?).await?;
    quadratic
        .sum(.., false)
        .await?
        .mul_scalar(T::ONE / T::integer(2))
        .await?
        .sub(&linear.sum(.., false).await?)
        .await
}
async fn coupled_quadratic<T: TestScalar>() -> Result<()>
where
    Mul: BinaryOp<T>,
{
    // The RHS is frozen problem data; a raw storage view has no backward rule.
    // Its first block is offset and strided. No decimal input passes through
    // binary floating point, including tolerances and constants.
    let backing = tensor::<T>(&[99, 2, 99, 11], &[4])?;
    let rhs = vec![
        backing.view(DynLayout::strided(&[2], &[2])?, 1)?,
        tensor::<T>(&[-5, 11], &[2])?,
    ];
    let calls = Cell::new(0);
    let solve = conjugate_gradient::<T>(&rhs, &cg_config(), async |direction: &[Tensor]| {
        calls.set(calls.get() + 1);
        coupled_operator::<T>(direction).await
    })
    .await?;
    assert_eq!(solve.report.termination, CgTermination::Converged);
    assert_eq!(solve.report.iterations, 2);
    assert_eq!(calls.get(), 2);
    assert_eq!(solve.solution.len(), 2);
    expect::<T>(&solve.solution[0], &[T::integer(1), T::integer(2)]).await?;
    expect::<T>(&solve.solution[1], &[T::integer(-2), T::integer(3)]).await?;
    assert!(
        solve
            .solution
            .iter()
            .all(|p| !p.requires_grad() && p.layout().dims().eq([2]))
    );
    close(solve.report.initial_residual_norm, T::integer(271).try_sqrt()?);
    assert!(solve.report.residual_norm <= T::cg_tolerance() * solve.report.initial_residual_norm);
    expect::<T>(
        &backing,
        &[T::integer(99), T::integer(2), T::integer(99), T::integer(11)],
    )
    .await?;

    let parameters = vec![
        tensor::<T>(&[0, 0], &[2])?.with_grad()?,
        tensor::<T>(&[0, 0], &[2])?.with_grad()?,
    ];
    let objective_calls = Cell::new(0);
    let step = newton_cg_step::<T>(&parameters, &newton_config(), async |p: &[Tensor]| {
        objective_calls.set(objective_calls.get() + 1);
        coupled_loss::<T>(p, &rhs).await
    })
    .await?;
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(step.report.objective_evaluations, 2);
    assert_eq!(objective_calls.get(), 2);
    assert_eq!(step.report.cg.as_ref().unwrap().iterations, 2);
    assert!(!step.report.used_gradient_fallback);
    assert_eq!(step.report.backtracks, 0);
    close(step.report.step_size, T::ONE);
    close(step.report.loss_before, T::ZERO);
    close(step.report.loss_after, T::integer(-67) / T::integer(2));
    close(step.report.gradient_norm, T::integer(271).try_sqrt()?);
    expect::<T>(&step.parameters[0], &[T::integer(1), T::integer(2)]).await?;
    expect::<T>(&step.parameters[1], &[T::integer(-2), T::integer(3)]).await?;
    expect::<T>(&step.gradients[0], &[T::integer(-2), T::integer(-11)]).await?;
    expect::<T>(&step.gradients[1], &[T::integer(5), T::integer(-11)]).await?;
    assert!(
        step.parameters
            .iter()
            .chain(&step.gradients)
            .all(|p| !p.requires_grad())
    );

    // The public extension also accepts a plain asynchronous closure. Keep
    // typed arithmetic and the same known solution for all four scalar types.
    let preparations = Cell::new(0);
    let custom = newton_cg_step_with_curvature::<T, _>(
        &parameters,
        &newton_config(),
        async |p: &[Tensor]| coupled_loss::<T>(p, &rhs).await,
        async |p: &[Tensor], loss: &Tensor| {
            preparations.set(preparations.get() + 1);
            Ok(PreparedCurvature {
                gradients: autograd::grad(loss, &p.iter().collect::<Vec<_>>()).await?,
                operator: async |direction: &[Tensor]| coupled_operator::<T>(direction).await,
            })
        },
    )
    .await?;
    assert_eq!(preparations.get(), 1);
    assert_eq!(custom.report.status, NewtonCgStatus::Accepted);
    assert_eq!(custom.report.objective_evaluations, 2);
    assert_eq!(custom.report.cg.as_ref().unwrap().iterations, 2);
    close(custom.report.loss_after, T::integer(-67) / T::integer(2));
    expect::<T>(&custom.parameters[0], &[T::integer(1), T::integer(2)]).await?;
    expect::<T>(&custom.parameters[1], &[T::integer(-2), T::integer(3)]).await?;
    for parameter in &parameters {
        assert!(parameter.requires_grad());
        expect::<T>(parameter, &[T::ZERO, T::ZERO]).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_f32_coupled_quadratic() -> Result<()> {
    coupled_quadratic::<f32>().await
}
#[clumsy_compute_macros::test]
async fn cpu_f64_coupled_quadratic() -> Result<()> {
    coupled_quadratic::<f64>().await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal128_coupled_quadratic() -> Result<()> {
    coupled_quadratic::<BigDecimal<3>>().await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal512_coupled_quadratic() -> Result<()> {
    coupled_quadratic::<BigDecimal<15>>().await
}

#[clumsy_compute_macros::test]
async fn cg_stopping_and_operator_contracts() -> Result<()> {
    let zero = vec![tensor::<f64>(&[0, 0], &[2])?];
    let calls = Cell::new(0);
    let result = conjugate_gradient::<f64>(&zero, &cg_config(), async |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        Ok(p.to_vec())
    })
    .await?;
    assert_eq!(calls.get(), 0);
    assert_eq!(result.report.iterations, 0);
    assert_eq!(result.report.termination, CgTermination::Converged);
    assert_eq!(result.report.residual_norm, 0.);
    expect::<f64>(&result.solution[0], &[0., 0.]).await?;

    let rhs = vec![tensor::<f64>(&[2, 11], &[2])?, tensor::<f64>(&[-5, 11], &[2])?];
    let one_iteration = CgConfig {
        max_iterations: 1,
        ..cg_config::<f64>()
    };
    let limited = conjugate_gradient(&rhs, &one_iteration, coupled_operator::<f64>).await?;
    assert_eq!(limited.report.termination, CgTermination::IterationLimit);
    assert_eq!(limited.report.iterations, 1);
    assert!(limited.report.residual_norm > 1e-12);

    for invalid in [
        CgConfig {
            max_iterations: 0,
            ..cg_config::<f64>()
        },
        CgConfig {
            relative_tolerance: f64::NAN,
            ..cg_config::<f64>()
        },
        CgConfig {
            absolute_tolerance: -1.,
            ..cg_config::<f64>()
        },
    ] {
        assert!(
            conjugate_gradient::<f64>(&rhs, &invalid, async |p: &[Tensor]| {
                calls.set(calls.get() + 1);
                Ok(p.to_vec())
            })
            .await
            .is_err()
        );
    }
    assert_eq!(calls.get(), 0, "invalid configuration must not invoke the operator");
    let nonfinite = vec![Tensor::from_slice(&[f64::NAN], &[1])?];
    assert!(
        conjugate_gradient::<f64>(&nonfinite, &cg_config(), async |p: &[Tensor]| {
            calls.set(calls.get() + 1);
            Ok(p.to_vec())
        })
        .await
        .is_err()
    );
    let wrong_dtype = vec![Tensor::from_slice(&[1f32], &[1])?];
    assert!(
        conjugate_gradient::<f64>(&wrong_dtype, &cg_config(), async |p: &[Tensor]| {
            calls.set(calls.get() + 1);
            Ok(p.to_vec())
        })
        .await
        .is_err()
    );
    assert_eq!(calls.get(), 0, "invalid RHS must not invoke the operator");

    // The value is representable, but its unscaled squared norm is not. A
    // future scaled solver may solve it; current range rejection is also valid.
    // Returning a successful zero solution would be false convergence.
    let tiny = vec![f64_scalar(1e-200)?];
    if let Ok(result) = conjugate_gradient::<f64>(&tiny, &cg_config(), async |p: &[Tensor]| Ok(p.to_vec())).await {
        assert_eq!(result.report.termination, CgTermination::Converged);
        let solution = result.solution[0].as_slice::<f64>()?[0];
        assert!((solution / 1e-200 - 1.).abs() < 1e-12, "tiny nonzero RHS was lost");
    }
    let huge = vec![f64_scalar(1e200)?];
    assert!(
        conjugate_gradient::<f64>(&huge, &cg_config(), async |p: &[Tensor]| Ok(p.to_vec()))
            .await
            .is_err()
    );

    let rhs = vec![tensor::<f64>(&[1, 2], &[2])?];
    for malformed in [
        vec![],
        vec![tensor::<f64>(&[1], &[1])?],
        vec![tensor::<f32>(&[1, 2], &[2])?],
        vec![Tensor::from_slice(&[f64::INFINITY, 1.], &[2])?],
    ] {
        assert!(
            conjugate_gradient::<f64>(&rhs, &cg_config(), async |_: &[Tensor]| Ok(malformed.clone()))
                .await
                .is_err()
        );
    }
    let failure = conjugate_gradient::<f64>(&rhs, &cg_config(), async |_: &[Tensor]| {
        Err(anyhow::anyhow!("operator failure witness"))
    })
    .await
    .expect_err("operator errors must propagate");
    assert!(format!("{failure:#}").contains("operator failure witness"));
    Ok(())
}

fn f64_scalar(value: f64) -> Result<Tensor> {
    Tensor::from_slice(&[value], &[])
}
async fn half_square(p: &[Tensor]) -> Result<Tensor> {
    p[0].sqr().await?.mul_scalar(0.5f64).await
}
async fn double_well(p: &[Tensor]) -> Result<Tensor> {
    let square = p[0].sqr().await?;
    square
        .sqr()
        .await?
        .mul_scalar(0.25f64)
        .await?
        .sub(&square.mul_scalar(0.5f64).await?)
        .await
}
#[clumsy_compute_macros::test]
async fn newton_curvature_and_constant_gradient() -> Result<()> {
    // f=x^4/4-x^2/2 has g=-3/8 and H=-1/4 at x=1/2. Steepest descent
    // therefore moves to 7/8 at alpha=1 when the CG solve detects curvature.
    let step = newton_cg_step::<f64>(&[f64_scalar(0.5)?], &newton_config(), double_well).await?;
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(
        step.report.cg.as_ref().unwrap().termination,
        CgTermination::NonPositiveCurvature
    );
    assert!(step.report.used_gradient_fallback);
    expect::<f64>(&step.parameters[0], &[0.875]).await?;
    assert!(step.report.loss_after < step.report.loss_before);

    // A constant gradient has no recorded producer. Its structural-zero HVP
    // must reach the same curvature fallback without rejecting the JVP.
    let linear = newton_cg_step::<f64>(&[f64_scalar(1.)?], &newton_config(), async |p: &[Tensor]| {
        p[0].mul_scalar(2f64).await
    })
    .await?;
    assert_eq!(linear.report.status, NewtonCgStatus::Accepted);
    assert!(linear.report.used_gradient_fallback);
    assert_eq!(
        linear.report.cg.as_ref().unwrap().termination,
        CgTermination::NonPositiveCurvature
    );
    expect::<f64>(&linear.parameters[0], &[-1.]).await?;
    assert_eq!(linear.report.objective_evaluations, 2);

    let stationary = newton_cg_step::<f64>(&[f64_scalar(0.)?], &newton_config(), half_square).await?;
    assert_eq!(stationary.report.status, NewtonCgStatus::GradientConverged);
    assert!(stationary.report.cg.is_none());
    assert_eq!(stationary.report.objective_evaluations, 1);
    expect::<f64>(&stationary.parameters[0], &[0.]).await?;
    if let Ok(tiny) = newton_cg_step::<f64>(&[f64_scalar(1.)?], &newton_config(), async |p: &[Tensor]| {
        p[0].mul_scalar(1e-200f64).await
    })
    .await
    {
        assert!(tiny.report.gradient_norm > 0.);
        assert_ne!(
            tiny.report.status,
            NewtonCgStatus::GradientConverged,
            "nonzero tiny gradient was lost"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn newton_backtracking_and_original_history() -> Result<()> {
    let root = f64_scalar(1.)?.with_grad()?;
    let input = root.sqr().await?;
    let retained = input.cube().await?;
    let config = NewtonCgConfig {
        initial_step: 4.,
        max_backtracks: 0,
        ..newton_config::<f64>()
    };
    let calls = Cell::new(0);
    let failed = newton_cg_step(std::slice::from_ref(&input), &config, async |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        half_square(p).await
    })
    .await?;
    assert_eq!(failed.report.status, NewtonCgStatus::LineSearchFailed);
    assert_eq!(failed.report.objective_evaluations, 2);
    assert_eq!(calls.get(), 2);
    assert_eq!(failed.report.backtracks, 0);
    assert_eq!(failed.report.step_size, 0.);
    assert_eq!(failed.report.loss_before, 0.5);
    assert_eq!(failed.report.loss_after, 0.5);
    expect::<f64>(&failed.parameters[0], &[1.]).await?;

    let config = NewtonCgConfig {
        max_backtracks: 3,
        ..config
    };
    let accepted = newton_cg_step(std::slice::from_ref(&input), &config, half_square).await?;
    assert_eq!(accepted.report.status, NewtonCgStatus::Accepted);
    assert_eq!(accepted.report.backtracks, 2);
    assert_eq!(accepted.report.objective_evaluations, 4);
    assert_eq!(accepted.report.step_size, 1.);
    expect::<f64>(&accepted.parameters[0], &[0.]).await?;

    // Explicit application errors are not converted to failed numerical trials.
    calls.set(0);
    let failure = newton_cg_step(
        std::slice::from_ref(&input),
        &newton_config::<f64>(),
        async |p: &[Tensor]| {
            calls.set(calls.get() + 1);
            if calls.get() == 2 {
                anyhow::bail!("trial failure witness");
            }
            half_square(p).await
        },
    )
    .await
    .expect_err("trial errors must propagate");
    assert!(format!("{failure:#}").contains("trial failure witness"));
    assert_eq!(calls.get(), 2);
    let invalid = NewtonCgConfig {
        damping: -1.,
        ..newton_config::<f64>()
    };
    calls.set(0);
    assert!(
        newton_cg_step(std::slice::from_ref(&input), &invalid, async |p: &[Tensor]| {
            calls.set(calls.get() + 1);
            half_square(p).await
        })
        .await
        .is_err()
    );
    assert_eq!(calls.get(), 0);
    assert!(
        newton_cg_step(
            &[tensor::<f64>(&[1, 2], &[2])?],
            &newton_config::<f64>(),
            async |p: &[Tensor]| Ok(p[0].clone())
        )
        .await
        .is_err(),
        "objective must be scalar"
    );

    // Neither accepted nor failed proposals mutate or replace the caller's
    // original nonleaf history. This later derivative must still reach root.
    assert!(root.requires_grad() && input.requires_grad() && retained.requires_grad());
    expect::<f64>(&root, &[1.]).await?;
    expect::<f64>(&input, &[1.]).await?;
    expect::<f64>(&retained, &[1.]).await?;
    expect::<f64>(&autograd::grad(&retained, &[&root]).await?[0], &[6.]).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn newton_nonlinear_quartic_progress() -> Result<()> {
    // Strictly convex f=x^4/4+x^2/2 has its known unique minimum at zero.
    // This bounds a full nonlinear outer iteration independently of the ODE demo.
    let objective = async |p: &[Tensor]| -> Result<Tensor> {
        let square = p[0].sqr().await?;
        square
            .sqr()
            .await?
            .mul_scalar(0.25f64)
            .await?
            .add(&square.mul_scalar(0.5f64).await?)
            .await
    };
    let config = NewtonCgConfig {
        damping: 1e-3,
        gradient_tolerance: 1e-10,
        ..newton_config::<f64>()
    };
    let mut parameters = vec![f64_scalar(2.)?];
    let mut accepted = 0;
    for _ in 0..8 {
        let step = newton_cg_step(&parameters, &config, &objective).await?;
        if step.report.status == NewtonCgStatus::GradientConverged {
            break;
        }
        assert_eq!(step.report.status, NewtonCgStatus::Accepted);
        assert!(step.report.loss_after < step.report.loss_before);
        accepted += 1;
        parameters = step.parameters;
    }
    assert!(accepted > 1, "one quadratic solve is not a nonlinear iteration test");
    let loss = objective(&parameters).await?;
    assert!(loss.as_slice::<f64>()?[0] < 1e-16);
    assert!(parameters[0].as_slice::<f64>()?[0].abs() < 1e-8);
    Ok(())
}

async fn least_squares_residuals(p: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        p[0].sqr().await?.add(&p[1]).await?.sub(&f64_scalar(3.)?).await?,
        p[0].add(&p[1].mul_scalar(2f64).await?)
            .await?
            .sub(&f64_scalar(1.)?)
            .await?,
        f64_scalar(4.)?,
    ])
}
async fn least_squares_loss(p: &[Tensor]) -> Result<Tensor> {
    let r = least_squares_residuals(p).await?;
    r[0].sqr()
        .await?
        .add(&r[1].sqr().await?)
        .await?
        .add(&r[2].sqr().await?)
        .await?
        .mul_scalar(0.5f64)
        .await
}

// This consumer lives outside the optimizer and uses only public transforms.
// Residuals and selected leaves are retained once; each adaptive CG direction
// gets Jv followed by J^T(Jv), without constructing either Jacobian or Hessian.
struct ResidualGaussNewton {
    parameters: Vec<Tensor>,
    residuals: Vec<Tensor>,
    parameter_ids: Vec<Option<autograd::TensorId>>,
    residual_ids: Vec<Option<autograd::TensorId>>,
    calls: Rc<Cell<usize>>,
    drops: Rc<Cell<usize>>,
}
impl Drop for ResidualGaussNewton {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}
impl CurvatureOperator for ResidualGaussNewton {
    async fn apply(&mut self, direction: &[Tensor]) -> Result<Vec<Tensor>> {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(
            self.parameters.iter().map(Tensor::id).collect::<Vec<_>>(),
            self.parameter_ids
        );
        assert_eq!(
            self.residuals.iter().map(Tensor::id).collect::<Vec<_>>(),
            self.residual_ids
        );
        for (value, expected) in self.parameters.iter().zip([1., 1., 7.]) {
            expect::<f64>(value, &[expected]).await?;
        }
        let inputs = self.parameters.iter().collect::<Vec<_>>();
        let outputs = self.residuals.iter().collect::<Vec<_>>();
        let tangents = autograd::jvp(
            &outputs,
            &inputs,
            &direction.iter().collect::<Vec<_>>(),
            autograd::ConstantOutputs::Allow,
        )
        .await?;
        expect::<f64>(&tangents[2], &[0.]).await?;
        let seeds = outputs.iter().copied().zip(tangents.iter()).collect::<Vec<_>>();
        let products = autograd::vjp(&seeds, &inputs, autograd::ConstantOutputs::Allow).await?;
        expect::<f64>(&products[2], &[0.]).await?;
        assert!(products.iter().all(|value| !value.requires_grad()));
        Ok(products)
    }
}

#[clumsy_compute_macros::test]
async fn external_gauss_newton_reuses_residual_graph() -> Result<()> {
    // r=(x^2+y-3, x+2y-1, 4), with unused z, at (1,1,7):
    // g=(0,3,0), J^T J=[[5,4,0],[4,5,0],[0,0,0]]. Damping 1
    // gives p=(0.6,-0.9,0). An omitted or repeated damping term changes it.
    let root = f64_scalar(1.)?.with_grad()?;
    let input = root.sqr().await?;
    let retained = input.cube().await?;
    let parameters = vec![
        input.clone(),
        f64_scalar(1.)?.with_grad()?,
        f64_scalar(7.)?.with_grad()?,
    ];
    let original_ids = parameters.iter().map(Tensor::id).collect::<Vec<_>>();
    let preparations = Cell::new(0);
    let products = Rc::new(Cell::new(0));
    let operator_drops = Rc::new(Cell::new(0));
    let evaluations = Cell::new(0);
    let initial_loss_id = Cell::new(None);
    let config = NewtonCgConfig {
        damping: 1.,
        ..newton_config::<f64>()
    };
    let step = autograd::no_grad(newton_cg_step_with_curvature(
        &parameters,
        &config,
        async |p: &[Tensor]| {
            evaluations.set(evaluations.get() + 1);
            if evaluations.get() > 1 {
                assert_eq!(
                    operator_drops.get(),
                    1,
                    "retained curvature state must drop before trials"
                );
            }
            let loss = least_squares_loss(p).await?;
            if evaluations.get() == 1 {
                assert!(p.iter().all(Tensor::requires_grad));
                initial_loss_id.set(loss.id());
            } else {
                assert!(p.iter().all(|value| !value.requires_grad()));
                assert!(!loss.requires_grad());
            }
            Ok(loss)
        },
        async |p: &[Tensor], loss: &Tensor| {
            preparations.set(preparations.get() + 1);
            assert_eq!(loss.id(), initial_loss_id.get());
            assert!(loss.requires_grad());
            for (fresh, original) in p.iter().zip(&parameters) {
                assert_ne!(fresh.id(), original.id());
                assert!(fresh.requires_grad());
            }
            let gradients = autograd::grad(loss, &p.iter().collect::<Vec<_>>()).await?;
            let residuals = least_squares_residuals(p).await?;
            assert!(residuals[0].requires_grad() && residuals[1].requires_grad());
            assert!(!residuals[2].requires_grad());
            Ok(PreparedCurvature {
                gradients,
                operator: ResidualGaussNewton {
                    parameters: p.to_vec(),
                    parameter_ids: p.iter().map(Tensor::id).collect(),
                    residual_ids: residuals.iter().map(Tensor::id).collect(),
                    residuals,
                    calls: products.clone(),
                    drops: operator_drops.clone(),
                },
            })
        },
    ))
    .await?;
    assert_eq!(preparations.get(), 1);
    assert_eq!(products.get(), 2);
    assert_eq!(operator_drops.get(), 1);
    assert_eq!(evaluations.get(), 2);
    assert_eq!(step.report.objective_evaluations, 2);
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(step.report.cg.as_ref().unwrap().termination, CgTermination::Converged);
    assert_eq!(step.report.cg.as_ref().unwrap().iterations, 2);
    assert!(!step.report.used_gradient_fallback);
    assert_eq!(step.report.backtracks, 0);
    close(step.report.loss_before, 10.5);
    close(step.report.loss_after, 8.3778);
    close(step.report.gradient_norm, 3.);
    close(step.report.step_size, 1.);
    for (value, expected) in step.parameters.iter().zip([1.6, 0.1, 7.]) {
        expect::<f64>(value, &[expected]).await?;
    }
    for (gradient, expected) in step.gradients.iter().zip([0., 3., 0.]) {
        expect::<f64>(gradient, &[expected]).await?;
    }
    assert!(
        step.parameters
            .iter()
            .chain(&step.gradients)
            .all(|value| !value.requires_grad())
    );

    // At the same point H has active block [[3,4],[4,5]], unlike J^T J.
    // Its damped direction is (1.5,-1.5): alpha=1 increases the loss,
    // while alpha=1/2 accepts (1.75,0.25,7). This witnesses an actual
    // curvature substitution, rather than an alias of the exact wrapper.
    let exact = newton_cg_step(&parameters, &config, least_squares_loss).await?;
    assert_eq!(exact.report.status, NewtonCgStatus::Accepted);
    assert_eq!(exact.report.backtracks, 1);
    assert_eq!(exact.report.objective_evaluations, 3);
    assert!(!exact.report.used_gradient_fallback);
    close(exact.report.step_size, 0.5);
    close(exact.report.loss_after, 8.830078125);
    for (value, expected) in exact.parameters.iter().zip([1.75, 0.25, 7.]) {
        expect::<f64>(value, &[expected]).await?;
    }
    assert_eq!(parameters.iter().map(Tensor::id).collect::<Vec<_>>(), original_ids);
    for (value, expected) in parameters.iter().zip([1., 1., 7.]) {
        expect::<f64>(value, &[expected]).await?;
    }
    expect::<f64>(&autograd::grad(&retained, &[&root]).await?[0], &[6.]).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn custom_curvature_contract_errors_preserve_history() -> Result<()> {
    let root = f64_scalar(1.)?.with_grad()?;
    let input = root.sqr().await?;
    let retained = input.cube().await?;
    let input_id = input.id();
    let config = NewtonCgConfig {
        damping: 1.,
        ..newton_config::<f64>()
    };
    let malformed = vec![
        vec![],
        vec![f64_scalar(1.)?, f64_scalar(1.)?],
        vec![Tensor::from_slice(&[1f64], &[1])?],
        vec![Tensor::from_slice(&[1f32], &[])?],
        vec![f64_scalar(f64::INFINITY)?],
    ];
    for invalid in &malformed {
        let products = Rc::new(Cell::new(0));
        let calls = products.clone();
        let evaluations = Cell::new(0);
        let prepared = PreparedCurvature {
            gradients: invalid.clone(),
            operator: async move |direction: &[Tensor]| {
                calls.set(calls.get() + 1);
                Ok(direction.to_vec())
            },
        };
        assert!(
            newton_cg_step_with_curvature(
                std::slice::from_ref(&input),
                &config,
                async |p: &[Tensor]| {
                    evaluations.set(evaluations.get() + 1);
                    half_square(p).await
                },
                async move |_: &[Tensor], _: &Tensor| Ok(prepared)
            )
            .await
            .is_err()
        );
        assert_eq!(products.get(), 0, "malformed prepared gradients must reject before CG");
        assert_eq!(evaluations.get(), 1);
    }
    for invalid in malformed {
        let products = Rc::new(Cell::new(0));
        let calls = products.clone();
        let evaluations = Cell::new(0);
        let prepared = PreparedCurvature {
            gradients: vec![f64_scalar(1.)?],
            operator: async move |_: &[Tensor]| {
                calls.set(calls.get() + 1);
                Ok(invalid.clone())
            },
        };
        assert!(
            newton_cg_step_with_curvature(
                std::slice::from_ref(&input),
                &config,
                async |p: &[Tensor]| {
                    evaluations.set(evaluations.get() + 1);
                    half_square(p).await
                },
                async move |_: &[Tensor], _: &Tensor| Ok(prepared)
            )
            .await
            .is_err()
        );
        assert_eq!(products.get(), 1);
        assert_eq!(evaluations.get(), 1, "a bad raw product must not reach line search");
    }
    for fail_preparation in [true, false] {
        let preparations = Cell::new(0);
        let evaluations = Cell::new(0);
        let failure = newton_cg_step_with_curvature(
            std::slice::from_ref(&input),
            &config,
            async |p: &[Tensor]| {
                evaluations.set(evaluations.get() + 1);
                half_square(p).await
            },
            async |_: &[Tensor], _: &Tensor| {
                preparations.set(preparations.get() + 1);
                if fail_preparation {
                    anyhow::bail!("preparation failure witness");
                }
                Ok(PreparedCurvature {
                    gradients: vec![f64_scalar(1.)?],
                    operator: async |_: &[Tensor]| -> Result<Vec<Tensor>> {
                        anyhow::bail!("custom product failure witness")
                    },
                })
            },
        )
        .await
        .expect_err("application errors must propagate");
        let expected = if fail_preparation {
            "preparation failure witness"
        } else {
            "custom product failure witness"
        };
        assert!(format!("{failure:#}").contains(expected));
        assert_eq!(preparations.get(), 1);
        assert_eq!(evaluations.get(), 1);
    }
    assert_eq!(input.id(), input_id);
    assert!(input.requires_grad());
    expect::<f64>(&root, &[1.]).await?;
    expect::<f64>(&input, &[1.]).await?;
    expect::<f64>(&retained, &[1.]).await?;
    expect::<f64>(&autograd::grad(&retained, &[&root]).await?[0], &[6.]).await?;
    Ok(())
}

async fn residual_adapter<T: TestScalar>() -> Result<()> {
    let root = tensor::<T>(&[1], &[])?.with_grad()?;
    let input = root.sqr().await?;
    let retained = input.cube().await?;
    let parameters = vec![
        input.clone(),
        tensor::<T>(&[1], &[])?.with_grad()?,
        tensor::<T>(&[7], &[])?.with_grad()?,
    ];
    let ids = parameters.iter().map(Tensor::id).collect::<Vec<_>>();
    let calls = Cell::new(0);
    let config = NewtonCgConfig {
        damping: T::ONE,
        ..newton_config::<T>()
    };
    let step = autograd::no_grad(gauss_newton_step(&parameters, &config, async |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            assert!(p.iter().all(Tensor::requires_grad));
            for (fresh, original) in p.iter().zip(&parameters) {
                assert_ne!(fresh.id(), original.id());
            }
        } else {
            assert!(p.iter().all(|value| !value.requires_grad()));
        }
        Ok(vec![
            p[0].sqr()
                .await?
                .add(&p[1])
                .await?
                .sub(&tensor::<T>(&[3], &[])?)
                .await?,
            p[0].add(&p[1].mul_scalar(T::integer(2)).await?)
                .await?
                .sub(&tensor::<T>(&[1], &[])?)
                .await?,
            tensor::<T>(&[4], &[])?,
        ])
    }))
    .await?;
    // Independent system: g=(0,3,0), J^T J=[[5,4,0],[4,5,0],[0,0,0]].
    // Damping one gives p=(0.6,-0.9,0); two products and one full trial.
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(step.report.cg.unwrap().iterations, 2);
    assert_eq!(calls.get(), 2);
    assert_eq!(step.report.objective_evaluations, calls.get());
    assert_eq!(step.report.backtracks, 0);
    assert!(!step.report.used_gradient_fallback);
    close(step.report.loss_before, T::integer(21) / T::integer(2));
    close(step.report.loss_after, T::integer(83778) / T::integer(10000));
    close(step.report.gradient_norm, T::integer(3));
    for (value, expected) in
        step.parameters
            .iter()
            .zip([T::integer(16) / T::integer(10), T::ONE / T::integer(10), T::integer(7)])
    {
        expect::<T>(value, &[expected]).await?;
    }
    for (value, expected) in step.gradients.iter().zip([T::ZERO, T::integer(3), T::ZERO]) {
        expect::<T>(value, &[expected]).await?;
    }
    assert!(
        step.parameters
            .iter()
            .chain(&step.gradients)
            .all(|value| !value.requires_grad())
    );
    assert_eq!(parameters.iter().map(Tensor::id).collect::<Vec<_>>(), ids);
    for (value, expected) in parameters.iter().zip([T::ONE, T::ONE, T::integer(7)]) {
        expect::<T>(value, &[expected]).await?;
    }
    expect::<T>(&autograd::grad(&retained, &[&root]).await?[0], &[T::integer(6)]).await?;

    // Constant observations still contribute to the loss, with zero gradient
    // and no CG/trial work when every residual is constant.
    calls.set(0);
    let constant = gauss_newton_step(&parameters, &config, async |_: &[Tensor]| {
        calls.set(calls.get() + 1);
        Ok(vec![tensor::<T>(&[3, 4], &[2])?])
    })
    .await?;
    assert_eq!(constant.report.status, NewtonCgStatus::GradientConverged);
    assert!(constant.report.cg.is_none());
    assert_eq!(calls.get(), 1);
    assert_eq!(constant.report.objective_evaluations, 1);
    close(constant.report.loss_before, T::integer(25) / T::integer(2));
    for value in &constant.gradients {
        expect::<T>(value, &[T::ZERO]).await?;
    }
    for (value, expected) in constant.parameters.iter().zip([T::ONE, T::ONE, T::integer(7)]) {
        expect::<T>(value, &[expected]).await?;
    }

    // Mixed residual shapes and an explicit weight: r=(2*x,3), x=[1,-2].
    // L=14.5, g=4*x and J^T J=4*I, so an undamped step reaches x=0.
    let matrix = tensor::<T>(&[1, -2], &[2, 1])?;
    let weighted = async |p: &[Tensor]| Ok(vec![p[0].mul_scalar(T::integer(2)).await?, tensor::<T>(&[3], &[])?]);
    close(
        number_for_test::<T>(&reduce_residuals::<T>(&weighted(std::slice::from_ref(&matrix)).await?).await?).await?,
        T::integer(29) / T::integer(2),
    );
    let step = gauss_newton_step(std::slice::from_ref(&matrix), &newton_config::<T>(), weighted).await?;
    assert_eq!(step.report.status, NewtonCgStatus::Accepted);
    assert_eq!(step.report.cg.unwrap().iterations, 1);
    assert_eq!(step.parameters[0].layout().dims().collect::<Vec<_>>(), [2, 1]);
    expect::<T>(&step.parameters[0], &[T::ZERO, T::ZERO]).await?;
    expect::<T>(&step.gradients[0], &[T::integer(4), T::integer(-8)]).await?;
    close(step.report.loss_after, T::integer(9) / T::integer(2));
    expect::<T>(&matrix, &[T::ONE, T::integer(-2)]).await?;
    Ok(())
}
async fn number_for_test<T: TestScalar>(value: &Tensor) -> Result<T> {
    assert_eq!(value.dtype(), T::DTYPE);
    assert_eq!(value.layout().rank(), 0);
    Ok(value.detach().contiguous().await?.as_slice::<T>()?[0])
}
#[clumsy_compute_macros::test]
async fn cpu_f32_residual_adapter() -> Result<()> {
    residual_adapter::<f32>().await
}
#[clumsy_compute_macros::test]
async fn cpu_f64_residual_adapter() -> Result<()> {
    residual_adapter::<f64>().await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal128_residual_adapter() -> Result<()> {
    residual_adapter::<BigDecimal<3>>().await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal512_residual_adapter() -> Result<()> {
    residual_adapter::<BigDecimal<15>>().await
}

#[clumsy_compute_macros::test]
async fn residual_adapter_errors() -> Result<()> {
    let input = f64_scalar(1.)?.with_grad()?;
    let id = input.id();
    let config = newton_config::<f64>();
    let malformed = vec![
        vec![],
        vec![Tensor::from_slice(&[1f32], &[])?],
        vec![f64_scalar(1.)?, Tensor::from_slice(&[1f32], &[])?],
        vec![f64_scalar(f64::NAN)?],
    ];
    for residuals in malformed {
        assert!(
            gauss_newton_step(std::slice::from_ref(&input), &config, async |_: &[Tensor]| Ok(
                residuals.clone()
            ))
            .await
            .is_err()
        );
    }
    let calls = Cell::new(0);
    let error = gauss_newton_step(std::slice::from_ref(&input), &config, async |p: &[Tensor]| {
        calls.set(calls.get() + 1);
        if calls.get() == 2 {
            anyhow::bail!("residual trial failure witness");
        }
        Ok(p.to_vec())
    })
    .await
    .expect_err("callback error must propagate");
    assert!(format!("{error:#}").contains("residual trial failure witness"));
    assert_eq!(calls.get(), 2);
    assert_eq!(input.id(), id);
    expect::<f64>(&input, &[1.]).await?;
    Ok(())
}
