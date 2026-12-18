//! Matrix-free CPU conjugate gradients and a functional damped Newton step.
//!
//! Parameter blocks stay in their original shapes and scalar dtype. Configuration,
//! dot products and stopping decisions use the same working type; decimal values
//! are never converted through F64. These solvers are nondifferentiable: input
//! histories remain untouched, while returned parameters and work vectors are
//! detached. A caller supplies a deterministic objective and must not mutate its
//! arguments or change captured numerical state during a solve or line search.
use super::{
    OptimizerElement,
    OptimizerScalar,
};
use crate::autograd::{
    self,
    ConstantOutputs,
};
use crate::operation::creation;
use crate::{
    DType,
    DeviceRef,
    Result,
    Tensor,
};
use anyhow::ensure;

fn ratio<T: OptimizerScalar>(numerator: u64, denominator: u64) -> T {
    T::from_u64(numerator)
        .and_then(|n| n.try_div(T::from_u64(denominator)?))
        .expect("optimizer default is representable")
}

#[derive(Clone, Copy, Debug)]
pub struct CgConfig<T = f64> {
    pub max_iterations: usize,
    pub relative_tolerance: T,
    pub absolute_tolerance: T,
}
impl<T: OptimizerScalar> Default for CgConfig<T> {
    fn default() -> Self {
        Self {
            max_iterations: 32,
            relative_tolerance: ratio(1, 10_000),
            absolute_tolerance: T::ZERO,
        }
    }
}
impl<T: OptimizerScalar> CgConfig<T> {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_iterations > 0, "CG max_iterations must be positive");
        ensure!(
            self.relative_tolerance.finite() && self.relative_tolerance >= T::ZERO && self.relative_tolerance < T::ONE,
            "CG relative tolerance must be finite and in [0,1)"
        );
        ensure!(
            self.absolute_tolerance.finite() && self.absolute_tolerance >= T::ZERO,
            "CG absolute tolerance must be finite and nonnegative"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CgTermination {
    Converged,
    NonPositiveCurvature,
    IterationLimit,
}
#[derive(Clone, Copy, Debug)]
pub struct CgReport<T = f64> {
    /// Number of operator evaluations, including a nonpositive-curvature probe.
    pub iterations: usize,
    pub initial_residual_norm: T,
    /// Norm of the recursively updated residual in working arithmetic.
    pub residual_norm: T,
    pub termination: CgTermination,
}
#[derive(Debug)]
pub struct CgResult<T = f64> {
    pub solution: Vec<Tensor>,
    pub report: CgReport<T>,
}

fn blocks<T: OptimizerElement>(values: &[Tensor]) -> Result<()> {
    ensure!(
        !values.is_empty() && values.iter().any(|value| value.numel() != 0),
        "solver requires nonempty parameter blocks"
    );
    ensure!(
        matches!(
            T::DTYPE,
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ),
        "unsupported solver working dtype"
    );
    for value in values {
        ensure!(
            value.dtype() == T::DTYPE,
            "solver block dtype differs from working dtype"
        );
        ensure!(
            matches!(value.device(), DeviceRef::Cpu),
            "Newton-CG currently supports CPU blocks only"
        );
        value.storage().require_dense("Newton-CG block")?;
    }
    Ok(())
}
fn matching<T: OptimizerElement>(values: &[Tensor], reference: &[Tensor]) -> Result<()> {
    ensure!(
        values.len() == reference.len(),
        "solver operator returned the wrong block count"
    );
    blocks::<T>(values)?;
    for (value, expected) in values.iter().zip(reference) {
        ensure!(
            value.layout().dims().eq(expected.layout().dims()),
            "solver operator returned the wrong block shape"
        );
        ensure!(
            value.device().same_device(&expected.device()),
            "solver operator changed execution owner"
        );
    }
    Ok(())
}
async fn finite<T: OptimizerElement>(values: &[Tensor]) -> Result<()> {
    for value in values {
        let value = value.detach().contiguous().await?;
        ensure!(
            value.as_slice::<T>()?.iter().all(|value| value.finite()),
            "solver block contains a nonfinite value"
        );
    }
    Ok(())
}
async fn number<T: OptimizerElement>(value: &Tensor) -> Result<T> {
    ensure!(
        value.dtype() == T::DTYPE && matches!(value.device(), DeviceRef::Cpu),
        "solver scalar dtype/owner mismatch"
    );
    ensure!(
        value.layout().rank() == 0 && value.numel() == 1,
        "solver objective must be a scalar"
    );
    let value = value.detach().contiguous().await?;
    Ok(value.as_slice::<T>()?[0])
}
async fn dot<T: OptimizerElement>(lhs: &[Tensor], rhs: &[Tensor]) -> Result<T> {
    let mut sum = T::ZERO;
    for (lhs, rhs) in lhs.iter().zip(rhs) {
        let term = number::<T>(&lhs.mul(rhs).await?.sum(.., false).await?).await?;
        sum = sum.try_add(term)?;
    }
    Ok(sum)
}
async fn norm_squared<T: OptimizerElement>(values: &[Tensor]) -> Result<T> {
    let square = dot::<T>(values, values).await?;
    if square == T::ZERO {
        for value in values {
            let value = value.detach().contiguous().await?;
            ensure!(
                value.as_slice::<T>()?.iter().all(|value| *value == T::ZERO),
                "solver squared norm underflowed for a nonzero vector"
            );
        }
    }
    Ok(square)
}
async fn axpy<T: OptimizerElement>(base: &[Tensor], scale: T, direction: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut result = Vec::with_capacity(base.len());
    for (base, direction) in base.iter().zip(direction) {
        result.push(base.add(&direction.mul_scalar(scale).await?).await?);
    }
    Ok(result)
}
async fn zeros(values: &[Tensor]) -> Result<Vec<Tensor>> {
    let mut result = Vec::with_capacity(values.len());
    for value in values {
        result.push(creation::full_like(value, 0.).await?);
    }
    Ok(result)
}

/// Solve `A x = rhs` from zero using an async matrix-vector operator.
///
/// `apply` must be a fixed linear, symmetric operator for the duration of the
/// call. It returns one CPU Tensor per RHS block with exactly matching dtype and
/// shape. Positive curvature is checked before each division; an indefinite
/// operator returns the accumulated solution with `NonPositiveCurvature`.
/// The residual stop is `||r|| <= max(atol, rtol * ||rhs||)`. Arithmetic and
/// callback execution run without recording. No input or callback result is
/// mutated, and a zero RHS needs no operator evaluation.
/// Norm squares use ordinary working arithmetic; overflow and a nonzero vector
/// whose squared norm underflows to zero are errors, not convergence.
pub async fn conjugate_gradient<T: OptimizerElement>(
    rhs: &[Tensor],
    config: &CgConfig<T>,
    mut apply: impl AsyncFnMut(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<CgResult<T>> {
    crate::reject_capture("conjugate-gradient execution")?;
    config.validate()?;
    blocks::<T>(rhs)?;
    finite::<T>(rhs).await?;
    crate::no_grad(async {
        let mut solution = zeros(rhs).await?;
        let mut residual = rhs.iter().map(Tensor::detach).collect::<Vec<_>>();
        let mut direction = residual.clone();
        let mut square = norm_squared::<T>(&residual).await?;
        let initial = square.try_sqrt()?;
        let relative = config.relative_tolerance.try_mul(initial)?;
        let tolerance = if relative > config.absolute_tolerance {
            relative
        } else {
            config.absolute_tolerance
        };
        let mut report = CgReport {
            iterations: 0,
            initial_residual_norm: initial,
            residual_norm: initial,
            termination: CgTermination::Converged,
        };
        if initial <= tolerance {
            return Ok(CgResult { solution, report });
        }
        report.termination = CgTermination::IterationLimit;
        for iteration in 1..=config.max_iterations {
            let image = apply(&direction).await?;
            matching::<T>(&image, rhs)?;
            finite::<T>(&image).await?;
            report.iterations = iteration;
            let curvature = dot::<T>(&direction, &image).await?;
            if curvature <= T::ZERO {
                report.termination = CgTermination::NonPositiveCurvature;
                break;
            }
            let alpha = square.try_div(curvature)?;
            solution = axpy(&solution, alpha, &direction).await?;
            finite::<T>(&solution).await?;
            residual = axpy(&residual, T::ZERO.try_sub(alpha)?, &image).await?;
            let next = norm_squared::<T>(&residual).await?;
            report.residual_norm = next.try_sqrt()?;
            if report.residual_norm <= tolerance {
                report.termination = CgTermination::Converged;
                break;
            }
            let beta = next.try_div(square)?;
            direction = axpy(&residual, beta, &direction).await?;
            square = next;
        }
        Ok(CgResult { solution, report })
    })
    .await
}

#[derive(Clone, Copy, Debug)]
pub struct NewtonCgConfig<T = f64> {
    pub cg: CgConfig<T>,
    pub damping: T,
    pub gradient_tolerance: T,
    pub initial_step: T,
    pub backtrack_factor: T,
    pub armijo: T,
    /// Number of step reductions after the first trial, so at most 1+N trials.
    pub max_backtracks: usize,
}
impl<T: OptimizerScalar> Default for NewtonCgConfig<T> {
    fn default() -> Self {
        Self {
            cg: CgConfig::default(),
            damping: ratio(1, 1_000),
            gradient_tolerance: ratio(1, 1_000_000),
            initial_step: T::ONE,
            backtrack_factor: ratio(1, 2),
            armijo: ratio(1, 10_000),
            max_backtracks: 16,
        }
    }
}
impl<T: OptimizerScalar> NewtonCgConfig<T> {
    pub fn validate(&self) -> Result<()> {
        self.cg.validate()?;
        ensure!(
            self.damping.finite() && self.damping >= T::ZERO,
            "Newton-CG damping must be finite and nonnegative"
        );
        ensure!(
            self.gradient_tolerance.finite() && self.gradient_tolerance >= T::ZERO,
            "Newton-CG gradient tolerance must be finite and nonnegative"
        );
        ensure!(
            self.initial_step.finite() && self.initial_step > T::ZERO,
            "Newton-CG initial step must be finite and positive"
        );
        ensure!(
            self.backtrack_factor.finite() && self.backtrack_factor > T::ZERO && self.backtrack_factor < T::ONE,
            "Newton-CG backtrack factor must be in (0,1)"
        );
        ensure!(
            self.armijo.finite() && self.armijo > T::ZERO && self.armijo < T::ONE,
            "Newton-CG Armijo coefficient must be in (0,1)"
        );
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NewtonCgStatus {
    Accepted,
    GradientConverged,
    LineSearchFailed,
}
#[derive(Clone, Copy, Debug)]
pub struct NewtonCgReport<T = f64> {
    pub loss_before: T,
    pub loss_after: T,
    pub gradient_norm: T,
    pub cg: Option<CgReport<T>>,
    pub step_size: T,
    pub backtracks: usize,
    pub used_gradient_fallback: bool,
    pub status: NewtonCgStatus,
    /// Includes the initial objective and every line-search trial.
    pub objective_evaluations: usize,
}
#[derive(Debug)]
pub struct NewtonCgStep<T = f64> {
    pub parameters: Vec<Tensor>,
    /// Detached first gradient at the original parameter values.
    pub gradients: Vec<Tensor>,
    pub report: NewtonCgReport<T>,
}

/// A prepared, fixed symmetric curvature operator at one parameter point.
///
/// Return undamped `B v`, with one Tensor per supplied direction block and exactly
/// matching dtype, shape and owner. The shared driver adds its configured damping.
/// Calls run without recording, although an implementation may use terminal JVP
/// and VJP on graphs retained during preparation. Shape and finite-value checks
/// cannot establish that a user operator is linear, symmetric or numerically
/// correct; those are the implementer's contract.
pub trait CurvatureOperator {
    async fn apply(&mut self, direction: &[Tensor]) -> Result<Vec<Tensor>>;
}
impl<F: AsyncFnMut(&[Tensor]) -> Result<Vec<Tensor>>> CurvatureOperator for F {
    async fn apply(&mut self, direction: &[Tensor]) -> Result<Vec<Tensor>> {
        self(direction).await
    }
}

/// The objective's first gradient and a curvature operator prepared at the same
/// fresh parameter leaves. Gradients may be tracked or detached; they must be the
/// actual gradient of the supplied initial loss, not a curvature approximation.
/// Own cloned Tensor handles needed by the operator, rather than borrowing the
/// temporary preparation input slice. The driver drops this state before trials.
#[derive(Debug)]
pub struct PreparedCurvature<C> {
    pub gradients: Vec<Tensor>,
    pub operator: C,
}

struct GaussNewton {
    inputs: Vec<Tensor>,
    residuals: Vec<Tensor>,
}
impl CurvatureOperator for GaussNewton {
    async fn apply(&mut self, direction: &[Tensor]) -> Result<Vec<Tensor>> {
        let inputs = self.inputs.iter().collect::<Vec<_>>();
        let outputs = self.residuals.iter().collect::<Vec<_>>();
        let directions = direction.iter().collect::<Vec<_>>();
        let tangents = autograd::jvp(&outputs, &inputs, &directions, ConstantOutputs::Allow).await?;
        let seeds = outputs.iter().copied().zip(tangents.iter()).collect::<Vec<_>>();
        autograd::vjp(&seeds, &inputs, ConstantOutputs::Allow).await
    }
}

/// Compute half the sum of squared residuals without flattening blocks.
///
/// Residuals may have different shapes, but the collection must be nonempty and
/// use one dense F32/F64/DECIMAL128/DECIMAL512 dtype and execution owner matching
/// `T`. Weights, observation projections and mean normalization belong in the
/// residual expression. This helper preserves recording and works on any owner
/// supporting its Tensor operations; it does not copy values to the host.
pub async fn least_squares_loss<T: OptimizerElement>(residuals: &[Tensor]) -> Result<Tensor> {
    ensure!(
        !residuals.is_empty(),
        "least squares requires at least one residual block"
    );
    ensure!(
        matches!(
            T::DTYPE,
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ),
        "unsupported least-squares working dtype"
    );
    for residual in residuals {
        ensure!(
            residual.dtype() == T::DTYPE,
            "residual dtype differs from working dtype"
        );
        ensure!(
            residual.device().same_device(&residuals[0].device()),
            "residuals changed execution owner"
        );
        residual.storage().require_dense("least-squares residual")?;
    }
    let mut loss = residuals[0].sqr().await?.sum(.., false).await?;
    for residual in &residuals[1..] {
        loss = loss.add(&residual.sqr().await?.sum(.., false).await?).await?;
    }
    loss.mul_scalar(ratio::<T>(1, 2)).await
}

/// Compute one CPU Gauss–Newton step from arbitrary shaped residual blocks.
///
/// The objective is [`least_squares_loss`]. The callback must be deterministic
/// during the solve and line search, record its initial dependence on the
/// supplied parameter leaves, and obtain every trainable value from those
/// blocks. Constant residuals and disconnected parameters are allowed. An
/// unsupported tracked derivative remains an error.
///
/// The first residual evaluation supplies both the loss and retained graph.
/// Its scalar VJP gives the actual gradient; each CG product applies
/// `J^T (J v)` on that same graph. No dense Jacobian or second residual forward
/// is needed during preparation. `report.objective_evaluations` counts every
/// residual callback, including line-search trials.
///
/// Damping, CG, Armijo backtracking, validation and detached return values come
/// from [`newton_cg_step_with_curvature`]. The graph is released before trials.
/// Original parameter identities and histories are untouched. This optimizes
/// the supplied squared residual objective; it is not an exact-Hessian step or
/// differentiation through the optimizer.
pub async fn gauss_newton_step<T: OptimizerElement>(
    parameters: &[Tensor],
    config: &NewtonCgConfig<T>,
    mut residuals: impl AsyncFnMut(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<NewtonCgStep<T>> {
    let first = std::cell::Cell::new(true);
    let retained = std::cell::RefCell::new(None);
    newton_cg_step_with_curvature(
        parameters,
        config,
        async |leaves: &[Tensor]| {
            let values = residuals(leaves).await?;
            let loss = least_squares_loss::<T>(&values).await?;
            if first.replace(false) {
                *retained.borrow_mut() = Some(values);
            }
            Ok(loss)
        },
        async |leaves: &[Tensor], loss: &Tensor| {
            // Take ownership before awaiting: no RefCell borrow spans an async call.
            let values = retained.borrow_mut().take().expect("initial residual evaluation");
            let ones = creation::ones_like(loss).await?;
            let gradients = autograd::vjp(
                &[(loss, &ones)],
                &leaves.iter().collect::<Vec<_>>(),
                ConstantOutputs::Allow,
            )
            .await?;
            Ok(PreparedCurvature {
                gradients,
                operator: GaussNewton {
                    inputs: leaves.to_vec(),
                    residuals: values,
                },
            })
        },
    )
    .await
}

struct ExactHessian {
    inputs: Vec<Tensor>,
    gradients: Vec<Tensor>,
}
impl CurvatureOperator for ExactHessian {
    async fn apply(&mut self, direction: &[Tensor]) -> Result<Vec<Tensor>> {
        let inputs = self.inputs.iter().collect::<Vec<_>>();
        let outputs = self.gradients.iter().collect::<Vec<_>>();
        let directions = direction.iter().collect::<Vec<_>>();
        autograd::jvp(&outputs, &inputs, &directions, ConstantOutputs::Allow).await
    }
}

/// Compute one damped Newton-CG step with Armijo backtracking.
///
/// The objective is called first on fresh independent tracked leaves and then
/// on detached trial blocks. All trainable dependencies must come from those
/// supplied blocks. It must return a same-dtype CPU scalar and provide a recorded
/// initial loss whose first gradient supports JVP. Constant gradient components
/// are admitted as zero curvature. The initial forward and first gradient are
/// recorded once; each CG direction reuses that gradient graph for `H v`.
///
/// Solve `(H + damping*I) p = -g`. A nonpositive-curvature probe or a direction
/// that is not descent falls back to `-g`. Only finite trials satisfying Armijo
/// and strictly reducing the loss are accepted. A failed search returns unchanged
/// parameter values; callback/signature errors propagate. No input is mutated.
/// All returned blocks are detached, so this is not differentiation through an
/// optimizer. The caller's original Tensor histories remain intact.
pub async fn newton_cg_step<T: OptimizerElement>(
    parameters: &[Tensor],
    config: &NewtonCgConfig<T>,
    objective: impl AsyncFnMut(&[Tensor]) -> Result<Tensor>,
) -> Result<NewtonCgStep<T>> {
    newton_cg_step_with_curvature(
        parameters,
        config,
        objective,
        async |leaves: &[Tensor], loss: &Tensor| {
            let inputs = leaves.iter().collect::<Vec<_>>();
            let graph = autograd::grad_graph(loss, &inputs).await?;
            Ok(PreparedCurvature {
                gradients: graph.clone(),
                operator: ExactHessian {
                    inputs: leaves.to_vec(),
                    gradients: graph,
                },
            })
        },
    )
    .await
}

/// Compute a damped curvature step with caller-supplied preparation.
///
/// The driver runs one objective callback with recording enabled on fresh independent
/// parameter leaves, validates its scalar result, then calls `prepare(leaves, loss)` once
/// under recording. Preparation supplies the actual first gradient and a fixed
/// undamped curvature operator at those leaves. It can use terminal `grad` and
/// first-derivative JVP/VJP products, analytic derivatives, or another numerical
/// implementation; this path does not call `grad_graph` or differentiate a
/// gradient itself. A Gauss-Newton preparation may retain a residual graph and
/// apply `J^T (J v)` without a dense Jacobian.
/// An untracked scalar loss is allowed when preparation supplies its actual
/// analytic gradient; only the exact-Hessian adapter requires a recorded loss.
///
/// An operator may be a user type implementing [`CurvatureOperator`] or an async
/// closure. If its residual graph is not shared from the first objective, building
/// it in `prepare` is an additional forward evaluation. Preparation is still done
/// once per step, never once per CG direction. `objective_evaluations` counts only
/// the objective callback, not additional work performed inside preparation.
///
/// The same CG, damping, descent fallback, Armijo search, checks and reports as
/// [`newton_cg_step`] apply. Raw operator outputs are validated before damping, so
/// broadcasting or a truncated block list cannot repair a malformed operator.
/// Prepared state is dropped after the solve and before detached trial callbacks.
/// The objective and operator must remain mathematically fixed during their
/// respective phases. Callback errors propagate; original inputs are never
/// mutated, and returned parameters and gradients are detached.
pub async fn newton_cg_step_with_curvature<T: OptimizerElement, C: CurvatureOperator>(
    parameters: &[Tensor],
    config: &NewtonCgConfig<T>,
    mut objective: impl AsyncFnMut(&[Tensor]) -> Result<Tensor>,
    prepare: impl AsyncFnOnce(&[Tensor], &Tensor) -> Result<PreparedCurvature<C>>,
) -> Result<NewtonCgStep<T>> {
    crate::reject_capture("Newton-CG execution")?;
    config.validate()?;
    blocks::<T>(parameters)?;
    finite::<T>(parameters).await?;
    // Only this scope owns the loss/gradient linearization. Trial evaluations do
    // not retain it, and no accepted update can mutate values saved by its tape.
    let (gradients, mut direction, mut report) = autograd::with_recording(async {
        let leaves = parameters
            .iter()
            .map(|value| value.detach().with_grad())
            .collect::<Result<Vec<_>>>()?;
        let loss = objective(&leaves).await?;
        let before = number::<T>(&loss).await?;
        ensure!(before.finite(), "Newton-CG initial objective is nonfinite");
        let mut prepared = prepare(&leaves, &loss).await?;
        matching::<T>(&prepared.gradients, &leaves)?;
        finite::<T>(&prepared.gradients).await?;
        let gradients = prepared.gradients.iter().map(Tensor::detach).collect::<Vec<_>>();
        let norm = crate::no_grad(norm_squared::<T>(&gradients)).await?.try_sqrt()?;
        let mut report = NewtonCgReport {
            loss_before: before,
            loss_after: before,
            gradient_norm: norm,
            cg: None,
            step_size: T::ZERO,
            backtracks: 0,
            used_gradient_fallback: false,
            status: NewtonCgStatus::GradientConverged,
            objective_evaluations: 1,
        };
        if norm <= config.gradient_tolerance {
            return Ok((gradients, Vec::new(), report));
        }
        let negative = T::ZERO.try_sub(T::ONE)?;
        let rhs = crate::no_grad(async { axpy(&zeros(&gradients).await?, negative, &gradients).await }).await?;
        let cg = conjugate_gradient(&rhs, &config.cg, async |direction: &[Tensor]| {
            let product = prepared.operator.apply(direction).await?;
            matching::<T>(&product, &leaves)?;
            finite::<T>(&product).await?;
            axpy(&product, config.damping, direction).await
        })
        .await?;
        report.cg = Some(cg.report);
        report.status = NewtonCgStatus::LineSearchFailed;
        let mut direction = cg.solution;
        let slope = crate::no_grad(dot::<T>(&gradients, &direction)).await?;
        if cg.report.termination == CgTermination::NonPositiveCurvature || slope >= T::ZERO {
            direction = rhs;
            report.used_gradient_fallback = true;
        }
        Ok::<_, crate::Error>((gradients, direction, report))
    })
    .await?;
    let unchanged = parameters.iter().map(Tensor::detach).collect::<Vec<_>>();
    if report.status == NewtonCgStatus::GradientConverged {
        return Ok(NewtonCgStep {
            parameters: unchanged,
            gradients,
            report,
        });
    }
    // Detach explicitly even if a custom operator returned an existing tracked handle.
    direction = direction.iter().map(Tensor::detach).collect();
    let slope = crate::no_grad(dot::<T>(&gradients, &direction)).await?;
    ensure!(slope < T::ZERO, "Newton-CG could not construct a descent direction");
    let mut step = config.initial_step;
    for backtracks in 0..=config.max_backtracks {
        let trial = crate::no_grad(axpy(&unchanged, step, &direction)).await?;
        finite::<T>(&trial).await?;
        let loss = crate::no_grad(objective(&trial)).await?;
        let value = number::<T>(&loss).await?;
        report.objective_evaluations += 1;
        report.backtracks = backtracks;
        let bound = report
            .loss_before
            .try_add(config.armijo.try_mul(step)?.try_mul(slope)?)?;
        if value.finite() && value < report.loss_before && value <= bound {
            report.loss_after = value;
            report.step_size = step;
            report.status = NewtonCgStatus::Accepted;
            return Ok(NewtonCgStep {
                parameters: trial,
                gradients,
                report,
            });
        }
        if backtracks < config.max_backtracks {
            step = step.try_mul(config.backtrack_factor)?;
            if step <= T::ZERO {
                break;
            }
        }
    }
    Ok(NewtonCgStep {
        parameters: unchanged,
        gradients,
        report,
    })
}
