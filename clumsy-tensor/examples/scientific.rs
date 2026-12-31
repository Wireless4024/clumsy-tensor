//! Scientific workloads and dtype-selectable verification on the selected owner.
use anyhow::{
    Context,
    ensure,
};
use clap::{
    CommandFactory,
    FromArgMatches,
    Parser,
    ValueEnum,
    parser::ValueSource,
};
use clumsy_compute::ops::{
    Tanh,
    TanhVariant,
};
use clumsy_nn::{
    Activation,
    Linear,
    Module,
    seq,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    jet_graph,
};
use clumsy_tensor::optim::newton_cg::{
    CgConfig,
    NewtonCgConfig,
    NewtonCgStatus,
    newton_cg_step,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    no_grad,
};
use serde_json::{
    Value,
    json,
};
use std::{
    path::PathBuf,
    time::Instant,
};
#[path = "scientific/execution.rs"]
mod execution;
use execution::Execution;
#[path = "scientific/accuracy.rs"]
mod accuracy;
#[path = "scientific/coefficients.rs"]
mod coefficients;
#[path = "scientific/data.rs"]
mod data;
#[path = "scientific/decimal_checkpoint.rs"]
mod decimal_checkpoint;
#[path = "scientific/decimal_grid.rs"]
mod decimal_grid;
#[path = "scientific/decimal_neural_observations.rs"]
mod decimal_neural_observations;
#[path = "common/decimal_neural_ode.rs"]
mod decimal_neural_ode;
#[path = "scientific/decimal_normalization.rs"]
mod decimal_normalization;
#[path = "common/decimal_taylor_green.rs"]
mod decimal_taylor_green;
#[path = "scientific/diagnostics.rs"]
mod diagnostics;
#[path = "scientific/dynamics.rs"]
mod dynamics;
#[path = "common/hamiltonian.rs"]
mod hamiltonian;
#[path = "common/hamiltonian_fit.rs"]
mod hamiltonian_fit;
#[path = "scientific/ode.rs"]
mod ode;
#[path = "scientific/physics.rs"]
mod physics;
#[path = "common/scientific_fields.rs"]
mod scientific_fields;
#[path = "scientific/time_grid.rs"]
mod time_grid;
use time_grid::TimeGrid;
#[path = "common/experiment.rs"]
mod experiment;
#[path = "common/higher_order_verify.rs"]
mod higher_order_verify;
#[path = "scientific/reference.rs"]
mod reference;

type Parameters = Vec<Tensor>;
#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    Verify,
    PhysicsVerify,
    OdeVerify,
    HamiltonianVerify,
    HamiltonianFit,
    NavierStokes,
    Cylinder,
    NeuralOde,
    DynamicsVerify,
    NeuralDynamics,
    OrderProbe,
    CoefficientVerify,
    RolloutVerify,
    ControlsVerify,
    GridVerify,
    DecimalGridVerify,
    DecimalNormalizationVerify,
    DecimalCheckpointVerify,
    DecimalInverseVerify,
    DecimalNeuralObservationsVerify,
    DecimalRegularizationVerify,
    InverseDynamics,
    InverseVerify,
    AccuracyProbe,
    DiagnosticsVerify,
}
#[derive(Clone, Copy, Debug, ValueEnum)]
enum VerificationDType {
    F32,
    F64,
    Decimal128,
    Decimal512,
}
#[derive(Clone, Copy, Debug, ValueEnum)]
enum HamiltonianObservation {
    FullState,
    Position,
}
impl HamiltonianObservation {
    fn observation(self) -> hamiltonian_fit::Observation {
        match self {
            Self::FullState => hamiltonian_fit::Observation::FullState,
            Self::Position => hamiltonian_fit::Observation::Position,
        }
    }
}
#[derive(Clone, Copy, Debug, ValueEnum)]
enum HamiltonianPotential {
    Duffing,
    Neural,
}
impl HamiltonianPotential {
    fn model(self) -> hamiltonian_fit::Model {
        match self {
            Self::Duffing => hamiltonian_fit::Model::Duffing,
            Self::Neural => hamiltonian_fit::Model::Neural,
        }
    }
}
impl VerificationDType {
    fn dtype(self) -> clumsy_tensor::DType {
        match self {
            Self::F32 => clumsy_tensor::DType::F32,
            Self::F64 => clumsy_tensor::DType::F64,
            Self::Decimal128 => clumsy_tensor::DType::DECIMAL128,
            Self::Decimal512 => clumsy_tensor::DType::DECIMAL512,
        }
    }
}
#[derive(Clone, Copy, Debug, ValueEnum)]
enum ProbeCase {
    Riccati,
    Matrix,
    Neural,
}
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum CoefficientEngine {
    #[default]
    GraphJvp,
    Recurrence,
}
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum OptimizerChoice {
    #[default]
    Sgd,
    NewtonCg,
    GaussNewton,
}
#[derive(Parser, Debug)]
#[command(about = "Scientific graph-jet and Hamiltonian workloads on CLUMSY_DEVICE")]
struct Args {
    #[arg(value_enum,default_value_t=Task::Verify)]
    task: Task,
    /// Scalar domain for focused verification or Hamiltonian fitting (default: f64).
    #[arg(long, value_enum)]
    dtype: Option<VerificationDType>,
    /// Potential for hamiltonian-fit (default: duffing); neural uses a four-unit sine network.
    #[arg(long, value_enum)]
    potential: Option<HamiltonianPotential>,
    /// Future observations for hamiltonian-fit (default: full state).
    #[arg(long, value_enum)]
    observe: Option<HamiltonianObservation>,
    /// Jointly fit training initial momentum from zero; held-out initial conditions stay known.
    #[arg(long)]
    learn_initial_momentum: bool,
    #[arg(long, default_value = "data/higher-order/cylinder/prepared")]
    data: PathBuf,
    /// Update budget; Hamiltonian SGD uses 200 (Duffing) or 2000 (neural), Gauss-Newton uses 20.
    #[arg(long, default_value_t = 20)]
    iterations: usize,
    #[arg(long, default_value_t = 8)]
    width: usize,
    #[arg(long, default_value_t = 32)]
    batch: usize,
    #[arg(long, default_value_t = 0.01)]
    learning_rate: f64,
    /// SGD by default; newton-cg supports neural-ode, gauss-newton supports CPU hamiltonian-fit.
    #[arg(long,value_enum,default_value_t=OptimizerChoice::Sgd)]
    optimizer: OptimizerChoice,
    /// Maximum curvature products for neural-ode --optimizer newton-cg.
    #[arg(long, default_value_t = 16)]
    cg_iterations: usize,
    /// Relative residual tolerance in each Newton-CG linear solve.
    #[arg(long, default_value_t = 1e-3)]
    cg_tolerance: f64,
    /// Diagonal damping added to the exact Hessian in Newton-CG.
    #[arg(long, default_value_t = 1e-3)]
    newton_damping: f64,
    /// Maximum step halvings in the Newton-CG backtracking search.
    #[arg(long, default_value_t = 16)]
    newton_backtracks: usize,
    #[arg(long, default_value_t = 4)]
    order: usize,
    #[arg(long, default_value_t = 4)]
    steps: usize,
    #[arg(long, default_value_t = 0.05)]
    step_size: f64,
    #[arg(long, default_value_t = 0.)]
    start_time: f64,
    #[arg(long,value_delimiter=',',conflicts_with_all=["step_size","terminal_time","mesh_weights"])]
    step_sizes: Vec<f64>,
    #[arg(long, requires = "mesh_weights", conflicts_with = "step_size")]
    terminal_time: Option<f64>,
    #[arg(long, value_delimiter = ',', requires = "terminal_time")]
    mesh_weights: Vec<f64>,
    #[arg(long,value_delimiter=',',conflicts_with_all=["steps","step_size","start_time","step_sizes","terminal_time","mesh_weights"])]
    observation_times: Vec<f64>,
    #[arg(long)]
    learn_initial_state: bool,
    #[arg(long, default_value_t = 1)]
    integration_substeps: usize,
    #[arg(long, allow_hyphen_values = true)]
    damping_raw: Option<f64>,
    #[arg(long, allow_hyphen_values = true)]
    rotation_rate: Option<f64>,
    #[arg(long, default_value_t = 73)]
    seed: u64,
    #[arg(long, default_value_t = 3)]
    regularization_order: usize,
    #[arg(long, default_value_t = 0.001)]
    regularization_weight: f64,
    #[arg(long,value_enum,default_value_t=ProbeCase::Riccati)]
    probe_case: ProbeCase,
    #[arg(long,value_enum,default_value_t=CoefficientEngine::GraphJvp)]
    coefficient_engine: CoefficientEngine,
    #[arg(long, default_value_t = 1)]
    probe_repeats: usize,
    #[arg(long)]
    quiet_stages: bool,
    #[arg(long)]
    output: Option<PathBuf>,
    #[command(flatten)]
    experiment: experiment::Options,
}
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn index(&mut self, n: usize) -> usize {
        assert!(n > 0);
        let n = n as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            let x = self.next();
            if x >= threshold {
                return (x % n) as usize;
            }
        }
    }
}
async fn values(x: &Tensor) -> Result<Vec<f64>> {
    Ok(x.detach()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn values_many(tensors: &[Tensor]) -> Result<Vec<Vec<f64>>> {
    let mut result = Vec::new();
    for tensor in tensors {
        result.push(values(tensor).await?);
    }
    Ok(result)
}
async fn zeros(x: &Tensor) -> Result<Tensor> {
    let ctx = Execution::from_tensor(x);
    let zero = match x.dtype() {
        clumsy_tensor::DType::F64 => ctx.scalar(0.).await?,
        clumsy_tensor::DType::DECIMAL512 => ctx.scalar(execution::Decimal::ZERO).await?,
        _ => anyhow::bail!("scientific zero requires F64 or DECIMAL512"),
    };
    zero.broadcast_as(&x.layout().dims().collect::<Vec<_>>())
}
async fn number(x: &Tensor) -> Result<f64> {
    ensure!(x.numel() == 1, "expected scalar");
    let v = values(x).await?[0];
    ensure!(v.is_finite(), "nonfinite scalar");
    Ok(v)
}
fn close(actual: f64, expected: f64, tolerance: f64) -> Result<()> {
    ensure!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance * expected.abs().max(1.),
        "reference mismatch: {actual} != {expected}, tolerance {tolerance}"
    );
    Ok(())
}
async fn finite(p: &[Tensor]) -> Result<()> {
    for x in p {
        ensure!(values(x).await?.iter().all(|v| v.is_finite()), "nonfinite tensor");
    }
    Ok(())
}
fn leaves(p: &[Tensor]) -> Result<Parameters> {
    p.iter().map(|p| p.detach().with_grad()).collect()
}
async fn update<T: clumsy_tensor::TensorElement>(p: &[Tensor], g: &[Tensor], rate: T) -> Result<Parameters>
where
    clumsy_compute::ops::Mul: clumsy_compute::ops::BinaryOp<T>,
{
    ensure!(p.len() == g.len(), "gradient tuple length");
    no_grad(async {
        let mut result = Vec::new();
        for (p, g) in p.iter().zip(g) {
            result.push(p.sub(&g.mul_scalar(rate).await?).await?);
        }
        Ok(result)
    })
    .await
}
async fn dot(a: &[Tensor], b: &[Tensor]) -> Result<f64> {
    ensure!(a.len() == b.len(), "dot tuple length");
    let mut sum = 0.;
    for (a, b) in a.iter().zip(b) {
        let a = values(a).await?;
        let b = values(b).await?;
        ensure!(a.len() == b.len(), "dot shape");
        sum += a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    }
    Ok(sum)
}
// Scale before squaring; finite entries can have an overflowing squared norm.
async fn gradient_l2(gradient: &[Tensor]) -> Result<f64> {
    let mut scale = 0f64;
    let mut sum = 1f64;
    for tensor in gradient {
        for value in values(tensor).await? {
            ensure!(value.is_finite(), "nonfinite gradient norm input");
            let value = value.abs();
            if value > scale {
                sum = 1. + sum * (scale / value).powi(2);
                scale = value;
            } else if value > 0. {
                sum += (value / scale).powi(2);
            }
        }
    }
    let norm = scale * sum.sqrt();
    ensure!(norm.is_finite(), "gradient norm exceeds F64 range");
    Ok(norm)
}
async fn parameters(ctx: &Execution, input: usize, width: usize, output: usize, seed: u64) -> Result<Parameters> {
    // Reference runs draw from one continuous stream, even for zero biases.
    // The trainer makes fresh gradient leaves from these untracked initial values.
    let mut rng = Random(seed);
    let mut block = async |shape: &[usize]| {
        let scale = match shape {
            [fan_in, _] => (3. / *fan_in as f64).sqrt(),
            _ => 0.,
        };
        let values = (0..shape.iter().product())
            .map(|_| (2. * rng.unit() - 1.) * scale)
            .collect::<Vec<_>>();
        ctx.tensor(&values, shape).await
    };
    Ok(vec![
        block(&[input, width]).await?,
        block(&[width]).await?,
        block(&[width, output]).await?,
        block(&[output]).await?,
    ])
}
async fn mlp(p: &[Tensor], x: &Tensor) -> Result<Tensor> {
    let [w1, b1, w2, b2] = p else {
        anyhow::bail!("MLP parameter blocks");
    };
    seq()
        .add(Linear::from_matmul(w1.clone(), Some(b1.clone()))?.with_activation(Activation::TanhAccurate))
        .add(Linear::from_matmul(w2.clone(), Some(b2.clone()))?)
        .forward_single(x)
        .await
}
async fn report_parameters(p: &[Tensor]) -> Result<Value> {
    let mut result = Vec::new();
    for p in p {
        result.push(json!({"shape":p.layout().dims().collect::<Vec<_>>(),"values":values(p).await?}));
    }
    Ok(Value::Array(result))
}
fn newton_config(args: &Args) -> NewtonCgConfig<f64> {
    NewtonCgConfig {
        cg: CgConfig {
            max_iterations: args.cg_iterations,
            relative_tolerance: args.cg_tolerance,
            ..Default::default()
        },
        damping: args.newton_damping,
        max_backtracks: args.newton_backtracks,
        ..Default::default()
    }
}
fn newton_configuration(args: &Args) -> Value {
    let config = newton_config(args);
    json!({"cg":{"max_iterations":config.cg.max_iterations,"relative_tolerance":config.cg.relative_tolerance,
        "absolute_tolerance":config.cg.absolute_tolerance},"damping":config.damping,
        "gradient_tolerance":config.gradient_tolerance,"initial_step":config.initial_step,
        "backtrack_factor":config.backtrack_factor,"armijo":config.armijo,"max_backtracks":config.max_backtracks})
}
fn protocol(args: &Args, fixed: Value) -> Value {
    let mut value = json!({"task":format!("{:?}",args.task),"model":"tanh-mlp-v1","seed":args.seed,"width":args.width,
        "batch":args.batch,"learning_rate_bits":args.learning_rate.to_bits(),"optimizer":"fixed-sgd-v1","fixed":fixed});
    if matches!(args.optimizer, OptimizerChoice::NewtonCg) {
        value["optimizer"] = json!("damped-newton-cg-v1");
        value.as_object_mut().unwrap().remove("learning_rate_bits");
        value["newton_cg"] = newton_configuration(args);
    }
    if matches!(args.task, Task::NeuralOde | Task::NeuralDynamics) {
        value["solver"] = json!({"order":args.order,"steps":args.steps,"step_size_bits":args.step_size.to_bits(),"start_time_bits":args.start_time.to_bits(),
            "coefficient_engine":format!("{:?}",args.coefficient_engine)});
    }
    if matches!(args.task, Task::NeuralDynamics) {
        value["regularizer"] =
            json!({"order":args.regularization_order,"weight_bits":args.regularization_weight.to_bits()});
    }
    value
}
async fn directional_check(
    name: &str,
    initial: &[Tensor],
    objective: impl AsyncFn(&[Tensor]) -> Result<Tensor>,
) -> Result<Value> {
    let original = values_many(initial).await?;
    let p = leaves(initial)?;
    let loss = objective(&p).await?;
    let gradient = grad(&loss, &p.iter().collect::<Vec<_>>()).await?;
    finite(&gradient).await?;
    let mut rng = Random(97);
    let mut direction = Vec::new();
    for x in &p {
        direction.push(
            Execution::from_tensor(x)
                .tensor(
                    &(0..x.numel()).map(|_| (2. * rng.unit() - 1.) * 0.1).collect::<Vec<_>>(),
                    &x.layout().dims().collect::<Vec<_>>(),
                )
                .await?,
        );
    }
    let exact = dot(&gradient, &direction).await?;
    ensure!(exact.abs() > 1e-8, "{name}: vacuous directional gradient");
    let mut checks = Vec::new();
    for epsilon in [1e-4, 1e-5] {
        let plus = number(&objective(&update(initial, &direction, -epsilon).await?).await?).await?;
        let minus = number(&objective(&update(initial, &direction, epsilon).await?).await?).await?;
        let numeric = (plus - minus) / (2. * epsilon);
        close(exact, numeric, 3e-6)?;
        checks.push(json!({"epsilon":epsilon,"finite_difference":numeric,"absolute_error":(exact-numeric).abs()}));
    }
    ensure!(values_many(initial).await? == original, "objective mutated parameters");
    Ok(json!({"case":name,"directional_gradient":exact,"gradient_l2":gradient_l2(&gradient).await?,"checks":checks}))
}
// VmHWM belongs to the post-exec address space; wait4 also retains pre-exec usage.
fn process_memory() -> Value {
    let status = std::fs::read_to_string("/proc/self/status").ok();
    let field = |name: &str| {
        status
            .as_ref()
            .and_then(|s| s.lines().find(|s| s.starts_with(name)))
            .and_then(|s| s.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u64>().ok())
    };
    json!({"peak_rss_kib":field("VmHWM:"),"rss_kib":field("VmRSS:"),
        "scope":"Linux /proc/self/status post-exec address space; kernel RSS accounting, whole process, not graph allocation"})
}
// The new entry points reuse the established F64 verification suites and the
// fixed decimal workloads. Their inputs and checks are intentionally reported
// separately. Full MPFR qualification of the decimal reports remains in
// big_decimal_taylor_green and big_decimal_neural_ode tests.
async fn focused_verification(ctx: &Execution, task: Task, dtype: VerificationDType) -> Result<Value> {
    if matches!(task, Task::HamiltonianVerify) {
        return hamiltonian::run(&ctx.device, dtype.dtype()).await;
    }
    let (mut report, scope, configuration) = match (task, dtype) {
        (Task::PhysicsVerify, VerificationDType::F64) => (
            physics::verify(ctx).await?,
            "Taylor-Green fields and residuals; polynomial, normalization and neural objective checks",
            json!({"inputs":"fixed F64 reference and finite-difference cases"}),
        ),
        (Task::OdeVerify, VerificationDType::F64) => (
            ode::verify(ctx).await?,
            "Riccati, time-dependent, matrix and exponential rollouts; neural parameter and initial-state checks",
            json!({"inputs":"fixed F64 reference and finite-difference cases","solver_orders":[2,4]}),
        ),
        (Task::PhysicsVerify, VerificationDType::Decimal512) => {
            let outcome = decimal_taylor_green::run(&ctx.device).await?;
            (
                json!({"precision":decimal_taylor_green::Decimal::max_precision(),
                "values":decimal_taylor_green::exact_report(&outcome)}),
                "Exact-input Taylor-Green fields, coordinate jets, residuals and retained derivatives; no time integration",
                json!({"inputs":"exact coefficient/scale construction with 1e-100 tails","coordinates":3,
                    "time_order":1,"spatial_order":2,"time_integration":false}),
            )
        }
        (Task::OdeVerify, VerificationDType::Decimal512) => {
            let outcome = decimal_neural_ode::run(&ctx.device).await?;
            (
                json!({"precision":decimal_neural_ode::Decimal::max_precision(),
                "order":decimal_neural_ode::ORDER,"steps":decimal_neural_ode::STEPS,
                "loss_before":format!("{:e}",outcome.values["loss"][0]),
                "loss_after":format!("{:e}",outcome.values["loss_after"][0]),
                "tail_loss_delta":format!("{:e}",outcome.values["tail_loss_delta"][0]),
                "values":decimal_neural_ode::exact_report(&outcome)}),
                "Fixed exact-input neural ODE rollout, retained Hessian products and one SGD update",
                json!({"inputs":"exact coefficient/scale construction with a 1e-100 parameter tail",
                    "order":decimal_neural_ode::ORDER,"steps":decimal_neural_ode::STEPS,"step_size":["125",3],
                    "batch":1,"width":2,"updates":1,"learning_rate":["1",2],"coefficient_engine":"Recurrence"}),
            )
        }
        _ => anyhow::bail!("physics-verify and ode-verify support f64 or decimal512"),
    };
    report["status"] = json!(if matches!(dtype, VerificationDType::F64) {
        "verified"
    } else {
        "completed"
    });
    report["device"] = json!(format!("{:?}", ctx.device));
    report["scope"] = json!(scope);
    report["configuration"] = configuration;
    report["configuration"]["task"] = json!(format!("{task:?}"));
    Ok(report)
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let command = Args::command();
    let matches = command.clone().get_matches();
    let mut args = Args::from_arg_matches(&matches)?;
    let fitting = matches!(args.task, Task::HamiltonianFit);
    ensure!(
        fitting || args.potential.is_none(),
        "--potential requires hamiltonian-fit"
    );
    ensure!(fitting || args.observe.is_none(), "--observe requires hamiltonian-fit");
    ensure!(
        fitting || !args.learn_initial_momentum,
        "--learn-initial-momentum requires hamiltonian-fit"
    );
    let observation = args.observe.unwrap_or(HamiltonianObservation::FullState).observation();
    let potential = args.potential.unwrap_or(HamiltonianPotential::Duffing).model();
    let focused = matches!(
        args.task,
        Task::PhysicsVerify | Task::OdeVerify | Task::HamiltonianVerify | Task::HamiltonianFit
    );
    ensure!(
        !matches!(args.optimizer, OptimizerChoice::GaussNewton) || fitting,
        "--optimizer gauss-newton requires hamiltonian-fit"
    );
    ensure!(
        !fitting || !matches!(args.optimizer, OptimizerChoice::NewtonCg),
        "hamiltonian-fit supports --optimizer sgd or gauss-newton"
    );
    let fit_optimizer = if matches!(args.optimizer, OptimizerChoice::GaussNewton) {
        hamiltonian_fit::Optimizer::GaussNewton
    } else {
        hamiltonian_fit::Optimizer::Sgd
    };
    if fitting && matches.value_source("iterations") != Some(ValueSource::CommandLine) {
        args.iterations = fit_optimizer.default_iterations(potential);
    }
    ensure!(
        focused || args.dtype.is_none(),
        "--dtype is supported only by physics-verify, ode-verify, hamiltonian-verify and hamiltonian-fit"
    );
    if focused {
        for argument in command.get_arguments() {
            let id = argument.get_id().as_str();
            if !(matches!(id, "task" | "dtype" | "output")
                || fitting
                    && matches!(
                        id,
                        "iterations" | "potential" | "optimizer" | "observe" | "learn_initial_momentum"
                    ))
            {
                ensure!(
                    matches.value_source(id) != Some(ValueSource::CommandLine),
                    "--{} does not apply to this focused workload; use --dtype, optional --output, and --iterations/--potential/--optimizer/--observe/--learn-initial-momentum for hamiltonian-fit",
                    argument.get_long().unwrap_or(id)
                );
            }
        }
    }
    let verification_dtype = args.dtype.unwrap_or(VerificationDType::F64);
    let execution = Execution::from_env()?;
    let ctx = &execution;
    ensure!(
        matches.value_source("optimizer") != Some(ValueSource::CommandLine)
            || fitting
            || matches!(args.task, Task::NeuralOde),
        "optimizer options require neural-ode or hamiltonian-fit"
    );
    for id in ["cg_iterations", "cg_tolerance", "newton_damping", "newton_backtracks"] {
        ensure!(
            matches.value_source(id) != Some(ValueSource::CommandLine) || matches!(args.task, Task::NeuralOde),
            "CG tuning flags require neural-ode; Hamiltonian Gauss-Newton uses typed defaults"
        );
    }
    if matches!(args.optimizer, OptimizerChoice::GaussNewton) {
        ensure!(
            matches!(ctx.device.as_ref(), clumsy_tensor::DeviceRef::Cpu),
            "Hamiltonian Gauss-Newton currently requires CPU"
        );
    }
    if matches!(args.optimizer, OptimizerChoice::NewtonCg) {
        ensure!(
            matches!(ctx.device.as_ref(), clumsy_tensor::DeviceRef::Cpu),
            "Newton-CG scientific training currently requires CPU"
        );
        ensure!(
            matches.value_source("learning_rate") != Some(ValueSource::CommandLine),
            "--learning-rate applies to SGD; Newton-CG selects its step by backtracking"
        );
        newton_config(&args).validate()?;
    } else {
        for id in ["cg_iterations", "cg_tolerance", "newton_damping", "newton_backtracks"] {
            ensure!(
                matches.value_source(id) != Some(ValueSource::CommandLine),
                "CG and Newton options require --optimizer newton-cg"
            );
        }
    }
    if higher_order_verify::enabled()? {
        ensure!(
            matches!(args.task, Task::Verify),
            "CLUMSY_HIGHER_ORDER_VERIFY requires the verify task"
        );
        args.experiment.validate(false, &args.output)?;
        ensure!(
            args.output.is_none(),
            "reference verification writes under target/higher-order-verify"
        );
        let mut export = higher_order_verify::Export::new("scientific")?;
        let cases = reference::export(ctx, &mut export).await?;
        return export.finish(cases);
    }
    if matches!(args.task, Task::InverseDynamics) && !args.observation_times.is_empty() {
        args.steps = args.observation_times.len();
    }
    ensure!(
        args.iterations > 0 && args.width > 0 && args.width <= 64 && args.batch > 0 && args.batch <= 4096,
        "invalid workload size"
    );
    ensure!(
        (1..=8).contains(&args.order) && args.steps > 0 && args.steps <= 64,
        "this qualification runner supports order 1..8 and steps 1..64"
    );
    ensure!(
        args.learning_rate.is_finite() && args.learning_rate > 0. && args.step_size.is_finite() && args.step_size > 0.,
        "invalid step size"
    );
    ensure!(args.start_time.is_finite(), "invalid start time");
    ensure!(
        (args.observation_times.is_empty()
            && !args.learn_initial_state
            && args.integration_substeps == 1
            && args.damping_raw.is_none()
            && args.rotation_rate.is_none())
            || matches!(args.task, Task::InverseDynamics),
        "inverse options require inverse-dynamics"
    );
    ensure!(
        (1..=16).contains(&args.integration_substeps) && args.steps * args.integration_substeps <= 64,
        "inverse refinement supports 1..16 substeps and at most 64 integration intervals"
    );
    ensure!(
        !matches!(args.task, Task::InverseDynamics) || args.start_time == 0.,
        "inverse observations use elapsed times from zero"
    );
    ensure!(
        (args.step_sizes.is_empty() && args.terminal_time.is_none() && args.mesh_weights.is_empty())
            || matches!(args.task, Task::NeuralOde | Task::NeuralDynamics),
        "time-grid options require a neural rollout workload"
    );
    ensure!(
        [3, 4].contains(&args.regularization_order)
            && args.regularization_weight.is_finite()
            && args.regularization_weight >= 0.,
        "invalid trajectory regularizer"
    );
    ensure!((1..=32).contains(&args.probe_repeats), "invalid probe repeat count");
    args.experiment.validate(
        matches!(
            args.task,
            Task::NavierStokes | Task::Cylinder | Task::NeuralOde | Task::NeuralDynamics | Task::InverseDynamics
        ),
        &args.output,
    )?;
    // Focused workloads do not create or resume an experiment checkpoint.
    let producer = if focused {
        Value::Null
    } else {
        experiment::producer(&[
            ("examples/scientific.rs", include_bytes!("scientific.rs")),
            (
                "examples/common/scientific_fields.rs",
                include_bytes!("common/scientific_fields.rs"),
            ),
            (
                "examples/scientific/execution.rs",
                include_bytes!("scientific/execution.rs"),
            ),
            (
                "examples/scientific/physics.rs",
                include_bytes!("scientific/physics.rs"),
            ),
            ("examples/scientific/data.rs", include_bytes!("scientific/data.rs")),
            ("examples/scientific/ode.rs", include_bytes!("scientific/ode.rs")),
            (
                "examples/scientific/dynamics.rs",
                include_bytes!("scientific/dynamics.rs"),
            ),
            (
                "examples/scientific/coefficients.rs",
                include_bytes!("scientific/coefficients.rs"),
            ),
            (
                "examples/scientific/rollout.rs",
                include_bytes!("scientific/rollout.rs"),
            ),
            (
                "examples/scientific/controls.rs",
                include_bytes!("scientific/controls.rs"),
            ),
            (
                "examples/scientific/inverse.rs",
                include_bytes!("scientific/inverse.rs"),
            ),
            (
                "examples/scientific/inverse_verify.rs",
                include_bytes!("scientific/inverse_verify.rs"),
            ),
            (
                "examples/scientific/time_grid.rs",
                include_bytes!("scientific/time_grid.rs"),
            ),
            ("examples/scientific/grid.rs", include_bytes!("scientific/grid.rs")),
            (
                "examples/scientific/decimal_grid.rs",
                include_bytes!("scientific/decimal_grid.rs"),
            ),
            (
                "examples/scientific/diagnostics.rs",
                include_bytes!("scientific/diagnostics.rs"),
            ),
            (
                "examples/scientific/decimal_normalization.rs",
                include_bytes!("scientific/decimal_normalization.rs"),
            ),
            (
                "examples/scientific/decimal_checkpoint.rs",
                include_bytes!("scientific/decimal_checkpoint.rs"),
            ),
            (
                "examples/scientific/decimal_inverse.rs",
                include_bytes!("scientific/decimal_inverse.rs"),
            ),
            (
                "examples/scientific/decimal_regularization.rs",
                include_bytes!("scientific/decimal_regularization.rs"),
            ),
            (
                "tests/fixtures/decimal_regularization_512.json",
                include_bytes!("../tests/fixtures/decimal_regularization_512.json"),
            ),
            (
                "examples/scientific/decimal_neural_observations.rs",
                include_bytes!("scientific/decimal_neural_observations.rs"),
            ),
            (
                "tests/fixtures/decimal_neural_observations_512.json",
                include_bytes!("../tests/fixtures/decimal_neural_observations_512.json"),
            ),
            (
                "tests/fixtures/decimal_observations_512.json",
                include_bytes!("../tests/fixtures/decimal_observations_512.json"),
            ),
            (
                "tests/fixtures/decimal_checkpoint_512.json",
                include_bytes!("../tests/fixtures/decimal_checkpoint_512.json"),
            ),
            (
                "tests/fixtures/decimal_normalization_512.json",
                include_bytes!("../tests/fixtures/decimal_normalization_512.json"),
            ),
            (
                "tests/fixtures/decimal_time_grid_512.json",
                include_bytes!("../tests/fixtures/decimal_time_grid_512.json"),
            ),
            (
                "examples/scientific/accuracy.rs",
                include_bytes!("scientific/accuracy.rs"),
            ),
            ("examples/common/experiment.rs", include_bytes!("common/experiment.rs")),
            ("package/Cargo.toml", include_bytes!("../Cargo.toml")),
            (
                "examples/common/decimal_codec.rs",
                include_bytes!("common/decimal_codec.rs"),
            ),
            ("workspace/Cargo.toml", include_bytes!("../../Cargo.toml")),
            ("Cargo.lock", include_bytes!("../../Cargo.lock")),
        ])?
    };
    let initial_memory = process_memory();
    let start = Instant::now();
    let mut report = match args.task {
        Task::PhysicsVerify | Task::OdeVerify | Task::HamiltonianVerify => {
            focused_verification(ctx, args.task, verification_dtype).await?
        }
        Task::HamiltonianFit => {
            hamiltonian_fit::run(
                &ctx.device,
                verification_dtype.dtype(),
                args.iterations,
                hamiltonian_fit::FitOptions {
                    model: potential,
                    optimizer: fit_optimizer,
                    observation,
                    learn_initial_momentum: args.learn_initial_momentum,
                },
            )
            .await?
        }
        Task::Verify => {
            let physics = physics::verify(ctx).await?;
            println!("SCIENTIFIC_PHYSICS_REFERENCES_OK");
            let ode = ode::verify(ctx).await?;
            println!("SCIENTIFIC_ODE_REFERENCES_OK");
            let data = data::Cylinder::load(ctx, &args.data)
                .await?
                .check_contracts(ctx)
                .await?;
            json!({"status":"verified","physics":physics,"ode":ode,"cylinder":data})
        }
        Task::NavierStokes => physics::train(ctx, &args, &producer).await?,
        Task::Cylinder => data::train(ctx, &args, &producer).await?,
        Task::NeuralOde => ode::train(ctx, &args, &producer).await?,
        Task::DynamicsVerify => dynamics::verify(ctx, args.coefficient_engine).await?,
        Task::CoefficientVerify => coefficients::verify(ctx).await?,
        Task::RolloutVerify => dynamics::verify_rollouts(ctx).await?,
        Task::ControlsVerify => dynamics::verify_controls(ctx).await?,
        Task::GridVerify => dynamics::verify_grid(ctx).await?,
        Task::DecimalGridVerify => decimal_grid::verify(ctx).await?,
        Task::DecimalNormalizationVerify => decimal_normalization::verify(ctx).await?,
        Task::DecimalCheckpointVerify => decimal_checkpoint::verify(ctx, &producer).await?,
        Task::DecimalInverseVerify => dynamics::verify_decimal_inverse(ctx, &producer).await?,
        Task::DecimalRegularizationVerify => dynamics::verify_decimal_regularization(ctx).await?,
        Task::DecimalNeuralObservationsVerify => decimal_neural_observations::verify(ctx, &producer).await?,
        Task::InverseVerify => dynamics::verify_inverse(ctx).await?,
        Task::AccuracyProbe => accuracy::run(ctx).await?,
        Task::DiagnosticsVerify => accuracy::diagnostics(ctx).await?,
        Task::InverseDynamics => dynamics::train_inverse(ctx, &args, &producer).await?,
        Task::NeuralDynamics => dynamics::train(ctx, &args, &producer).await?,
        Task::OrderProbe => dynamics::probe(ctx, &args).await?,
    };
    ctx.device.synchronize().await?;
    let dtype = if focused {
        match verification_dtype {
            VerificationDType::F32 => "F32",
            VerificationDType::F64 => "F64",
            VerificationDType::Decimal128 => "DECIMAL128",
            VerificationDType::Decimal512 => "DECIMAL512",
        }
    } else if matches!(
        args.task,
        Task::DecimalGridVerify
            | Task::DecimalNormalizationVerify
            | Task::DecimalCheckpointVerify
            | Task::DecimalInverseVerify
            | Task::DecimalNeuralObservationsVerify
            | Task::DecimalRegularizationVerify
    ) {
        "DECIMAL512"
    } else {
        "F64"
    };
    report["backend"] = json!(ctx.backend());
    report["dtype"] = json!(dtype);
    report["schema"] = json!("scientific-workload-v2");
    if !focused {
        report["producer"] = producer;
    }
    report["total_seconds"] = json!(start.elapsed().as_secs_f64());
    report["process_memory"] = json!({"initial":initial_memory,"final":process_memory()});
    if !focused {
        report["configuration"] = json!({"task":format!("{:?}",args.task),"iterations":args.iterations,"width":args.width,
        "batch":args.batch,"learning_rate":args.learning_rate,"order":args.order,"steps":args.steps,
        "step_size":args.step_size,"start_time":args.start_time,"seed":args.seed,"regularization_order":args.regularization_order,
        "step_sizes":args.step_sizes,"terminal_time":args.terminal_time,"mesh_weights":args.mesh_weights,
        "observation_times":args.observation_times,"learn_initial_state":args.learn_initial_state,"damping_raw":args.damping_raw,"rotation_rate":args.rotation_rate,
        "integration_substeps":args.integration_substeps,
        "regularization_weight":args.regularization_weight,"probe_case":format!("{:?}",args.probe_case),
        "coefficient_engine":format!("{:?}",args.coefficient_engine),"probe_repeats":args.probe_repeats,"quiet_stages":args.quiet_stages});
    }
    if matches!(args.task, Task::DecimalGridVerify) {
        report["configuration"] = json!({"task":"DecimalGridVerify","order":3,"steps":3,"inputs":"exact coefficient/scale fixture",
            "engines":["GraphJvp","Recurrence"],"grids":["uniform","explicit","normalized"]});
    }
    if matches!(args.task, Task::DecimalNormalizationVerify) {
        report["configuration"] = json!({"task":"DecimalNormalizationVerify","inputs":"exact coefficient/scale fixture",
            "field":"amplitude * normalized_coordinates^3","layouts":["contiguous","offset-transposed"],"diagnostics":"detached host inspection"});
    }
    if matches!(args.task, Task::DecimalCheckpointVerify) {
        report["configuration"] = json!({"task":"DecimalCheckpointVerify","inputs":"exact coefficient/scale fixture",
            "updates":2,"rate":["125",3],"sampled_weights":[2,1],"modes":["fresh","resume","evaluation-only"],"format":"logical shape and stored decimal parts"});
    }
    if matches!(args.task, Task::DecimalInverseVerify) {
        report["configuration"] = json!({"task":"DecimalInverseVerify","inputs":"exact coefficient/scale fixture","updates":2,
            "order":3,"observations":2,"substeps":2,"batch":2,"rate":["625",4],"engines":["GraphJvp","Recurrence"],
            "model":"damped rotation; raw damping and raw initial-state square producers","targets":"fixed analytic snapshots"});
    }
    if matches!(args.task, Task::DecimalNeuralObservationsVerify) {
        report["configuration"] = json!({"task":"DecimalNeuralObservationsVerify","inputs":"exact coefficient/scale fixture","updates":2,
            "order":3,"observations":2,"batch":2,"width":1,"rate":["2",0],"engines":["GraphJvp","Recurrence"],
            "model":"3-1-2 accurate tanh MLP; hidden bias square producer","targets":"fixed analytic snapshots"});
    }
    if matches!(args.task, Task::DecimalRegularizationVerify) {
        report["configuration"] = json!({"task":"DecimalRegularizationVerify","inputs":"exact coefficient/scale fixture","order":2,
            "regularizer_orders":[3,4],"batch":2,"width":1,"updates":1,"refinement_orders":[2,4],"refinement_steps":[2,4,8],
            "model":"3-1-2 accurate tanh MLP; squared hidden bias, mesh and regularizer weight","targets":"fixed analytic snapshots"});
    }
    if let Some(path) = &args.output {
        experiment::publish(path, &serde_json::to_vec_pretty(&report)?)?;
    }
    let mut summary = report.clone();
    if let Some(object) = summary.as_object_mut() {
        for key in [
            "trace",
            "initial_parameters",
            "parameters",
            "training_samples",
            "observations",
        ] {
            if !(fitting && matches!(key, "initial_parameters" | "parameters")) {
                object.remove(key);
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&summary)?);
    println!("SCIENTIFIC_WORKLOAD_OK {} {dtype}", ctx.backend());
    Ok(())
}
