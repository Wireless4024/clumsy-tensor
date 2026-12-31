//! Train a simply supported beam PINN with AdamW or CPU Newton–CG.
//!
//! Solve `u'''' = (2 pi)^4 sin(2 pi x)` on [0, 1], with `u = u'' = 0` at
//! both ends. The exact solution is `sin(2 pi x)`. One Taylor sweep gives
//! `u`, `u'' = 2 c_2` and `u'''' = 24 c_4` at every collocation point.
//!
//! `CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --example taylor_pinn -- 8 4 32 1`
//! selects steps, interior points, width and timing batch size. Add
//! `--optimizer newton-cg --newton-damping 32` or `--output path.json`.

use clumsy_nn::*;
use std::f64::consts::{
    PI,
    TAU,
};
use std::time::Instant;

const SEED: u64 = 7;

fn beam_network(width: usize) -> SequentialConfig {
    let layer = |inputs, outputs, activation| {
        // Xavier normal, dividing before sqrt to reproduce the reference F64 draws.
        let std = (2. / (inputs + outputs) as f64).sqrt();
        LinearConfig::new(inputs, outputs)
            .with_activation(activation)
            .builder()
            .in_matmul_order()
            .with_weight_init(Init::Normal { mean: 0., std })
            .with_bias_init(Init::Zeros)
    };
    SequentialConfig::new()
        .add("input", layer(1, width, Activation::TanhAccurate))
        .add("hidden", layer(width, width, Activation::TanhAccurate))
        .add("output", layer(width, 1, Activation::Linear))
}

// The report and CG dot products use forward order, not alphabetical order.
const BLOCKS: [&str; 6] = [
    "input.weight",
    "input.bias",
    "hidden.weight",
    "hidden.bias",
    "output.weight",
    "output.bias",
];

/// Keep the change of coordinates inside the graph so each x derivative includes a factor of 2 pi.
async fn beam_field(model: &Sequential, x: &Tensor) -> Result<Tensor> {
    let z = x.mul_scalar(TAU).await?.add_scalar(-PI).await?;
    model.forward_single(&z).await
}

/// The interior rows enforce the equation; the last two rows enforce the boundary conditions.
async fn beam_objective(model: &Sequential, x: &Tensor, target: &Tensor) -> Result<Tensor> {
    let points = target.dim(0)?;
    let rows = taylor_rows(async |x| beam_field(model, x).await, x, 4).await?;

    // Scale out the powers of 2 pi so all three terms are of comparable size.
    let fourth = rows.derivative(4, 0).await?.narrow(0, 0, points)?;
    let residual = fourth.mul_scalar(1. / TAU.powi(4)).await?.sub(target).await?;
    let ends = rows.coefficient(0, 0)?.narrow(0, points, 2)?;
    let displacement_loss = ends.sqr().await?.sum(.., false).await?;
    let bending = rows
        .derivative(2, 0)
        .await?
        .narrow(0, points, 2)?
        .mul_scalar(1. / TAU.powi(2))
        .await?;
    let bending_loss = bending.sqr().await?.sum(.., false).await?;
    let boundary_loss = displacement_loss.add(&bending_loss).await?;
    residual.sqr().await?.mean(.., false).await?.add(&boundary_loss).await
}

fn adamw_config() -> AdamWConfig<f64> {
    AdamWConfig {
        learning_rate: 5e-3,
        weight_decay: 0.,
        ..Default::default()
    }
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let device = Device::from_env()?;
    let newton_config = args.validate(&device)?;
    let jet_budget = jet_budget_gib()?;
    args.print_header(&device, jet_budget);

    let network = beam_network(args.width);
    let store = VarStore::for_training()?;
    let variables = VarBuilder::from_store(store.clone(), DType::F64, device.clone()).with_rng(Rng::new(SEED));
    let model = network.clone().load(variables.clone()).await?;
    let parameters = store.parameters().select_names(&BLOCKS)?;

    let checks = verify_derivatives(&model, &device).await?;
    benchmark_operators(&model, &parameters, &device, &args, jet_budget).await?;

    // Interior midpoints first, then the two ends.
    let mut points = (0..args.points)
        .map(|i| (i as f64 + 0.5) / args.points as f64)
        .collect::<Vec<_>>();
    points.extend([0., 1.]);
    let x = column(&points, &device).await?;
    let target = x.narrow(0, 0, args.points)?.mul_scalar(TAU).await?.sin().await?;
    let objective = async |model: &Sequential| beam_objective(model, &x, &target).await;

    let initial_loss = no_grad(objective(&model)).await?;
    let mut report = Report::start(&parameters, initial_loss, args.output.is_some()).await?;

    let start = Instant::now();
    match args.optimizer {
        OptimizerChoice::AdamW => {
            let mut optimizer = AdamW::new_typed(parameters, adamw_config(), variables.pp("optimizer")).await?;
            for _ in 0..args.steps {
                let loss = objective(&model).await?;
                let before = scalar(&loss).await?;
                // Each Taylor sweep creates a fresh shift leaf. Keep its gradient for one step only.
                let gradients = backward(&loss, None, BackwardMode::Detached).await?;
                drop(loss);
                let updated = optimizer.step(&gradients).await?;
                anyhow::ensure!(updated == BLOCKS.len(), "missing beam gradient");
                report.adamw(before);
            }
        }
        OptimizerChoice::NewtonCg => {
            let mut optimizer = NewtonCg::new(parameters, newton_config)?;
            for _ in 0..args.steps {
                let step = optimizer.step(&network, objective).await?;
                report.newton(&step);
                if step.status != NewtonCgStatus::Accepted {
                    break;
                }
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let final_loss = no_grad(objective(&model)).await?;
    report
        .finish(&args, newton_config, checks, &model, &final_loss, seconds)
        .await
}

// Boilerplate: Taylor seeds, command-line options, cross-checks, timings and reports.

use clumsy_tensor::autograd::{
    BackwardMode,
    ConstantOutputs,
    TaylorRows,
    backward,
    direction_coefficients,
    grad,
    jet_graph,
    taylor_graph_with,
};
use clumsy_tensor::operation::creation;

/// Expand field(x + t) for every row, retaining the graph for parameter gradients.
async fn taylor_rows(
    field: impl AsyncFnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    order: usize,
) -> Result<TaylorRows> {
    let seeds = direction_coefficients(&creation::ones_like(x).await?, order).await?;
    let seeds = seeds.iter().collect::<Box<[_]>>();
    TaylorRows::new(
        taylor_graph_with(&[x], &[&seeds], ConstantOutputs::Reject, async |q| {
            Ok(vec![field(&q[0]).await?])
        })
        .await?,
    )
}

/// The same coefficients by repeated JVP (reference composition, cost grows with order).
async fn jet_rows(field: impl AsyncFnOnce(&Tensor) -> Result<Tensor>, x: &Tensor, order: usize) -> Result<TaylorRows> {
    let seeds = direction_coefficients(&creation::ones_like(x).await?, order).await?;
    let seeds = seeds.iter().collect::<Box<[_]>>();
    TaylorRows::new(
        jet_graph(&[x], &[&seeds], ConstantOutputs::Reject, async |q| {
            Ok(vec![field(&q[0]).await?])
        })
        .await?,
    )
}

async fn column(values: &[f64], device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(values, &[values.len(), 1], device).await
}

async fn host(value: &Tensor) -> Result<Box<[f64]>> {
    let cpu = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
    Ok(Box::from(&*cpu.as_slice::<f64>()?))
}

// Command-line options
use clap::Parser;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum OptimizerChoice {
    #[value(name = "adamw")]
    AdamW,
    NewtonCg,
}

#[derive(Parser)]
#[command(about = "Taylor-mode beam PINN with AdamW or CPU Newton-CG")]
struct Args {
    #[arg(default_value_t = 3000)]
    steps: usize,
    #[arg(default_value_t = 64)]
    points: usize,
    #[arg(default_value_t = 32)]
    width: usize,
    #[arg(default_value_t = 4096)]
    cost_batch: usize,
    #[arg(long, value_enum, default_value = "adamw")]
    optimizer: OptimizerChoice,
    /// Newton-CG iteration limit (default: 16).
    #[arg(long)]
    cg_iterations: Option<usize>,
    /// Newton-CG relative residual tolerance (default: 0.001).
    #[arg(long)]
    cg_tolerance: Option<f64>,
    /// Newton-CG diagonal damping (default: 0.001).
    #[arg(long)]
    newton_damping: Option<f64>,
    /// Newton-CG line-search backtrack limit (default: 16).
    #[arg(long)]
    newton_backtracks: Option<usize>,
    /// Save the report with complete parameter blocks and prediction grid.
    #[arg(long)]
    output: Option<std::path::PathBuf>,
}

impl Args {
    fn print_header(&self, device: &Device, jet_budget: f64) {
        println!(
            "device={device} optimizer={} steps={} points={} width={} cost_batch={} jet_budget={jet_budget} GiB",
            self.optimizer_name(),
            self.steps,
            self.points,
            self.width,
            self.cost_batch
        );
    }

    fn optimizer_name(&self) -> &'static str {
        match self.optimizer {
            OptimizerChoice::AdamW => "adamw",
            OptimizerChoice::NewtonCg => "newton-cg",
        }
    }

    fn validate(&self, device: &Device) -> Result<NewtonCgConfig<f64>> {
        anyhow::ensure!(
            self.optimizer != OptimizerChoice::NewtonCg || matches!(device, Device::Cpu),
            "Newton-CG requires a CPU device"
        );
        anyhow::ensure!(
            self.steps > 0 && self.points > 0 && self.width > 0 && self.cost_batch > 0,
            "steps, points, width, and cost_batch must be positive"
        );
        anyhow::ensure!(
            self.points.checked_add(2).is_some()
                && self.width.checked_mul(self.width).is_some()
                && self
                    .cost_batch
                    .checked_mul(self.width)
                    .and_then(|n| n.checked_mul(8))
                    .is_some(),
            "workload dimensions overflow usize"
        );
        let tuned = self.cg_iterations.is_some()
            || self.cg_tolerance.is_some()
            || self.newton_damping.is_some()
            || self.newton_backtracks.is_some();
        anyhow::ensure!(
            self.optimizer == OptimizerChoice::NewtonCg || !tuned,
            "CG, damping, and backtrack options require --optimizer newton-cg"
        );
        let mut config = NewtonCgConfig::<f64>::default();
        config.cg.max_iterations = self.cg_iterations.unwrap_or(16);
        config.cg.relative_tolerance = self.cg_tolerance.unwrap_or(1e-3);
        config.damping = self.newton_damping.unwrap_or(1e-3);
        config.max_backtracks = self.newton_backtracks.unwrap_or(16);
        config.validate()?;
        Ok(config)
    }
}

// Derivative checks and timings
// TAYLOR_PINN_JET_BUDGET_GIB bounds the repeated-JVP timings, not the correctness checks.
#[derive(serde::Serialize)]
struct Checks {
    analytic_coefficient_error: f64,
    taylor_jvp_fourth_difference: f64,
    finite_difference_relative_error: f64,
}

fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0., f64::max)
}

/// Every coefficient of sin(2 pi (x + t)) is known in closed form.
async fn analytic(xs: &[f64], x: &Tensor) -> Result<f64> {
    let rows = taylor_rows(async |x| x.mul_scalar(TAU).await?.sin().await, x, 4).await?;
    let mut analytic_error = 0f64;
    for k in 0..=rows.order() {
        let factorial = (1..=k).fold(1f64, |f, i| f * i as f64);
        let expected = xs
            .iter()
            .map(|&x| {
                let phase = TAU * x + k as f64 * std::f64::consts::FRAC_PI_2;
                TAU.powi(k as i32) * phase.sin() / factorial
            })
            .collect::<Vec<_>>();
        analytic_error = analytic_error.max(max_abs(&host(rows.coefficient(k, 0)?).await?, &expected));
    }
    println!("analytic sin(2 pi x) coefficients c_0..c_4: max abs error {analytic_error:.3e}");
    anyhow::ensure!(
        analytic_error < 1e-9,
        "Taylor coefficients disagree with the analytic field"
    );
    Ok(analytic_error)
}

async fn verify_derivatives(model: &Sequential, device: &Device) -> Result<Checks> {
    let xs = [0.1f64, 0.37, 0.5, 0.71, 0.93];
    let x = column(&xs, device).await?;
    let analytic_coefficient_error = analytic(&xs, &x).await?;
    let field = async |x: &Tensor| beam_field(model, x).await;
    let fourth = host(&taylor_rows(field, &x, 4).await?.derivative(4, 0).await?).await?;
    let fourth_jet = host(&jet_rows(field, &x, 4).await?.derivative(4, 0).await?).await?;
    let difference = max_abs(&fourth, &fourth_jet);
    let scale = fourth.iter().fold(0f64, |m, v| m.max(v.abs()));
    println!("network u'''' Taylor vs repeated JVP: max abs difference {difference:.3e} (values ~{scale:.3e})");
    let h = 1e-2;
    let mut stencil = Vec::new();
    for &x in &xs {
        stencil.extend([x - 2. * h, x - h, x, x + h, x + 2. * h]);
    }
    let stencil = column(&stencil, device).await?;
    let samples = host(&no_grad(field(&stencil)).await?).await?;
    let finite = samples
        .chunks(5)
        .map(|u| (u[0] - 4. * u[1] + 6. * u[2] - 4. * u[3] + u[4]) / h.powi(4))
        .collect::<Vec<_>>();
    let finite_error = max_abs(&fourth, &finite) / scale;
    println!(
        "network u'''' Taylor vs central differences (h={h}): max error relative to max |u''''| {finite_error:.3e}"
    );
    anyhow::ensure!(
        difference < 1e-9 * scale && finite_error < 1e-2,
        "network fourth derivative cross-check failed"
    );
    Ok(Checks {
        analytic_coefficient_error,
        taylor_jvp_fourth_difference: difference,
        finite_difference_relative_error: finite_error,
    })
}

fn jet_budget_gib() -> Result<f64> {
    let jet_budget_gib = std::env::var("TAYLOR_PINN_JET_BUDGET_GIB")
        .ok()
        .map(|s| s.parse::<f64>())
        .transpose()?
        .unwrap_or(4.);
    anyhow::ensure!(
        jet_budget_gib.is_finite() && jet_budget_gib >= 0.,
        "TAYLOR_PINN_JET_BUDGET_GIB must be finite and nonnegative"
    );
    Ok(jet_budget_gib)
}

/// Best of three requests, each completed by a host read of its highest coefficient.
async fn best_seconds(work: impl AsyncFn() -> Result<TaylorRows>) -> Result<f64> {
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        let rows = work().await?;
        host(rows.coefficient(rows.order(), 0)?).await?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    Ok(best)
}

/// Process high-water resident memory in MiB (Linux); None elsewhere.
fn peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    line.split_whitespace()
        .nth(1)?
        .parse::<f64>()
        .ok()
        .map(|kib| kib / 1024.)
}

/// Compare requests of order 2..=6, then the gradient through order four.
async fn benchmark_operators(
    model: &Sequential,
    parameters: &Parameters,
    device: &Device,
    args: &Args,
    jet_budget_gib: f64,
) -> Result<()> {
    let (cost_batch, width) = (args.cost_batch, args.width);
    let field = async |x: &Tensor| beam_field(model, x).await;
    let batch = (0..cost_batch)
        .map(|i| (i as f64 + 0.5) / cost_batch as f64)
        .collect::<Vec<_>>();
    let xb = column(&batch, device).await?;
    // Repeated JVP retains every intermediate tangent: roughly 3^order times the network.
    let jet_gib = |order: usize| (cost_batch * width * 8) as f64 * 12. * 3f64.powi(order as i32) / 1073741824.;
    let mut timings = Vec::new();
    for order in 2..=6 {
        let seconds = best_seconds(async || taylor_rows(field, &xb, order).await).await?;
        timings.push((order, seconds));
    }
    let taylor_peak = peak_rss_mib();
    println!("order | taylor_graph_with s | jet_graph s | ratio jet/taylor   (batch {cost_batch}, width {width})");
    for (order, best_taylor) in timings {
        let estimate = jet_gib(order);
        if estimate > jet_budget_gib {
            println!(
                "{order:>5} | {best_taylor:>19.4} |     skipped | jet_graph would retain ~{estimate:.1} GiB; raise TAYLOR_PINN_JET_BUDGET_GIB to run it"
            );
            continue;
        }
        let best_jet = best_seconds(async || jet_rows(field, &xb, order).await).await?;
        println!(
            "{order:>5} | {best_taylor:>19.4} | {best_jet:>11.4} | {:>6.2}",
            best_jet / best_taylor
        );
    }
    if let (Some(before), Some(after)) = (taylor_peak, peak_rss_mib()) {
        println!("host peak RSS after the Taylor sweep: {before:.0} MiB; after the jet_graph sweep: {after:.0} MiB");
    }
    let leaves = parameters.active().map(|p| p.tensor()).collect::<Box<[_]>>();
    let gradient_cost = async |rows: TaylorRows| -> Result<f64> {
        let start = Instant::now();
        let loss = rows.derivative(4, 0).await?.sqr().await?.mean(.., false).await?;
        let g = grad(&loss, &leaves).await?;
        host(&g[0]).await?;
        Ok(start.elapsed().as_secs_f64())
    };
    // The first call can include one-time kernel loading on native devices; report both.
    let first = gradient_cost(taylor_rows(field, &xb, 4).await?).await?;
    let second = gradient_cost(taylor_rows(field, &xb, 4).await?).await?;
    println!(
        "parameter gradient through order-4 operator, taylor_graph_with: first {first:.4} s, second {second:.4} s"
    );
    let estimate = jet_gib(4);
    if estimate > jet_budget_gib {
        println!("parameter gradient through order-4 operator, jet_graph: skipped (would retain ~{estimate:.1} GiB)");
    } else {
        let first = gradient_cost(jet_rows(field, &xb, 4).await?).await?;
        let second = gradient_cost(jet_rows(field, &xb, 4).await?).await?;
        println!("parameter gradient through order-4 operator, jet_graph: first {first:.4} s, second {second:.4} s");
    }
    Ok(())
}

// Progress and optional JSON report
use serde_json::json;

async fn snapshot(parameters: &[Tensor]) -> Result<Box<[Box<[f64]>]>> {
    let mut blocks = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        let values = host(parameter).await?;
        anyhow::ensure!(values.iter().all(|v| v.is_finite()), "nonfinite parameter value");
        blocks.push(values);
    }
    Ok(blocks.into_boxed_slice())
}

async fn scalar(loss: &Tensor) -> Result<f64> {
    loss.detach().to_device(&Device::Cpu).await?.get(&[])
}

#[derive(Default)]
struct Report {
    parameters: Box<[Tensor]>,
    initial_parameters: Box<[Box<[f64]>]>,
    initial_loss: f64,
    last_preupdate_loss: f64,
    last_reported_loss: Option<f64>,
    attempted_steps: usize,
    applied_updates: usize,
    gradient_fallbacks: usize,
    cg_iterations: usize,
    objective_evaluations: usize,
    termination: &'static str,
    trace: Option<Vec<serde_json::Value>>,
}

impl Report {
    async fn start(parameters: &Parameters, initial_loss: Tensor, save_trace: bool) -> Result<Self> {
        let parameters = parameters.active().map(|p| p.tensor().clone()).collect::<Box<[_]>>();
        let initial_loss = scalar(&initial_loss).await?;
        anyhow::ensure!(initial_loss.is_finite(), "nonfinite initial objective");
        Ok(Self {
            initial_parameters: snapshot(&parameters).await?,
            parameters,
            initial_loss,
            termination: "iteration_limit",
            trace: save_trace.then(Vec::new),
            ..Default::default()
        })
    }

    fn adamw(&mut self, loss: f64) {
        self.attempted_steps += 1;
        self.applied_updates += 1;
        self.objective_evaluations += 1;
        self.last_preupdate_loss = loss;
        let step = self.attempted_steps;
        if step == 1 || step.is_multiple_of(1000) {
            println!("step {step:>5} loss {loss:.3e}");
        }
    }

    fn newton(&mut self, report: &NewtonCgReport) {
        self.attempted_steps += 1;
        self.last_preupdate_loss = report.loss_before;
        self.last_reported_loss = Some(report.loss_after);
        self.gradient_fallbacks += usize::from(report.used_gradient_fallback);
        self.objective_evaluations += report.objective_evaluations;
        let iterations = report.cg.map_or(0, |cg| cg.iterations);
        self.cg_iterations += iterations;
        let status = match report.status {
            NewtonCgStatus::Accepted => "accepted",
            NewtonCgStatus::GradientConverged => "gradient_converged",
            NewtonCgStatus::LineSearchFailed => "line_search_failed",
        };
        if report.status == NewtonCgStatus::Accepted {
            self.applied_updates += 1;
        } else {
            self.termination = status;
        }
        let step = self.attempted_steps;
        if let Some(trace) = &mut self.trace {
            let cg = report.cg.map(|cg| {
                json!({
                    "iterations": iterations, "initial_residual_norm": cg.initial_residual_norm,
                    "residual_norm": cg.residual_norm, "termination": format!("{:?}", cg.termination)
                })
            });
            trace.push(json!({
                "step": step, "status": status, "loss_before": report.loss_before, "loss_after": report.loss_after,
                "gradient_norm": report.gradient_norm, "cg": cg, "step_size": report.step_size, "backtracks": report.backtracks,
                "used_gradient_fallback": report.used_gradient_fallback, "objective_evaluations": report.objective_evaluations
            }));
        }
        println!(
            "Newton-CG step {step:>5}: {:.6e} -> {:.6e}; {status}; CG {iterations}, alpha {:.3e}, fallback {}",
            report.loss_before, report.loss_after, report.step_size, report.used_gradient_fallback
        );
    }

    async fn finish(
        self,
        args: &Args,
        config: NewtonCgConfig,
        checks: Checks,
        model: &Sequential,
        final_loss: &Tensor,
        train_seconds: f64,
    ) -> Result<()> {
        let device = final_loss.device().to_owned();
        let final_loss = scalar(final_loss).await?;
        let final_parameters = snapshot(&self.parameters).await?;
        let grid = (0..=200).map(|i| i as f64 / 200.).collect::<Box<[_]>>();
        let xg = column(&grid, &device).await?;
        let prediction = host(&no_grad(beam_field(model, &xg)).await?).await?;
        let exact = grid.iter().map(|x| (TAU * x).sin()).collect::<Box<[_]>>();
        let l2 = (prediction.iter().zip(&exact).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
            / exact.iter().map(|b| b * b).sum::<f64>())
        .sqrt();
        anyhow::ensure!(
            final_loss.is_finite() && prediction.iter().all(|v| v.is_finite()) && l2.is_finite(),
            "nonfinite final objective or prediction"
        );
        let (parameter_max_abs_change, parameter_l2_change) = self
            .initial_parameters
            .iter()
            .flatten()
            .zip(final_parameters.iter().flatten())
            .fold((0f64, 0f64), |(maximum, norm), (before, after)| {
                let change = after - before;
                (maximum.max(change.abs()), norm.hypot(change))
            });
        let prediction_sample =
            [0usize, 50, 100, 150, 200].map(|i| json!({"x":grid[i],"prediction":prediction[i],"exact":exact[i]}));
        let optimizer_configuration = match args.optimizer {
            OptimizerChoice::AdamW => {
                let config = adamw_config();
                json!({"learning_rate":config.learning_rate,"weight_decay":config.weight_decay})
            }
            OptimizerChoice::NewtonCg => json!({
                "cg":{"max_iterations":config.cg.max_iterations,"relative_tolerance":config.cg.relative_tolerance,
                    "absolute_tolerance":config.cg.absolute_tolerance},
                "damping":config.damping,"gradient_tolerance":config.gradient_tolerance,"initial_step":config.initial_step,
                "backtrack_factor":config.backtrack_factor,"armijo":config.armijo,"max_backtracks":config.max_backtracks
            }),
        };
        let summary = json!({
            "workload":"beam-pinn", "optimizer":args.optimizer_name(), "optimizer_configuration":optimizer_configuration,
            "requested_steps":args.steps, "attempted_steps":self.attempted_steps, "applied_updates":self.applied_updates,
            "accepted_steps":(args.optimizer==OptimizerChoice::NewtonCg).then_some(self.applied_updates),
            "optimizer_termination":self.termination, "gradient_fallbacks":self.gradient_fallbacks, "cg_iterations":self.cg_iterations,
            "optimizer_objective_evaluations":self.objective_evaluations, "points":args.points, "width":args.width,
            "cost_batch":args.cost_batch, "seed":SEED, "initial_loss":self.initial_loss, "final_loss":final_loss,
            "last_preupdate_loss":self.last_preupdate_loss, "last_reported_loss":self.last_reported_loss,
            "final_loss_consistency_error":self.last_reported_loss.map(|loss|(final_loss-loss).abs()),
            "relative_l2":l2, "training_seconds":train_seconds, "parameter_max_abs_change":parameter_max_abs_change,
            "parameter_l2_change":parameter_l2_change, "prediction_sample":prediction_sample, "checks":checks,
            "acceptance":"existing derivative checks and finite final objective/predictions; analytic solution error is informational"
        });
        println!(
            "training: {}/{} updates in {train_seconds:.2} s; objective {:.6e} -> {final_loss:.6e}; relative L2 error vs sin(2 pi x): {l2:.3e}",
            self.applied_updates, args.steps, self.initial_loss
        );
        println!("{summary}");
        if let Some(path) = &args.output {
            let mut report = summary;
            report["initial_parameters"] = json!(self.initial_parameters);
            report["final_parameters"] = json!(final_parameters);
            report["prediction_grid"] = json!(grid);
            report["prediction"] = json!(prediction);
            report["exact"] = json!(exact);
            report["optimizer_trace"] = serde_json::Value::Array(self.trace.unwrap_or_default());
            std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
            println!("report: {}", path.display());
        }
        Ok(())
    }
}

#[clumsy_tensor::test]
async fn trial_bias_changes_the_field_without_changing_the_named_model() -> Result<()> {
    let store = VarStore::for_training()?;
    let variables = VarBuilder::from_store(store.clone(), DType::F64, Device::Cpu);
    let network = beam_network(2);
    let model = network.clone().load(variables).await?;
    let parameters = store.parameters().select_names(&BLOCKS)?;
    // At x = 1/2 the scaled input vanishes, so only the output bias survives.
    let x = Tensor::from_slice(&[0.5f64], &[1, 1])?;
    store.set("output.bias", &Tensor::from_slice(&[1f64], &[1])?).await?;
    let mut trial = parameters.active().map(|p| p.tensor().clone()).collect::<Vec<_>>();
    let bias = Tensor::from_slice(&[2f64], &[1])?.with_grad()?;
    *trial.last_mut().unwrap() = bias.clone();
    let candidate = network.load(VarBuilder::from_parameters(&parameters, &trial)?).await?;
    let y = beam_field(&candidate, &x).await?.reshape(&[])?;
    assert_eq!(y.get::<f64>(&[])?, 2.);
    assert_eq!(grad(&y, &[&bias]).await?[0].get::<f64>(&[0])?, 1.);
    assert_eq!(beam_field(&model, &x).await?.get::<f64>(&[0, 0])?, 1.);
    Ok(())
}
