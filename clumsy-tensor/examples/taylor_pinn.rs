//! Taylor-mode PDE operators for a physics-informed network, batched over collocation points.
//!
//! `u(x; p)` is a tanh MLP on [0,1]. One `taylor_graph_with` request over the whole batch returns
//! the ordinary coefficients `c_0..c_K` of `t -> u(x + t)` at every point, so `u'' = 2 c_2`
//! and `u'''' = 24 c_4` come from a single sweep instead of nested backward passes. The same
//! coefficients are also obtained with `jet_graph` (repeated JVP) for an engine-to-engine
//! comparison, and the operator is cross-checked on an analytic field and by finite differences.
//! The network is then trained on the simply supported beam equation `u'''' = (2 pi)^4 sin(2 pi x)`
//! with `u = u'' = 0` at both ends, whose solution is `sin(2 pi x)`.
//!
//! Usage: `CLUMSY_DEVICE=cpu cargo run --release -p clumsy-tensor --example taylor_pinn -- [steps]
//! [points] [width] [cost_batch]` AdamW remains the default. Add `--optimizer newton-cg` for CPU Newton-CG, and
//! `--output path.json` to save the optimizer trace, parameter blocks, and predictions.
//! `TAYLOR_PINN_JET_BUDGET_GIB` (default 4) bounds the graph the repeated-JVP comparison may retain.
use clap::Parser;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    TaylorRows,
    direction_coefficients,
    grad,
    jet_graph,
    taylor_graph_with,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::optim::newton_cg::{
    NewtonCgConfig,
    NewtonCgStatus,
    newton_cg_step,
};
use clumsy_tensor::optim::{
    AdamWConfig,
    AdamWOptimizer,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Rng,
    Tanh,
    TanhVariant,
    Tensor,
    TensorMut,
};
use serde_json::json;
use std::f64::consts::TAU;
use std::time::Instant;

const REJECT: ConstantOutputs = ConstantOutputs::Reject;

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
    fn newton_config(&self) -> Result<NewtonCgConfig<f64>> {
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

async fn tensor(values: &[f64], dims: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(values, dims, device).await
}
async fn host(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0., f64::max)
}
async fn parameter_values(parameters: &[Tensor]) -> Result<Vec<Vec<f64>>> {
    let mut blocks = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        let values = host(parameter).await?;
        anyhow::ensure!(values.iter().all(|v| v.is_finite()), "nonfinite parameter value");
        blocks.push(values);
    }
    Ok(blocks)
}

/// Two hidden tanh layers. Parameters: W1 [1,H], b1 [H], W2 [H,H], b2 [H], W3 [H,1], b3 [1].
/// The network sees z = 2 pi x - pi, so O(1) weights give O(1) derivatives in z; the chain
/// rule through the fixed scaling supplies the (2 pi)^k factors of the x-derivatives.
async fn mlp(p: &[Tensor], x: &Tensor) -> Result<Tensor> {
    let accurate = Tanh::new(TanhVariant::Accurate);
    let z = x.mul_scalar(TAU).await?.add_scalar(-std::f64::consts::PI).await?;
    let h = z.matmul(&p[0], None).await?.add(&p[1]).await?.apply(accurate).await?;
    let h = h.matmul(&p[2], None).await?.add(&p[3]).await?.apply(accurate).await?;
    h.matmul(&p[4], None).await?.add(&p[5]).await
}

/// Coefficients c_0..c_order of t -> field(x + t) for every row of x, in one graph walk.
/// Rows retain the full graph, so later gradients with respect to parameters flow through them.
async fn taylor_rows(
    field: impl AsyncFnOnce(&Tensor) -> Result<Tensor>,
    x: &Tensor,
    order: usize,
) -> Result<TaylorRows> {
    let seeds = direction_coefficients(&creation::ones_like(x).await?, order).await?;
    let seeds = seeds.iter().collect::<Vec<_>>();
    TaylorRows::new(
        taylor_graph_with(&[x], &[seeds.as_slice()], REJECT, async |q| {
            Ok(vec![field(&q[0]).await?])
        })
        .await?,
    )
}
/// The same coefficients by repeated JVP (reference composition, cost grows with order).
async fn jet_rows(field: impl AsyncFnOnce(&Tensor) -> Result<Tensor>, x: &Tensor, order: usize) -> Result<TaylorRows> {
    let seeds = direction_coefficients(&creation::ones_like(x).await?, order).await?;
    let seeds = seeds.iter().collect::<Vec<_>>();
    TaylorRows::new(
        jet_graph(&[x], &[seeds.as_slice()], REJECT, async |q| {
            Ok(vec![field(&q[0]).await?])
        })
        .await?,
    )
}

/// The same scaled beam residual and boundary penalties for either optimizer.
async fn beam_objective(p: &[Tensor], x: &Tensor, target: &Tensor, points: usize) -> Result<Tensor> {
    let rows = taylor_rows(async |x| mlp(p, x).await, x, 4).await?;
    // Residual scaled by (2 pi)^4 so every term is O(1): 24 c_4 / (2 pi)^4 - sin(2 pi x).
    let residual = rows
        .derivative(4, 0)
        .await?
        .narrow(0, 0, points)?
        .mul_scalar(1. / TAU.powi(4))
        .await?
        .sub(target)
        .await?;
    let ends = rows
        .coefficient(0, 0)?
        .narrow(0, points, 2)?
        .sqr()
        .await?
        .sum(.., false)
        .await?
        .add(
            &rows
                .derivative(2, 0)
                .await?
                .narrow(0, points, 2)?
                .mul_scalar(1. / TAU.powi(2))
                .await?
                .sqr()
                .await?
                .sum(.., false)
                .await?,
        )
        .await?;
    residual.sqr().await?.mean(.., false).await?.add(&ends).await
}

async fn parameters(width: usize, seed: u64, device: &Device) -> Result<Vec<TensorMut>> {
    let rng = Rng::new(seed);
    let layer = async |shape: &[usize], fan_in: usize, fan_out: usize| -> Result<TensorMut> {
        rng.normal(shape, DType::F64, device, 0., (2. / (fan_in + fan_out) as f64).sqrt())
            .await?
            .with_grad()
    };
    Ok(vec![
        layer(&[1, width], 1, width).await?,
        TensorMut::full(0f64, &[width], device).await?.with_grad()?,
        layer(&[width, width], width, width).await?,
        TensorMut::full(0f64, &[width], device).await?.with_grad()?,
        layer(&[width, 1], width, 1).await?,
        TensorMut::full(0f64, &[1], device).await?.with_grad()?,
    ])
}

/// Wall-clock seconds for one request, completed by a host read of its highest coefficient.
async fn timed(work: impl AsyncFnOnce() -> Result<TaylorRows>) -> Result<f64> {
    let start = Instant::now();
    let rows = work().await?;
    host(rows.coefficient(rows.order(), 0)?).await?;
    Ok(start.elapsed().as_secs_f64())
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
/// Graph-mode repeated JVP retains every intermediate tangent, so its graph grows like
/// 3^order times the network. Skip the comparison when that would exceed the budget.
fn jet_graph_estimate_bytes(batch: usize, width: usize, order: usize) -> f64 {
    (batch * width * 8) as f64 * 12. * 3f64.powi(order as i32)
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let newton_config = args.newton_config()?;
    let (steps, points, width, cost_batch) = (args.steps, args.points, args.width, args.cost_batch);
    let jet_budget_gib = std::env::var("TAYLOR_PINN_JET_BUDGET_GIB")
        .ok()
        .map(|s| s.parse::<f64>())
        .transpose()?
        .unwrap_or(4.);
    anyhow::ensure!(
        jet_budget_gib.is_finite() && jet_budget_gib >= 0.,
        "TAYLOR_PINN_JET_BUDGET_GIB must be finite and nonnegative"
    );
    let device = Device::from_env()?;
    anyhow::ensure!(
        args.optimizer != OptimizerChoice::NewtonCg || matches!(&device, Device::Cpu),
        "Newton-CG requires a CPU device"
    );
    let optimizer_name = match args.optimizer {
        OptimizerChoice::AdamW => "adamw",
        OptimizerChoice::NewtonCg => "newton-cg",
    };
    println!(
        "device={device} optimizer={optimizer_name} steps={steps} points={points} width={width} cost_batch={cost_batch} jet_budget={jet_budget_gib} GiB"
    );

    // 1. Analytic field: every coefficient of sin(2 pi (x + t)) is known in closed form.
    let xs = [0.1f64, 0.37, 0.5, 0.71, 0.93];
    let x = tensor(&xs, &[xs.len(), 1], &device).await?;
    let rows = taylor_rows(async |x| x.mul_scalar(TAU).await?.sin().await, &x, 4).await?;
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

    // 2. Network operator: Taylor mode against repeated JVP and against finite differences.
    let mut p = parameters(width, 7, &device).await?;
    let model = |p: &[TensorMut]| p.iter().map(TensorMut::to_tensor).collect::<Vec<_>>();
    let values = model(&p);
    let taylor = taylor_rows(async |x| mlp(&values, x).await, &x, 4).await?;
    let jets = jet_rows(async |x| mlp(&values, x).await, &x, 4).await?;
    let fourth = host(&taylor.derivative(4, 0).await?).await?;
    let fourth_jet = host(&jets.derivative(4, 0).await?).await?;
    let scale = fourth.iter().fold(0f64, |m, v| m.max(v.abs()));
    println!(
        "network u'''' Taylor vs repeated JVP: max abs difference {:.3e} (values ~{scale:.3e})",
        max_abs(&fourth, &fourth_jet)
    );
    let h = 1e-2;
    let mut stencil = Vec::new();
    for &x in &xs {
        stencil.extend([x - 2. * h, x - h, x, x + h, x + 2. * h]);
    }
    let samples =
        host(&clumsy_tensor::no_grad(mlp(&values, &tensor(&stencil, &[stencil.len(), 1], &device).await?)).await?)
            .await?;
    let finite = samples
        .chunks(5)
        .map(|u| (u[0] - 4. * u[1] + 6. * u[2] - 4. * u[3] + u[4]) / h.powi(4))
        .collect::<Vec<_>>();
    let finite_error = max_abs(&fourth, &finite) / scale;
    println!(
        "network u'''' Taylor vs central differences (h={h}): max error relative to max |u''''| {finite_error:.3e}"
    );
    anyhow::ensure!(
        max_abs(&fourth, &fourth_jet) < 1e-9 * scale && finite_error < 1e-2,
        "network fourth derivative cross-check failed"
    );

    // 3. Cost of one batched operator request per order: Taylor mode against repeated JVP, plus the parameter gradient
    //    through the order-4 operator for each engine.
    let batch = (0..cost_batch)
        .map(|i| (i as f64 + 0.5) / cost_batch as f64)
        .collect::<Vec<_>>();
    let xb = tensor(&batch, &[batch.len(), 1], &device).await?;
    let orders = 2..=6usize;
    let mut taylor_seconds = Vec::new();
    for order in orders.clone() {
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            best = best.min(timed(async || taylor_rows(async |x| mlp(&values, x).await, &xb, order).await).await?);
        }
        taylor_seconds.push(best);
    }
    let taylor_peak = peak_rss_mib();
    println!("order | taylor_graph_with s | jet_graph s | ratio jet/taylor   (batch {cost_batch}, width {width})");
    for (order, best_taylor) in orders.clone().zip(&taylor_seconds) {
        let estimate = jet_graph_estimate_bytes(cost_batch, width, order);
        if estimate > jet_budget_gib * 1073741824. {
            println!(
                "{order:>5} | {best_taylor:>19.4} |     skipped | jet_graph would retain ~{:.1} GiB; raise TAYLOR_PINN_JET_BUDGET_GIB to run it",
                estimate / 1073741824.
            );
            continue;
        }
        let mut best_jet = f64::INFINITY;
        for _ in 0..3 {
            best_jet = best_jet.min(timed(async || jet_rows(async |x| mlp(&values, x).await, &xb, order).await).await?);
        }
        println!(
            "{order:>5} | {best_taylor:>19.4} | {best_jet:>11.4} | {:>6.2}",
            best_jet / best_taylor
        );
    }
    if let (Some(before), Some(after)) = (taylor_peak, peak_rss_mib()) {
        println!("host peak RSS after the Taylor sweep: {before:.0} MiB; after the jet_graph sweep: {after:.0} MiB");
    }
    let leaves = values.iter().collect::<Vec<_>>();
    let gradient_cost = async |rows: TaylorRows| -> Result<f64> {
        let start = Instant::now();
        let loss = rows.derivative(4, 0).await?.sqr().await?.mean(.., false).await?;
        let g = grad(&loss, &leaves).await?;
        host(&g[0]).await?;
        Ok(start.elapsed().as_secs_f64())
    };
    for engine in ["taylor_graph_with", "jet_graph"] {
        let estimate = jet_graph_estimate_bytes(cost_batch, width, 4);
        if engine == "jet_graph" && estimate > jet_budget_gib * 1073741824. {
            println!(
                "parameter gradient through order-4 operator, jet_graph: skipped (would retain ~{:.1} GiB)",
                estimate / 1073741824.
            );
            continue;
        }
        // The first call can include one-time kernel loading on native devices; report both.
        let mut seconds = Vec::new();
        for _ in 0..2 {
            let rows = if engine == "taylor_graph_with" {
                taylor_rows(async |x| mlp(&values, x).await, &xb, 4).await?
            } else {
                jet_rows(async |x| mlp(&values, x).await, &xb, 4).await?
            };
            seconds.push(gradient_cost(rows).await?);
        }
        println!(
            "parameter gradient through order-4 operator, {engine}: first {:.4} s, second {:.4} s",
            seconds[0], seconds[1]
        );
    }
    drop(values);

    // 4. Train the beam equation u'''' = f with u = u'' = 0 at both ends, f chosen so u = sin(2 pi x).
    let mut interior = (0..points)
        .map(|i| (i as f64 + 0.5) / points as f64)
        .collect::<Vec<_>>();
    interior.extend([0., 1.]);
    let x = tensor(&interior, &[points + 2, 1], &device).await?;
    let target = x.narrow(0, 0, points)?.mul_scalar(TAU).await?.sin().await?;
    let initial_values = model(&p);
    let initial_parameters = parameter_values(&initial_values).await?;
    let initial_loss =
        host(&clumsy_tensor::no_grad(beam_objective(&initial_values, &x, &target, points)).await?).await?[0];
    anyhow::ensure!(initial_loss.is_finite(), "nonfinite initial objective");
    let start = Instant::now();
    let mut last_preupdate_loss = initial_loss;
    let mut applied_updates = 0usize;
    let mut attempted_steps = 0usize;
    let mut gradient_fallbacks = 0usize;
    let mut cg_iterations = 0usize;
    let mut optimizer_objective_evaluations = 0usize;
    let mut optimizer_termination = "iteration_limit";
    let mut newton_trace = Vec::new();
    let mut last_reported_loss = None;
    // Both branches return the parameter blocks used by the final objective and prediction.
    let values = match args.optimizer {
        OptimizerChoice::AdamW => {
            drop(initial_values);
            let config = AdamWConfig::<f64> {
                learning_rate: 5e-3,
                weight_decay: 0.,
                ..Default::default()
            };
            let mut optimizer = AdamWOptimizer::<f64>::new(config, &p).await?;
            for step in 1..=steps {
                let gradients = {
                    let values = model(&p);
                    let loss = beam_objective(&values, &x, &target, points).await?;
                    last_preupdate_loss = host(&loss).await?[0];
                    let leaves = values.iter().collect::<Vec<_>>();
                    grad(&loss, &leaves).await?
                }; // The graph is released before parameters change.
                optimizer.step(&mut p, &gradients).await?;
                attempted_steps += 1;
                applied_updates += 1;
                optimizer_objective_evaluations += 1;
                if step % 1000 == 0 || step == 1 {
                    println!("step {step:>5} loss {last_preupdate_loss:.3e}");
                }
            }
            model(&p)
        }
        OptimizerChoice::NewtonCg => {
            let mut values = initial_values.iter().map(Tensor::detach).collect::<Vec<_>>();
            drop(initial_values);
            for step in 1..=steps {
                let update = newton_cg_step::<f64>(&values, &newton_config, async |p| {
                    beam_objective(p, &x, &target, points).await
                })
                .await?;
                let report = update.report;
                attempted_steps += 1;
                last_preupdate_loss = report.loss_before;
                last_reported_loss = Some(report.loss_after);
                if report.used_gradient_fallback {
                    gradient_fallbacks += 1;
                }
                optimizer_objective_evaluations += report.objective_evaluations;
                let cg = report.cg.as_ref().map(|cg| {
                    cg_iterations += cg.iterations;
                    json!({"iterations":cg.iterations,"initial_residual_norm":cg.initial_residual_norm,
                        "residual_norm":cg.residual_norm,"termination":format!("{:?}",cg.termination)})
                });
                let status = match report.status {
                    NewtonCgStatus::Accepted => "accepted",
                    NewtonCgStatus::GradientConverged => "gradient_converged",
                    NewtonCgStatus::LineSearchFailed => "line_search_failed",
                };
                newton_trace.push(json!({"step":step,"status":status,"loss_before":report.loss_before,"loss_after":report.loss_after,
                    "gradient_norm":report.gradient_norm,"cg":cg,"step_size":report.step_size,"backtracks":report.backtracks,
                    "used_gradient_fallback":report.used_gradient_fallback,"objective_evaluations":report.objective_evaluations}));
                println!(
                    "Newton-CG step {step:>5}: {:.6e} -> {:.6e}; {status}; CG {}, alpha {:.3e}, fallback {}",
                    report.loss_before,
                    report.loss_after,
                    report.cg.as_ref().map_or(0, |cg| cg.iterations),
                    report.step_size,
                    report.used_gradient_fallback
                );
                values = update.parameters;
                match report.status {
                    NewtonCgStatus::Accepted => applied_updates += 1,
                    NewtonCgStatus::GradientConverged => {
                        optimizer_termination = "gradient_converged";
                        break;
                    }
                    NewtonCgStatus::LineSearchFailed => {
                        optimizer_termination = "line_search_failed";
                        break;
                    }
                }
            }
            values
        }
    };
    let train_seconds = start.elapsed().as_secs_f64();
    let final_loss = host(&clumsy_tensor::no_grad(beam_objective(&values, &x, &target, points)).await?).await?[0];
    let final_parameters = parameter_values(&values).await?;
    let grid = (0..=200).map(|i| i as f64 / 200.).collect::<Vec<_>>();
    let xg = tensor(&grid, &[grid.len(), 1], &device).await?;
    let prediction = host(&clumsy_tensor::no_grad(mlp(&values, &xg)).await?).await?;
    let exact = grid.iter().map(|x| (TAU * x).sin()).collect::<Vec<_>>();
    let l2 = (prediction.iter().zip(&exact).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
        / exact.iter().map(|b| b * b).sum::<f64>())
    .sqrt();
    anyhow::ensure!(
        final_loss.is_finite() && prediction.iter().all(|v| v.is_finite()) && l2.is_finite(),
        "nonfinite final objective or prediction"
    );
    let (parameter_max_abs_change, parameter_l2_change) = initial_parameters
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
        OptimizerChoice::AdamW => json!({"learning_rate":5e-3,"weight_decay":0.}),
        OptimizerChoice::NewtonCg => json!({"cg":{"max_iterations":newton_config.cg.max_iterations,
            "relative_tolerance":newton_config.cg.relative_tolerance,"absolute_tolerance":newton_config.cg.absolute_tolerance},
            "damping":newton_config.damping,"gradient_tolerance":newton_config.gradient_tolerance,
            "initial_step":newton_config.initial_step,"backtrack_factor":newton_config.backtrack_factor,
            "armijo":newton_config.armijo,"max_backtracks":newton_config.max_backtracks}),
    };
    let summary = json!({"workload":"beam-pinn","optimizer":optimizer_name,"optimizer_configuration":optimizer_configuration,
        "requested_steps":steps,"attempted_steps":attempted_steps,"applied_updates":applied_updates,
        "accepted_steps":(args.optimizer==OptimizerChoice::NewtonCg).then_some(applied_updates),
        "optimizer_termination":optimizer_termination,"gradient_fallbacks":gradient_fallbacks,"cg_iterations":cg_iterations,
        "optimizer_objective_evaluations":optimizer_objective_evaluations,"points":points,"width":width,"cost_batch":cost_batch,"seed":7,
        "initial_loss":initial_loss,"final_loss":final_loss,"last_preupdate_loss":last_preupdate_loss,
        "last_reported_loss":last_reported_loss,"final_loss_consistency_error":last_reported_loss.map(|reported|(final_loss-reported).abs()),
        "relative_l2":l2,"training_seconds":train_seconds,"parameter_max_abs_change":parameter_max_abs_change,
        "parameter_l2_change":parameter_l2_change,"prediction_sample":prediction_sample,
        "checks":{"analytic_coefficient_error":analytic_error,"taylor_jvp_fourth_difference":max_abs(&fourth,&fourth_jet),
            "finite_difference_relative_error":finite_error},
        "acceptance":"existing derivative checks and finite final objective/predictions; analytic solution error is informational"});
    println!(
        "training: {applied_updates}/{steps} updates in {train_seconds:.2} s; objective {initial_loss:.6e} -> {final_loss:.6e}; relative L2 error vs sin(2 pi x): {l2:.3e}"
    );
    println!("{summary}");
    if let Some(path) = &args.output {
        let mut report = summary;
        report["initial_parameters"] = json!(initial_parameters);
        report["final_parameters"] = json!(final_parameters);
        report["prediction_grid"] = json!(grid);
        report["prediction"] = json!(prediction);
        report["exact"] = json!(exact);
        report["optimizer_trace"] = json!(newton_trace);
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
        println!("report: {}", path.display());
    }
    Ok(())
}
