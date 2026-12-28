//! Infer a tracer's fractional order and diffusivity from eight measurements on CPU.
//! Run with `cargo run --locked -p clumsy-tensor --no-default-features --example inverse_fpinn`.
use anyhow::ensure;
use clumsy_compute::math::gamma_f64;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    TaylorRows,
    direction_coefficients,
    jvp_graph,
    taylor_graph_with,
};
use clumsy_tensor::operation::{
    creation::ones_like,
    fractional::caputo_l1,
};
use clumsy_tensor::optim::newton_cg::{
    NewtonCgConfig,
    NewtonCgStatus,
    gauss_newton_step,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Rng,
    Tanh,
    TanhVariant,
    Tensor,
};
use std::f64::consts::PI;
use std::time::Instant;

const SEED: u64 = 42;
const WIDTH: usize = 6;
const INTERVALS: usize = 64;
const STEPS: usize = 20;

struct Observations {
    x: Tensor,
    t: Tensor,
    values: Tensor,
}

// Only the sensor generator and final comparison know these parameters.
struct Tracer {
    alpha: f64,
    kappa: f64,
}

impl Tracer {
    fn observe(&self, x: &[f64], t: &[f64]) -> Result<Observations> {
        // Independent of L1: E_alpha(z) = sum z^j / Gamma(1 + alpha*j).
        // At alpha=0.8 and |z| <= 1 the first omitted term is at most 1/20!.
        let coefficients: [f64; 25] = std::array::from_fn(|j| 1. / gamma_f64(1. + self.alpha * j as f64));
        let decay: Box<[_]> = t
            .iter()
            .map(|&time| {
                let z = -self.kappa * PI.powi(2) * time.powf(self.alpha);
                coefficients.iter().rev().fold(0., |sum, c| z * sum + c)
            })
            .collect();
        let values = x.iter().flat_map(|&x| {
            let initial = (PI * x).sin();
            decay.iter().map(move |v| initial * v)
        });
        Ok(Observations {
            x: Tensor::from_slice(x, &[x.len(), 1])?,
            t: Tensor::from_slice(t, &[t.len(), 1])?,
            values: Tensor::from_boxed_slice(values.collect(), &[x.len(), t.len()])?,
        })
    }
}

// Outer broadcast of two columns: each output depends only on its own (x,t).
// All four rows of w (x and time weights, bias, readout) are trainable.
async fn field(w: &Tensor, x: &Tensor, t: &Tensor) -> Result<Tensor> {
    let s = t.sqrt().await?;
    let space = x.add_scalar(-0.5).await?.mul(&w.narrow(0, 0, 1)?).await?;
    let time = s.mul(&w.narrow(0, 1, 1)?).await?.add(&w.narrow(0, 2, 1)?).await?;
    let network = space
        .unsqueeze(1)?
        .add(&time)
        .await?
        .apply(Tanh::new(TanhVariant::Accurate))
        .await?
        .mul(&w.narrow(0, 3, 1)?)
        .await?
        .sum(-1, false)
        .await?;
    // Hard initial and boundary data. sqrt(t) permits a steep initial transient
    // without putting the candidate order or a prescribed decay in the network.
    let initial = x.mul_scalar(PI).await?.sin().await?;
    let envelope = x.sub(&x.sqr().await?).await?.mul_scalar(4.).await?;
    initial
        .add(&network.mul(&envelope).await?.mul(&s.transpose(0, 1)?).await?)
        .await
}

struct Grid {
    x: Tensor,
    t: Tensor,
    x_seeds: Box<[Tensor]>,
}

impl Grid {
    async fn new(x: &[f64], intervals: usize) -> Result<Self> {
        let x = Tensor::from_slice(x, &[x.len(), 1])?;
        let x_seeds = direction_coefficients(&ones_like(&x).await?, 2)
            .await?
            .into_boxed_slice();
        let times = (0..=intervals).map(|i| i as f64 / intervals as f64);
        Ok(Self {
            x,
            t: Tensor::from_boxed_slice(times.collect(), &[intervals + 1, 1])?,
            x_seeds,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Time {
    Ordinary,
    Caputo(f64),
}

async fn physics_residual(p: &[Tensor], grid: &Grid, law: Time) -> Result<Tensor> {
    let n = grid.t.numel() - 1;
    // The ordinary derivative of sqrt(t) is only needed at positive times.
    let t = match law {
        Time::Ordinary => grid.t.narrow(0, 1, n)?.with_grad()?,
        Time::Caputo(_) => grid.t.clone(),
    };
    let rows = TaylorRows::new(
        taylor_graph_with(
            &[&grid.x],
            &[&[&grid.x_seeds[0], &grid.x_seeds[1]]],
            ConstantOutputs::Reject,
            async |q| Ok(vec![field(&p[0], &q[0], &t).await?]),
        )
        .await?,
    )?;
    // One forward supplies both u and u_xx at fixed t. One convolution serves
    // every spatial row and every prefix, including the initial sample.
    let u = rows.coefficient(0, 0)?;
    let xx = rows.derivative(2, 0).await?;
    let (rate, xx) = match law {
        Time::Ordinary => {
            let mut dt = jvp_graph(&[u], &[&t], &[&ones_like(&t).await?], ConstantOutputs::Reject).await?;
            (dt.remove(0), xx)
        }
        Time::Caputo(alpha) => {
            let dt = caputo_l1(u, 1, alpha, 1. / n as f64).await?;
            (dt.narrow(1, 1, n)?, xx.narrow(1, 1, n)?)
        }
    };
    let kappa = p[1].exp().await?;
    let residual = rate.sub(&xx.mul(&kappa).await?).await?;
    residual.mul_scalar(1. / (residual.numel() as f64).sqrt()).await
}

impl Observations {
    async fn error(&self, w: &Tensor) -> Result<Tensor> {
        field(w, &self.x, &self.t).await?.sub(&self.values).await
    }

    async fn relative_l2(&self, w: &Tensor) -> Result<f64> {
        let error = self.error(w).await?.sqr().await?.sum(.., false).await?;
        let norm = self.values.sqr().await?.sum(.., false).await?;
        let relative = (error.as_slice::<f64>()?[0] / norm.as_slice::<f64>()?[0]).sqrt();
        ensure!(relative.is_finite(), "nonfinite field error");
        Ok(relative)
    }
}

#[derive(Default)]
struct Cost {
    updates: usize,
    evaluations: usize,
    products: usize,
}

impl Cost {
    fn report(&self, label: &str, start: Instant) {
        println!(
            "{label}: {} updates, {} residual evaluations, {} CG products, {:.3} s",
            self.updates,
            self.evaluations,
            self.products,
            start.elapsed().as_secs_f64()
        );
    }
}

struct Fit {
    alpha: f64,
    kappa: f64,
    weights: Tensor,
}

async fn fit(law: Time, initial: &[Tensor], grid: &Grid, train: &Observations, cost: &mut Cost) -> Result<Fit> {
    let mut config = NewtonCgConfig::<f64>::default();
    let mut p = initial.to_vec();
    let mut first = 0.;
    let mut last_cg = None;
    for step in 1..=STEPS {
        let update = gauss_newton_step::<f64>(&p, &config, async |params| {
            let pde = physics_residual(params, grid, law).await?;
            let data = train.error(&params[0]).await?;
            // Half the sum of the physics MSE and four times the sensor MSE.
            Ok(vec![pde, data.mul_scalar(2. / (data.numel() as f64).sqrt()).await?])
        })
        .await?;
        let r = update.report;
        if step == 1 {
            first = r.loss_before;
        }
        cost.evaluations += r.objective_evaluations;
        if let Some(cg) = r.cg {
            cost.products += cg.iterations;
            last_cg = Some(cg);
        }
        ensure!(
            r.status != NewtonCgStatus::LineSearchFailed,
            "{law:?}: line search failed at step {step}"
        );
        cost.updates += usize::from(r.status == NewtonCgStatus::Accepted);
        p = update.parameters;
        if r.status == NewtonCgStatus::GradientConverged || step == STEPS {
            print!(
                "{law:?}: loss {first:.3e} -> {:.3e}, step {step}: {:?}, pre-step |g|={:.2e}",
                r.loss_after, r.status, r.gradient_norm
            );
            if let Some(cg) = last_cg {
                print!(", last CG {:?} {:.2e}", cg.termination, cg.residual_norm);
            }
            println!();
            break;
        }
        // Constrain weakly identified directions most strongly at initialization,
        // where the linearized residual is least reliable.
        config.damping = (0.5 * config.damping).max(1e-5);
    }
    let kappa = p[1].as_slice::<f64>()?[0].exp();
    ensure!(kappa.is_finite() && kappa > 0., "invalid fitted diffusivity");
    let alpha = match law {
        Time::Ordinary => 1.,
        Time::Caputo(alpha) => alpha,
    };
    Ok(Fit {
        alpha,
        kappa,
        weights: p.swap_remove(0),
    })
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let truth = Tracer { alpha: 0.8, kappa: 0.1 };
    let train = truth.observe(&[0.24, 0.57], &[0.06, 0.21, 0.47, 0.93])?;
    let validation = truth.observe(&[0.38, 0.76], &[0.035, 0.14, 0.34, 0.69, 0.98])?;
    let grid = Grid::new(&[0.1, 0.3, 0.5, 0.7, 0.9], INTERVALS).await?;
    let start = Instant::now();
    let initial = [
        Rng::new(SEED)
            .uniform(&[4, WIDTH], DType::F64, &Device::Cpu, -0.7, 0.7)
            .await?
            .into_tensor(),
        Tensor::from_slice(&[0.2f64.ln()], &[1])?,
    ];
    let mut cost = Cost::default();
    println!("CPU F64, seed {SEED}, width {WIDTH}, {INTERVALS} time intervals, up to {STEPS} Gauss-Newton steps/fit");
    let mut candidates = Vec::new();
    for percent in (50..=95).step_by(5) {
        let model = fit(Time::Caputo(percent as f64 / 100.), &initial, &grid, &train, &mut cost).await?;
        let score = validation.relative_l2(&model.weights).await?;
        println!(
            "  alpha={:.2} kappa={:.6} validation relative L2={score:.6}",
            model.alpha, model.kappa
        );
        candidates.push((score, model));
    }
    let (_, inverse) = candidates.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    cost.report("Order search", start);
    let ordinary = fit(Time::Ordinary, &initial, &grid, &train, &mut cost).await?;
    cost.report("Total training (including search)", start);

    // Only now identify the known-order control. Its identical fit was already paid for.
    let (_, known) = candidates
        .iter()
        .find(|(_, m)| m.alpha == truth.alpha)
        .expect("control order must be on the search grid");
    let x: [f64; 16] = std::array::from_fn(|i| (i as f64 + 0.5) / 16.);
    let t: [f64; INTERVALS] = std::array::from_fn(|i| (i as f64 + 0.5) / INTERVALS as f64);
    let test = truth.observe(&x, &t)?;
    println!("Truth: alpha={} kappa={}", truth.alpha, truth.kappa);
    for (label, m) in [("ordinary", &ordinary), ("known order", known), ("inverse", inverse)] {
        println!(
            "{label}: alpha={:.2} |error|={:.2} kappa={:.6} |error|={:.6} test relative L2={:.6}",
            m.alpha,
            (m.alpha - truth.alpha).abs(),
            m.kappa,
            (m.kappa - truth.kappa).abs(),
            test.relative_l2(&m.weights).await?
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_tensor::autograd::grad;
    use clumsy_tensor::optim::newton_cg::least_squares_loss;

    #[clumsy_tensor::test]
    async fn tracer_and_hard_conditions() -> Result<()> {
        let tracer = Tracer { alpha: 0.8, kappa: 0.1 };
        let data = tracer.observe(&[0., 0.5, 1.], &[0., 1.])?;
        // Direct 60-term scalar sum with Python math.gamma and math.fsum.
        assert!((data.values.as_slice::<f64>()?[3] - 0.391_147_606_025_433_3).abs() < 1e-14);
        let w = Tensor::from_slice(&[0.3f64; 4], &[4, 1])?;
        let error = data.error(&w).await?;
        for i in [0, 1, 2, 4, 5] {
            assert!(error.as_slice::<f64>()?[i].abs() < 1e-14);
        }
        Ok(())
    }

    #[clumsy_tensor::test]
    async fn physics_gradients_match_one_neuron_by_hand() -> Result<()> {
        let positions = [0.25, 0.65];
        let grid = Grid::new(&positions, 2).await?;
        let [wx, wt, b, v] = [0.6, -0.4, 0.2, 0.7];
        let k = 0.17f64;
        let w = Tensor::from_slice(&[wx, wt, b, v], &[4, 1])?.with_grad()?;
        let log_k = Tensor::from_slice(&[k.ln()], &[1])?.with_grad()?;
        for law in [Time::Caputo(0.5), Time::Ordinary] {
            let residual = physics_residual(&[w.clone(), log_k.clone()], &grid, law).await?;
            let loss = least_squares_loss::<f64>(&[residual]).await?;
            let gradients = grad(&loss, &[&w, &log_k]).await?;

            // u = sin(pi*x) + v*f, f = a(x)*sqrt(t)*tanh(z). Split dL/dv
            // so a detached time or space derivative cannot pass unnoticed.
            let (mut time, mut space, mut diffusivity) = (0., 0., 0.);
            for x in positions {
                let a = 4. * x * (1. - x);
                let hidden = |s: f64| (wx * (x - 0.5) + wt * s + b).tanh();
                let mut previous = 0.;
                for t in [0.5f64, 1.] {
                    let s = t.sqrt();
                    let h = hidden(s);
                    let dh = 1. - h * h;
                    let fxx = s * (-8. * h + 8. * (1. - 2. * x) * wx * dh - 2. * a * wx * wx * h * dh);
                    let xx = -PI.powi(2) * (PI * x).sin() + v * fxx;
                    let ft = match law {
                        Time::Ordinary => a * (h / s + wt * dh) / 2.,
                        Time::Caputo(_) => {
                            // h_step = 1/2: taps 2 sqrt(2/pi) times [1, sqrt(2)-1].
                            let f = a * s * h;
                            let rate = 2. * (2. / PI).sqrt() * (f + (2f64.sqrt() - 2.) * previous);
                            previous = f;
                            rate
                        }
                    };
                    // Half the mean square over two positions and two positive times.
                    let r = (v * ft - k * xx) / 4.;
                    time += r * ft;
                    space -= r * k * fxx;
                    diffusivity -= r * k * xx;
                }
            }
            assert!(time.abs() > 1e-3 && space.abs() > 1e-3 && diffusivity.abs() > 1e-3);
            assert!((gradients[0].as_slice::<f64>()?[3] - (time + space)).abs() < 1e-11);
            assert!((gradients[1].as_slice::<f64>()?[0] - diffusivity).abs() < 1e-11);
        }
        Ok(())
    }
}
