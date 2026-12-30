//! Identify one shared memory order and two pulse gains from separate calibration shots.
use super::{
    I,
    X,
    Y,
    Z,
    initial_bloch,
    memory::Grid,
    slot,
};
use anyhow::ensure;
use clumsy_tensor::{
    Result,
    Tensor,
    optim::newton_cg::{
        NewtonCgConfig,
        NewtonCgStatus,
        gauss_newton_step,
    },
};
use std::array;

#[derive(Clone, Copy)]
pub(super) struct Model {
    pub alpha: f64,
    pub gains: [f64; 2],
}

const STEPS: usize = 256;
const TICKS: [usize; 5] = [1, 2, 4, 6, 8]; // eighths of a pulse

async fn measurements(hidden: Model) -> Result<Tensor> {
    let grid = Grid::new(hidden.alpha, STEPS).await?;
    let initial = initial_bloch()?;
    let rows = initial.as_slice::<f64>()?;
    let states = rows.as_chunks::<15>().0;
    // |00> under XX, then a separate |+x,0> preparation with XX switched off.
    // The idle interval has zero slope, so the ZI shot starts with no memory.
    let xx = grid.path(states[0], [hidden.gains[0], 0.]);
    let zi = grid.path(states[8], [0., hidden.gains[1]]);
    let mut data = [[0.; 2]; 10];
    for (j, tick) in TICKS.into_iter().enumerate() {
        let n = tick * STEPS / 8;
        data[j] = [xx[n][slot(Z, I)], -xx[n][slot(X, Y)]];
        data[j + 5] = [zi[n + STEPS][slot(X, I)], zi[n + STEPS][slot(Y, I)]];
    }
    // Fixed additive readout errors, not fresh noise on each solver evaluation.
    let noise = [
        1., -2., -1., 1., 2., 0., -2., -1., 1., 2., -1., 1., 2., -2., 0., 1., -1., -2., 2., -1.,
    ];
    for (value, delta) in data.as_flattened_mut().iter_mut().zip(noise) {
        *value += 0.001 * delta;
    }
    Tensor::from_slice(data.as_flattened(), &[10, 2])
}

async fn decode(raw: &Tensor) -> Result<(Tensor, Tensor)> {
    let bounded = raw.sigmoid().await?;
    let alpha = bounded.narrow(0, 0, 1)?.affine(0.3f64, 0.7).await?;
    let gains = bounded.narrow(0, 1, 2)?.affine(1.5f64, 0.5).await?;
    Ok((alpha, gains))
}

// For one constant drive, the pair obeys D^α z = i g z, z(0)=1. Its solution
// is Σ (i g s^α)^k / Γ(1 + α k). Fit this response, not the L1 simulator
// that made the observations. Both α and g stay on the F64 autodiff graph.
async fn fit(data: &Tensor) -> Result<Model> {
    const TERMS: usize = 32;
    let time = TICKS.map(|tick| (tick as f64 / 8.).ln());
    let log_time = Tensor::from_slice(&time, &[1, 5])?;
    let powers = array::from_fn::<_, TERMS, _>(|k| k as f64);
    let k = Tensor::from_slice(&powers, &[1, TERMS])?;
    let phase: [[f64; 2]; TERMS] = array::from_fn(|j| [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]][j % 4]);
    let phase = Tensor::from_slice(phase.as_flattened(), &[TERMS, 2])?;
    let mut params = vec![Tensor::from_slice(&[0f64; 3], &[3])?];
    let config = NewtonCgConfig::<f64>::default();
    let mut first = 0.;
    let mut last_cg = None;
    for step in 1..=10 {
        let update = gauss_newton_step(&params, &config, async |p| {
            let (alpha, gains) = decode(&p[0]).await?;
            let log_scale = gains
                .log()
                .await?
                .reshape(&[2, 1])?
                .add(&log_time.mul(&alpha).await?)
                .await?;
            let log_gamma = k.mul(&alpha).await?.add_scalar(1f64).await?.log_gamma().await?;
            let terms = log_scale
                .reshape(&[10, 1])?
                .mul(&k)
                .await?
                .sub(&log_gamma)
                .await?
                .exp()
                .await?;
            Ok(vec![terms.matmul(&phase, None).await?.sub(data).await?])
        })
        .await?;
        let report = update.report;
        ensure!(
            report.status != NewtonCgStatus::LineSearchFailed,
            "calibration line search failed"
        );
        if step == 1 {
            first = report.loss_before;
        }
        params = update.parameters;
        if let Some(cg) = report.cg {
            last_cg = Some(cg);
        }
        if report.status == NewtonCgStatus::GradientConverged || step == 10 {
            println!(
                "calibration step={step} status={:?} loss={first:.3e}->{:.3e}",
                report.status, report.loss_after
            );
            if let Some(cg) = last_cg {
                println!("last_cg={:?} residual={:.3e}", cg.termination, cg.residual_norm);
            }
            ensure!(
                report.loss_after < first && report.loss_after < 0.0002,
                "poor calibration fit"
            );
            break;
        }
    }
    let (alpha, gains) = decode(&params[0]).await?;
    let g = gains.as_slice::<f64>()?;
    Ok(Model {
        alpha: alpha.as_slice::<f64>()?[0],
        gains: [g[0], g[1]],
    })
}

pub(super) async fn recover(hidden: Model) -> Result<Model> {
    let data = measurements(hidden).await?;
    let estimated = fit(&data).await?;
    // Unseen |+y,0> input, both drives active, all 15 components after the switch.
    let initial = initial_bloch()?.as_slice::<f64>()?.as_chunks::<15>().0[12];
    let target = Grid::new(hidden.alpha, STEPS).await?.path(initial, hidden.gains);
    let prediction = Grid::new(estimated.alpha, STEPS / 2)
        .await?
        .path(initial, estimated.gains);
    let mut squared = 0.;
    for (a, b) in target.iter().step_by(2).zip(&*prediction).skip(STEPS / 2 + 1) {
        squared += a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    }
    let rmse = (squared / (15 * STEPS / 2) as f64).sqrt();
    println!(
        "inverse alpha={:.6} gains={:.6?} hidden_alpha={} hidden_gains={:?} held_out_rmse={rmse:.3e}",
        estimated.alpha, estimated.gains, hidden.alpha, hidden.gains
    );
    ensure!((estimated.alpha - hidden.alpha).abs() < 0.015, "incorrect memory order");
    for (a, b) in estimated.gains.into_iter().zip(hidden.gains) {
        ensure!((a - b).abs() < 0.02, "incorrect pulse gain");
    }
    ensure!(rmse < 0.01, "poor held-out prediction");
    Ok(estimated)
}

#[clumsy_tensor::test]
async fn recover_a_different_order_and_reversed_gain_ordering() -> Result<()> {
    recover(Model {
        alpha: 0.79,
        gains: [0.91, 1.49],
    })
    .await?;
    Ok(())
}
