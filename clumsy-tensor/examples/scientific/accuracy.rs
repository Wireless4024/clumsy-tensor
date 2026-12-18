//! Bounded F64 measurements; an independent high-precision reader checks the maps.
use super::coefficients::{
    Field,
    PreparedField,
};
use super::ode::Cost;
use super::*;
use clumsy_tensor::operation::shape;

pub async fn diagnostics(ctx: &Execution) -> Result<Value> {
    let mut accepted = Vec::new();
    for (name, entries, expected) in [
        ("empty", vec![], 0.),
        ("zero", vec![0., -0.], 0.),
        ("ordinary", vec![-3., 4.], 5.),
        ("large", vec![3e200, 4e200], 5e200),
        ("small", vec![3e-200, 4e-200], 5e-200),
        ("mixed-range", vec![1e300, 1e-300], 1e300),
        ("subnormal", vec![f64::from_bits(1)], f64::from_bits(1)),
        (
            "near-maximum",
            vec![f64::MAX * 0.5, f64::MAX * 0.5],
            f64::MAX * (0.5f64).sqrt(),
        ),
    ] {
        let blocks = ctx.scalars(&entries).await?;
        let norm = gradient_l2(&blocks).await?;
        ensure!(
            if expected == 0. {
                norm == 0.
            } else {
                norm > 0. && (norm / expected - 1.).abs() <= 5e-15
            },
            "norm reference mismatch: {name}"
        );
        let encoded = serde_json::to_string(&json!({"gradient_l2":norm}))?;
        let decoded: Value = serde_json::from_str(&encoded)?;
        let read = decoded["gradient_l2"]
            .as_f64()
            .context("finite norm serialized as null")?;
        ensure!(read.to_bits() == norm.to_bits(), "norm JSON roundtrip changed: {name}");
        accepted.push(json!({"case":name,"gradient_l2":norm,"expected":expected,"json_roundtrip_bits":read.to_bits()}));
    }
    let together = ctx.tensor(&[-3f64, 4.], &[2]).await?;
    ensure!(
        gradient_l2(&[together]).await? == 5. && gradient_l2(&[]).await? == 0.,
        "norm tensor grouping"
    );
    let mut rejected = Vec::new();
    for (name, entries) in [
        ("nan", vec![f64::NAN]),
        ("positive-infinity", vec![f64::INFINITY]),
        ("negative-infinity", vec![f64::NEG_INFINITY]),
        ("unrepresentable", vec![f64::MAX, f64::MAX]),
    ] {
        let block = ctx.tensor(&entries, &[entries.len()]).await?;
        let error = gradient_l2(&[block])
            .await
            .expect_err("invalid norm must reject before serialization");
        rejected.push(json!({"case":name,"error":error.to_string()}));
    }
    ensure!(json!(f64::INFINITY).is_null(), "serde nonfinite behavior changed");
    Ok(json!({"status":"verified","accepted":accepted,"rejected":rejected,
        "contract":"scaled sum of squares; finite inputs and representable norm required before JSON construction"}))
}

async fn measured(ctx: &Execution, name: &str, order: usize, steps: usize) -> Result<Value> {
    let start = Instant::now();
    let h = 1. / steps as f64;
    let clock = if name == "timed-linear" { 0.5 } else { 0. };
    let p = match name {
        "riccati" => vec![ctx.scalar(0.4).await?, ctx.scalar(0.8).await?],
        "timed-linear" => vec![ctx.scalar(0.3).await?, ctx.scalar(0.7).await?],
        _ => vec![
            ctx.scalar(0.1).await?,
            ctx.scalar(1.).await?,
            ctx.tensor(&[1f64, 0.3], &[2, 1]).await?,
        ],
    };
    let p = leaves(&p)?;
    let initial = p.last().unwrap();
    let matrix;
    let field = match name {
        "riccati" => Field::Riccati(&p[0]),
        "timed-linear" => Field::Timed(&p[0]),
        _ => {
            let negative = p[0].mul_scalar(-1.).await?.reshape(&[1])?;
            let rotation = p[1].reshape(&[1])?;
            matrix = shape::cat(&[&negative, &rotation.mul_scalar(-1.).await?, &rotation, &negative], 0)
                .await?
                .reshape(&[2, 2])?;
            Field::Matrix(&matrix)
        }
    };
    let mut cost = Cost::for_engine(CoefficientEngine::Recurrence);
    let prepared = PreparedField::new(field, &mut cost)?;
    let grid = TimeGrid::uniform(&ctx.scalar(clock).await?, &ctx.scalar(h).await?, steps).await?;
    let states = ode::rollout_on_grid(
        initial,
        &grid,
        order,
        order,
        async |t, z, q, c| prepared.coefficients(t, z, q, c).await,
        async |_, _| Ok(()),
        &mut cost,
    )
    .await?;
    finite(&states).await?;
    let indices = [steps / 2, steps];
    let mut jacobians = Vec::new();
    for index in indices {
        let state = states[index].reshape(&[states[index].numel()])?;
        let mut rows = Vec::new();
        for coordinate in 0..state.numel() {
            let component = state.narrow(0, coordinate, 1)?.sum(.., false).await?;
            let g = grad(&component, &p.iter().collect::<Vec<_>>()).await?;
            finite(&g).await?;
            rows.push(values_many(&g).await?.concat());
        }
        jacobians.push(rows);
    }
    Ok(
        json!({"problem":name,"order":order,"steps":steps,"start_time":clock,"horizon":1.,"step_size":h,
        "inputs":values_many(&p).await?.concat(),"observation_indices":indices,
        "observation_elapsed_times":[0.5,1.],"trajectory":values_many(&states).await?,
        "parameter_and_initial_state_jacobians":jacobians,"forward_work":cost.report(),"seconds":start.elapsed().as_secs_f64()}),
    )
}

pub async fn run(ctx: &Execution) -> Result<Value> {
    let mut cases = Vec::new();
    for name in ["riccati", "timed-linear", "damped-rotation"] {
        for order in [2, 4, 8] {
            for steps in [2, 4, 8] {
                cases.push(measured(ctx, name, order, steps).await?);
            }
        }
    }
    Ok(
        json!({"status":"measured","cases":cases,"engine":"Recurrence","fixed_elapsed_observation_times":[0.5,1.],
        "contract":"same horizon, observation times and inputs; full parameter/initial-state Jacobians at fixed observations",
        "reference_policy":"independent reader separates continuous error from evaluation of the same finite Taylor map"}),
    )
}
