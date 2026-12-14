//! Independent scalar-polynomial and replay-facing contracts for inverse dynamics.
use super::super::controls::{
    Reference,
    Sample,
    compare,
    flatten,
    reference_check,
    sample,
};
use super::*;

fn polynomial<const N: usize>(d: Reference<N>, w: Reference<N>, h: f64, order: usize) -> (Reference<N>, Reference<N>) {
    let mut u = Reference::constant(1.)
        .add(d.scale(-h))
        .add(d.pow(2).add(w.pow(2).scale(-1.)).scale(h * h / 2.));
    let mut v = w.scale(h).add(d.mul(w).scale(-h * h));
    if order == 4 {
        u = u
            .add(d.pow(3).scale(-1.).add(d.mul(w.pow(2)).scale(3.)).scale(h.powi(3) / 6.))
            .add(
                d.pow(4)
                    .add(d.pow(2).mul(w.pow(2)).scale(-6.))
                    .add(w.pow(4))
                    .scale(h.powi(4) / 24.),
            );
        v = v
            .add(d.pow(2).mul(w).scale(3.).add(w.pow(3).scale(-1.)).scale(h.powi(3) / 6.))
            .add(
                d.pow(3)
                    .mul(w)
                    .scale(-4.)
                    .add(d.mul(w.pow(3)).scale(4.))
                    .scale(h.powi(4) / 24.),
            );
    }
    (u, v)
}
// Ordinary f64 reference uses u I + v J, not production matrix coefficients.
fn reference<const N: usize>(
    d: Reference<N>,
    w: Reference<N>,
    mut z: [Reference<N>; 4],
    times: &[f64],
    targets: &[Vec<f64>],
    order: usize,
) -> (Reference<N>, Vec<Vec<f64>>, f64) {
    let mut loss = Reference::constant(0.);
    let mut states = vec![z.iter().map(|x| x.value).collect()];
    let mut previous = 0.;
    let mut magnitude = 1.;
    let mut lambda = 0.;
    for (&t, target) in times.iter().zip(targets) {
        let (u, v) = polynomial(d, w, t - previous, order);
        previous = t;
        let old = z;
        for b in 0..2 {
            z[b] = u.mul(old[b]).add(v.mul(old[b + 2]).scale(-1.));
            z[b + 2] = v.mul(old[b]).add(u.mul(old[b + 2]));
        }
        for i in 0..4 {
            loss = loss.add(
                z[i].add(Reference::constant(-target[i]))
                    .pow(2)
                    .scale(1. / (8 * times.len()) as f64),
            );
        }
        magnitude *= u.value * u.value + v.value * v.value;
        lambda += magnitude / (4 * times.len()) as f64;
        states.push(z.iter().map(|x| x.value).collect());
    }
    (loss, states, lambda)
}
fn joint_reference(
    raw: &[f64],
    times: &[f64],
    targets: &[Vec<f64>],
    order: usize,
    physical: bool,
) -> (Reference<6>, Vec<Vec<f64>>, f64) {
    let x = std::array::from_fn::<_, 6, _>(|i| {
        Reference::<6>::leaf(
            if i == 0 && physical {
                raw[0] * raw[0] + DAMPING_FLOOR
            } else {
                raw[i]
            },
            i,
        )
    });
    let d = if physical {
        x[0]
    } else {
        x[0].pow(2).add(Reference::constant(DAMPING_FLOOR))
    };
    reference(d, x[1], [x[2], x[3], x[4], x[5]], times, targets, order)
}
async fn blocks(ctx: &Execution, flat: &[f64]) -> Result<Vec<Tensor>> {
    ensure!(flat.len() == 6, "inverse fixture arity");
    Ok(vec![
        ctx.scalar(flat[0]).await?,
        ctx.scalar(flat[1]).await?,
        ctx.tensor(&flat[2..], &[2, 2]).await?,
    ])
}
fn check_work(cost: &Cost, order: usize) -> Result<()> {
    ensure!(
        match cost.engine {
            CoefficientEngine::GraphJvp =>
                cost.rhs == 3 * order
                    && cost.jvp == 3 * order * (order - 1) / 2
                    && cost.parameter_series == 0
                    && cost.work.coefficient_steps == 0
                    && cost.work.matmul_terms == 0,
            CoefficientEngine::Recurrence =>
                cost.rhs == 0
                    && cost.jvp == 0
                    && cost.parameter_series == 1
                    && cost.work.coefficient_steps == 3 * order
                    && cost.work.matmul_terms == 3 * order,
        } && cost.work.product_terms == 0
            && cost.work.tanh_primals == 0,
        "inverse coefficient work changed"
    );
    Ok(())
}
async fn derivatives(ctx: &Execution) -> Result<Vec<Value>> {
    let data = Data::new(
        ctx.tensor(&[1., -0.4, 0.3, 0.8], &[2, 2]).await?,
        vec![0.125, 0.3125, 0.5],
    )
    .await?;
    let targets = values_many(&data.train.targets).await?;
    let base = vec![
        ctx.scalar(0.6).await?,
        ctx.scalar(0.7).await?,
        data.train.targets[0].clone(),
    ];
    let original = flatten(&base).await?;
    let fixed = data.digest().await?;
    let mut directions = Vec::new();
    for row in [
        [0.2, -0.13, 0.1, -0.07, 0.05, 0.09],
        [1., 0., 0., 0., 0., 0.],
        [0., 0., 1., 0., 0., 0.],
    ] {
        directions.push(blocks(ctx, &row).await?);
    }
    let mut previous: Vec<(usize, Sample)> = Vec::new();
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for order in [2, 4] {
            let raw = leaves(&base)?;
            let mut cost = Cost::for_engine(engine);
            let fit = objective(&raw, &data, true, order, &mut cost).await?;
            let actual = sample(&fit.loss, &raw, &directions).await?;
            check_work(&cost, order)?;
            let (expected, states, lambda) = joint_reference(&original, &data.train.times, &targets, order, false);
            let (physical, _, _) = joint_reference(&original, &data.train.times, &targets, order, true);
            for (a, b) in fit.states.iter().zip(states) {
                compare(&values(a).await?, &b, 3e-10)?;
            }
            let checked = reference_check(&actual, expected, &directions).await?;
            let r = original[0];
            close(actual.gradient[0], 2. * r * physical.g[0], 3e-10)?;
            let nonlinear = actual.actions[1][0] - 4. * r * r * physical.h[0][0];
            close(nonlinear, 2. * physical.g[0], 3e-10)?;
            ensure!(nonlinear.abs() > 1e-5, "vacuous nonlinear damping Hessian witness");
            for i in 1..6 {
                close(actual.actions[1][i], 2. * r * physical.h[i][0], 3e-10)?;
            }
            for (i, &action) in actual.actions[2][2..6].iter().enumerate() {
                close(action, if i == 0 { lambda } else { 0. }, 3e-10)?;
            }
            let mixed = actual.actions[2][..2].iter().map(|x| x.abs()).fold(0f64, f64::max);
            ensure!(mixed > 1e-5, "vacuous physical/initial-state Hessian block");
            let joint = flatten(&directions[0]).await?;
            let mut symmetry = 0f64;
            for (direction, coordinate) in [(1, 0), (2, 2)] {
                let lhs: f64 = joint.iter().zip(&actual.actions[direction]).map(|(a, b)| a * b).sum();
                close(lhs, actual.actions[0][coordinate], 3e-10)?;
                symmetry = symmetry.max((lhs - actual.actions[0][coordinate]).abs());
            }
            let mut cross_engine = 0f64;
            if let Some((_, old)) = previous.iter().find(|(p, _)| *p == order) {
                close(actual.value, old.value, 3e-10)?;
                cross_engine = compare(&actual.gradient, &old.gradient, 3e-10)?;
                for (a, b) in actual.actions.iter().zip(&old.actions) {
                    cross_engine = cross_engine.max(compare(a, b, 3e-10)?);
                }
            }
            let mut differences = Vec::new();
            if order == 2 {
                for (index, v) in directions[..2].iter().enumerate() {
                    for epsilon in [1e-4, 1e-5] {
                        let plus = leaves(&update(&base, v, -epsilon).await?)?;
                        let minus = leaves(&update(&base, v, epsilon).await?)?;
                        let lp = objective(&plus, &data, true, order, &mut Cost::for_engine(engine))
                            .await?
                            .loss;
                        let lm = objective(&minus, &data, true, order, &mut Cost::for_engine(engine))
                            .await?
                            .loss;
                        let gp = flatten(&grad(&lp, &plus.iter().collect::<Vec<_>>()).await?).await?;
                        let gm = flatten(&grad(&lm, &minus.iter().collect::<Vec<_>>()).await?).await?;
                        let numeric = gp
                            .iter()
                            .zip(gm)
                            .map(|(a, b)| (a - b) / (2. * epsilon))
                            .collect::<Vec<_>>();
                        let error = compare(&actual.actions[index], &numeric, 3e-6)?;
                        let fd = (number(&lp).await? - number(&lm).await?) / (2. * epsilon);
                        close(actual.jvps[index], fd, 3e-6)?;
                        differences.push(json!({"direction":index,"epsilon":epsilon,"maximum_hvp_error":error,"jvp_error":(actual.jvps[index]-fd).abs()}));
                    }
                }
                // Hold exactly the same state values fixed; project to physical coordinates.
                let raw = leaves(&base[..2])?;
                let z = initial(&raw, &base[2], false).await?;
                let mut known_cost = Cost::for_engine(engine);
                let known = super::fit(&raw, z, &data.train, order, &mut known_cost).await?;
                let v = vec![
                    vec![ctx.scalar(0.2).await?, ctx.scalar(-0.13).await?],
                    vec![ctx.scalar(1.).await?, ctx.scalar(0.).await?],
                ];
                let known = sample(&known.loss, &raw, &v).await?;
                check_work(&known_cost, order)?;
                let d = Reference::<2>::leaf(original[0], 0)
                    .pow(2)
                    .add(Reference::constant(DAMPING_FLOOR));
                let w = Reference::<2>::leaf(original[1], 1);
                let z = std::array::from_fn::<_, 4, _>(|i| Reference::<2>::constant(original[i + 2]));
                let (expected, _, _) = reference(d, w, z, &data.train.times, &targets, order);
                compare(&known.gradient, &actual.gradient[..2], 3e-10)?;
                compare(&known.actions[1], &actual.actions[1][..2], 3e-10)?;
                reports.push(json!({"mode":"known-state-projection","engine":format!("{engine:?}"),"P":order,"differentiated_scalars":2,
                "reference":reference_check(&known,expected,&v).await?,"work":known_cost.report()}));
            }
            ensure!(
                flatten(&base).await? == original && data.digest().await? == fixed,
                "inverse verification mutated parameters or fixed data"
            );
            reports.push(json!({"mode":"joint-physical-and-initial-state","engine":format!("{engine:?}"),"P":order,"differentiated_scalars":6,
            "reference":checked,"work":cost.report(),"directions":["joint","raw_damping","initial_x_first_trajectory"],
            "nonlinear_chain_term":nonlinear,"state_hessian_diagonal":lambda,"mixed_block_maximum":mixed,
            "hessian_symmetry_error":symmetry,"cross_engine_maximum_error":cross_engine,"finite_differences":differences}));
            previous.push((order, actual));
        }
    }
    Ok(reports)
}
fn unprepared(cost: &Cost) -> bool {
    cost.rhs == 0
        && cost.jvp == 0
        && cost.parameter_series == 0
        && cost.work.coefficient_steps == 0
        && cost.work.matmul_terms == 0
}
async fn boundaries(ctx: &Execution) -> Result<Value> {
    let known = ctx.tensor(&[1., -0.4, 0.3, 0.8], &[2, 2]).await?;
    let mut timestamps = Vec::new();
    for (name, times) in [
        ("empty", vec![]),
        ("zero", vec![0.]),
        ("negative", vec![-0.1]),
        ("duplicate", vec![0.1, 0.1]),
        ("reversed", vec![0.2, 0.1]),
        ("nan", vec![f64::NAN]),
        ("infinite", vec![f64::INFINITY]),
        ("too-many", (1..=65).map(|i| i as f64 * 0.01).collect()),
        ("forecast-overflow", vec![1e308]),
        ("midpoint-underflow", vec![f64::from_bits(1)]),
    ] {
        ensure!(
            Data::new(known.clone(), times).await.is_err(),
            "invalid inverse timestamp accepted: {name}"
        );
        timestamps.push(name);
    }
    let data = Data::new(known, vec![0.125, 0.3125, 0.5]).await?;
    let mut parameters = Vec::new();
    let good = async || Ok::<_, anyhow::Error>(vec![ctx.scalar(0.6).await?, ctx.scalar(0.7).await?]);
    let mut bad = Vec::new();
    for (name, value) in [
        ("raw-nan", ctx.scalar(f64::NAN).await?),
        ("raw-infinite", ctx.scalar(f64::INFINITY).await?),
        ("transform-overflow", ctx.scalar(1e308).await?),
        ("raw-rank", ctx.tensor(&[0.6f64], &[1]).await?),
        ("raw-dtype", ctx.tensor(&[0.6f32], &[]).await?),
        (
            "raw-cotangent",
            ctx.scalar(0.6).await?.with_grad_dtype(clumsy_tensor::DType::F32)?,
        ),
    ] {
        let mut p = good().await?;
        p[0] = value;
        bad.push((name, p, false));
    }
    bad.push((
        "rotation-nan",
        vec![ctx.scalar(0.6).await?, ctx.scalar(f64::NAN).await?],
        false,
    ));
    bad.push(("missing-physical", vec![ctx.scalar(0.6).await?], false));
    bad.push(("missing-learned-state", good().await?, true));
    for (name, z) in [
        ("state-rank", ctx.tensor(&[1., 0.3], &[2]).await?),
        ("state-batch", ctx.tensor(&[1., 0.3], &[2, 1]).await?),
        ("state-empty", ctx.tensor(&[] as &[f64], &[2, 0]).await?),
        ("state-nan", ctx.tensor(&[1., 0., f64::NAN, 0.], &[2, 2]).await?),
        ("state-dtype", ctx.tensor(&[1f32, 0., 0., 1.], &[2, 2]).await?),
        (
            "state-cotangent",
            data.known.with_grad_dtype(clumsy_tensor::DType::F32)?,
        ),
    ] {
        let mut p = good().await?;
        p.push(z);
        bad.push((name, p, true));
    }
    for (name, p, learn) in bad {
        let mut cost = Cost::for_engine(CoefficientEngine::Recurrence);
        ensure!(
            objective(&p, &data, learn, 2, &mut cost).await.is_err() && unprepared(&cost),
            "invalid inverse input reached field preparation: {name}"
        );
        parameters.push(name);
    }
    let mut targets = Vec::new();
    for name in ["length", "shape", "cotangent"] {
        let mut observations = Observations::new(&data.known, data.train.times.clone(), 0., None).await?;
        match name {
            "length" => {
                observations.targets.pop();
            }
            "shape" => {
                observations.targets[0] = ctx.tensor(&[1., 0.], &[2, 1]).await?;
            }
            _ => {
                observations.targets[0] = observations.targets[0].with_grad_dtype(clumsy_tensor::DType::F32)?;
            }
        }
        let mut cost = Cost::for_engine(CoefficientEngine::Recurrence);
        ensure!(
            super::fit(&good().await?, &data.known, &observations, 2, &mut cost)
                .await
                .is_err()
                && unprepared(&cost),
            "invalid inverse target reached field preparation"
        );
        targets.push(name);
    }
    Ok(
        json!({"rejected_timestamp_cases":timestamps,"rejected_parameter_state_cases":parameters,"rejected_target_cases":targets,
        "field_preparation_on_invalid_inputs":"none","recording_scope":"normal recording mode; F64 on the selected execution owner"}),
    )
}
pub(super) async fn run(ctx: &Execution) -> Result<Value> {
    let derivatives = derivatives(ctx).await?;
    let boundaries = boundaries(ctx).await?;
    println!("INVERSE_DYNAMICS_REFERENCES_OK");
    Ok(
        json!({"status":"verified","derivative_cases":derivatives,"boundaries":boundaries,"principal_objective_builds":6,"finite_difference_objective_builds":16,
        "contract":"fixed observations; nonlinear constrained physical coefficients; optional joint initial states; finite Taylor-map derivatives",
        "oracle":"ordinary f64 product/chain rules through explicit u_P I + v_P J polynomials, P2/P4",
        "accuracy":"continuous-solution and parameter-recovery accuracy deferred"}),
    )
}
