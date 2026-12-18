//! Nonuniform interval and fixed-terminal sensitivities of the discrete solver.
use super::controls::{
    Reference,
    Sample,
    compare,
    flatten,
    reference_check,
    reference_coefficients,
    sample,
};
use super::*;
use clumsy_tensor::autograd::TaylorSeries;
use clumsy_tensor::operation::creation;

async fn scalar_leaves(ctx: &Execution, x: &[f64]) -> Result<Vec<Tensor>> {
    ctx.scalars(x)
        .await?
        .into_iter()
        .map(|value| value.with_grad())
        .collect()
}
async fn directions(ctx: &Execution, x: &[Vec<f64>]) -> Result<Vec<Vec<Tensor>>> {
    let mut result = Vec::new();
    for row in x {
        result.push(ctx.scalars(row).await?);
    }
    Ok(result)
}
async fn field_rollout(
    initial: &Tensor,
    grid: &TimeGrid,
    p: usize,
    k: usize,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Rollout> {
    let ctx = &Execution::from_tensor(initial);
    if k > 0 {
        return regularized_on_grid(
            initial,
            grid,
            p,
            Regularizer {
                order: k,
                weight: 0.001,
                batch: 1,
            },
            field,
            cost,
        )
        .await;
    }
    let prepared = coefficients::PreparedField::new(field, cost)?;
    let states = ode::rollout_on_grid(
        initial,
        grid,
        p,
        p,
        async |t, z, q, c| prepared.coefficients(t, z, q, c).await,
        async |_, _| Ok(()),
        cost,
    )
    .await?;
    Ok(Rollout {
        states,
        derivatives: Vec::new(),
        penalty: ctx.scalar(0.).await?,
    })
}
fn timed_reference<const N: usize>(
    a: Reference<N>,
    mut y: Reference<N>,
    mut t: Reference<N>,
    h: &[Reference<N>],
    p: usize,
) -> (Reference<N>, Vec<f64>) {
    let mut states = vec![y.value];
    for h in h {
        let c = reference_coefficients(a, y, t, true);
        y = (0..=p).fold(Reference::constant(0.), |s, k| s.add(c[k].mul(h.pow(k))));
        t = t.add(*h);
        states.push(y.value);
    }
    (y.pow(2), states)
}
async fn intervals(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for p in [2, 4] {
            let base = [0.3, 0.7, 0.4, 0.06, 0.10, 0.14];
            let raw = scalar_leaves(ctx, &base).await?;
            let grid = TimeGrid::from_intervals(&raw[2], &raw[3..]).await?;
            let mut cost = Cost::for_engine(engine);
            let out = field_rollout(&raw[1], &grid, p, 0, Field::Timed(&raw[0]), &mut cost).await?;
            let v = directions(
                ctx,
                &[
                    vec![0.2, -0.1, 0.07, 0.03, -0.02, 0.04],
                    vec![0., 0., 0., 1., 0., 0.],
                    vec![0., 0., 0., 0., 0., 1.],
                ],
            )
            .await?;
            let actual = sample(&out.states.last().unwrap().sqr().await?, &raw, &v).await?;
            let x = std::array::from_fn::<_, 6, _>(|i| Reference::<6>::leaf(base[i], i));
            let (expected, states) = timed_reference(x[0], x[1], x[2], &x[3..], p);
            let mut state_values = Vec::new();
            for state in &out.states {
                state_values.push(number(state).await?);
            }
            compare(&state_values, &states, 3e-10)?;
            for (state, unused) in [(1, 4), (1, 5), (2, 5)] {
                close(
                    number(&grad(&out.states[state], &[&raw[unused]]).await?[0]).await?,
                    0.,
                    0.,
                )?;
            }
            ensure!(
                actual.actions[1][5].abs() > 1e-5,
                "vacuous early/late interval mixed sensitivity"
            );
            reports.push(json!({"case":"independent-intervals","engine":format!("{engine:?}"),"P":p,"steps":3,"work":cost.report(),
            "future_interval_causality":"passed","early_late_hessian":actual.actions[1][5],"reference":reference_check(&actual,expected,&v).await?}));
        }
    }
    Ok(reports)
}
async fn uniform_bridge(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let raw = scalar_leaves(ctx, &[0.3, 0.7, 0.4, 0.1, 0.1, 0.1]).await?;
        let grid = TimeGrid::from_intervals(&raw[2], &raw[3..]).await?;
        let out = field_rollout(
            &raw[1],
            &grid,
            2,
            0,
            Field::Timed(&raw[0]),
            &mut Cost::for_engine(engine),
        )
        .await?;
        let v = directions(
            ctx,
            &[vec![0.2, -0.1, 0.07, 0.03, 0.03, 0.03], vec![0., 0., 0., 1., 1., 1.]],
        )
        .await?;
        let independent = sample(&out.states.last().unwrap().sqr().await?, &raw, &v).await?;
        let shared = scalar_leaves(ctx, &[0.3, 0.7, 0.4, 0.1]).await?;
        let grid = TimeGrid::uniform(&shared[2], &shared[3], 3).await?;
        let out = field_rollout(
            &shared[1],
            &grid,
            2,
            0,
            Field::Timed(&shared[0]),
            &mut Cost::for_engine(engine),
        )
        .await?;
        let v = directions(ctx, &[vec![0.2, -0.1, 0.07, 0.03], vec![0., 0., 0., 1.]]).await?;
        let tied = sample(&out.states.last().unwrap().sqr().await?, &shared, &v).await?;
        let pullback = |x: &[f64]| {
            let mut y = x[..3].to_vec();
            y.push(x[3..].iter().sum());
            y
        };
        close(tied.value, independent.value, 3e-10)?;
        let gradient_error = compare(&tied.gradient, &pullback(&independent.gradient), 3e-10)?;
        let action_errors = tied
            .actions
            .iter()
            .zip(&independent.actions)
            .map(|(a, b)| compare(a, &pullback(b), 3e-10))
            .collect::<Result<Vec<_>>>()?;
        reports.push(json!({"engine":format!("{engine:?}"),"P":2,"shared_step_gradient":tied.gradient[3],
            "shared_step_second_derivative":tied.actions[1][3],"gradient_pullback_error":gradient_error,"hessian_pullback_errors":action_errors,
            "identity":"g_shared=A^T g_intervals; H_shared v=A^T H_intervals A v; equal values do not tie independent leaves"}));
    }
    Ok(reports)
}
async fn normalized(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let base = [0.3, 0.7, 0.4, 0.7, 0.2, 0.3, 0.4];
        let raw = scalar_leaves(ctx, &base).await?;
        let mut weights = Vec::new();
        for x in &raw[4..] {
            weights.push(x.sqr().await?.add_scalar(0.01).await?);
        }
        let grid = TimeGrid::normalized(&raw[2], &raw[3], &weights).await?;
        let v = directions(
            ctx,
            &[
                vec![0.2, -0.1, 0.07, -0.03, 0.03, -0.02, 0.04],
                vec![0., 0., 0., 0., 1., 0., 0.],
                vec![0., 0., 0., 1., 0., 0., 0.],
            ],
        )
        .await?;
        let endpoint = sample(grid.terminal(), &raw, &v).await?;
        let endpoint_check = reference_check(&endpoint, Reference::<7>::leaf(base[3], 3), &v).await?;
        let out = field_rollout(
            &raw[1],
            &grid,
            2,
            0,
            Field::Timed(&raw[0]),
            &mut Cost::for_engine(engine),
        )
        .await?;
        let actual = sample(&out.states.last().unwrap().sqr().await?, &raw, &v).await?;
        let x = std::array::from_fn::<_, 7, _>(|i| Reference::<7>::leaf(base[i], i));
        let w = x[4..]
            .iter()
            .map(|x| x.pow(2).add(Reference::constant(0.01)))
            .collect::<Vec<_>>();
        let inv = w.iter().fold(Reference::constant(0.), |s, x| s.add(*x)).reciprocal();
        let horizon = x[3].add(x[2].scale(-1.));
        let h = w.iter().map(|w| horizon.mul(w.mul(inv))).collect::<Vec<_>>();
        let (expected, states) = timed_reference(x[0], x[1], x[2], &h, 2);
        let mut state_values = Vec::new();
        for state in &out.states {
            state_values.push(number(state).await?);
        }
        compare(&state_values, &states, 3e-10)?;
        ensure!(
            actual.gradient[4..].iter().any(|v| v.abs() > 1e-6),
            "vacuous fixed-terminal mesh sensitivity"
        );
        reports.push(json!({"engine":format!("{engine:?}"),"P":2,"weights":"r_i^2+0.01","step_sizes":h.iter().map(|x|x.value).collect::<Vec<_>>(),
            "computed_endpoint":endpoint_check,"reference":reference_check(&actual,expected,&v).await?}));
    }
    Ok(reports)
}
fn matrix_reference(base: [f64; 10]) -> (Reference<10>, Vec<Vec<f64>>, f64) {
    let x = std::array::from_fn::<_, 10, _>(|i| Reference::leaf(base[i], i));
    let a = [[x[0], x[1]], [x[2], x[3]]];
    let mut y = [x[4], x[5]];
    let mut penalty = Reference::constant(0.);
    let mut states = vec![y.iter().map(|x| x.value).collect()];
    for h in &x[7..] {
        let mut powers = vec![y];
        for k in 1..=4 {
            let z = powers[k - 1];
            powers.push(std::array::from_fn(|i| a[i][0].mul(z[0]).add(a[i][1].mul(z[1]))));
        }
        penalty = penalty.add(powers[4][0].pow(2).add(powers[4][1].pow(2)).mul(*h));
        y = std::array::from_fn(|i| {
            (0..=2).fold(Reference::constant(0.), |s, k| {
                s.add(powers[k][i].mul(h.pow(k)).scale(1. / factorial(k)))
            })
        });
        states.push(y.iter().map(|x| x.value).collect());
    }
    (
        y[0].scale(0.7).add(y[1].scale(-0.2)).add(penalty.scale(0.001)),
        states,
        penalty.value,
    )
}
async fn matrix(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let base = [0., -1., 1., 0., 1., 0.3, 0.4, 0.06, 0.10, 0.14];
        let mut raw = vec![
            ctx.tensor(&base[..4], &[2, 2]).await?.with_grad()?,
            ctx.tensor(&base[4..6], &[2, 1]).await?.with_grad()?,
        ];
        raw.extend(scalar_leaves(ctx, &base[6..]).await?);
        let grid = TimeGrid::from_intervals(&raw[2], &raw[3..]).await?;
        let mut cost = Cost::for_engine(engine);
        let out = field_rollout(&raw[1], &grid, 2, 4, Field::Matrix(&raw[0]), &mut cost).await?;
        let loss = out
            .states
            .last()
            .unwrap()
            .mul(&ctx.tensor(&[0.7, -0.2], &[2, 1]).await?)
            .await?
            .sum(.., false)
            .await?
            .add(&out.penalty.mul_scalar(0.001).await?)
            .await?;
        let mut v = vec![vec![
            ctx.tensor(&[0.3, 0.2, 0.1, -0.4], &[2, 2]).await?,
            ctx.tensor(&[0.2, -0.1], &[2, 1]).await?,
            ctx.scalar(0.07).await?,
            ctx.scalar(0.03).await?,
            ctx.scalar(-0.02).await?,
            ctx.scalar(0.04).await?,
        ]];
        for index in [3, 5] {
            let mut direction = Vec::new();
            for (i, x) in raw.iter().enumerate() {
                direction.push(if i == index {
                    creation::ones_like(x).await?
                } else {
                    zeros(x).await?
                });
            }
            v.push(direction);
        }
        let actual = sample(&loss, &raw, &v).await?;
        let (expected, states, penalty) = matrix_reference(base);
        for (a, b) in out.states.iter().zip(states) {
            compare(&values(a).await?, &b, 3e-10)?;
        }
        close(number(&out.penalty).await?, penalty, 3e-10)?;
        close(actual.gradient[6], 0., 0.)?;
        ensure!(
            actual.actions[1][..4].iter().any(|v| v.abs() > 1e-5),
            "vacuous matrix/interval Hessian block"
        );
        reports.push(json!({"engine":format!("{engine:?}"),"P":2,"K":4,"work":cost.report(),
            "noncommuting_direction":"A E - E A = [[-.3,.7],[.7,.3]]","reference":reference_check(&actual,expected,&v).await?}));
    }
    Ok(reports)
}
async fn quadrature(ctx: &Execution) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let a = ctx.tensor(&[0., -1., 1., 0.], &[2, 2]).await?;
        let y = ctx.tensor(&[1., 0.3], &[2, 1]).await?;
        let h = scalar_leaves(ctx, &[0.06, 0.10, 0.14]).await?;
        let grid = TimeGrid::from_intervals(&ctx.scalar(0.4).await?, &h).await?;
        let out = field_rollout(&y, &grid, 2, 4, Field::Matrix(&a), &mut Cost::for_engine(engine)).await?;
        let v = directions(ctx, &[vec![0., 0., 1.]]).await?;
        let actual = sample(&out.penalty, &h, &v).await?;
        let x = std::array::from_fn::<_, 3, _>(|i| Reference::<3>::leaf([0.06, 0.10, 0.14][i], i));
        let rho = x[..2]
            .iter()
            .map(|h| Reference::constant(1.).add(h.pow(4).scale(0.25)))
            .collect::<Vec<_>>();
        let expected = x[0].add(x[1].mul(rho[0])).add(x[2].mul(rho[0]).mul(rho[1])).scale(1.09);
        let check = reference_check(&actual, expected, &v).await?;
        let mut detached = ctx.scalar(0.).await?;
        for (d, h) in out.derivatives.iter().zip(&h) {
            detached = detached
                .add(&d.sqr().await?.sum(.., false).await?.mul(&h.detach()).await?)
                .await?;
        }
        let missing = actual.gradient[2] - number(&grad(&detached, &[&h[2]]).await?[0]).await?;
        close(
            missing,
            1.09 * (1. + 0.06f64.powi(4) / 4.) * (1. + 0.10f64.powi(4) / 4.),
            3e-10,
        )?;
        ensure!(missing > 1., "vacuous live quadrature witness");
        let expanded = field_rollout(&y, &grid, 4, 4, Field::Matrix(&a), &mut Cost::for_engine(engine)).await?;
        let gap = values(out.states.last().unwrap())
            .await?
            .iter()
            .zip(values(expanded.states.last().unwrap()).await?)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        ensure!(gap > 1e-5, "vacuous P2 versus P4 witness");
        reports.push(json!({"engine":format!("{engine:?}"),"P":2,"K":4,"reference":check,
            "detached_last_quadrature_derivative_gap":missing,"P2_versus_P4_state_gap":gap}));
    }
    Ok(reports)
}
async fn neural_grid(raw: &[Tensor]) -> Result<TimeGrid> {
    let mut weights = Vec::new();
    for x in &raw[7..] {
        weights.push(x.sqr().await?.add_scalar(0.01).await?);
    }
    TimeGrid::normalized(&raw[5], &raw[6], &weights).await
}
async fn neural_loss(raw: &[Tensor], targets: &[Tensor], cost: &mut Cost) -> Result<Tensor> {
    let mut p = Vec::new();
    for (i, x) in raw[..4].iter().enumerate() {
        p.push(x.mul_scalar(1. + 0.05 * i as f64).await?);
    }
    let initial = raw[4].mul_scalar(0.9).await?;
    let grid = neural_grid(raw).await?;
    Ok(objective_on_grid(
        &p,
        &initial,
        targets,
        &grid,
        2,
        Regularizer {
            order: 4,
            weight: 0.001,
            batch: 2,
        },
        cost,
    )
    .await?
    .total)
}
async fn neural(ctx: &Execution) -> Result<Vec<Value>> {
    let mut base = parameters(ctx, 3, 2, 2, 43).await?;
    base.push(ode::initial_states(ctx, 2, 61).await?);
    for x in [0.4, 0.7, 0.2, 0.3, 0.4] {
        base.push(ctx.scalar(x).await?);
    }
    let original = flatten(&base).await?;
    ensure!(original.len() == 23, "neural fixture scalar count");
    // Targets belong to nominal observation indices and stay frozen under all perturbations.
    let targets = ode::observations_at(&base[4].mul_scalar(0.9).await?, neural_grid(&base).await?.elapsed()?).await?;
    let mut rng = Random(97);
    let mut random = Vec::new();
    for x in &base {
        random.push(
            ctx.tensor(
                &(0..x.numel()).map(|_| (2. * rng.unit() - 1.) * 0.1).collect::<Vec<_>>(),
                &x.layout().dims().collect::<Vec<_>>(),
            )
            .await?,
        );
    }
    let mut v = vec![random];
    let mut direction = Vec::new();
    for (i, x) in base.iter().enumerate() {
        direction.push(if i == 7 {
            creation::ones_like(x).await?
        } else {
            zeros(x).await?
        });
    }
    v.push(direction);
    let mut previous: Option<Sample> = None;
    let mut reports = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let raw = leaves(&base)?;
        let mut cost = Cost::for_engine(engine);
        let loss = neural_loss(&raw, &targets, &mut cost).await?;
        let actual = sample(&loss, &raw, &v).await?;
        ensure!(
            actual.gradient[20..].iter().any(|v| v.abs() > 1e-6),
            "vacuous neural mesh gradient"
        );
        ensure!(
            actual.actions[1][..14].iter().any(|v| v.abs() > 1e-6),
            "vacuous neural parameter/mesh Hessian block"
        );
        ensure!(
            match engine {
                CoefficientEngine::GraphJvp => cost.rhs == 12 && cost.jvp == 18 && cost.parameter_series == 0,
                CoefficientEngine::Recurrence =>
                    cost.rhs == 0
                        && cost.jvp == 0
                        && cost.work.coefficient_steps == 12
                        && cost.work.matmul_terms == 24
                        && cost.work.product_terms == 36
                        && cost.work.tanh_primals == 3
                        && cost.parameter_series == 4,
            },
            "time grid changed coefficient work"
        );
        let mut cross_engine_error = 0f64;
        if let Some(previous) = &previous {
            close(actual.value, previous.value, 3e-10)?;
            cross_engine_error = compare(&actual.gradient, &previous.gradient, 3e-10)?;
            for (a, b) in actual.actions.iter().zip(&previous.actions) {
                cross_engine_error = cross_engine_error.max(compare(a, b, 3e-10)?);
            }
        }
        let mut finite_differences = Vec::new();
        for (index, v) in v.iter().enumerate() {
            for epsilon in [1e-4, 1e-5] {
                let plus = leaves(&update(&base, v, -epsilon).await?)?;
                let minus = leaves(&update(&base, v, epsilon).await?)?;
                let lp = neural_loss(&plus, &targets, &mut Cost::for_engine(engine)).await?;
                let lm = neural_loss(&minus, &targets, &mut Cost::for_engine(engine)).await?;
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
                finite_differences.push(json!({"direction":index,"epsilon":epsilon,"maximum_hvp_error":error,"jvp_error":(actual.jvps[index]-fd).abs()}));
            }
        }
        let joint = flatten(&v[0]).await?;
        let lhs: f64 = joint.iter().zip(&actual.actions[1]).map(|(a, b)| a * b).sum();
        let rhs = actual.actions[0][20];
        close(lhs, rhs, 3e-10)?;
        ensure!(flatten(&base).await? == original, "grid verification mutated inputs");
        reports.push(json!({"engine":format!("{engine:?}"),"P":2,"K":4,"steps":3,"differentiated_scalars":original.len(),"work":cost.report(),
            "loss":actual.value,"gradient":actual.gradient,"hessian_actions":actual.actions,"directions":"joint, raw-first-weight-only",
            "cross_engine_maximum_error":cross_engine_error,"hessian_symmetry_error":(lhs-rhs).abs(),"finite_differences":finite_differences}));
        previous = Some(actual);
    }
    Ok(reports)
}
async fn boundaries(ctx: &Execution) -> Result<Value> {
    let mut rejected = 0;
    let y = ctx.scalar(0.7).await?.with_grad()?;
    let t = ctx.scalar(0.4).await?;
    let bad = vec![
        vec![ctx.scalar(0.1).await?, ctx.scalar(-0.1).await?],
        vec![ctx.scalar(0.1).await?, ctx.scalar(f64::NAN).await?],
        vec![ctx.scalar(0.1).await?, ctx.tensor(&[0.1f64], &[1]).await?],
        vec![ctx.scalar(0.1).await?, ctx.tensor(&[0.1f32], &[]).await?],
        vec![
            ctx.scalar(0.1).await?,
            ctx.scalar(0.1).await?.with_grad_dtype(clumsy_tensor::DType::F32)?,
        ],
        vec![ctx.scalar(0.1).await?; 65],
    ];
    for h in bad {
        let mut called = false;
        let result = match TimeGrid::from_intervals(&t, &h).await {
            Ok(g) => {
                ode::rollout_on_grid(
                    &y,
                    &g,
                    2,
                    2,
                    async |_, z, _, _| {
                        called = true;
                        TaylorSeries::constant(z.clone())
                    },
                    async |_, _| Ok(()),
                    &mut Cost::default(),
                )
                .await
            }
            Err(error) => Err(error),
        };
        ensure!(
            result.is_err() && !called,
            "invalid interval grid reached coefficient callback"
        );
        rejected += 1;
    }
    for (start, end, w) in [
        (0.4, 0.4, vec![1.]),
        (0.4, 0.7, vec![]),
        (0.4, 0.7, vec![1., 0.]),
        (0.4, 0.7, vec![1., f64::NAN]),
        (0.4, 0.7, vec![1e308, 1e308]),
        (-1e308, 1e308, vec![1.]),
        (0., 1., vec![f64::from_bits(1), 1e308]),
    ] {
        let w = ctx.scalars(&w).await?;
        ensure!(
            TimeGrid::normalized(&ctx.scalar(start).await?, &ctx.scalar(end).await?, &w)
                .await
                .is_err(),
            "invalid normalized grid accepted"
        );
        rejected += 1;
    }
    ensure!(
        TimeGrid::from_intervals(&ctx.scalar(1e308).await?, &[ctx.scalar(1e308).await?])
            .await
            .is_err(),
        "nonfinite prefix clock accepted"
    );
    rejected += 1;
    let empty = TimeGrid::from_intervals(&t, &[]).await?;
    let out = ode::rollout_on_grid(
        &y,
        &empty,
        0,
        0,
        async |_, _, _, _| anyhow::bail!("empty coefficient callback"),
        async |_, _| anyhow::bail!("empty observer"),
        &mut Cost::default(),
    )
    .await?;
    ensure!(out.len() == 1 && out[0].id() == y.id(), "empty grid identity changed");
    ensure!(
        regularized_on_grid(
            &y,
            &empty,
            2,
            Regularizer {
                order: 4,
                weight: 0.001,
                batch: 1
            },
            Field::Constant(&y),
            &mut Cost::default()
        )
        .await
        .is_err(),
        "regularized empty grid accepted"
    );
    let grid = TimeGrid::from_intervals(&t, &[ctx.scalar(0.1).await?, ctx.scalar(0.2).await?]).await?;
    let p = parameters(ctx, 3, 2, 2, 43).await?;
    let initial = ode::initial_states(ctx, 2, 61).await?;
    let targets = ode::observations(&initial, 0.1, 1).await?;
    let mut cost = Cost::for_engine(CoefficientEngine::Recurrence);
    ensure!(
        ode::neural_loss_on_grid(&p, &initial, &targets, &grid, 2, &mut cost)
            .await
            .is_err(),
        "ODE observation/grid mismatch accepted"
    );
    ensure!(
        objective_on_grid(
            &p,
            &initial,
            &targets,
            &grid,
            2,
            Regularizer {
                order: 4,
                weight: 0.001,
                batch: 2
            },
            &mut cost
        )
        .await
        .is_err(),
        "dynamics observation/grid mismatch accepted"
    );
    ensure!(
        cost.parameter_series == 0 && cost.work.coefficient_steps == 0,
        "observation mismatch prepared a field"
    );
    Ok(
        json!({"invalid_grids_rejected":rejected,"empty_grid_identity_and_no_callbacks":"passed","regularized_empty_grid":"rejected",
        "observation_length_mismatches_before_field_preparation":2,"recording_scope":"normal recording mode; F64 on the selected execution owner"}),
    )
}
pub(super) async fn verify(ctx: &Execution) -> Result<Value> {
    let intervals = intervals(ctx).await?;
    let uniform_bridge = uniform_bridge(ctx).await?;
    let normalized = normalized(ctx).await?;
    let matrix = matrix(ctx).await?;
    let quadrature = quadrature(ctx).await?;
    println!("TIME_GRID_ANALYTIC_OK");
    let neural = neural(ctx).await?;
    let boundaries = boundaries(ctx).await?;
    println!("TIME_GRID_NEURAL_OK");
    Ok(
        json!({"status":"verified","contract":"fixed interval count; live cumulative clocks and local quadrature; fixed nominal observation targets",
        "intervals":intervals,"uniform_bridge":uniform_bridge,"normalized":normalized,"matrix":matrix,"quadrature":quadrature,"neural":neural,"boundaries":boundaries,
        "accuracy_tuning":"deferred"}),
    )
}
