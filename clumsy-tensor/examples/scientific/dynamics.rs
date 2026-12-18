//! Total-trajectory regularization and bounded variable-order probes.
use super::coefficients::Field;
use super::ode::Cost;
use super::*;
use clumsy_tensor::operation::shape;
#[path = "rollout.rs"]
mod rollout;
pub async fn verify_rollouts(ctx: &Execution) -> Result<Value> {
    rollout::verify(ctx).await
}
#[path = "controls.rs"]
mod controls;
pub async fn verify_controls(ctx: &Execution) -> Result<Value> {
    controls::verify(ctx).await
}
#[path = "grid.rs"]
mod grid;
pub async fn verify_grid(ctx: &Execution) -> Result<Value> {
    grid::verify(ctx).await
}
#[path = "decimal_regularization.rs"]
mod decimal_regularization;
pub async fn verify_decimal_regularization(ctx: &Execution) -> Result<Value> {
    decimal_regularization::verify(ctx).await
}
#[path = "inverse.rs"]
mod inverse;
pub async fn verify_inverse(ctx: &Execution) -> Result<Value> {
    inverse::qualify(ctx).await
}
pub async fn verify_decimal_inverse(ctx: &Execution, producer: &Value) -> Result<Value> {
    inverse::qualify_decimal(ctx, producer).await
}
pub async fn train_inverse(ctx: &Execution, args: &Args, producer: &Value) -> Result<Value> {
    inverse::train(ctx, args, producer).await
}

#[derive(Clone, Copy)]
struct Regularizer {
    order: usize,
    weight: f64,
    batch: usize,
}
struct Rollout {
    states: Vec<Tensor>,
    derivatives: Vec<Tensor>,
    penalty: Tensor,
}
struct Objective {
    rollout: Rollout,
    data: Tensor,
    total: Tensor,
}
fn factorial(n: usize) -> f64 {
    (1..=n).fold(1., |a, b| a * b as f64)
}
#[allow(clippy::too_many_arguments)] // Explicit controls and field share the same regularized solver implementation.
async fn regularized(
    initial: &Tensor,
    start: f64,
    h: f64,
    steps: usize,
    order: usize,
    reg: Regularizer,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Rollout> {
    let ctx = &Execution::from_tensor(initial);
    regularized_with_controls(
        initial,
        &ctx.scalar(start).await?,
        &ctx.scalar(h).await?,
        steps,
        order,
        reg,
        field,
        cost,
    )
    .await
}
#[allow(clippy::too_many_arguments)] // Explicit controls and field share the same regularized solver implementation.
async fn regularized_with_controls(
    initial: &Tensor,
    start: &Tensor,
    h: &Tensor,
    steps: usize,
    order: usize,
    reg: Regularizer,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Rollout> {
    regularized_on_grid(
        initial,
        &TimeGrid::uniform(start, h, steps).await?,
        order,
        reg,
        field,
        cost,
    )
    .await
}
async fn regularized_on_grid(
    initial: &Tensor,
    grid: &TimeGrid,
    order: usize,
    reg: Regularizer,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Rollout> {
    ensure!(reg.weight.is_finite() && reg.weight >= 0., "invalid regularizer");
    regularized_core(initial, grid, order, reg.order, reg.batch, field, cost).await
}
async fn regularized_core(
    initial: &Tensor,
    grid: &TimeGrid,
    order: usize,
    k: usize,
    batch: usize,
    field: Field<'_>,
    cost: &mut Cost,
) -> Result<Rollout> {
    let ctx = &Execution::from_tensor(initial);
    ensure!([3, 4].contains(&k), "invalid regularizer");
    ensure!((1..=8).contains(&order) && grid.len() > 0, "invalid trajectory");
    ensure!(
        batch > 0 && initial.numel() > 0 && initial.numel().is_multiple_of(batch),
        "invalid batch normalization"
    );
    grid.validate_for(initial).await?;
    if let Field::Neural(p) = field {
        ode::validate_neural_trajectory(p, initial, grid, order).await?;
    }
    let decimal = initial.dtype() == clumsy_tensor::DType::DECIMAL512;
    let mut derivatives = Vec::new();
    let mut penalty = if decimal {
        ctx.scalar(execution::Decimal::ZERO).await?
    } else {
        ctx.scalar(0.).await?
    };
    let prepared = coefficients::PreparedField::new(field, cost)?;
    let states = ode::rollout_on_grid(
        initial,
        grid,
        order,
        order.max(k),
        async |t, z, q, c| prepared.coefficients(t, z, q, c).await,
        async |a, h| {
            let derivative = execution::mul_integer(&a.coefficients()[k], (1..=k).product()).await?;
            // Preserve F64 division here; coefficient reciprocal multiplication is a different contract.
            let normalized = if decimal {
                h.div_scalar(execution::integer(batch)).await?
            } else {
                h.div_scalar(batch as f64).await?
            };
            penalty = penalty
                .add(&derivative.sqr().await?.sum(.., false).await?.mul(&normalized).await?)
                .await?;
            derivatives.push(derivative);
            Ok(())
        },
        cost,
    )
    .await?;
    Ok(Rollout {
        states,
        derivatives,
        penalty,
    })
}
async fn objective(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    h: f64,
    order: usize,
    reg: Regularizer,
    cost: &mut Cost,
) -> Result<Objective> {
    let ctx = &Execution::from_tensor(initial);
    objective_with_controls(
        p,
        initial,
        targets,
        &ctx.scalar(0.).await?,
        &ctx.scalar(h).await?,
        order,
        reg,
        cost,
    )
    .await
}
#[allow(clippy::too_many_arguments)] // Keep model, observations and differentiable controls explicit.
async fn objective_with_controls(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    start: &Tensor,
    h: &Tensor,
    order: usize,
    reg: Regularizer,
    cost: &mut Cost,
) -> Result<Objective> {
    objective_on_grid(
        p,
        initial,
        targets,
        &TimeGrid::uniform(start, h, targets.len()).await?,
        order,
        reg,
        cost,
    )
    .await
}
async fn objective_on_grid(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    grid: &TimeGrid,
    order: usize,
    reg: Regularizer,
    cost: &mut Cost,
) -> Result<Objective> {
    ode::validate_neural_targets(initial, targets, grid)?;
    let rollout = regularized_on_grid(initial, grid, order, reg, Field::Neural(p), cost).await?;
    let data = ode::observation_loss(&rollout.states, targets).await?;
    let total = data.add(&rollout.penalty.mul_scalar(reg.weight).await?).await?;
    Ok(Objective { rollout, data, total })
}
async fn validate_weight(initial: &Tensor, weight: &Tensor) -> Result<()> {
    ode::validate_scalar_controls(initial, &[weight]).await?;
    let nonnegative = if weight.dtype() == clumsy_tensor::DType::DECIMAL512 {
        execution::decimal_number(weight).await? >= execution::Decimal::ZERO
    } else {
        number(weight).await? >= 0.
    };
    ensure!(nonnegative, "regularization weight must be nonnegative");
    Ok(())
}
async fn weighted_objective(data: &Tensor, penalty: &Tensor, weight: &Tensor) -> Result<Tensor> {
    validate_weight(data, weight).await?;
    data.add(&penalty.mul(weight).await?).await
}
#[allow(clippy::too_many_arguments)] // Live weight and unweighted penalty have distinct derivative contracts.
async fn objective_with_weight(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    grid: &TimeGrid,
    order: usize,
    k: usize,
    batch: usize,
    weight: &Tensor,
    cost: &mut Cost,
) -> Result<Objective> {
    validate_weight(initial, weight).await?;
    ode::validate_neural_targets(initial, targets, grid)?;
    let rollout = regularized_core(initial, grid, order, k, batch, Field::Neural(p), cost).await?;
    let data = ode::observation_loss(&rollout.states, targets).await?;
    let total = weighted_objective(&data, &rollout.penalty, weight).await?;
    Ok(Objective { rollout, data, total })
}
async fn metrics(value: &Objective) -> Result<Value> {
    Ok(
        json!({"data_half_mse":number(&value.data).await?,"trajectory_penalty":number(&value.rollout.penalty).await?,
        "total":number(&value.total).await?}),
    )
}
fn riccati_penalty(mut y: f64, a: f64, h: f64, steps: usize, order: usize, k: usize) -> [f64; 4] {
    let mut ya = 0.;
    let mut yb = 1.;
    let mut r = 0.;
    let mut ra = 0.;
    let mut rb = 0.;
    let mut local_only = 0.;
    for _ in 0..steps {
        let d = factorial(k) * a.powi(k as i32) * y.powi(k as i32 + 1);
        let da = factorial(k) * k as f64 * a.powi(k as i32 - 1) * y.powi(k as i32 + 1);
        let dy = factorial(k) * (k + 1) as f64 * a.powi(k as i32) * y.powi(k as i32);
        r += h * d * d;
        ra += 2. * h * d * (da + dy * ya);
        rb += 2. * h * d * dy * yb;
        local_only += 2. * h * d * da;
        let mut next = 0.;
        let mut fa = 0.;
        let mut fy = 0.;
        for j in 0..=order {
            next += a.powi(j as i32) * y.powi(j as i32 + 1) * h.powi(j as i32);
            fy += (j + 1) as f64 * a.powi(j as i32) * y.powi(j as i32) * h.powi(j as i32);
            if j > 0 {
                fa += j as f64 * a.powi(j as i32 - 1) * y.powi(j as i32 + 1) * h.powi(j as i32);
            }
        }
        ya = fa + fy * ya;
        yb *= fy;
        y = next;
    }
    [r, ra, rb, local_only]
}
type Matrix = [[f64; 2]; 2];
fn mv(a: Matrix, y: [f64; 2]) -> [f64; 2] {
    [a[0][0] * y[0] + a[0][1] * y[1], a[1][0] * y[0] + a[1][1] * y[1]]
}
fn matrix_power_direction(
    a: Matrix,
    e: Matrix,
    mut y: [f64; 2],
    mut d: [f64; 2],
    order: usize,
) -> ([f64; 2], [f64; 2]) {
    for _ in 0..order {
        let ad = mv(a, d);
        let ey = mv(e, y);
        d = [ad[0] + ey[0], ad[1] + ey[1]];
        y = mv(a, y);
    }
    (y, d)
}
#[allow(clippy::too_many_arguments)] // Independent scalar reference retains its state, directions and solver controls.
fn matrix_penalty(
    a: Matrix,
    e: Matrix,
    mut y: [f64; 2],
    mut d: [f64; 2],
    h: f64,
    steps: usize,
    order: usize,
    k: usize,
) -> [f64; 2] {
    let mut value = 0.;
    let mut derivative = 0.;
    for _ in 0..steps {
        let (dk, ddk) = matrix_power_direction(a, e, y, d, k);
        value += h * (dk[0] * dk[0] + dk[1] * dk[1]);
        derivative += 2. * h * (dk[0] * ddk[0] + dk[1] * ddk[1]);
        (y, d) = ode::matrix_reference(a, e, y, d, h, 1, order);
    }
    [value, derivative]
}
pub async fn verify(ctx: &Execution, engine: CoefficientEngine) -> Result<Value> {
    let start = Instant::now();
    let mut references = Vec::new();
    for k in [3, 4] {
        for order in [2, 4] {
            let a = ctx.scalar(0.4).await?.with_grad()?;
            let initial = ctx.scalar(0.8).await?.with_grad()?;
            let reg = Regularizer {
                order: k,
                weight: 0.001,
                batch: 1,
            };
            let mut cost = Cost::for_engine(engine);
            let rollout = regularized(&initial, 0., 0.1, 3, order, reg, Field::Riccati(&a), &mut cost).await?;
            let gradient = grad(&rollout.penalty, &[&a, &initial]).await?;
            let actual = [
                number(&rollout.penalty).await?,
                number(&gradient[0]).await?,
                number(&gradient[1]).await?,
            ];
            let expected = riccati_penalty(0.8, 0.4, 0.1, 3, order, k);
            for (actual, expected) in actual.into_iter().zip(expected) {
                close(actual, expected, 3e-10)?;
            }
            ensure!(
                (expected[1] - expected[3]).abs() > 1e-6,
                "cross-step history witness is vacuous"
            );
            let unregularized = ode::trajectory(
                &initial,
                0.,
                0.1,
                3,
                order,
                &async |_, z| a.mul(&z.sqr().await?).await,
                &mut Cost::for_engine(engine),
            )
            .await?;
            for (actual, expected) in rollout.states.iter().zip(unregularized) {
                close(number(actual).await?, number(&expected).await?, 2e-12)?;
            }
            let degree = order.max(k);
            ensure!(
                match engine {
                    CoefficientEngine::GraphJvp => cost.rhs == 3 * degree && cost.jvp == 3 * degree * (degree - 1) / 2,
                    CoefficientEngine::Recurrence =>
                        cost.rhs == 0 && cost.jvp == 0 && cost.work.coefficient_steps == 3 * degree,
                },
                "recurrence invocation counts"
            );
            references.push(
                json!({"case":"riccati-penalty","solver_order":order,"regularization_order":k,
            "actual_value_da_dinitial":actual,"reference_value_da_dinitial":&expected[..3],
            "detached_state_da":expected[3],"cross_step_derivative_gap":expected[1]-expected[3]}),
            );

            let av = [[0., -1.], [1., 0.]];
            let e = [[0.3, 0.2], [0.1, -0.4]];
            let z = [1., 0.3];
            let dz = [0.2, -0.1];
            let matrix = ctx.tensor(&av.concat(), &[2, 2]).await?.with_grad()?;
            let initial = ctx.tensor(&z, &[2, 1]).await?.with_grad()?;
            let rollout = regularized(
                &initial,
                0.,
                0.1,
                3,
                order,
                reg,
                Field::Matrix(&matrix),
                &mut Cost::for_engine(engine),
            )
            .await?;
            let g = grad(&rollout.penalty, &[&matrix, &initial]).await?;
            let ga = values(&g[0])
                .await?
                .iter()
                .zip(e.concat())
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let gz = values(&g[1]).await?.iter().zip(dz).map(|(a, b)| a * b).sum::<f64>();
            let ra = matrix_penalty(av, e, z, [0.; 2], 0.1, 3, order, k);
            let rz = matrix_penalty(av, [[0.; 2]; 2], z, dz, 0.1, 3, order, k);
            close(number(&rollout.penalty).await?, ra[0], 3e-10)?;
            close(ga, ra[1], 3e-10)?;
            close(gz, rz[1], 3e-10)?;
            references.push(
                json!({"case":"matrix-penalty-noncommuting","solver_order":order,"regularization_order":k,
            "value":number(&rollout.penalty).await?,"parameter_direction":ga,"initial_direction":gz,
            "reference_value":ra[0],"reference_parameter_direction":ra[1],"reference_initial_direction":rz[1]}),
            );
        }
    }
    for k in [3, 4] {
        let av = 0.3f64;
        let tv = 0.4f64;
        let yv = 0.7f64;
        let a = ctx.scalar(av).await?.with_grad()?;
        let t = ctx.scalar(tv).await?.with_grad()?;
        let y = ctx.scalar(yv).await?.with_grad()?;
        let series = coefficients::solve(&t, &y, k, Field::Timed(&a), &mut Cost::for_engine(engine)).await?;
        let derivative = series[k].mul_scalar(factorial(k)).await?;
        let g = grad(&derivative, &[&a, &t, &y]).await?;
        let (f, fa, ft) = if k == 3 {
            (
                3. * av * av * tv + av.powi(3) * tv.powi(3),
                6. * av * tv + 3. * av * av * tv.powi(3),
                3. * av * av + 3. * av.powi(3) * tv * tv,
            )
        } else {
            (
                3. * av * av + 6. * av.powi(3) * tv * tv + av.powi(4) * tv.powi(4),
                6. * av + 18. * av * av * tv * tv + 4. * av.powi(3) * tv.powi(4),
                12. * av.powi(3) * tv + 4. * av.powi(4) * tv.powi(3),
            )
        };
        let actual = [
            number(&derivative).await?,
            number(&g[0]).await?,
            number(&g[1]).await?,
            number(&g[2]).await?,
        ];
        let expected = [f * yv, fa * yv, ft * yv, f];
        for (actual, expected) in actual.into_iter().zip(expected) {
            close(actual, expected, 3e-10)?;
        }
        ensure!(expected[0].abs() > 1e-3, "total-versus-partial witness is vacuous");
        references.push(json!({"case":"nonautonomous-total-derivative","order":k,"value_da_dt_dinitial":actual,"reference":expected}));
        let constant = regularized(
            &ctx.scalar(0.8).await?,
            0.,
            0.1,
            2,
            2,
            Regularizer {
                order: k,
                weight: 0.,
                batch: 1,
            },
            Field::Constant(&ctx.scalar(0.3).await?),
            &mut Cost::for_engine(engine),
        )
        .await?;
        close(number(&constant.penalty).await?, 0., 0.)?;
    }
    let p = parameters(ctx, 3, 2, 2, 43).await?;
    let initial = ode::initial_states(ctx, 2, 61).await?;
    let targets = ode::observations(&initial, 0.05, 2).await?;
    let mut finite_differences = Vec::new();
    let mut zero_weight = Vec::new();
    for k in [3, 4] {
        let reg = Regularizer {
            order: k,
            weight: 0.001,
            batch: 2,
        };
        finite_differences.push(
            directional_check(&format!("neural-total-penalty-K{k}"), &p, async |p| {
                Ok(
                    objective(p, &initial, &targets, 0.05, 4, reg, &mut Cost::for_engine(engine))
                        .await?
                        .rollout
                        .penalty,
                )
            })
            .await?,
        );
        finite_differences.push(
            directional_check(&format!("neural-combined-objective-K{k}"), &p, async |p| {
                Ok(
                    objective(p, &initial, &targets, 0.05, 4, reg, &mut Cost::for_engine(engine))
                        .await?
                        .total,
                )
            })
            .await?,
        );
        finite_differences.push(
            directional_check(
                &format!("neural-initial-state-penalty-K{k}"),
                std::slice::from_ref(&initial),
                async |z| {
                    Ok(
                        objective(&p, &z[0], &targets, 0.05, 4, reg, &mut Cost::for_engine(engine))
                            .await?
                            .rollout
                            .penalty,
                    )
                },
            )
            .await?,
        );
        let p = leaves(&p)?;
        let refs = p.iter().collect::<Vec<_>>();
        let old = ode::neural_loss(&p, &initial, &targets, 0.05, 4, &mut Cost::for_engine(engine)).await?;
        let new = objective(
            &p,
            &initial,
            &targets,
            0.05,
            4,
            Regularizer { weight: 0., ..reg },
            &mut Cost::for_engine(engine),
        )
        .await?;
        close(number(&new.total).await?, number(&old).await?, 2e-12)?;
        let old_gradient = grad(&old, &refs).await?;
        let new_gradient = grad(&new.total, &refs).await?;
        let mut error = 0f64;
        for (old, new) in old_gradient.iter().zip(new_gradient) {
            for (a, b) in values(old).await?.into_iter().zip(values(&new).await?) {
                close(a, b, 3e-10)?;
                error = error.max((a - b).abs());
            }
        }
        let duplicated = shape::cat(&[&initial, &initial], 0).await?;
        let mut repeated_targets = Vec::new();
        for t in &targets {
            repeated_targets.push(shape::cat(&[t, t], 0).await?);
        }
        let base = objective(&p, &initial, &targets, 0.05, 4, reg, &mut Cost::for_engine(engine)).await?;
        let doubled = objective(
            &p,
            &duplicated,
            &repeated_targets,
            0.05,
            4,
            Regularizer { batch: 4, ..reg },
            &mut Cost::for_engine(engine),
        )
        .await?;
        close(
            number(&base.rollout.penalty).await?,
            number(&doubled.rollout.penalty).await?,
            3e-10,
        )?;
        close(number(&base.total).await?, number(&doubled.total).await?, 3e-10)?;
        zero_weight.push(json!({"order":k,"value":number(&new.total).await?,"maximum_gradient_error":error,"duplicated_batch_invariance":"passed"}));
    }
    let good = Regularizer {
        order: 3,
        weight: 0.001,
        batch: 1,
    };
    for bad in [
        Regularizer { order: 2, ..good },
        Regularizer { weight: -1., ..good },
        Regularizer {
            weight: f64::NAN,
            ..good
        },
        Regularizer { batch: 0, ..good },
    ] {
        ensure!(
            regularized(
                &ctx.scalar(1.).await?,
                0.,
                0.1,
                1,
                2,
                bad,
                Field::Constant(&ctx.scalar(1.).await?),
                &mut Cost::for_engine(engine)
            )
            .await
            .is_err(),
            "invalid regularizer accepted"
        );
    }
    println!("DYNAMICS_REFERENCES_OK");
    Ok(
        json!({"status":"verified","references":references,"finite_differences":finite_differences,
        "zero_weight_controls":zero_weight,"constant_field_zero_penalty":"passed","invalid_regularizers":"rejected",
        "seconds":start.elapsed().as_secs_f64()}),
    )
}
pub async fn train(ctx: &Execution, args: &Args, producer: &Value) -> Result<Value> {
    let grid = TimeGrid::from_args(ctx, args).await?;
    let reg = Regularizer {
        order: args.regularization_order,
        weight: args.regularization_weight,
        batch: args.batch,
    };
    let initial = ode::initial_states(ctx, args.batch, args.seed ^ 0x747261696e).await?;
    let targets = ode::observations_on_grid(&initial, &grid).await?;
    let validation = ode::initial_states(ctx, args.batch, args.seed ^ 0x76616c).await?;
    let vt = ode::observations_on_grid(&validation, &grid).await?;
    let test = ode::initial_states(ctx, args.batch, args.seed ^ 0x74657374).await?;
    let tt = ode::observations_on_grid(&test, &grid).await?;
    let fixed = experiment::tensor_digest(
        &[
            vec![&initial, &validation, &test],
            targets.iter().chain(&vt).chain(&tt).collect(),
        ]
        .concat(),
    )
    .await?;
    let (session,mut p,_)=experiment::Session::begin(&args.experiment,args.iterations,
        protocol(args,json!({"generator":"damped-rotation-v1","samples_targets_sha256":fixed,"time_grid":grid.identity(args).await?})),
        &parameters(ctx,3,args.width,2,args.seed).await?,None,producer).await?;
    let initial_parameters = report_parameters(&p).await?;
    let mut first_gradient = Value::Null;
    let before = metrics(
        &objective_on_grid(
            &p,
            &validation,
            &vt,
            &grid,
            args.order,
            reg,
            &mut Cost::for_engine(args.coefficient_engine),
        )
        .await?,
    )
    .await?;
    let mut trace = Vec::new();
    let mut cost = Cost::for_engine(args.coefficient_engine);
    let start = Instant::now();
    let mut construction_seconds = 0.;
    let mut backward_seconds = 0.;
    for iteration in session.start..session.end {
        p = leaves(&p)?;
        let now = Instant::now();
        let result = objective_on_grid(&p, &initial, &targets, &grid, args.order, reg, &mut cost).await?;
        let mut point = metrics(&result).await?;
        construction_seconds += now.elapsed().as_secs_f64();
        let now = Instant::now();
        let gradient = grad(&result.total, &p.iter().collect::<Vec<_>>()).await?;
        finite(&gradient).await?;
        backward_seconds += now.elapsed().as_secs_f64();
        if iteration == session.start {
            first_gradient = report_parameters(&gradient).await?;
        }
        let gradient_sha256 = experiment::tensor_digest(&gradient.iter().collect::<Vec<_>>()).await?;
        point["iteration"] = json!(iteration + 1);
        point["gradient_l2"] = json!(gradient_l2(&gradient).await?);
        point["gradient"] = report_parameters(&gradient).await?;
        point["gradient_sha256"] = json!(gradient_sha256);
        p = update(&p, &gradient, args.learning_rate).await?;
        finite(&p).await?;
        if iteration == 0 || (iteration + 1) % 10 == 0 {
            println!("DYNAMICS_UPDATE iteration={} total={}", iteration + 1, point["total"]);
        }
        trace.push(point);
    }
    ctx.device.synchronize().await?;
    let training_seconds = start.elapsed().as_secs_f64();
    let after = metrics(
        &objective_on_grid(
            &p,
            &validation,
            &vt,
            &grid,
            args.order,
            reg,
            &mut Cost::for_engine(args.coefficient_engine),
        )
        .await?,
    )
    .await?;
    let test_result = objective_on_grid(
        &p,
        &test,
        &tt,
        &grid,
        args.order,
        reg,
        &mut Cost::for_engine(args.coefficient_engine),
    )
    .await?;
    let final_parameters = report_parameters(&p).await?;
    ensure!(
        session.start == session.end || initial_parameters != final_parameters,
        "neural parameters unchanged"
    );
    let segment = session.finish(&p, None).await?;
    Ok(
        json!({"status":"completed","workload":"total-trajectory-regularized neural dynamics",
        "time_grid":grid.report(args).await?,
        "target":"two-dimensional damped rotation, damping 0.1 and angular speed 1; analytic observations",
        "validation_initial":before,"validation_final":after,"test_final":metrics(&test_result).await?,
        "regularizer":{"order":reg.order,"weight":reg.weight,"quadrature":if args.step_sizes.is_empty() && args.terminal_time.is_none() {
            "left endpoint, h times sum over steps"}else{"left endpoint, each step weighted by its interval"},
            "norm":"sum of squared state components, mean over batch; no division by duration","coefficient_to_derivative":"K! * a[K]",
            "coefficient_order":args.order.max(reg.order)},
        "training_seconds":training_seconds,"construction_seconds":construction_seconds,"backward_seconds":backward_seconds,
        "timing_scope":"construction includes eager forward arithmetic and graph recording; backward is terminal parameter gradient",
"training_rhs_evaluations":cost.rhs,"training_jvp_sweeps":cost.jvp,"coefficient_work":cost.work.report(),
        "training_parameter_series":cost.parameter_series,"trace":trace,
        "training_samples":values(&initial).await?,"validation_samples":values(&validation).await?,"test_samples":values(&test).await?,
        "observations":values_many(&targets).await?,
        "test_predictions":values_many(&test_result.rollout.states).await?,
        "test_total_derivatives":values_many(&test_result.rollout.derivatives).await?,
        "initial_parameters":initial_parameters,"parameters":final_parameters,"segment":segment,"first_update_gradient":first_gradient,
        "derivative_contract":"total derivatives along local ODE solutions at the numerical trajectory states; all cross-step histories retained",
        "acceptance":"finite end-to-end updates; accuracy and adaptive-solver speed tuning deferred"}),
    )
}
async fn probe_once(ctx: &Execution, args: &Args) -> Result<Value> {
    let order = args.order;
    let time = ctx.scalar(0.2).await?;
    let mut cost = Cost {
        profile: !args.quiet_stages,
        ..Cost::for_engine(args.coefficient_engine)
    };
    let (p, initial) = match args.probe_case {
        ProbeCase::Riccati => (
            vec![ctx.scalar(1.).await?.with_grad()?],
            ctx.scalar(1.).await?.with_grad()?,
        ),
        ProbeCase::Matrix => (
            vec![ctx.tensor(&[0., -1., 1., 0.], &[2, 2]).await?.with_grad()?],
            ctx.tensor(&[1., 0.3], &[2, 1]).await?.with_grad()?,
        ),
        ProbeCase::Neural => (
            leaves(&parameters(ctx, 3, args.width, 2, args.seed).await?)?,
            ode::initial_states(ctx, args.batch, args.seed ^ 0x747261696e)
                .await?
                .with_grad()?,
        ),
    };
    let start = Instant::now();
    let field = match args.probe_case {
        ProbeCase::Riccati => Field::Riccati(&p[0]),
        ProbeCase::Matrix => Field::Matrix(&p[0]),
        ProbeCase::Neural => Field::Neural(&p),
    };
    let series = coefficients::solve(&time, &initial, order, field, &mut cost).await?;
    let objective = match args.probe_case {
        ProbeCase::Riccati => series[order].clone(),
        ProbeCase::Matrix => {
            series[order]
                .mul(&ctx.tensor(&[0.7, -0.2], &[2, 1]).await?)
                .await?
                .sum(.., false)
                .await?
        }
        ProbeCase::Neural => series[order].sqr().await?.sum(.., false).await?.mul_scalar(0.5).await?,
    };
    ctx.device.synchronize().await?;
    let construction_seconds = start.elapsed().as_secs_f64();
    if !args.quiet_stages {
        println!("DYNAMICS_FORWARD_READY order={order} seconds={construction_seconds}");
    }
    let refs = p.iter().chain([&initial]).collect::<Vec<_>>();
    let start = Instant::now();
    let gradient = grad(&objective, &refs).await?;
    finite(&gradient).await?;
    let backward_seconds = start.elapsed().as_secs_f64();
    let reference = match args.probe_case {
        ProbeCase::Riccati => {
            for (k, c) in series.iter().enumerate() {
                close(number(c).await?, 1., 3e-10)?;
                ensure!(k <= order, "coefficient count");
            }
            close(number(&gradient[0]).await?, order as f64, 3e-9)?;
            close(number(&gradient[1]).await?, (order + 1) as f64, 3e-9)?;
            json!({"status":"passed","coefficients":vec![1.;order+1],"parameter_gradient":order,"initial_gradient":order+1})
        }
        ProbeCase::Matrix => {
            let av = [[0., -1.], [1., 0.]];
            let e = [[0.3, 0.2], [0.1, -0.4]];
            let z = [1., 0.3];
            let dz = [0.2, -0.1];
            let w = [0.7, -0.2];
            let mut expected = Vec::new();
            for (k, term) in series[..=order].iter().enumerate() {
                let (value, _) = matrix_power_direction(av, [[0.; 2]; 2], z, [0.; 2], k);
                let coefficient = value.map(|v| v / factorial(k));
                for (actual, expected) in values(term).await?.into_iter().zip(coefficient) {
                    close(actual, expected, 3e-10)?;
                }
                expected.push(coefficient);
            }
            let (_, da) = matrix_power_direction(av, e, z, [0.; 2], order);
            let (_, dy) = matrix_power_direction(av, [[0.; 2]; 2], z, dz, order);
            let ga = values(&gradient[0])
                .await?
                .iter()
                .zip(e.concat())
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let gy = values(&gradient[1])
                .await?
                .iter()
                .zip(dz)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            close(ga, (da[0] * w[0] + da[1] * w[1]) / factorial(order), 3e-9)?;
            close(gy, (dy[0] * w[0] + dy[1] * w[1]) / factorial(order), 3e-9)?;
            json!({"status":"passed","coefficients":expected,"parameter_direction":ga,"initial_direction":gy})
        }
        ProbeCase::Neural => json!({"status":"pending-independent-artifact-reconstruction"}),
    };
    ensure!(
        match args.coefficient_engine {
            CoefficientEngine::GraphJvp => cost.rhs == order && cost.jvp == order * (order - 1) / 2,
            CoefficientEngine::Recurrence => cost.rhs == 0 && cost.jvp == 0 && cost.work.coefficient_steps == order,
        },
        "probe invocation counts"
    );
    if matches!(
        (args.coefficient_engine, args.probe_case),
        (CoefficientEngine::Recurrence, ProbeCase::Neural)
    ) {
        ensure!(
            cost.work.matmul_terms == 2 * order
                && cost.work.product_terms == order * (order - 1)
                && cost.work.tanh_primals == 1,
            "neural coefficient work count"
        );
    }
    Ok(
        json!({"status":"completed","workload":"one local ODE coefficient and its parameter/initial-state gradient",
        "case":format!("{:?}",args.probe_case),"time":0.2,"coefficient_convention":"ordinary, a[k]=z^(k)/k!",
        "coefficients":values_many(&series).await?,"objective":number(&objective).await?,
        "parameters":report_parameters(&p).await?,"initial_state":report_parameters(&[initial]).await?,"gradient":report_parameters(&gradient).await?,
        "construction_seconds":construction_seconds,"backward_seconds":backward_seconds,"stages":cost.stages,
        "timing_scope":"construction includes eager forward arithmetic and graph recording; backward is one terminal gradient",
        "rhs_evaluations":cost.rhs,"jvp_sweeps":cost.jvp,"coefficient_work":cost.work.report(),"reference":reference}),
    )
}
pub async fn probe(ctx: &Execution, args: &Args) -> Result<Value> {
    let mut report = probe_once(ctx, args).await?;
    let mut timings = Vec::new();
    if args.probe_repeats == 1 {
        timings.push(json!({"construction_seconds":report["construction_seconds"],"backward_seconds":report["backward_seconds"]}));
    } else {
        // First evaluation warms caches/allocator; all recorded repetitions rebuild the complete graph.
        for _ in 0..args.probe_repeats {
            let repeated = probe_once(ctx, args).await?;
            ensure!(
                report["coefficients"] == repeated["coefficients"] && report["gradient"] == repeated["gradient"],
                "repeat numerical identity"
            );
            timings.push(json!({"construction_seconds":repeated["construction_seconds"],"backward_seconds":repeated["backward_seconds"]}));
        }
    }
    report["timing_samples"] = json!(timings);
    report["warmup_evaluations"] = json!(usize::from(args.probe_repeats > 1));
    Ok(report)
}
