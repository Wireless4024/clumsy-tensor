//! Grouped rollout boundary checks; the scalar-Horner reference stays independent.
use super::*;
use clumsy_tensor::autograd::{
    TaylorSeries,
    hvp,
};
use clumsy_tensor::operation::creation;

#[derive(Clone, Copy)]
enum Path {
    Production,
    PreparedOnce,
    PreparedPerStep,
    ScalarReference,
}
#[derive(Clone, Copy)]
struct Case {
    order: usize,
    k: usize,
    steps: usize,
    width: usize,
    batch: usize,
}
async fn penalty(
    a: &TaylorSeries,
    k: usize,
    h: f64,
    batch: usize,
    derivatives: &mut Vec<Tensor>,
    sum: &mut Tensor,
) -> Result<()> {
    if k > 0 {
        let derivative = a.coefficients()[k].mul_scalar(factorial(k)).await?;
        *sum = sum
            .add(
                &derivative
                    .sqr()
                    .await?
                    .sum(.., false)
                    .await?
                    .mul_scalar(h / batch as f64)
                    .await?,
            )
            .await?;
        derivatives.push(derivative);
    }
    Ok(())
}
async fn build(
    p: &[Tensor],
    initial: &Tensor,
    targets: &[Tensor],
    case: Case,
    path: Path,
    cost: &mut Cost,
) -> Result<Objective> {
    let ctx = &Execution::from_tensor(initial);
    let h = 0.05;
    let q = case.order.max(case.k);
    if matches!(path, Path::Production) && case.k > 0 {
        return objective(
            p,
            initial,
            targets,
            h,
            case.order,
            Regularizer {
                order: case.k,
                weight: 0.001,
                batch: case.batch,
            },
            cost,
        )
        .await;
    }
    let mut derivatives = Vec::new();
    let mut sum = ctx.scalar(0.).await?;
    let states = match path {
        Path::Production => ode::neural_trajectory(p, initial, h, case.steps, case.order, cost).await?,
        Path::PreparedOnce | Path::PreparedPerStep => {
            let prepared = if matches!(path, Path::PreparedOnce) {
                Some(coefficients::PreparedField::new(Field::Neural(p), cost)?)
            } else {
                None
            };
            ode::rollout(
                initial,
                0.,
                h,
                case.steps,
                case.order,
                q,
                async |t, z, q, c| match &prepared {
                    Some(prepared) => prepared.coefficients(t, z, q, c).await,
                    None => {
                        coefficients::PreparedField::new(Field::Neural(p), c)?
                            .coefficients(t, z, q, c)
                            .await
                    }
                },
                async |a| penalty(a, case.k, h, case.batch, &mut derivatives, &mut sum).await,
                cost,
            )
            .await?
        }
        Path::ScalarReference => {
            // Retain the old coefficient callback and captured-scalar Horner loop.
            let mut states = vec![initial.clone()];
            for step in 0..case.steps {
                let time = ctx.scalar(step as f64 * h).await?;
                let a = ode::coefficients(
                    &time,
                    states.last().unwrap(),
                    q,
                    &async |t, z| ode::neural_rhs(p, t, z).await,
                    cost,
                )
                .await?;
                if case.k > 0 {
                    let derivative = a[case.k].mul_scalar(factorial(case.k)).await?;
                    sum = sum
                        .add(
                            &derivative
                                .sqr()
                                .await?
                                .sum(.., false)
                                .await?
                                .mul_scalar(h / case.batch as f64)
                                .await?,
                        )
                        .await?;
                    derivatives.push(derivative);
                }
                let mut next = a[case.order].clone();
                for coefficient in a[..case.order].iter().rev() {
                    next = next.mul_scalar(h).await?.add(coefficient).await?;
                }
                states.push(next);
            }
            states
        }
    };
    let mut data = ctx.scalar(0.).await?;
    for (state, target) in states[1..].iter().zip(targets) {
        data = data
            .add(
                &state
                    .sub(target)
                    .await?
                    .sqr()
                    .await?
                    .mean(.., false)
                    .await?
                    .mul_scalar(0.5 / targets.len() as f64)
                    .await?,
            )
            .await?;
    }
    let total = if case.k == 0 {
        data.clone()
    } else {
        data.add(&sum.mul_scalar(0.001).await?).await?
    };
    Ok(Objective {
        rollout: Rollout {
            states,
            derivatives,
            penalty: sum,
        },
        data,
        total,
    })
}
fn compare(actual: &Value, expected: &Value) -> Result<f64> {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let a = a.as_f64().context("numeric comparison")?;
            let b = b.as_f64().context("numeric comparison")?;
            close(a, b, 3e-10)?;
            Ok((a - b).abs())
        }
        (Value::Array(a), Value::Array(b)) => {
            ensure!(a.len() == b.len(), "rollout comparison arity");
            let mut error = 0f64;
            for (a, b) in a.iter().zip(b) {
                error = error.max(compare(a, b)?);
            }
            Ok(error)
        }
        (Value::Object(a), Value::Object(b)) => {
            ensure!(a.len() == b.len(), "rollout comparison fields");
            let mut error = 0f64;
            for (key, a) in a {
                error = error.max(compare(a, b.get(key).context("missing rollout comparison field")?)?);
            }
            Ok(error)
        }
        _ => {
            ensure!(actual == expected, "rollout comparison kind");
            Ok(0.)
        }
    }
}
async fn record(value: &Objective, gradient: &[Tensor], second: &[Tensor]) -> Result<Value> {
    Ok(json!({"states":values_many(&value.rollout.states).await?,
        "derivatives":values_many(&value.rollout.derivatives).await?,
        "loss":[number(&value.data).await?,number(&value.rollout.penalty).await?,number(&value.total).await?],
        "raw_input_gradient":report_parameters(gradient).await?,"raw_input_hvp":report_parameters(second).await?}))
}
struct Sample {
    result: Value,
    work: Value,
    construction: f64,
    backward: f64,
}
async fn sample(ctx: &Execution, case: Case, path: Path, engine: CoefficientEngine, second: bool) -> Result<Sample> {
    let mut raw = leaves(&parameters(ctx, 3, case.width, 2, 73).await?)?;
    raw.push(ode::initial_states(ctx, case.batch, 79).await?.with_grad()?);
    // Differentiate raw leaves through nonleaf parameters and initial state.
    let mut p = Vec::new();
    for (i, v) in raw[..4].iter().enumerate() {
        p.push(v.mul_scalar(1. + i as f64 * 0.05).await?);
    }
    let initial = raw[4].mul_scalar(0.9).await?;
    let targets = ode::observations(&initial.detach(), 0.05, case.steps).await?;
    let mut cost = Cost::for_engine(engine);
    let now = Instant::now();
    let value = build(&p, &initial, &targets, case, path, &mut cost).await?;
    ctx.device.synchronize().await?;
    let construction = now.elapsed().as_secs_f64();
    let refs = raw.iter().collect::<Vec<_>>();
    let now = Instant::now();
    let gradient = grad(&value.total, &refs).await?;
    ctx.device.synchronize().await?;
    let backward = now.elapsed().as_secs_f64();
    finite(&gradient).await?;
    ensure!(dot(&gradient, &gradient).await? > 1e-16, "vacuous rollout gradient");
    let second = if second {
        let mut direction = Vec::new();
        for (i, v) in raw.iter().enumerate() {
            direction.push(creation::ones_like(v).await?.mul_scalar(0.03 * (i + 1) as f64).await?);
        }
        let second = hvp(&value.total, &refs, &direction.iter().collect::<Vec<_>>()).await?;
        finite(&second).await?;
        ensure!(dot(&second, &second).await? > 1e-16, "vacuous multistep HVP");
        second
    } else {
        Vec::new()
    };
    let q = case.order.max(case.k);
    match engine {
        CoefficientEngine::GraphJvp => {
            ensure!(
                cost.rhs == case.steps * q && cost.jvp == case.steps * q * (q - 1) / 2 && cost.parameter_series == 0,
                "graph rollout work"
            );
        }
        CoefficientEngine::Recurrence => {
            let setups = if matches!(path, Path::PreparedPerStep) {
                4 * case.steps
            } else {
                4
            };
            ensure!(
                cost.rhs == 0 && cost.jvp == 0 && cost.parameter_series == setups,
                "recurrence rollout preparation"
            );
            ensure!(
                cost.work.coefficient_steps == case.steps * q
                    && cost.work.matmul_terms == 2 * case.steps * q
                    && cost.work.product_terms == case.steps * q * (q - 1)
                    && cost.work.tanh_primals == case.steps,
                "recurrence rollout work"
            );
        }
    }
    Ok(Sample {
        result: record(&value, &gradient, &second).await?,
        work: cost.report(),
        construction,
        backward,
    })
}
async fn truncation(ctx: &Execution) -> Result<Value> {
    let a = ctx.scalar(0.4).await?.with_grad()?;
    let y = ctx.scalar(0.8).await?.with_grad()?;
    let reg = Regularizer {
        order: 4,
        weight: 0.001,
        batch: 1,
    };
    let actual = regularized(
        &y,
        0.,
        0.1,
        3,
        2,
        reg,
        Field::Riccati(&a),
        &mut Cost::for_engine(CoefficientEngine::Recurrence),
    )
    .await?;
    let mut states = vec![y.clone()];
    let mut derivatives = Vec::new();
    let mut sum = ctx.scalar(0.).await?;
    for _ in 0..3 {
        let state = states.last().unwrap();
        let mut ak = ctx.scalar(1.).await?;
        let mut yk = state.clone();
        let mut next = ctx.scalar(0.).await?;
        for k in 0..=4 {
            let coefficient = ak.mul(&yk).await?;
            if k <= 2 {
                next = next.add(&coefficient.mul_scalar(0.1f64.powi(k)).await?).await?;
            }
            if k == 4 {
                let d = coefficient.mul_scalar(24.).await?;
                sum = sum.add(&d.sqr().await?.mul_scalar(0.1).await?).await?;
                derivatives.push(d);
            }
            ak = ak.mul(&a).await?;
            yk = yk.mul(state).await?;
        }
        states.push(next);
    }
    let reference = Rollout {
        states,
        derivatives,
        penalty: sum,
    };
    let mut records = Vec::new();
    for rollout in [actual, reference] {
        let data = rollout.states.last().unwrap().sqr().await?;
        let total = data.add(&rollout.penalty.mul_scalar(0.001).await?).await?;
        let value = Objective { rollout, data, total };
        let gradient = grad(&value.total, &[&a, &y]).await?;
        let second = hvp(
            &value.total,
            &[&a, &y],
            &[&ctx.scalar(0.2).await?, &ctx.scalar(-0.1).await?],
        )
        .await?;
        records.push(record(&value, &gradient, &second).await?);
    }
    let error = compare(&records[0], &records[1])?;
    let expanded = regularized(
        &y,
        0.,
        0.1,
        3,
        4,
        reg,
        Field::Riccati(&a),
        &mut Cost::for_engine(CoefficientEngine::Recurrence),
    )
    .await?;
    let truncated = records[0]["states"][3][0].as_f64().context("truncated final state")?;
    let gap = number(expanded.states.last().unwrap()).await? - truncated;
    ensure!(gap.abs() > 1e-6, "solver truncation witness is vacuous");
    Ok(
        json!({"solver_order":2,"regularization_order":4,"steps":3,"maximum_error":error,
        "order4_advance_gap":gap,"actual":records[0],"independent_polynomial_reference":records[1]}),
    )
}
fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
async fn preparation_costs(ctx: &Execution) -> Result<Value> {
    let mut cases = Vec::new();
    for steps in [1, 4, 8] {
        let case = Case {
            order: 4,
            k: 0,
            steps,
            width: 8,
            batch: 32,
        };
        let once = sample(ctx, case, Path::PreparedOnce, CoefficientEngine::Recurrence, false).await?;
        let per_step = sample(ctx, case, Path::PreparedPerStep, CoefficientEngine::Recurrence, false).await?;
        let mut error = compare(&once.result, &per_step.result)?;
        let mut pairs = Vec::new();
        let mut ratios = Vec::new();
        for pair in 0..5 {
            let paths = if pair % 2 == 0 {
                [Path::PreparedOnce, Path::PreparedPerStep]
            } else {
                [Path::PreparedPerStep, Path::PreparedOnce]
            };
            let first = sample(ctx, case, paths[0], CoefficientEngine::Recurrence, false).await?;
            let second = sample(ctx, case, paths[1], CoefficientEngine::Recurrence, false).await?;
            let (once, per_step) = if pair % 2 == 0 {
                (first, second)
            } else {
                (second, first)
            };
            error = error.max(compare(&once.result, &per_step.result)?);
            let ratio = (once.construction + once.backward) / (per_step.construction + per_step.backward);
            ratios.push(ratio);
            pairs.push(json!({"pair":pair+1,"once_first":pair%2==0,"once":{"construction":once.construction,"backward":once.backward},
                "per_step":{"construction":per_step.construction,"backward":per_step.backward},"combined_ratio":ratio}));
        }
        cases.push(
            json!({"steps":steps,"order":4,"width":8,"batch":32,"warmup_pairs":1,"pairs":pairs,
            "median_paired_combined_ratio":median(&ratios),"maximum_numerical_error":error,
            "parameter_series":{"once":once.work["parameter_series"],"per_step":per_step.work["parameter_series"]},
            "coefficient_work":once.work["coefficient_work"]}),
        );
    }
    Ok(
        json!({"scope":"same common loop and Tensor-step Horner; fresh identical raw leaves; complete preparation included; serialization excluded",
        "samples_per_mode":5,"cases":cases,"inference":"ratios measure preparation lifetime only; counts do not imply runtime gain"}),
    )
}
pub(super) async fn verify(ctx: &Execution) -> Result<Value> {
    let mut checks = Vec::new();
    for (order, k) in [(2, 0), (4, 0), (2, 4), (4, 3), (4, 4)] {
        let case = Case {
            order,
            k,
            steps: 3,
            width: 2,
            batch: 2,
        };
        let reference = sample(ctx, case, Path::ScalarReference, CoefficientEngine::GraphJvp, true).await?;
        let mut comparisons = Vec::new();
        for (name, path, engine) in [
            ("production-graph", Path::Production, CoefficientEngine::GraphJvp),
            ("production-recurrence", Path::Production, CoefficientEngine::Recurrence),
            ("prepare-once", Path::PreparedOnce, CoefficientEngine::Recurrence),
            ("prepare-per-step", Path::PreparedPerStep, CoefficientEngine::Recurrence),
        ] {
            let actual = sample(ctx, case, path, engine, true).await?;
            comparisons.push(
                json!({"path":name,"maximum_error":compare(&actual.result,&reference.result)?,
                "work":actual.work,"result":actual.result}),
            );
        }
        checks.push(json!({"solver_order":order,"regularization_order":k,"steps":3,
            "reference":reference.result,"comparisons":comparisons}));
    }
    let x = ctx.scalar(0.8).await?.with_grad()?;
    let mut cost = Cost::default();
    let empty = ode::trajectory(
        &x,
        0.,
        0.,
        0,
        0,
        &async |_, _| anyhow::bail!("zero-step callback executed"),
        &mut cost,
    )
    .await?;
    ensure!(
        empty.len() == 1 && empty[0].id() == x.id() && cost.rhs == 0,
        "generic zero-step behavior"
    );
    let mut cost = Cost::for_engine(CoefficientEngine::Recurrence);
    let prepared = coefficients::PreparedField::new(Field::Riccati(&x), &mut cost)?;
    cost.engine = CoefficientEngine::GraphJvp;
    ensure!(
        prepared
            .coefficients(&ctx.scalar(0.).await?, &x, 2, &mut cost)
            .await
            .is_err(),
        "changed prepared engine accepted"
    );
    let truncation = truncation(ctx).await?;
    let preparation_costs = preparation_costs(ctx).await?;
    println!("ROLLOUT_BOUNDARIES_OK");
    Ok(
        json!({"status":"verified","checks":checks,"truncation":truncation,"preparation_costs":preparation_costs,
        "generic_zero_steps":"initial identity retained, no callback","engine_mismatch":"rejected",
        "scope":"F64 on the selected execution owner; live raw-parameter and initial-state histories; no accuracy tuning or whole-solver step-size sensitivity claim"}),
    )
}
