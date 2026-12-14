//! Exact-decimal regularization through the shared trajectory and neural owners.
use super::*;
use clumsy_tensor::autograd::grad_graph;
use execution::{
    Decimal,
    decimal_number,
    decimal_values,
    integer,
};
use experiment::decimal_codec as codec;

fn parse(value: &Value) -> Result<Vec<Decimal>> {
    value
        .as_array()
        .context("decimal array")?
        .iter()
        .map(codec::value)
        .collect()
}
async fn flat(tensors: &[Tensor]) -> Result<Value> {
    let mut result = Vec::new();
    for tensor in tensors {
        result.extend(decimal_values(tensor).await?.into_iter().map(codec::parts));
    }
    Ok(json!(result))
}
fn close(actual: &Value, expected: &Value, tolerance: Decimal, name: &str) -> Result<()> {
    let actual = parse(actual)?;
    let expected = parse(expected)?;
    ensure!(actual.len() == expected.len(), "{name}: reference size");
    for (a, b) in actual.into_iter().zip(expected) {
        decimal_grid::close_decimal(a, b, tolerance, true, name)?;
    }
    Ok(())
}
async fn blocks(ctx: &Execution, values: &[Decimal]) -> Result<Vec<Tensor>> {
    ensure!(values.len() == 8, "neural template size");
    let mut p = Vec::new();
    let mut offset = 0;
    for shape in [&[3, 1][..], &[1], &[1, 2], &[2]] {
        let n = shape.iter().product::<usize>();
        p.push(ctx.tensor(&values[offset..offset + n], shape).await?);
        offset += n;
    }
    Ok(p)
}
async fn model(raw: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        raw[0].clone(),
        raw[1].sqr().await?,
        raw[2].clone(),
        raw[3].clone(),
    ])
}
struct Inputs {
    raw: Vec<Tensor>,
    mesh: Vec<Tensor>,
    rho: Tensor,
    initial: Tensor,
    targets: Vec<Tensor>,
    grid: TimeGrid,
}
impl Inputs {
    async fn new(ctx: &Execution, fixture: &Value, tail: bool, copies: usize) -> Result<Self> {
        let mut p = parse(&fixture["parameters"])?;
        if tail {
            p[3] += codec::value(&fixture["tail"])?;
        }
        let raw = leaves(&blocks(ctx, &p).await?)?;
        let mesh = leaves(&ctx.scalars(&parse(&fixture["mesh"])?).await?)?;
        let rho = ctx.scalar(codec::value(&fixture["raw_weight"])?).await?.with_grad()?;
        let initial = ctx
            .tensor(&parse(&fixture["state"])?.repeat(copies), &[2 * copies, 2])
            .await?;
        let mut intervals = Vec::new();
        for eta in &mesh {
            intervals.push(
                eta.sqr()
                    .await?
                    .add_scalar(codec::value(&fixture["interval_floor"])?)
                    .await?,
            );
        }
        let grid = TimeGrid::from_intervals(&ctx.scalar(Decimal::ZERO).await?, &intervals).await?;
        // Observation times stay fixed when differentiating the live mesh.
        let targets = ode::observations_at_decimal(&initial, &parse(&fixture["times"])?).await?;
        Ok(Self {
            raw,
            mesh,
            rho,
            initial,
            targets,
            grid,
        })
    }
    fn variables(&self) -> Vec<&Tensor> {
        self.raw
            .iter()
            .chain(self.mesh.iter())
            .chain(std::iter::once(&self.rho))
            .collect()
    }
    fn selected(&self) -> [&Tensor; 3] {
        [&self.raw[1], &self.mesh[0], &self.mesh[1]]
    }
    async fn objective(&self, k: usize, cost: &mut Cost) -> Result<Objective> {
        objective_with_weight(
            &model(&self.raw).await?,
            &self.initial,
            &self.targets,
            &self.grid,
            2,
            k,
            self.initial.numel() / 2,
            &self.rho.sqr().await?,
            cost,
        )
        .await
    }
}
async fn values_of(value: &Objective) -> Result<Value> {
    let mut result = json!({"penalty":flat(std::slice::from_ref(&value.rollout.penalty)).await?,"data":flat(std::slice::from_ref(&value.data)).await?,"total":flat(std::slice::from_ref(&value.total)).await?});
    for (name, rows) in [
        ("state", &value.rollout.states),
        ("derivative", &value.rollout.derivatives),
    ] {
        for (i, row) in rows.iter().enumerate() {
            result[format!("{name}_{i}")] = flat(std::slice::from_ref(row)).await?;
        }
    }
    Ok(result)
}
fn check_work(cost: &Cost, n: usize, p: usize, k: usize) -> Result<()> {
    let q = p.max(k);
    let recurrence = matches!(cost.engine, CoefficientEngine::Recurrence);
    ensure!(
        (
            cost.rhs,
            cost.jvp,
            cost.parameter_series,
            cost.work.coefficient_steps,
            cost.work.matmul_terms,
            cost.work.product_terms,
            cost.work.tanh_primals
        ) == if recurrence {
            (0, 0, 4, n * q, 2 * n * q, n * q * (q - 1), n)
        } else {
            (n * q, n * q * (q - 1) / 2, 0, 0, 0, 0, 0)
        },
        "coefficient prefix work changed"
    );
    Ok(())
}
async fn boundaries(ctx: &Execution, fixture: &Value) -> Result<Value> {
    let input = Inputs::new(ctx, fixture, false, 1).await?;
    let original = model(&input.raw).await?;
    let mut rejected = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for kind in 0..18 {
            let mut p = original.clone();
            let mut initial = input.initial.clone();
            let mut targets = input.targets.clone();
            let mut order = 2;
            let mut k = 4;
            let mut batch = 2;
            let mut weight = input.rho.sqr().await?;
            let empty = TimeGrid::from_intervals(&ctx.scalar(Decimal::ZERO).await?, &[]).await?;
            let mut grid = &input.grid;
            match kind {
                0 => k = 2,
                1 => k = 5,
                2 => batch = 0,
                3 => batch = 3,
                4 => order = 0,
                5 => order = 9,
                6 => weight = ctx.scalar(-Decimal::ONE).await?,
                7 => weight = ctx.tensor(&[Decimal::ONE], &[1]).await?,
                8 => weight = ctx.scalar(1f64).await?,
                9 => {
                    p.pop();
                }
                10 => p[0] = ctx.tensor(&[Decimal::ONE; 2], &[2, 1]).await?,
                11 => p[0] = ctx.tensor(&[1f64; 3], &[3, 1]).await?,
                12 => initial = ctx.tensor(&[Decimal::ONE; 4], &[4]).await?,
                13 => {
                    targets.pop();
                }
                14 => targets[0] = ctx.tensor(&[Decimal::ONE; 2], &[1, 2]).await?,
                15 => targets[0] = ctx.tensor(&[1f64; 4], &[2, 2]).await?,
                16 => {
                    grid = &empty;
                    targets.clear();
                }
                _ => initial = ctx.tensor(&[] as &[Decimal], &[0, 2]).await?,
            }
            let mut cost = Cost::for_engine(engine);
            ensure!(
                objective_with_weight(&p, &initial, &targets, grid, order, k, batch, &weight, &mut cost)
                    .await
                    .is_err()
                    && cost.rhs == 0
                    && cost.parameter_series == 0
                    && cost.work.coefficient_steps == 0,
                "invalid regularizer reached field work: {engine:?}/{kind}"
            );
            rejected.push(format!("{engine:?}/{kind}"));
        }
        if !matches!(ctx.device, Device::Cpu) {
            for kind in 0..3 {
                let mut p = original.clone();
                let mut targets = input.targets.clone();
                let mut weight = input.rho.sqr().await?;
                match kind {
                    0 => p[0] = Tensor::from_slice(&[Decimal::ONE; 3], &[3, 1])?,
                    1 => targets[0] = Tensor::from_slice(&[Decimal::ONE; 4], &[2, 2])?,
                    _ => weight = Tensor::from_slice(&[Decimal::ONE], &[])?,
                }
                let mut cost = Cost::for_engine(engine);
                ensure!(
                    objective_with_weight(&p, &input.initial, &targets, &input.grid, 2, 4, 2, &weight, &mut cost)
                        .await
                        .is_err()
                        && cost.rhs == 0
                        && cost.parameter_series == 0
                        && cost.work.coefficient_steps == 0,
                    "foreign input reached field work"
                );
                rejected.push(format!("{engine:?}/owner/{kind}"));
            }
        }
    }
    Ok(json!(rejected))
}
fn abs(value: Decimal) -> Decimal {
    if value < Decimal::ZERO { -value } else { value }
}
async fn refinement(ctx: &Execution, fixture: &Value, tolerance: Decimal) -> Result<Value> {
    let p = model(&blocks(ctx, &parse(&fixture["soluble_parameters"])?).await?).await?;
    let initial = ctx.tensor(&parse(&fixture["state"])?, &[2, 2]).await?;
    let horizon = codec::value(&fixture["horizon"])?;
    let mut rows = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for order in [2, 4] {
            let mut previous = None;
            for steps in [2, 4, 8] {
                let expected = fixture["refinement"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|x| x["order"] == order && x["steps"] == steps)
                    .unwrap();
                let grid = TimeGrid::uniform(
                    &ctx.scalar(Decimal::ZERO).await?,
                    &ctx.scalar(horizon / integer(steps)).await?,
                    steps,
                )
                .await?;
                let mut cost = Cost::for_engine(engine);
                let rollout = regularized_core(&initial, &grid, order, 3, 2, Field::Neural(&p), &mut cost).await?;
                check_work(&cost, steps, order, 3)?;
                let terminal = decimal_values(rollout.states.last().unwrap()).await?;
                let penalty = decimal_number(&rollout.penalty).await?;
                let state_error = terminal
                    .iter()
                    .zip(parse(&expected["continuous_state"])?)
                    .map(|(a, b)| *a - b)
                    .collect::<Vec<_>>();
                let penalty_error = penalty - codec::value(&expected["continuous_penalty"][0])?;
                let maximum = state_error.iter().copied().map(abs).max().unwrap();
                let magnitude = abs(penalty_error);
                let mut row = json!({"engine":format!("{engine:?}"),"order":order,"steps":steps,"terminal":terminal.into_iter().map(codec::parts).collect::<Vec<_>>(),
                "penalty":[codec::parts(penalty)],"continuous_state":expected["continuous_state"],"continuous_penalty":expected["continuous_penalty"],
                "state_error":state_error.into_iter().map(codec::parts).collect::<Vec<_>>(),"penalty_error":[codec::parts(penalty_error)],"work":cost.report()});
                close(&row["terminal"], &expected["terminal"], tolerance, "finite neural map")?;
                close(
                    &row["penalty"],
                    &expected["penalty"],
                    tolerance,
                    "finite neural quadrature",
                )?;
                if let Some((state, penalty)) = previous {
                    let state_ratio = state / maximum;
                    let penalty_ratio = penalty / magnitude;
                    ensure!(
                        state_ratio > integer(if order == 2 { 3 } else { 12 })
                            && penalty_ratio > integer(3) / integer(2),
                        "refinement failed"
                    );
                    row["state_refinement_ratio"] = codec::parts(state_ratio);
                    row["penalty_refinement_ratio"] = codec::parts(penalty_ratio);
                }
                previous = Some((maximum, magnitude));
                rows.push(row);
            }
        }
    }
    Ok(json!(rows))
}
pub(super) async fn verify(ctx: &Execution) -> Result<Value> {
    let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/decimal_regularization_512.json"))?;
    let tolerance = codec::value(&fixture["ordinary_relative_tolerance"])?;
    let tail_tolerance = codec::value(&fixture["tail_relative_tolerance"])?;
    let images = decimal_grid::images_with_nn(ctx)?;
    let boundaries = boundaries(ctx, &fixture).await?;
    let mut cases = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for k in [3, 4] {
            let input = Inputs::new(ctx, &fixture, false, 1).await?;
            let mut cost = Cost::for_engine(engine);
            let value = input.objective(k, &mut cost).await?;
            check_work(&cost, 2, 2, k)?;
            for (actual, expected) in input.targets.iter().zip(fixture["targets"].as_array().unwrap()) {
                close(
                    &flat(std::slice::from_ref(actual)).await?,
                    expected,
                    tolerance,
                    "fixed analytic target",
                )?;
            }
            let gradient = grad_graph(&value.total, &input.variables()).await?;
            let second = grad_graph(&gradient[6], &[&input.rho]).await?.remove(0);
            let mixed = grad(&gradient[6], &input.selected()).await?;
            let third = grad(&second, &input.selected()).await?;
            let selected = grad(&value.rollout.penalty, &input.selected()).await?;
            let mut initial = values_of(&value).await?;
            initial["gradient"] = flat(&gradient).await?;
            initial["penalty_selected"] = flat(&selected).await?;
            initial["weight_second"] = flat(&[second]).await?;
            initial["weight_mixed"] = flat(&mixed).await?;
            initial["weight_third"] = flat(&third).await?;
            let expected = &fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["regularizer_order"] == k)
                .unwrap()["expected"];
            for (name, row) in expected.as_object().unwrap() {
                close(&initial[name], row, tolerance, name)?;
            }
            for name in [
                "gradient",
                "penalty_selected",
                "weight_second",
                "weight_mixed",
                "weight_third",
            ] {
                ensure!(
                    parse(&initial[name])?.iter().all(|v| *v != Decimal::ZERO),
                    "{name}: missing live derivative"
                );
            }
            let zero = ctx.scalar(Decimal::ZERO).await?.with_grad()?;
            let direct = weighted_objective(&value.data, &value.rollout.penalty, &zero).await?;
            let direct_gradient = grad(&direct, &[&zero]).await?;
            let squared = weighted_objective(&value.data, &value.rollout.penalty, &zero.sqr().await?).await?;
            let raw_gradient = grad_graph(&squared, &[&zero]).await?;
            let raw_second = grad(&raw_gradient[0], &[&zero]).await?;
            let zero_weight = json!({"total":flat(&[direct]).await?,"direct_gradient":flat(&direct_gradient).await?,
            "raw_gradient":flat(&raw_gradient).await?,"raw_second":flat(&raw_second).await?});
            close(&zero_weight["total"], &initial["data"], tolerance, "zero weight data")?;
            close(
                &zero_weight["direct_gradient"],
                &initial["penalty"],
                tolerance,
                "zero live weight derivative",
            )?;
            close(
                &zero_weight["raw_gradient"],
                &json!([["0", 0]]),
                tolerance,
                "zero raw weight derivative",
            )?;
            close(
                &zero_weight["raw_second"],
                &initial["weight_second"],
                tolerance,
                "zero raw weight curvature",
            )?;
            let ordinary = ode::neural_trajectory_on_grid(
                &model(&input.raw).await?,
                &input.initial,
                &input.grid,
                2,
                &mut Cost::for_engine(engine),
            )
            .await?;
            ensure!(
                flat(&ordinary).await? == flat(&value.rollout.states).await?,
                "coefficient depth changed advance order"
            );
            let duplicate = Inputs::new(ctx, &fixture, false, 2)
                .await?
                .objective(k, &mut Cost::for_engine(engine))
                .await?;
            close(
                &flat(&[duplicate.data, duplicate.rollout.penalty, duplicate.total]).await?,
                &flat(&[value.data.clone(), value.rollout.penalty.clone(), value.total.clone()]).await?,
                tolerance,
                "duplicated batch normalization",
            )?;
            let updated = update(&input.raw, &gradient[..4], codec::value(&fixture["rate"])?).await?;
            let after = objective_with_weight(
                &model(&updated).await?,
                &input.initial,
                &input.targets,
                &input.grid,
                2,
                k,
                2,
                &input.rho.sqr().await?,
                &mut Cost::for_engine(engine),
            )
            .await?;
            ensure!(
                decimal_number(&after.total).await? < decimal_number(&value.total).await?,
                "parameter-only SGD did not decrease objective"
            );
            let mut update = values_of(&after).await?;
            update["before"] = flat(&input.raw).await?;
            update["after"] = flat(&updated).await?;
            let tail = Inputs::new(ctx, &fixture, true, 1).await?;
            let tailed = tail.objective(k, &mut Cost::for_engine(engine)).await?;
            let mut tailed_values = values_of(&tailed).await?;
            tailed_values["penalty_selected"] = flat(&grad(&tailed.rollout.penalty, &tail.selected()).await?).await?;
            let tail_reference = &fixture["tail_differences"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["regularizer_order"] == k)
                .unwrap()["expected"];
            let mut differences = json!({});
            for (name, wanted) in tail_reference.as_object().unwrap() {
                let actual = parse(&tailed_values[name])?
                    .into_iter()
                    .zip(parse(&initial[name])?)
                    .map(|(a, b)| codec::parts(a - b))
                    .collect::<Vec<_>>();
                differences[name] = json!(actual);
                close(&differences[name], wanted, tail_tolerance, "parameter tail difference")?;
            }
            cases.push(json!({"engine":format!("{engine:?}"),"regularizer_order":k,"parameters":flat(&input.raw).await?,
            "mesh":flat(&input.mesh).await?,"raw_weight":codec::parts(decimal_number(&input.rho).await?),"grid":input.grid.decimal_record().await?,
            "targets":flat(&input.targets).await?,"initial":initial,"zero_weight":zero_weight,"update":update,
            "prefix_states_equal":true,"duplicate_batch_equal":true,"tail_differences":differences,"work":cost.report()}));
            println!("DECIMAL_REGULARIZATION_OK {engine:?} K{k}");
        }
    }
    let refinement = refinement(ctx, &fixture, tolerance).await?;
    Ok(
        json!({"status":"verified","precision":144,"oracle":fixture["oracle"],"ordinary_relative_tolerance":fixture["ordinary_relative_tolerance"],
        "tail_relative_tolerance":fixture["tail_relative_tolerance"],"images":images,"boundaries":boundaries,"cases":cases,"refinement":refinement,
        "scope":"shared neural regularizer; live raw weight and mesh; fixed-time state order versus left-endpoint quadrature"}),
    )
}
