//! Exact observations fitted by the shared MLP, neural rollout and Session.
use super::*;
use clumsy_tensor::autograd::grad_graph;
use execution::{
    Decimal,
    decimal_number,
    decimal_values,
    integer,
};
use experiment::{
    Options,
    Session,
    decimal_codec as codec,
};
use ode::Cost;
use std::{
    fs,
    path::Path,
    time::{
        SystemTime,
        UNIX_EPOCH,
    },
};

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
async fn records(tensors: &[Tensor]) -> Result<Value> {
    let mut result = Vec::new();
    for tensor in tensors {
        result.push(codec::tensor_record(tensor).await?);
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
struct Batch {
    grid: TimeGrid,
    targets: Vec<Tensor>,
}
struct Fixed {
    known: Tensor,
    initial: Tensor,
    train: Batch,
    validation: Batch,
    forecast: Batch,
}
impl Fixed {
    async fn new(ctx: &Execution, case: &Value, fixture: &Value) -> Result<Self> {
        let known = ctx.tensor(&parse(&case["known"])?, &[2, 2]).await?;
        let initial = ctx.tensor(&parse(&fixture["state"])?, &[2, 2]).await?;
        async fn batch(ctx: &Execution, known: &Tensor, times: Vec<Decimal>, start: Decimal) -> Result<Batch> {
            let mut previous = start;
            let mut intervals = Vec::new();
            for &time in &times {
                intervals.push(
                    ctx.scalar(time.sub_with_context(previous, &Decimal::default_context())?)
                        .await?,
                );
                previous = time;
            }
            let grid = TimeGrid::from_intervals(&ctx.scalar(start).await?, &intervals).await?;
            Ok(Batch {
                grid,
                targets: ode::observations_at_decimal(known, &times).await?,
            })
        }
        let times = parse(&fixture["times"])?;
        let terminal = *times.last().unwrap();
        let train = batch(ctx, &known, times, Decimal::ZERO).await?;
        let validation = batch(ctx, &known, parse(&fixture["validation_times"])?, Decimal::ZERO).await?;
        let forecast = batch(ctx, &known, parse(&fixture["forecast_times"])?, terminal).await?;
        Ok(Self {
            known,
            initial,
            train,
            validation,
            forecast,
        })
    }
    async fn report(&self) -> Result<Value> {
        Ok(
            json!({"known":codec::tensor_record(&self.known).await?,"initial":codec::tensor_record(&self.initial).await?,
            "train":records(&self.train.targets).await?,"validation":records(&self.validation.targets).await?,"forecast":records(&self.forecast.targets).await?,
            "grids":{"train":self.train.grid.decimal_record().await?,"validation":self.validation.grid.decimal_record().await?,"forecast":self.forecast.grid.decimal_record().await?}}),
        )
    }
}
fn shapes() -> [&'static [usize]; 4] {
    [&[3, 1], &[1], &[1, 2], &[2]]
}
async fn blocks(ctx: &Execution, values: &[Decimal]) -> Result<Vec<Tensor>> {
    ensure!(values.len() == 8, "neural template size");
    let mut p = Vec::new();
    let mut start = 0;
    for shape in shapes() {
        let count = shape.iter().product::<usize>();
        p.push(ctx.tensor(&values[start..start + count], shape).await?);
        start += count;
    }
    Ok(p)
}
async fn template(ctx: &Execution, case: &Value) -> Result<Vec<Tensor>> {
    blocks(ctx, &parse(&case["initial"])?).await
}
async fn model(raw: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![
        raw[0].clone(),
        raw[1].sqr().await?,
        raw[2].clone(),
        raw[3].clone(),
    ])
}
struct Prediction {
    states: Vec<Tensor>,
    loss: Tensor,
}
async fn fit(raw: &[Tensor], initial: &Tensor, data: &Batch, cost: &mut Cost) -> Result<Prediction> {
    let states = ode::neural_trajectory_on_grid(&model(raw).await?, initial, &data.grid, 3, cost).await?;
    let loss = ode::observation_loss(&states, &data.targets).await?;
    Ok(Prediction { states, loss })
}
async fn run(
    ctx: &Execution,
    options: &Options,
    target: usize,
    case: &Value,
    fixture: &Value,
    data: &Fixed,
    engine: CoefficientEngine,
    producer: &Value,
) -> Result<(Vec<Tensor>, Value)> {
    let template = template(ctx, case).await?;
    let fixed = data.report().await?;
    let digest = experiment::digest(&fixed)?;
    let protocol = json!({"task":"decimal-neural-observations-v1","model":"3-1-2 accurate tanh MLP","parameter_roles":["input_weights","raw_hidden_bias","output_weights","output_bias"],
        "hidden_bias":"raw_hidden_bias^2","optimizer":"fixed-sgd-v1","rate":fixture["rate"],"order":3,
        "engine":format!("{engine:?}"),"fixed_data_sha256":digest,"initial":case["initial"],
        "target_policy":"fixed detached analytic observations; initial solver state independent of known-state tail",
        "loss":"half coordinate mean, equal observation mean","fixture_sha256":experiment::sha256(include_bytes!("../../tests/fixtures/decimal_neural_observations_512.json"))});
    let (session, mut p, _) = Session::begin(options, target, protocol, &template, None, producer).await?;
    ensure!(
        p.iter()
            .all(|p| p.gradient_spec().is_none() && p.device().same_device(&ctx.device.as_ref())),
        "restored state graph/owner"
    );
    let rate = codec::value(&fixture["rate"])?;
    let mut trace = Vec::new();
    for iteration in session.start..session.end {
        let before = flat(&p).await?;
        let raw = leaves(&p)?;
        let mut cost = Cost::for_engine(engine);
        let loss = ode::neural_loss_on_grid(
            &model(&raw).await?,
            &data.initial,
            &data.train.targets,
            &data.train.grid,
            3,
            &mut cost,
        )
        .await?;
        let gradient = grad(&loss, &raw.iter().collect::<Vec<_>>()).await?;
        ensure!(
            parse(&flat(&gradient).await?)?.iter().all(|g| *g != Decimal::ZERO),
            "vacuous training gradient"
        );
        p = update(&raw, &gradient, rate).await?;
        ensure!(flat(&p).await? != before, "SGD did not change parameters");
        let after_loss = fit(&p, &data.initial, &data.train, &mut Cost::for_engine(engine))
            .await?
            .loss;
        ensure!(
            decimal_number(&after_loss).await? < decimal_number(&loss).await?,
            "SGD did not decrease observation loss"
        );
        trace.push(json!({"iteration":iteration+1,"before":before,"loss":flat(&[loss]).await?,
            "gradient":flat(&gradient).await?,"after":flat(&p).await?,"after_loss":flat(&[after_loss]).await?,"work":cost.report()}));
    }
    ensure!(data.report().await? == fixed, "training mutated fixed observations");
    let state = session.finish(&p, None).await?;
    Ok((p, json!({"state":state,"trace":trace,"fixed_data_sha256":digest})))
}
async fn evaluate(
    ctx: &Execution,
    p: &[Tensor],
    data: &Fixed,
    fixture: &Value,
    engine: CoefficientEngine,
    path: Option<&Path>,
    producer: &Value,
) -> Result<Value> {
    let raw = leaves(p)?;
    let mut cost = Cost::for_engine(engine);
    let result = fit(&raw, &data.initial, &data.train, &mut cost).await?;
    let recurrence = matches!(engine, CoefficientEngine::Recurrence);
    ensure!(
        (
            cost.rhs,
            cost.jvp,
            cost.parameter_series,
            cost.work.coefficient_steps,
            cost.work.matmul_terms,
            cost.work.tanh_primals
        ) == if recurrence {
            (0, 0, 4, 6, 12, 2)
        } else {
            (6, 6, 0, 0, 0, 0)
        },
        "neural coefficient work changed"
    );
    let gradient = grad_graph(&result.loss, &raw.iter().collect::<Vec<_>>()).await?;
    let mut export = Value::Null;
    if let Some(path) = path {
        let mut named = Vec::new();
        for (i, target) in data.train.targets.iter().enumerate() {
            named.push((format!("target_{i}"), target.clone()));
        }
        for (i, state) in result.states.iter().enumerate() {
            named.push((format!("state_{i}"), state.clone()));
        }
        named.push(("loss".to_owned(), result.loss.clone()));
        for (i, g) in gradient.iter().enumerate() {
            named.push((format!("gradient_{i}"), g.clone()));
        }
        let refs = named
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        let shapes = named
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.layout().dims().collect()))
            .collect::<Vec<_>>();
        let metadata =
            json!({"engine":format!("{engine:?}"),"fixed_data_sha256":experiment::digest(&data.report().await?)?});
        let hash = codec::write_export(path, &ctx.device, &refs, &metadata, producer).await?;
        let (imported, payload) = codec::read_export(path, &ctx.device, &shapes).await?;
        ensure!(
            &payload["producer"] == producer && payload["metadata"] == metadata,
            "export provenance"
        );
        for ((_, tensor), snapshot) in named.iter().zip(&imported) {
            ensure!(
                codec::tensor_record(tensor).await? == codec::tensor_record(snapshot).await?
                    && snapshot.gradient_spec().is_none()
                    && snapshot.device().same_device(&ctx.device.as_ref()),
                "export changed snapshot/owner"
            );
        }
        let imported_loss = ode::observation_loss(&result.states, &imported[..data.train.targets.len()]).await?;
        ensure!(
            codec::tensor_record(&imported_loss).await? == codec::tensor_record(&result.loss).await?,
            "imported observations changed fitting loss"
        );
        export =
            json!({"path":path,"sha256":hash,"imported_observations_used":true,"later_derivatives_after_export":true});
    }
    // Differentiate original live gradients after their detached export.
    let seed = ctx.scalar(codec::value(&fixture["seed"])?).await?.with_grad()?;
    let direction = seed.sqr().await?;
    let weights = blocks(ctx, &(1..=8).map(integer).collect::<Vec<_>>()).await?;
    let mut contraction = ctx.scalar(Decimal::ZERO).await?;
    for (g, w) in gradient.iter().zip(&weights) {
        contraction = contraction
            .add(&g.mul(&w.mul(&direction).await?).await?.sum(.., false).await?)
            .await?;
    }
    let mut inputs = raw.iter().collect::<Vec<_>>();
    inputs.push(&seed);
    let hvp = grad(&contraction, &inputs).await?;
    let mixed = grad_graph(&gradient[1].sum(.., false).await?, &[&raw[2]])
        .await?
        .remove(0);
    let third = grad(&mixed.sum(.., false).await?, &[&raw[1]]).await?.remove(0);
    let mut output = json!({"parameters":flat(p).await?,"loss":flat(&[result.loss]).await?,"gradient":flat(&gradient).await?,
        "hvp":flat(&hvp[..4]).await?,"seed_history":flat(&hvp[4..]).await?,"mixed_output":flat(&[mixed]).await?,
        "third":flat(&[third]).await?,"work":cost.report(),"export":export});
    for (i, state) in result.states.iter().enumerate() {
        output[format!("state_{i}")] = flat(std::slice::from_ref(state)).await?;
    }
    for name in ["gradient", "hvp", "mixed_output", "third", "seed_history"] {
        ensure!(
            parse(&output[name])?.iter().all(|v| *v != Decimal::ZERO),
            "{name}: missing later derivative"
        );
    }
    let validation = fit(&raw, &data.initial, &data.validation, &mut Cost::for_engine(engine)).await?;
    let forecast = fit(
        &raw,
        result.states.last().unwrap(),
        &data.forecast,
        &mut Cost::for_engine(engine),
    )
    .await?;
    output["validation_loss"] = codec::parts(decimal_number(&validation.loss).await?);
    output["forecast_loss"] = codec::parts(decimal_number(&forecast.loss).await?);
    output["validation_terminal"] = flat(&[validation.states.last().unwrap().clone()]).await?;
    output["forecast_terminal"] = flat(&[forecast.states.last().unwrap().clone()]).await?;
    Ok(output)
}
async fn boundaries(ctx: &Execution, fixture: &Value) -> Result<Value> {
    let case = &fixture["cases"][0];
    let data = Fixed::new(ctx, case, fixture).await?;
    let p = model(&template(ctx, case).await?).await?;
    let mut rejected = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        for kind in 0..12 {
            let mut p = p.clone();
            let mut initial = data.initial.clone();
            let mut targets = data.train.targets.clone();
            let mut order = 3;
            match kind {
                0 => {
                    p.pop();
                }
                1 => p[0] = ctx.tensor(&[Decimal::ONE; 2], &[2, 1]).await?,
                2 => p[1] = ctx.tensor(&[Decimal::ONE; 2], &[2]).await?,
                3 => p[2] = ctx.tensor(&[Decimal::ONE; 3], &[1, 3]).await?,
                4 => p[3] = ctx.tensor(&[Decimal::ONE], &[1]).await?,
                5 => p[0] = ctx.tensor(&[1f64; 3], &[3, 1]).await?,
                6 => initial = ctx.tensor(&[Decimal::ONE; 4], &[4]).await?,
                7 => {
                    targets.pop();
                }
                8 => targets[0] = ctx.tensor(&[Decimal::ONE; 2], &[1, 2]).await?,
                9 => targets[0] = ctx.tensor(&[1f64; 4], &[2, 2]).await?,
                10 => order = 0,
                _ => order = 9,
            }
            let mut cost = Cost::for_engine(engine);
            ensure!(
                ode::neural_loss_on_grid(&p, &initial, &targets, &data.train.grid, order, &mut cost)
                    .await
                    .is_err()
                    && cost.parameter_series == 0
                    && cost.rhs == 0
                    && cost.work.coefficient_steps == 0,
                "invalid neural fit reached field work: {engine:?}/{kind}"
            );
            rejected.push(format!("{engine:?}/{kind}"));
        }
        if !matches!(ctx.device, Device::Cpu) {
            for target in [false, true] {
                let mut p = p.clone();
                let mut targets = data.train.targets.clone();
                let mut cost = Cost::for_engine(engine);
                if target {
                    targets[0] = Tensor::from_slice(&[Decimal::ONE; 4], &[2, 2])?;
                } else {
                    p[0] = Tensor::from_slice(&[Decimal::ONE; 3], &[3, 1])?;
                }
                ensure!(
                    ode::neural_loss_on_grid(&p, &data.initial, &targets, &data.train.grid, 3, &mut cost)
                        .await
                        .is_err()
                        && cost.parameter_series == 0
                        && cost.rhs == 0,
                    "foreign neural input reached field work"
                );
                rejected.push(format!("{engine:?}/owner/{target}"));
            }
        }
        let initial = data.initial.clone().with_grad()?;
        let unused = ctx.scalar(0f64).await?;
        let grid = TimeGrid::uniform(&unused, &unused, 0).await?;
        let identity = ode::neural_trajectory_on_grid(&p, &initial, &grid, 0, &mut Cost::for_engine(engine)).await?;
        ensure!(
            identity.len() == 1 && codec::tensor_record(&identity[0]).await? == codec::tensor_record(&initial).await?,
            "empty neural rollout identity"
        );
        let history = grad(&identity[0].sqr().await?.sum(.., false).await?, &[&initial])
            .await?
            .remove(0);
        ensure!(
            decimal_values(&history).await?
                == decimal_values(&initial)
                    .await?
                    .iter()
                    .map(|x| *x * integer(2))
                    .collect::<Vec<_>>(),
            "empty neural rollout history"
        );
    }
    Ok(json!({"invalid_inputs_rejected":rejected,"empty_rollout_identity_history":true}))
}
pub(super) async fn verify(ctx: &Execution, producer: &Value) -> Result<Value> {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/decimal_neural_observations_512.json"
    ))?;
    let tolerance = codec::value(&fixture["ordinary_relative_tolerance"])?;
    let tail_tolerance = codec::value(&fixture["tail_relative_tolerance"])?;
    let images = decimal_grid::images_with_nn(ctx)?;
    let boundaries = boundaries(ctx, &fixture).await?;
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../target/decimal-neural-observations/workloads")
        .join(format!(
            "{}-{}-{}",
            ctx.backend(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
            std::process::id()
        ));
    fs::create_dir_all(&directory)?;
    let directory = fs::canonicalize(directory)?;
    let mut cases = Vec::new();
    let mut differences = Vec::new();
    for engine in [CoefficientEngine::GraphJvp, CoefficientEngine::Recurrence] {
        let mut initial_evaluations = Vec::new();
        for case in fixture["cases"].as_array().unwrap() {
            let label = case["label"].as_str().unwrap();
            let data = Fixed::new(ctx, case, &fixture).await?;
            let fixed = data.report().await?;
            for name in ["train", "validation", "forecast"] {
                for (actual, expected) in fixed[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(case["targets"][name].as_array().unwrap())
                {
                    close(&actual["values"], expected, tolerance, "analytic observation")?;
                }
            }
            let initial = evaluate(
                ctx,
                &template(ctx, case).await?,
                &data,
                &fixture,
                engine,
                None,
                producer,
            )
            .await?;
            for (name, expected) in case["expected"].as_object().unwrap() {
                close(&initial[name], expected, tolerance, name)?;
            }
            initial_evaluations.push(initial.clone());
            let dir = directory.join(format!("{engine:?}-{label}"));
            fs::create_dir(&dir)?;
            let full_path = dir.join("full.json");
            let first_path = dir.join("first.json");
            let resumed_path = dir.join("resumed.json");
            let replay_path = dir.join("replay.json");
            let (_, full) = run(
                ctx,
                &Options {
                    checkpoint: Some(full_path.clone()),
                    ..Options::default()
                },
                2,
                case,
                &fixture,
                &data,
                engine,
                producer,
            )
            .await?;
            let (_, first) = run(
                ctx,
                &Options {
                    checkpoint: Some(first_path.clone()),
                    ..Options::default()
                },
                1,
                case,
                &fixture,
                &data,
                engine,
                producer,
            )
            .await?;
            let (_, resumed) = run(
                ctx,
                &Options {
                    checkpoint: Some(resumed_path.clone()),
                    resume: Some(first_path.clone()),
                    evaluate_only: false,
                },
                2,
                case,
                &fixture,
                &data,
                engine,
                producer,
            )
            .await?;
            let (restored, replay) = run(
                ctx,
                &Options {
                    checkpoint: Some(replay_path.clone()),
                    resume: Some(resumed_path.clone()),
                    evaluate_only: true,
                },
                1,
                case,
                &fixture,
                &data,
                engine,
                producer,
            )
            .await?;
            let bytes = fs::read(&full_path)?;
            ensure!(
                bytes == fs::read(&resumed_path)? && bytes == fs::read(&replay_path)?,
                "continuation checkpoint bytes"
            );
            ensure!(
                first["trace"][0] == full["trace"][0]
                    && resumed["trace"][0] == full["trace"][1]
                    && replay["trace"] == json!([]),
                "continuation trace"
            );
            ensure!(
                resumed["state"]["start_updates"] == 1
                    && replay["state"]["completed_updates"] == 2
                    && replay["state"]["executed_updates"] == 0,
                "continuation counters"
            );
            ensure!(
                resumed["state"]["parent_checkpoint_sha256"] == json!(experiment::sha256(&fs::read(&first_path)?))
                    && replay["state"]["parent_checkpoint_sha256"]
                        == json!(experiment::sha256(&fs::read(&resumed_path)?)),
                "continuation lineage"
            );
            let evaluation = evaluate(
                ctx,
                &restored,
                &data,
                &fixture,
                engine,
                Some(&dir.join("fit.decimal.json")),
                producer,
            )
            .await?;
            ensure!(
                codec::value(&evaluation["loss"][0])?
                    < codec::value(&initial["loss"][0])? * codec::value(&json!(["9", 1]))?,
                "short-run loss decrease below ten percent"
            );
            ensure!(
                data.report().await? == fixed,
                "fixed observations changed through continuation"
            );
            cases.push(json!({"case":label,"engine":format!("{engine:?}"),"data":fixed,"initial_evaluation":initial,"evaluation":evaluation,
                "full":full,"first":first,"resumed":resumed,"replay":replay,"identical_final_bytes":true,"fixed_targets_unchanged":true,
                "checkpoints":{"full":full_path,"first":first_path,"resumed":resumed_path,"replay":replay_path}}));
            println!("DECIMAL_NEURAL_OBSERVATION_FIT_OK {engine:?} {label}");
        }
        for name in ["loss", "gradient"] {
            let plain = parse(&initial_evaluations[0][name])?;
            let tail = parse(&initial_evaluations[1][name])?;
            let delta = json!(
                tail.into_iter()
                    .zip(plain)
                    .map(|(a, b)| codec::parts(a - b))
                    .collect::<Vec<_>>()
            );
            close(
                &delta,
                &fixture["tail_differences"][name],
                tail_tolerance,
                "fixed-data tail difference",
            )?;
            differences.push(json!({"engine":format!("{engine:?}"),"name":name,"actual":delta,"expected":fixture["tail_differences"][name]}));
        }
    }
    Ok(
        json!({"status":"verified","precision":144,"oracle":fixture["oracle"],"ordinary_relative_tolerance":fixture["ordinary_relative_tolerance"],
        "tail_relative_tolerance":fixture["tail_relative_tolerance"],"images":images,"boundaries":boundaries,"cases":cases,
        "tail_differences":differences,"artifact_directory":directory,"scope":"host analytic observations; shared native tanh MLP finite P3 fit and AD; two-update loss decrease"}),
    )
}
