//! Exact observations consumed by the shared constrained inverse fit and Session.
use super::*;
use clumsy_tensor::{
    DType,
    autograd::grad_graph,
};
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
struct Fixed {
    known: Tensor,
    train: Observations<Decimal>,
    validation: Observations<Decimal>,
    forecast: Observations<Decimal>,
}
impl Fixed {
    async fn new(ctx: &Execution, case: &Value, fixture: &Value) -> Result<Self> {
        let known = ctx.tensor(&parse(&case["known"])?, &[2, 2]).await?;
        let times = parse(&fixture["times"])?;
        let terminal = *times.last().unwrap();
        let mut previous = Decimal::ZERO;
        let mut intervals = Vec::new();
        for &time in &times {
            intervals.push(time.sub_with_context(previous, &Decimal::default_context())?);
            previous = time;
        }
        let mut train = Observations::new_decimal(&known, times, Decimal::ZERO, None).await?;
        let mut validation =
            Observations::new_decimal(&known, parse(&fixture["validation_times"])?, Decimal::ZERO, None).await?;
        let mut forecast =
            Observations::new_decimal(&known, parse(&fixture["forecast_times"])?, terminal, Some(&intervals)).await?;
        for observations in [&mut train, &mut validation, &mut forecast] {
            observations.substeps = 2;
            observations.integration_grid().await?;
        }
        Ok(Self {
            known,
            train,
            validation,
            forecast,
        })
    }
    async fn report(&self) -> Result<Value> {
        Ok(
            json!({"known":codec::tensor_record(&self.known).await?,"train":records(&self.train.targets).await?,
            "validation":records(&self.validation.targets).await?,"forecast":records(&self.forecast.targets).await?,
            "requested_times":self.train.times.iter().copied().map(codec::parts).collect::<Vec<_>>(),
            "grids":{"train":self.train.integration_grid().await?.decimal_record().await?,
                "validation":self.validation.integration_grid().await?.decimal_record().await?,
                "forecast":self.forecast.integration_grid().await?.decimal_record().await?}}),
        )
    }
}
async fn template(ctx: &Execution, case: &Value) -> Result<Vec<Tensor>> {
    let p = parse(&case["initial"])?;
    Ok(vec![
        ctx.scalar(p[0]).await?,
        ctx.scalar(p[1]).await?,
        ctx.tensor(&p[2..], &[2, 2]).await?,
    ])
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
    let protocol = json!({"task":"decimal-inverse-verify-v1","model":"constrained-damped-rotation","parameter_roles":["raw_damping","rotation","raw_initial_state"],
        "damping":"raw_damping^2 + 0.01","initial_state":"raw_initial_state^2","optimizer":"fixed-sgd-v1","rate":fixture["rate"],
        "order":3,"substeps":2,"engine":format!("{engine:?}"),"fixed_data_sha256":digest,"initial":case["initial"],
        "target_policy":"fixed detached observations from known state and requested absolute elapsed times",
        "loss":"half coordinate mean, equal observation mean","fixture_sha256":experiment::sha256(include_bytes!("../../tests/fixtures/decimal_observations_512.json"))});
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
        let result = fit(&raw, &raw[2].sqr().await?, &data.train, 3, &mut cost).await?;
        let gradient = grad(&result.loss, &raw.iter().collect::<Vec<_>>()).await?;
        ensure!(
            parse(&flat(&gradient).await?)?.iter().all(|g| *g != Decimal::ZERO),
            "vacuous training gradient"
        );
        p = update(&raw, &gradient, rate).await?;
        let after_loss = fit(&p, &p[2].sqr().await?, &data.train, 3, &mut Cost::for_engine(engine))
            .await?
            .loss;
        ensure!(
            decimal_number(&after_loss).await? < decimal_number(&result.loss).await?,
            "SGD did not decrease observation loss"
        );
        trace.push(json!({"iteration":iteration+1,"before":before,"loss":flat(&[result.loss]).await?,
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
    let result = fit(&raw, &raw[2].sqr().await?, &data.train, 3, &mut cost).await?;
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
    let mut contraction = gradient[0]
        .mul(&direction)
        .await?
        .add(&gradient[1].mul(&direction.mul_scalar(integer(2)).await?).await?)
        .await?;
    let weights = ctx
        .tensor(&[integer(3), integer(4), integer(5), integer(6)], &[2, 2])
        .await?;
    contraction = contraction
        .add(
            &gradient[2]
                .mul(&weights.mul(&direction).await?)
                .await?
                .sum(.., false)
                .await?,
        )
        .await?;
    let hvp = grad(&contraction, &[&raw[0], &raw[1], &raw[2], &seed]).await?;
    let mixed = grad_graph(&gradient[0], &[&raw[2]]).await?.remove(0);
    let third = grad(&mixed.sum(.., false).await?, &[&raw[0]]).await?.remove(0);
    let mut output = json!({"parameters":flat(p).await?,"loss":flat(&[result.loss]).await?,"gradient":flat(&gradient).await?,
        "hvp":flat(&hvp[..3]).await?,"seed_history":flat(&hvp[3..]).await?,"mixed_initial":flat(&[mixed]).await?,
        "third":flat(&[third]).await?,"work":cost.report(),"export":export});
    for (i, state) in result.states.iter().enumerate() {
        output[format!("state_{i}")] = flat(std::slice::from_ref(state)).await?;
    }
    for name in ["gradient", "hvp", "mixed_initial", "third", "seed_history"] {
        ensure!(
            parse(&output[name])?.iter().all(|v| *v != Decimal::ZERO),
            "{name}: missing later derivative"
        );
    }
    let validation = fit(
        &raw,
        &raw[2].sqr().await?,
        &data.validation,
        3,
        &mut Cost::for_engine(engine),
    )
    .await?;
    let forecast = fit(
        &raw,
        result.states.last().unwrap(),
        &data.forecast,
        3,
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
    let primitive = &fixture["primitive"];
    let input = parse(&primitive["known"])?;
    let times = parse(&primitive["times"])?;
    // Logical [batch,2] input with an offset and transposed physical storage.
    let mut padded = vec![integer(19); 2];
    padded.extend([input[0], input[2], input[1], input[3]]);
    let raw = ctx
        .tensor(&padded, &[3, 2])
        .await?
        .narrow(0, 1, 2)?
        .permute(&[1, 0])?
        .with_grad()?;
    let producer = raw.mul_scalar(Decimal::ONE).await?;
    let targets = ode::observations_at_decimal(&producer, &times).await?;
    let tolerance = codec::value(&fixture["ordinary_relative_tolerance"])?;
    for (target, expected) in targets.iter().zip(primitive["targets"].as_array().unwrap()) {
        ensure!(
            target.gradient_spec().is_none()
                && target.device().same_device(&ctx.device.as_ref())
                && target.dtype() == DType::DECIMAL512,
            "fixed observation snapshot"
        );
        close(
            &flat(&[target.permute(&[1, 0])?]).await?,
            expected,
            tolerance,
            "signed/zero/tailed time",
        )?;
    }
    let history = grad(&producer.sqr().await?.sum(.., false).await?, &[&raw])
        .await?
        .remove(0);
    ensure!(
        decimal_values(&history).await? == input.iter().map(|x| *x * integer(2)).collect::<Vec<_>>(),
        "observation readback lost generator history"
    );
    let zero = ctx.scalar(Decimal::ZERO).await?;
    let h = ctx.scalar(codec::value(&json!(["1", 100]))?).await?;
    let origin = ctx.scalar(codec::value(&json!(["1", -100]))?).await?;
    let large = TimeGrid::uniform(&origin, &h, 2).await?;
    ensure!(
        decimal_number(large.terminal()).await? == decimal_number(&origin).await?
            && large.decimal_elapsed()?[0] == decimal_number(&h).await?,
        "elapsed cancellation witness"
    );
    let from_grid = ode::observations_on_grid(&producer, &large).await?;
    let direct = ode::observations_at_decimal(&producer, large.decimal_elapsed()?).await?;
    ensure!(
        records(&from_grid).await? == records(&direct).await? && decimal_values(&from_grid[0]).await? != input,
        "elapsed cache lost tiny interval"
    );
    for grid in [
        TimeGrid::from_intervals(&zero, &[h.clone(), h.clone()]).await?,
        TimeGrid::normalized(&zero, &h.mul_scalar(integer(2)).await?, &[h.clone(), h.clone()]).await?,
    ] {
        ensure!(
            records(&ode::observations_on_grid(&producer, &grid).await?).await?
                == records(&ode::observations_at_decimal(&producer, grid.decimal_elapsed()?).await?).await?,
            "decimal grid observation dispatch"
        );
    }
    let known = ctx.tensor(&input, &[2, 2]).await?;
    let case = &fixture["cases"][0];
    let p = template(ctx, case).await?;
    let mut rejected = Vec::new();
    for times in [
        vec![],
        vec![Decimal::ZERO],
        vec![Decimal::ONE, Decimal::ONE],
        vec![integer(2), Decimal::ONE],
        vec![Decimal::ONE; 65],
    ] {
        ensure!(
            Observations::new_decimal(&known, times, Decimal::ZERO, None)
                .await
                .is_err(),
            "invalid observation times accepted"
        );
        rejected.push("times");
    }
    for invalid in [
        ctx.scalar(Decimal::ONE).await?,
        ctx.tensor(&[Decimal::ONE; 6], &[2, 3]).await?,
        ctx.tensor(&[1f64; 4], &[2, 2]).await?,
    ] {
        ensure!(
            ode::observations_at_decimal(&invalid, &times).await.is_err(),
            "invalid observation state accepted"
        );
        rejected.push("state");
    }
    let huge = Decimal::from_parts(clumsy_compute::BigInteger::MAX, i32::MIN);
    ensure!(
        ode::observations_at_decimal(&producer, &[Decimal::ZERO, huge])
            .await
            .is_err(),
        "unrepresentable analytic target accepted"
    );
    rejected.push("checked-arithmetic");
    for kind in 0..8 {
        let mut data = Fixed::new(ctx, case, fixture).await?;
        let mut p = p.clone();
        let mut order = 3;
        match kind {
            0 => data.train.targets.clear(),
            1 => data.train.targets[0] = ctx.tensor(&[Decimal::ONE; 2], &[2, 1]).await?,
            2 => data.train.targets[0] = ctx.tensor(&[1f64; 4], &[2, 2]).await?,
            3 => p[0] = ctx.tensor(&[Decimal::ONE], &[1]).await?,
            4 => p[0] = ctx.scalar(huge).await?,
            5 => order = 0,
            6 => data.train.substeps = 0,
            _ => {
                p[1] = ctx
                    .scalar(Decimal::from_parts(clumsy_compute::BigInteger::MIN, i32::MIN))
                    .await?
            }
        }
        let mut cost = Cost::for_engine(CoefficientEngine::Recurrence);
        ensure!(
            fit(&p, &known, &data.train, order, &mut cost).await.is_err()
                && cost.parameter_series == 0
                && cost.rhs == 0,
            "invalid inverse fit reached field preparation"
        );
        rejected.push("fit");
    }
    if !matches!(ctx.device, Device::Cpu) {
        let mut data = Fixed::new(ctx, case, fixture).await?;
        data.train.targets[0] = Tensor::from_slice(&input, &[2, 2])?;
        let mut cost = Cost::default();
        ensure!(
            fit(&p, &known, &data.train, 3, &mut cost).await.is_err() && cost.rhs == 0,
            "foreign target accepted"
        );
        rejected.push("owner");
    }
    Ok(
        json!({"signed_zero_tailed_times":records(&targets).await?,"large_origin_grid":large.decimal_record().await?,
        "fixed_target_generator_history":"preserved","invalid_inputs_rejected":rejected}),
    )
}
pub(super) async fn verify(ctx: &Execution, producer: &Value) -> Result<Value> {
    let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/decimal_observations_512.json"))?;
    let tolerance = codec::value(&fixture["ordinary_relative_tolerance"])?;
    let tail_tolerance = codec::value(&fixture["tail_relative_tolerance"])?;
    let images = decimal_grid::images_with_nn(ctx)?;
    let boundaries = boundaries(ctx, &fixture).await?;
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../target/decimal-observations/workloads")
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
            println!("DECIMAL_OBSERVATION_FIT_OK {engine:?} {label}");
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
        "tail_differences":differences,"artifact_directory":directory,"scope":"host analytic observations; native finite P3 fitting and AD; two-update loss decrease"}),
    )
}
