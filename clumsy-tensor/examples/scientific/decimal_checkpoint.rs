//! Lossless state continuation and reference exports through the shared application codecs.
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

fn parse(values: &Value) -> Result<Vec<Decimal>> {
    values
        .as_array()
        .context("decimal array")?
        .iter()
        .map(codec::value)
        .collect()
}
async fn flat(tensors: &[Tensor]) -> Result<Value> {
    let mut values = Vec::new();
    for tensor in tensors {
        values.extend(decimal_values(tensor).await?.into_iter().map(codec::parts));
    }
    Ok(json!(values))
}
async fn records(tensors: &[Tensor]) -> Result<Value> {
    let mut records = Vec::new();
    for tensor in tensors {
        records.push(codec::tensor_record(tensor).await?);
    }
    Ok(json!(records))
}
fn reject<T>(result: Result<T>, label: &str, errors: &mut Vec<Value>) -> Result<()> {
    match result {
        Ok(_) => anyhow::bail!("{label}: invalid input accepted"),
        Err(error) => errors.push(json!({"case":label,"error":error.to_string()})),
    }
    Ok(())
}
async fn initial(ctx: &Execution, case: &Value, fixture: &Value) -> Result<Vec<Tensor>> {
    let raw = parse(&case["initial"])?;
    let corpus = parse(&fixture["codec_pairs"])?;
    Ok(vec![
        ctx.tensor(&raw[..6], &[2, 3]).await?,
        ctx.scalar(raw[6]).await?,
        ctx.scalar(raw[7]).await?,
        ctx.tensor(&corpus, &[corpus.len()]).await?,
        ctx.tensor::<Decimal>(&[], &[0, 3]).await?,
    ])
}
fn protocol(case: &Value, fixture: &Value) -> Value {
    json!({"task":"decimal-checkpoint-verify-v1","optimizer":"fixed-sgd-v1","rate":fixture["rate"],
        "objective":"weight * sum(active_raw^2) / 2","sampler":"1 + (splitmix64-v1 % 2)",
        "active_roles":["raw_coordinates","raw_amplitude","raw_viscosity"],"preserved_roles":["literal_codec_pairs","empty"],
        "case":case["label"],"initial":case["initial"],"center":case["center"],"scale":case["scale"],
        "evaluation":"amplitude * normalized_coordinates^3; physical jets and PDE residual",
        "fixture_sha256":experiment::sha256(include_bytes!("../../tests/fixtures/decimal_checkpoint_512.json"))})
}
async fn run(
    ctx: &Execution,
    options: &Options,
    target: usize,
    case: &Value,
    fixture: &Value,
    producer: &Value,
) -> Result<(Vec<Tensor>, Value)> {
    let template = initial(ctx, case, fixture).await?;
    let (session, mut p, state) =
        Session::begin(options, target, protocol(case, fixture), &template, Some(0), producer).await?;
    ensure!(
        p.iter()
            .all(|p| p.gradient_spec().is_none() && p.device().same_device(&ctx.device.as_ref())),
        "restored state retained graph or changed owner"
    );
    let initial = records(&p).await?;
    let mut rng = Random(state.context("sampler state")?);
    let mut trace = Vec::new();
    let rate = codec::value(&fixture["rate"])?;
    let tolerance = codec::value(&fixture["ordinary_relative_tolerance"])?;
    for step in session.start..session.end {
        let weight = 1 + (rng.next() % 2) as usize;
        let active = leaves(&p[..3])?;
        let mut sum = active[0].sqr().await?.sum(.., false).await?;
        for tensor in &active[1..] {
            sum = sum.add(&tensor.sqr().await?.sum(.., false).await?).await?;
        }
        let loss = sum.mul_scalar(integer(weight)).await?.div_scalar(integer(2)).await?;
        let gradient = grad(&loss, &active.iter().collect::<Vec<_>>()).await?;
        let expected = &case["trace"][step];
        let gradient_parts = flat(&gradient).await?;
        ensure!(
            gradient_parts == expected["gradient"],
            "training gradient changed exact decimal state"
        );
        decimal_grid::close_decimal(
            decimal_number(&loss).await?,
            codec::value(&expected["loss"])?,
            tolerance,
            true,
            "training loss",
        )?;
        no_grad(async {
            for i in 0..3 {
                p[i] = p[i].sub(&gradient[i].mul_scalar(rate).await?).await?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await?;
        let state_parts = flat(&p[..3]).await?;
        ensure!(
            state_parts == expected["state"] && json!(weight) == expected["weight"] && json!(rng.0) == expected["rng"],
            "sampled update reference mismatch"
        );
        trace.push(
            json!({"iteration":step+1,"weight":weight,"rng":rng.0,"loss":codec::parts(decimal_number(&loss).await?),
            "gradient":gradient_parts,"state":state_parts}),
        );
    }
    ensure!(
        codec::tensor_record(&p[3]).await?["values"] == fixture["codec_pairs"] && p[4].layout().dims().eq([0, 3]),
        "preserved blocks changed"
    );
    let state = session.finish(&p, Some(rng.0)).await?;
    Ok((p, json!({"initial":initial,"state":state,"rng":rng.0,"trace":trace})))
}
async fn observe(
    ctx: &Execution,
    tensor: &Tensor,
    expected: &Value,
    label: &str,
    name: &str,
    observations: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<()> {
    ensure!(
        tensor.dtype() == DType::DECIMAL512 && tensor.device().same_device(&ctx.device.as_ref()),
        "{name}: dtype/owner"
    );
    ensure!(
        tensor.gradient_spec().is_none_or(|g| g.dtype() == DType::DECIMAL512),
        "{name}: cotangent dtype"
    );
    let actual = decimal_values(tensor).await?;
    let expected = expected.as_array().context("reference values")?;
    ensure!(actual.len() == expected.len(), "{name}: reference size");
    for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        decimal_grid::close_decimal(actual, codec::value(expected)?, tolerance, true, name)?;
        observations
            .push(json!({"case":label,"name":format!("{name}_{i}"),"actual":codec::parts(actual),"expected":expected}));
    }
    Ok(())
}
async fn heldout(
    ctx: &Execution,
    p: &[Tensor],
    case: &Value,
    path: &Path,
    producer: &Value,
    observations: &mut Vec<Value>,
    tolerance: Decimal,
) -> Result<Value> {
    let raw = leaves(&p[..3])?;
    let norm = physics::Normalize::<Decimal> {
        center: parse(&case["center"])?.try_into().unwrap(),
        scale: parse(&case["scale"])?.try_into().unwrap(),
    };
    let x = raw[0].sqr().await?;
    let amplitude = raw[1].sqr().await?;
    let viscosity = raw[2]
        .sqr()
        .await?
        .add(&ctx.scalar(codec::value(&json!(["1", 2]))?).await?)
        .await?;
    let normalized = norm.apply(&x).await?;
    let jet = physics::jets(&x, async |x| {
        let z = norm.apply(x).await?;
        amplitude.mul(&z.sqr().await?.mul(&z).await?).await
    })
    .await?;
    let residual = physics::residual(&jet, &viscosity).await?;
    let loss = physics::residual_loss(&residual).await?;
    let gradient = grad_graph(&loss, &raw.iter().collect::<Vec<_>>()).await?;
    let tensors = [
        ("normalized", &normalized),
        ("value", &jet.value),
        ("dxx", &jet.dxx),
        ("dyy", &jet.dyy),
        ("residual", &residual),
        ("loss", &loss),
        ("gradient_coordinates", &gradient[0]),
        ("gradient_amplitude", &gradient[1]),
        ("gradient_viscosity", &gradient[2]),
    ];
    let metadata = json!({"case":case["label"],"scope":"fresh graph built from restored values"});
    let hash = codec::write_export(path, &ctx.device, &tensors, &metadata, producer).await?;
    let expected_shapes = tensors
        .iter()
        .map(|(name, tensor)| (*name, tensor.layout().dims().collect()))
        .collect::<Vec<_>>();
    let (imported, payload) = codec::read_export(path, &ctx.device, &expected_shapes).await?;
    ensure!(
        payload["metadata"] == metadata
            && &payload["producer"] == producer
            && experiment::sha256(&fs::read(path)?) == hash,
        "export provenance/hash"
    );
    for ((_, original), imported) in tensors.iter().zip(&imported) {
        ensure!(
            codec::tensor_record(original).await? == codec::tensor_record(imported).await?
                && imported.gradient_spec().is_none()
                && imported.device().same_device(&ctx.device.as_ref()),
            "export import changed logical snapshot"
        );
    }
    // Exporting the live first gradients must leave their later graph derivatives usable.
    let later = grad(&gradient[2], &[&raw[1], &raw[2]]).await?;
    let probe = jet
        .dxx
        .sum(.., false)
        .await?
        .add(&jet.dyy.sum(.., false).await?)
        .await?;
    let amplitude_gradient = grad_graph(&probe, &[&raw[1]]).await?.remove(0);
    let mixed = grad_graph(&amplitude_gradient, &[&raw[0]]).await?.remove(0);
    let third = grad(&mixed.sum(.., false).await?, &[&raw[1]]).await?.remove(0);
    let label = case["label"].as_str().unwrap();
    let expected = &case["expected"];
    for (name, tensor) in tensors {
        observe(ctx, tensor, &expected[name], label, name, observations, tolerance).await?;
    }
    for (name, tensor) in [
        ("later_viscosity_amplitude", &later[0]),
        ("later_viscosity_viscosity", &later[1]),
        ("jet_probe", &probe),
        ("jet_mixed_coordinates", &mixed),
        ("jet_third", &third),
    ] {
        observe(ctx, tensor, &expected[name], label, name, observations, tolerance).await?;
    }
    Ok(
        json!({"path":path,"sha256":hash,"tensor_names":expected_shapes.iter().map(|(name,_)|name).collect::<Vec<_>>(),
        "snapshot":"logical values and shape; fresh untracked import","later_graph_derivatives":"verified after export"}),
    )
}
async fn codec_boundaries(ctx: &Execution, fixture: &Value, dir: &Path, producer: &Value) -> Result<Value> {
    let pairs = &fixture["codec_pairs"];
    let values = parse(pairs)?;
    let tensor = ctx.tensor(&values, &[3, 6]).await?;
    let mut storage = vec![integer(19); 3];
    storage.extend(&values);
    let strided = ctx.tensor(&storage, &[7, 3]).await?.narrow(0, 1, 6)?.permute(&[1, 0])?;
    let scalar = ctx.scalar(values[17]).await?;
    let broadcast = scalar.broadcast_as(&[2, 3])?;
    let empty = ctx.tensor::<Decimal>(&[], &[0, 3]).await?;
    let tensors = [
        ("matrix", &tensor),
        ("offset_transposed", &strided),
        ("scalar", &scalar),
        ("broadcast", &broadcast),
        ("empty", &empty),
    ];
    let expected = tensors
        .iter()
        .map(|(name, tensor)| (*name, tensor.layout().dims().collect()))
        .collect::<Vec<_>>();
    let path = dir.join("codec.decimal.json");
    let hash = codec::write_export(&path, &ctx.device, &tensors, &json!({"literal_storage":true}), producer).await?;
    let (restored, _) = codec::read_export(&path, &ctx.device, &expected).await?;
    for ((_, original), restored) in tensors.iter().zip(&restored) {
        ensure!(
            codec::tensor_record(original).await? == codec::tensor_record(restored).await?
                && restored.gradient_spec().is_none()
                && restored.device().same_device(&ctx.device.as_ref()),
            "literal tensor roundtrip changed storage/owner"
        );
    }
    ensure!(
        codec::tensor_record(&tensor).await?["values"] == *pairs,
        "literal coefficient/scale corpus changed"
    );
    let expected_strided = (0..3)
        .flat_map(|column| (0..6).map(move |row| pairs[row * 3 + column].clone()))
        .collect::<Vec<_>>();
    ensure!(
        codec::tensor_record(&strided).await?["values"] == json!(expected_strided),
        "logical strided order/padding"
    );
    ensure!(
        codec::tensor_record(&broadcast).await?["values"] == json!(vec![pairs[17].clone(); 6]),
        "broadcast logical order"
    );
    let mut errors = Vec::new();
    for (i, bad) in [
        json!(null),
        json!({}),
        json!([]),
        json!(["1"]),
        json!(["1", 0, 0]),
        json!([1, 0]),
        json!(["1", 0.5]),
        json!(["1", "0"]),
        json!(["1", true]),
        json!(["1", 2147483648i64]),
        json!(["1", -2147483649i64]),
    ]
    .into_iter()
    .enumerate()
    {
        reject(codec::value(&bad), &format!("pair-{i}"), &mut errors)?;
    }
    for text in ["", "+1", "01", "-0", "1.0", "1e3", " 1", "−1", "é"] {
        reject(
            codec::value(&json!([text, 0])),
            &format!("coefficient-{text}"),
            &mut errors,
        )?;
    }
    let positive_overflow = pairs[15][0].as_str().unwrap().strip_prefix('-').unwrap();
    let mut magnitude = positive_overflow.as_bytes().to_vec();
    let last = magnitude.last_mut().unwrap();
    *last += 1;
    for text in [
        positive_overflow.to_owned(),
        format!("-{}", clumsy_simd::utf8::from_utf8_owned(magnitude)?),
        "1".repeat(146),
    ] {
        reject(codec::value(&json!([text, 0])), "coefficient-overflow", &mut errors)?;
    }
    let record = codec::tensor_record(&tensor).await?;
    for (key, bad) in [
        ("dtype", json!("F64")),
        ("encoding", json!("decimal-string")),
        ("shape", json!([18])),
        ("shape", json!([3, -6])),
        ("shape", json!([3, 6.0])),
        ("shape", json!("3,6")),
        ("values", json!([])),
        ("values", json!({})),
    ] {
        let mut bad_record = record.clone();
        bad_record[key] = bad;
        reject(
            codec::decode_record(&bad_record, &[3, 6]),
            &format!("record-{key}"),
            &mut errors,
        )?;
    }
    let mut bad = record.clone();
    bad["extra"] = json!(0);
    reject(codec::decode_record(&bad, &[3, 6]), "record-extra", &mut errors)?;
    let mut bad = record.clone();
    bad.as_object_mut().unwrap().remove("encoding");
    reject(codec::decode_record(&bad, &[3, 6]), "record-missing", &mut errors)?;
    reject(
        codec::decode_record(&codec::tensor_record(&scalar).await?, &[1]),
        "scalar-shape",
        &mut errors,
    )?;
    for shape in [vec![usize::MAX, 2], vec![0, usize::MAX, 2], vec![usize::MAX, 2, 0]] {
        let bad = json!({"dtype":"DECIMAL512","encoding":"coefficient-string/scale","shape":shape,"values":[]});
        reject(codec::decode_record(&bad, &shape), "shape-overflow", &mut errors)?;
    }
    let original = fs::read(&path)?;
    let envelope: Value = serde_json::from_slice(&original)?;
    for (i, (pointer, bad)) in [
        ("/schema", json!("unknown")),
        ("/payload/dtype", json!("F64")),
        ("/payload/backend", json!(0)),
        ("/payload/tensors/0/name", json!("../escape")),
        ("/payload/tensors/1/name", json!("matrix")),
        ("/payload/tensors/0/tensor/shape", json!([18])),
        ("/payload/tensors/0/tensor/values/0", json!(["01", 0])),
    ]
    .into_iter()
    .enumerate()
    {
        let mut bad_envelope = envelope.clone();
        *bad_envelope.pointer_mut(pointer).unwrap() = bad;
        bad_envelope["payload_sha256"] = json!(experiment::digest(&bad_envelope["payload"])?);
        let bad_path = dir.join(format!("export-invalid-{i}.json"));
        experiment::publish(&bad_path, &serde_json::to_vec_pretty(&bad_envelope)?)?;
        reject(
            codec::read_export(&bad_path, &ctx.device, &expected).await,
            &format!("export-{pointer}"),
            &mut errors,
        )?;
    }
    let mut newline = original.clone();
    newline.push(b'\n');
    let bad_path = dir.join("export-noncanonical.json");
    experiment::publish(&bad_path, &newline)?;
    reject(
        codec::read_export(&bad_path, &ctx.device, &expected).await,
        "export-canonical",
        &mut errors,
    )?;
    let mut bad = envelope;
    bad["payload_sha256"] = json!("0");
    let bad_path = dir.join("export-checksum.json");
    experiment::publish(&bad_path, &serde_json::to_vec_pretty(&bad)?)?;
    reject(
        codec::read_export(&bad_path, &ctx.device, &expected).await,
        "export-checksum",
        &mut errors,
    )?;
    reject(
        codec::write_export(&path, &ctx.device, &tensors, &json!({}), producer).await,
        "export-overwrite",
        &mut errors,
    )?;
    let absent = dir.join("unpublished.json");
    for tensors in [vec![("a", &tensor), ("a", &tensor)], vec![("../a", &tensor)]] {
        reject(
            codec::write_export(&absent, &ctx.device, &tensors, &json!({}), producer).await,
            "export-name",
            &mut errors,
        )?;
    }
    let foreign = ctx.scalar(1f64).await?;
    reject(
        codec::write_export(&absent, &ctx.device, &[("f64", &foreign)], &json!({}), producer).await,
        "export-dtype",
        &mut errors,
    )?;
    if !matches!(ctx.device, Device::Cpu) {
        let foreign = Tensor::from_slice(&[Decimal::ONE], &[])?;
        reject(
            codec::write_export(&absent, &ctx.device, &[("foreign", &foreign)], &json!({}), producer).await,
            "export-owner",
            &mut errors,
        )?;
    }
    ensure!(
        !absent.exists() && fs::read(&path)? == original,
        "failed export changed publication"
    );
    Ok(
        json!({"path":path,"sha256":hash,"literal_pairs":pairs.as_array().unwrap().len(),"tensor_records":expected.len(),"rejected":errors}),
    )
}
async fn session_boundaries(
    ctx: &Execution,
    case: &Value,
    fixture: &Value,
    path: &Path,
    dir: &Path,
    producer: &Value,
) -> Result<Value> {
    let p = initial(ctx, case, fixture).await?;
    let protocol = protocol(case, fixture);
    let original = fs::read(path)?;
    let envelope: Value = serde_json::from_slice(&original)?;
    let mut errors = Vec::new();
    let absent = dir.join("rejected-checkpoint.json");
    let mutations = [
        ("/schema", json!("unknown")),
        ("/payload/dtype", json!("F64")),
        ("/payload/backend", json!("OTHER")),
        ("/payload/producer", json!({})),
        ("/payload/protocol", json!({})),
        ("/payload/completed_updates", json!(0)),
        ("/payload/completed_updates", json!(1.5)),
        ("/payload/training_rng", Value::Null),
        ("/payload/training_rng/algorithm", json!("other")),
        ("/payload/training_rng/state", json!(-1)),
        ("/payload/parameters/0/index", json!(1)),
        ("/payload/parameters/0/shape", json!([6])),
        ("/payload/parameters/0/values", json!([])),
        ("/payload/parameters/0/encoding", json!("text")),
        ("/payload/parameters/0/values/0", json!(["1", 0, 0])),
        ("/payload/parameters", json!([])),
    ];
    for (i, (pointer, bad)) in mutations.into_iter().enumerate() {
        let mut bad_envelope = envelope.clone();
        *bad_envelope.pointer_mut(pointer).unwrap() = bad;
        bad_envelope["payload_sha256"] = json!(experiment::digest(&bad_envelope["payload"])?);
        let bad_path = dir.join(format!("checkpoint-invalid-{i}.json"));
        experiment::publish(&bad_path, &serde_json::to_vec_pretty(&bad_envelope)?)?;
        let options = Options {
            resume: Some(bad_path),
            checkpoint: Some(absent.clone()),
            ..Options::default()
        };
        reject(
            Session::begin(&options, 2, protocol.clone(), &p, Some(0), producer).await,
            &format!("checkpoint-{pointer}"),
            &mut errors,
        )?;
    }
    let mut corrupt = envelope;
    corrupt["payload_sha256"] = json!("0");
    let mut newline = original.clone();
    newline.push(b'\n');
    let duplicate =
        clumsy_simd::utf8::from_utf8_owned(original.clone())?.replacen("{\n", "{\n  \"schema\": \"duplicate\",\n", 1);
    for (name, bytes) in [
        ("checksum", serde_json::to_vec_pretty(&corrupt)?),
        ("canonical", newline),
        ("duplicate", duplicate.into_bytes()),
        ("truncated", original[..original.len() / 2].to_vec()),
    ] {
        let path = dir.join(format!("checkpoint-{name}.json"));
        experiment::publish(&path, &bytes)?;
        reject(
            Session::begin(
                &Options {
                    resume: Some(path),
                    ..Options::default()
                },
                2,
                protocol.clone(),
                &p,
                Some(0),
                producer,
            )
            .await,
            name,
            &mut errors,
        )?;
    }
    let options = Options {
        resume: Some(path.to_owned()),
        ..Options::default()
    };
    reject(
        Session::begin(&options, 1, protocol.clone(), &p, Some(0), producer).await,
        "target-before-saved",
        &mut errors,
    )?;
    reject(
        Session::begin(&options, 2, protocol.clone(), &p, None, producer).await,
        "unexpected-rng",
        &mut errors,
    )?;
    reject(
        Session::begin(
            &Options {
                evaluate_only: true,
                ..Options::default()
            },
            2,
            protocol.clone(),
            &p,
            Some(0),
            producer,
        )
        .await,
        "replay-without-resume",
        &mut errors,
    )?;
    let f64_value = ctx.scalar(1f64).await?;
    let f32_value = ctx.scalar(1f32).await?;
    reject(
        Session::begin(
            &Options::default(),
            2,
            protocol.clone(),
            &[f32_value],
            Some(0),
            producer,
        )
        .await,
        "unsupported-dtype",
        &mut errors,
    )?;
    reject(
        Session::begin(
            &Options::default(),
            2,
            protocol.clone(),
            &[p[0].clone(), f64_value.clone()],
            Some(0),
            producer,
        )
        .await,
        "mixed-dtype",
        &mut errors,
    )?;
    reject(
        Session::begin(
            &options,
            2,
            protocol.clone(),
            std::slice::from_ref(&f64_value),
            Some(0),
            producer,
        )
        .await,
        "decimal-as-f64",
        &mut errors,
    )?;
    let (session, _, _) = Session::begin(&Options::default(), 2, protocol.clone(), &p, Some(0), producer).await?;
    reject(session.finish(&p, None).await, "finish-rng", &mut errors)?;
    reject(session.finish(&p[..4], Some(0)).await, "finish-shape", &mut errors)?;
    let mut wrong = p.clone();
    wrong[1] = f64_value;
    reject(session.finish(&wrong, Some(0)).await, "finish-dtype", &mut errors)?;
    if !matches!(ctx.device, Device::Cpu) {
        let mut wrong = p.clone();
        wrong[1] = Tensor::from_slice(&[Decimal::ONE], &[])?;
        reject(
            Session::begin(&Options::default(), 2, protocol.clone(), &wrong, Some(0), producer).await,
            "template-owner",
            &mut errors,
        )?;
        reject(session.finish(&wrong, Some(0)).await, "finish-owner", &mut errors)?;
    }
    let oversized = dir.join("oversized.json");
    let file = fs::File::create(&oversized)?;
    file.set_len(64 * 1024 * 1024 + 1)?;
    drop(file);
    reject(
        Session::begin(
            &Options {
                resume: Some(oversized.clone()),
                ..Options::default()
            },
            2,
            protocol,
            &p,
            Some(0),
            producer,
        )
        .await,
        "checkpoint-size",
        &mut errors,
    )?;
    reject(
        codec::read_export(&oversized, &ctx.device, &[]).await,
        "export-size",
        &mut errors,
    )?;
    fs::remove_file(oversized)?;
    reject(
        Options {
            checkpoint: Some(path.to_owned()),
            ..Options::default()
        }
        .validate(true, &None),
        "existing-destination",
        &mut errors,
    )?;
    reject(
        Options {
            checkpoint: Some(absent.clone()),
            ..Options::default()
        }
        .validate(true, &Some(absent.clone())),
        "destination-collision",
        &mut errors,
    )?;
    ensure!(
        !absent.exists() && fs::read(path)? == original,
        "rejection changed saved state"
    );
    Ok(json!({"rejected":errors,"unchanged_checkpoint_sha256":experiment::sha256(&original)}))
}
async fn f64_format(ctx: &Execution, dir: &Path) -> Result<Value> {
    let words = [0u64, 1u64 << 63, 1, 0x3ff0000000000001];
    let p = vec![ctx.tensor(&words.map(f64::from_bits), &[2, 2]).await?];
    let producer = json!({"fixed":"f64-codec-control-v1"});
    let protocol = json!({"rate_bits":0.1f64.to_bits()});
    let path = dir.join("f64-format.json");
    let options = Options {
        checkpoint: Some(path.clone()),
        ..Options::default()
    };
    let (session, _, _) = Session::begin(&options, 2, protocol.clone(), &p, Some(7), &producer).await?;
    session.finish(&p, Some(u64::MAX)).await?;
    let payload = json!({"backend":ctx.backend(),"dtype":"F64","producer":producer,"protocol":protocol,"completed_updates":2,
        "parameters":[{"index":0,"shape":[2,2],"bits":words}],"training_rng":{"algorithm":"splitmix64-v1","state":u64::MAX}});
    let golden = serde_json::to_vec_pretty(
        &json!({"schema":"clumsy-experiment-checkpoint-v1","payload_sha256":experiment::digest(&payload)?,"payload":payload}),
    )?;
    ensure!(fs::read(&path)? == golden, "F64 canonical bytes changed");
    let (_, restored, rng) = Session::begin(
        &Options {
            resume: Some(path.clone()),
            evaluate_only: true,
            ..Options::default()
        },
        1,
        protocol,
        &p,
        Some(0),
        &producer,
    )
    .await?;
    ensure!(
        values(&restored[0]).await?.into_iter().map(f64::to_bits).eq(words) && rng == Some(u64::MAX),
        "F64 words or RNG changed"
    );
    ensure!(
        session.finish(&p, Some(7)).await.is_err() && fs::read(&path)? == golden,
        "checkpoint overwrite changed bytes"
    );
    Ok(
        json!({"path":path,"sha256":experiment::sha256(&golden),"bits":words,"fixed_producer_canonical_bytes":"unchanged"}),
    )
}
pub(super) async fn verify(ctx: &Execution, producer: &Value) -> Result<Value> {
    let fixture: Value = serde_json::from_str(include_str!("../../tests/fixtures/decimal_checkpoint_512.json"))?;
    let tolerance = codec::value(&fixture["ordinary_relative_tolerance"])?;
    let images = decimal_grid::images(ctx)?;
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target/decimal-checkpoint/runs")
        .join(format!(
            "{}-{}-{}",
            ctx.backend(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
            std::process::id()
        ));
    fs::create_dir_all(&directory)?;
    let directory = fs::canonicalize(directory)?;
    let codec = codec_boundaries(ctx, &fixture, &directory, producer).await?;
    let f64 = f64_format(ctx, &directory).await?;
    let mut cases = Vec::new();
    let mut observations = Vec::new();
    let mut admission = Value::Null;
    for case in fixture["cases"].as_array().unwrap() {
        let label = case["label"].as_str().unwrap();
        let dir = directory.join(label);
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
            producer,
        )
        .await?;
        let full_bytes = fs::read(&full_path)?;
        ensure!(
            full_bytes == fs::read(&resumed_path)? && full_bytes == fs::read(&replay_path)?,
            "full/resumed/replayed checkpoint bytes differ"
        );
        ensure!(
            first["trace"][0] == full["trace"][0]
                && resumed["trace"][0] == full["trace"][1]
                && replay["trace"] == json!([]),
            "continuation trace/replay mismatch"
        );
        ensure!(
            resumed["state"]["start_updates"] == 1
                && replay["state"]["start_updates"] == 2
                && replay["state"]["completed_updates"] == 2
                && replay["state"]["executed_updates"] == 0
                && replay["rng"] == case["rng"],
            "continuation counts/RNG"
        );
        ensure!(
            resumed["state"]["parent_checkpoint_sha256"] == json!(experiment::sha256(&fs::read(&first_path)?))
                && replay["state"]["parent_checkpoint_sha256"] == json!(experiment::sha256(&fs::read(&resumed_path)?)),
            "checkpoint lineage"
        );
        ensure!(
            flat(&restored[..3]).await? == case["final"],
            "restored final exact state"
        );
        let export = heldout(
            ctx,
            &restored,
            case,
            &dir.join("heldout.decimal.json"),
            producer,
            &mut observations,
            tolerance,
        )
        .await?;
        if admission.is_null() {
            admission = session_boundaries(ctx, case, &fixture, &full_path, &dir, producer).await?;
        }
        cases.push(json!({"case":label,"full":full,"first":first,"resumed":resumed,"replay":replay,"export":export,
            "checkpoints":{"full":full_path,"first":first_path,"resumed":resumed_path,"replay":replay_path},"identical_final_bytes":true}));
        println!("DECIMAL_CHECKPOINT_CASE_OK {label}");
    }
    Ok(
        json!({"status":"verified","precision":144,"oracle":fixture["oracle"],"ordinary_relative_tolerance":fixture["ordinary_relative_tolerance"],
        "images":images,"artifact_directory":directory,"codec":codec,"f64_format":f64,"admission":admission,"cases":cases,"records":observations}),
    )
}
