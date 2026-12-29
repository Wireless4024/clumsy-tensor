//! Independent F32 HF Whisper references and explicit audio-conditioning contracts.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
    U24,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_transformer::{
    Logits,
    whisper::{
        Config,
        LoadOptions,
        Model,
    },
};
use serde::Deserialize;
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::PathBuf,
};
mod fixtures;
#[path = "support/lora.rs"]
mod lora;
#[path = "support/peft.rs"]
mod peft;

fn small_config() -> serde_json::Value {
    serde_json::json!({"model_type":"whisper", "architectures":["WhisperForConditionalGeneration"],
        "vocab_size":32, "num_mel_bins":80, "d_model":32, "encoder_layers":2, "decoder_layers":2,
        "encoder_attention_heads":4, "decoder_attention_heads":4,
        "encoder_ffn_dim":64, "decoder_ffn_dim":64,
        "max_source_positions":17, "max_target_positions":16,
        "activation_function":"gelu", "scale_embedding":false, "tie_word_embeddings":true,
        "is_encoder_decoder":true, "decoder_start_token_id":1, "eos_token_id":2,
        "pad_token_id":2, "bos_token_id":1, "dtype":"float32"})
}

#[clumsy_compute_macros::test]
async fn training_rejects_inference_memory_limits_before_weight_declaration() -> Result<()> {
    let config = Config::from_json(small_config())?;
    let source = SourceArchive::from_bytes(b"\x08\0\0\0\0\0\0\0{}      ")?;
    let options = LoadOptions {
        mode: clumsy_nn::LoadMode::Training,
        resident: clumsy_transformer::ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(1),
                ..Default::default()
            },
            retained_host_bytes: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let err = Model::from_archive(config, source, Device::Cpu, options)
        .await
        .unwrap_err();
    ensure!(
        err.to_string()
            .contains("phase memory policy requires resident inference"),
        "{err}"
    );
    Ok(())
}

#[test]
fn hf_configuration_is_typed_and_bounded() -> Result<()> {
    let config = Config::from_json(small_config())?;
    assert_eq!(config.input_frames()?, 34);
    assert_eq!(Config::from_json(serde_json::to_value(&config)?)?, config);
    let mut without_defaults = small_config();
    for key in [
        "tie_word_embeddings",
        "scale_embedding",
        "is_encoder_decoder",
        "architectures",
        "dtype",
    ] {
        without_defaults.as_object_mut().unwrap().remove(key);
    }
    Config::from_json(without_defaults)?;
    let mut checkpoint = small_config();
    for (key, value) in [
        ("vocab_size", 51864),
        ("d_model", 384),
        ("encoder_layers", 4),
        ("decoder_layers", 4),
        ("encoder_attention_heads", 6),
        ("decoder_attention_heads", 6),
        ("encoder_ffn_dim", 1536),
        ("decoder_ffn_dim", 1536),
        ("max_source_positions", 1500),
        ("max_target_positions", 448),
        ("decoder_start_token_id", 50257),
        ("eos_token_id", 50256),
        ("pad_token_id", 50256),
        ("bos_token_id", 50256),
    ] {
        checkpoint[key] = value.into();
    }
    assert_eq!(Config::from_json(checkpoint)?.input_frames()?, 3000);
    Ok(())
}

#[test]
fn unsupported_geometry_and_policy_fail_before_loading() -> Result<()> {
    for (key, value) in [
        ("model_type", serde_json::json!("qwen3_5")),
        ("architectures", serde_json::json!(["WhisperForCausalLM"])),
        ("activation_function", serde_json::json!("gelu_new")),
        ("tie_word_embeddings", serde_json::json!(false)),
        ("scale_embedding", serde_json::json!(true)),
        ("is_encoder_decoder", serde_json::json!(false)),
        ("dtype", serde_json::json!("bfloat16")),
        ("torch_dtype", serde_json::json!("float16")),
        ("vocab_size", serde_json::json!(U24::MAX + 1)),
        ("num_mel_bins", serde_json::json!(0)),
        ("d_model", serde_json::json!(31)),
        ("d_model", serde_json::json!(2)),
        ("encoder_attention_heads", serde_json::json!(0)),
        ("decoder_attention_heads", serde_json::json!(3)),
        ("encoder_layers", serde_json::json!(0)),
        ("decoder_layers", serde_json::json!(0)),
        ("encoder_ffn_dim", serde_json::json!(0)),
        ("max_source_positions", serde_json::json!(1501)),
        ("max_target_positions", serde_json::json!(449)),
        ("decoder_start_token_id", serde_json::json!(32)),
        ("eos_token_id", serde_json::json!([2, 3])),
        ("pad_token_id", serde_json::json!(32)),
    ] {
        let mut invalid = small_config();
        invalid[key] = value;
        assert!(Config::from_json(invalid).is_err(), "{key}");
    }
    for json in [
        serde_json::Value::Null,
        serde_json::json!([]),
        serde_json::json!("whisper"),
    ] {
        assert!(Config::from_json(json).is_err());
    }
    let mut overflow = Config::from_json(small_config())?;
    overflow.max_source_positions = usize::MAX;
    assert!(overflow.input_frames().is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn f32_loading_rejects_other_physical_dtypes() -> Result<()> {
    let payload = [0u8; 2];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &payload)?;
    let bytes = safetensors::serialize([("model.encoder.conv1.weight", view)], None)?;
    let error = Model::from_archive(
        Config::from_json(small_config())?,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        LoadOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("dense F32 storage"), "{error:#}");
    Ok(())
}

#[derive(Deserialize)]
struct Case {
    name: String,
    tokens: Vec<u32>,
    input_features: String,
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct Reference {
    recipe: u32,
    tensor_file: String,
    cases: Vec<Case>,
}
fn fixture() -> PathBuf {
    fixtures::fixture("whisper")
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Whisper F32 model and mel features"]
async fn explicit_speech_weights_use_adjacent_config_not_default_weights() -> Result<()> {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("whisper-sidecar-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    let dir = peft::Directory(path);
    for name in ["config.json", "model.safetensors"] {
        std::fs::copy(fixture().join(name), dir.0.join(name))?;
    }

    // The selected weights have no metadata and a zero tied output projection.
    let bytes = std::fs::read(dir.0.join("model.safetensors"))?;
    let archive = safetensors::SafeTensors::deserialize(&bytes)?;
    let mut tensors = archive.tensors();
    let (_, tied) = tensors
        .iter_mut()
        .find(|(name, _)| name == "model.decoder.embed_tokens.weight")
        .context("missing tied token table")?;
    let zeros = vec![0; tied.data().len()];
    *tied = safetensors::tensor::TensorView::new(tied.dtype(), tied.shape().to_vec(), &zeros)?;
    let selected = "selected.safetensors";
    let weight_map: BTreeMap<_, _> = archive.names().into_iter().map(|name| (name, selected)).collect();
    std::fs::write(dir.0.join(selected), safetensors::serialize(tensors, None)?)?;
    let index = "selected.index.json";
    std::fs::write(
        dir.0.join(index),
        serde_json::to_vec(&serde_json::json!({"weight_map": weight_map}))?,
    )?;

    let audio = SourceArchive::open(fixture().join("features.safetensors"))
        .await?
        .load_tensor("a", &Device::Cpu)
        .await?;
    let transcript = tokens(&[1, 3])?;
    let logits = async |path: PathBuf| {
        let model = Model::load(path, Device::Cpu).await?;
        values(&model.forward(&audio, &transcript, Logits::Last).await?).await
    };
    let default = logits(dir.0.clone()).await?;
    assert!(default.iter().any(|&x| x.is_finite() && x != 0.));
    for name in [selected, index] {
        assert_eq!(logits(dir.0.join(name)).await?, vec![0.; default.len()], "{name}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Whisper F32 model and mel features"]
async fn whisper_teacher_forced_adapters() -> Result<()> {
    let device = Device::from_env()?;
    let audio = SourceArchive::open(fixture().join("features.safetensors"))
        .await?
        .load_tensor("a", &device)
        .await?;
    let transcript = tokens(&[1, 3, 7, 11, 5, 19])?;
    let baseline = Model::load(fixture(), device.clone())
        .await?
        .forward(&audio, &transcript, Logits::All)
        .await?;
    for scope in [
        "model.encoder.layers.0.self_attn.q_proj",
        "model.decoder.layers.0.encoder_attn.q_proj",
    ] {
        let model = Model::load_with_options(
            fixture(),
            device.clone(),
            LoadOptions {
                mode: clumsy_nn::LoadMode::Training,
                lora: Some(lora::config(scope)),
                ..Default::default()
            },
        )
        .await?;
        lora::qualify(scope, model.parameters()?, &baseline, async || {
            model.forward(&audio, &transcript, Logits::All).await
        })
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Whisper F32 model and mel features"]
async fn whisper_frozen_peft_cross_attention_values() -> Result<()> {
    let device = Device::from_env()?;
    let load = async |options| Model::load_with_options(fixture(), device.clone(), options).await;
    let scope = "model.decoder.layers.0.encoder_attn.v_proj";
    let config = lora::config(scope);
    let training = load(LoadOptions {
        mode: clumsy_nn::LoadMode::Training,
        lora: Some(config.clone()),
        ..Default::default()
    })
    .await?;
    let audio = SourceArchive::open(fixture().join("features.safetensors"))
        .await?
        .load_tensor("a", &device)
        .await?;
    let transcript = tokens(&[1, 3, 7, 11, 5, 19, 4])?;
    let prefix = &transcript[..transcript.len() - 1];
    let logits = training.forward(&audio, prefix, Logits::All).await?;
    let targets = Tensor::from_slice_on(&transcript[1..], &[prefix.len()], &device).await?;
    let gradients = backward(
        &cross_entropy(&logits, &targets, -1, Reduction::Mean).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    let parameters = training.parameters()?;
    let mut optimizer = clumsy_nn::AdamW::new(
        parameters.clone(),
        clumsy_nn::AdamWConfig {
            weight_decay: 0.,
            ..Default::default()
        },
        clumsy_nn::VarBuilder::from_store(clumsy_nn::VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(optimizer.step(&gradients).await?, 2);
    let a = parameters.get(&format!("{scope}.lora.a.weight"))?.variable().tensor();
    let b = parameters.get(&format!("{scope}.lora.b.weight"))?.variable().tensor();
    let mut weights = peft::factors(scope, a, b, DType::F32).await?;
    let metadata = peft::config(
        config.rank,
        config.alpha,
        serde_json::json!({
            "task_type": "SEQ_2_SEQ_LM", "target_modules": ["v_proj"]
        }),
    );
    let scratch = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let directory = peft::directory(scratch, &metadata, &weights).await?;
    let adapter = clumsy_nn::peft::AdapterFile::open(&directory.0).await?;
    let mut wrong_width = training.config().clone();
    wrong_width.d_model *= 2;
    assert!(wrong_width.validate_decoder_adapter(&adapter).is_err());
    let adapted = load(LoadOptions {
        adapter: Some(adapter),
        ..Default::default()
    })
    .await?;
    assert!(adapted.parameters().is_err());
    let actual = adapted.forward(&audio, prefix, Logits::All).await?;
    assert!(!actual.requires_grad());
    let trained = training.forward(&audio, prefix, Logits::All).await?;
    compare(&actual, &trained, "frozen_peft_vs_training").await?;
    let bare = load(LoadOptions::default())
        .await?
        .forward(&audio, prefix, Logits::All)
        .await?;
    assert_ne!(to_le_bytes(&actual).await?, to_le_bytes(&bare).await?);
    let encoder = adapted.encode(&audio).await?;
    let prepared = adapted.prepare_decoder(&encoder).await?;
    for prefix in [&prefix[..1], prefix] {
        let cached = prepared.decode(prefix, Logits::Last).await?;
        let fresh = adapted.decode(&encoder, prefix, Logits::Last).await?;
        assert_eq!(to_le_bytes(&cached).await?, to_le_bytes(&fresh).await?);
    }

    // Never silently apply just the decoder half of an adapter for both towers.
    let unsupported = "model.encoder.layers.0.self_attn.v_proj";
    weights.extend(peft::factors(unsupported, a, b, DType::F32).await?);
    let mixed = peft::directory(scratch, &metadata, &weights).await?;
    let err = load(LoadOptions {
        adapter: Some(clumsy_nn::peft::AdapterFile::open(&mixed.0).await?),
        ..Default::default()
    })
    .await
    .unwrap_err();
    ensure!(format!("{err:#}").contains(unsupported), "{err:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "seeded HF gradient reference: see clumsy-transformer/MANUAL_TESTS.md"]
async fn whisper_teacher_forced_backward() -> Result<()> {
    let device = Device::from_env()?;
    let model = Model::load_with_options(
        fixture(),
        device.clone(),
        LoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            ..Default::default()
        },
    )
    .await?;
    let mut features = SourceArchive::open(fixture().join("features.safetensors")).await?;
    let audio = features.load_tensor("a", &device).await?;
    let mut reference = SourceArchive::open(fixture().join("training-f32-cuda.safetensors")).await?;
    let transcript = tokens(&[1, 3, 7, 11, 5, 19, 4])?;
    let len = transcript.len() - 1;
    let logits = model.forward(&audio, &transcript[..len], Logits::All).await?;
    let targets = Tensor::from_slice_on(&transcript[1..], &[len], &device).await?;
    let loss = cross_entropy(&logits, &targets, -1, Reduction::Mean).await?;
    compare(
        &logits.detach(),
        &reference.load_tensor("logits", &Device::Cpu).await?,
        "training.logits",
    )
    .await?;
    compare(
        &loss.detach(),
        &reference.load_tensor("loss", &Device::Cpu).await?,
        "training.loss",
    )
    .await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    let parameters = model.parameters()?;
    ensure!(
        reference.tensors().len() == parameters.len() + 2,
        "HF parameter set differs"
    );
    for parameter in &parameters {
        let name = parameter.name();
        let tensor = parameter.variable().tensor();
        let gradient = gradients
            .get(tensor)?
            .with_context(|| format!("missing gradient for {name}"))?;
        if matches!(name, "model.encoder.conv1.weight" | "model.decoder.embed_tokens.weight") {
            ensure!(
                values(gradient).await?.iter().any(|&x| x != 0.),
                "{name}: disconnected from transcript loss"
            );
        }
        compare(
            gradient,
            &reference.load_tensor(&format!("grad.{name}"), &Device::Cpu).await?,
            name,
        )
        .await?;
    }
    let tied = parameters.get("model.decoder.embed_tokens.weight")?.variable().tensor();
    let before = values(&tied.detach()).await?;
    let mut optimizer = clumsy_nn::AdamW::new(
        parameters.clone(),
        clumsy_nn::AdamWConfig {
            weight_decay: 0.,
            ..Default::default()
        },
        clumsy_nn::VarBuilder::from_store(clumsy_nn::VarStore::new(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    ensure!(
        optimizer.step(&gradients).await? == parameters.len(),
        "incomplete AdamW step"
    );
    let after = values(&tied.detach()).await?;
    ensure!(
        after.iter().all(|v| v.is_finite()) && before != after,
        "tied decoder weight did not update"
    );
    println!(
        "WHISPER_BACKWARD {device:?}: {} named gradients; AdamW changed the tied decoder weight",
        parameters.len()
    );
    Ok(())
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Whisper F32 model and mel features"]
async fn whisper_q8_0_cross_attention_value() -> Result<()> {
    const WEIGHT: &str = "model.decoder.layers.1.encoder_attn.v_proj.weight";
    let device = Device::from_env()?;
    let model = Model::load_with_options(
        fixture(),
        device.clone(),
        LoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            cross_attention_value_qat: Some((1, clumsy_nn::QuantizedFormat::Q8_0)),
            ..Default::default()
        },
    )
    .await?;
    let audio = SourceArchive::open(fixture().join("features.safetensors"))
        .await?
        .load_tensor("a", &device)
        .await?;
    let transcript = tokens(&[1, 3, 7, 11, 5, 19, 4])?;
    let prefix = &transcript[..transcript.len() - 1];
    let parameters = model.parameters()?;
    assert_eq!(parameters.len(), 1);
    let master = parameters.get(WEIGHT)?.variable().tensor().clone();
    assert_eq!(master.dtype(), DType::F32);
    let initial = to_le_bytes(&master).await?;
    let logits = model.forward(&audio, prefix, Logits::All).await?;
    let before = to_le_bytes(&logits).await?;
    let targets = Tensor::from_slice_on(&transcript[1..], &[prefix.len()], &device).await?;
    let loss = cross_entropy(&logits, &targets, -1, Reduction::Mean).await?;
    assert_eq!(loss.dtype(), DType::F32);
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    let mut optimizer = clumsy_nn::AdamW::new(
        parameters,
        clumsy_nn::AdamWConfig {
            learning_rate: 0.01,
            weight_decay: 0.,
            ..Default::default()
        },
        clumsy_nn::VarBuilder::from_store(clumsy_nn::VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(optimizer.step(&gradients).await?, 1);
    assert_ne!(initial, to_le_bytes(&master).await?);
    let trained = model.forward(&audio, prefix, Logits::All).await?;
    assert!(values(&trained).await?.iter().all(|v| v.is_finite()));
    let after = to_le_bytes(&trained).await?;
    assert_ne!(before, after);

    let dir =
        peft::Directory(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("whisper-qat-{}", std::process::id())));
    std::fs::create_dir(&dir.0)?;
    std::fs::copy(fixture().join("config.json"), dir.0.join("config.json"))?;
    let file = dir.0.join("model.safetensors");
    model
        .placement()
        .export(
            &file,
            clumsy_nn::ExportRequest::Qat {
                mode: clumsy_nn::QatExport::Full,
                metadata: &Default::default(),
            },
        )
        .await?;
    let mut saved = SourceArchive::open(&file).await?;
    let mut base = SourceArchive::open(fixture()).await?;
    let state = saved.inspect_state()?;
    assert_eq!(state.state.len(), base.tensors().len());
    assert_eq!(
        state.state_info(WEIGHT)?.encoding,
        Some(clumsy_tensor::QuantizedFormat::Q8_0)
    );
    for entry in state.state {
        assert_eq!(entry.dtype, DType::F32);
        if entry.name.as_ref() != WEIGHT {
            let bytes = async |a: &mut SourceArchive<'_>| -> Result<Vec<u8>> {
                let range = a.range(&entry.name)?;
                let mut bytes = vec![0; range.len()];
                a.read_range(&range, &mut bytes).await?;
                Ok(bytes)
            };
            assert_eq!(bytes(&mut saved).await?, bytes(&mut base).await?, "{}", entry.name);
        }
    }
    let frozen = Model::load(&file, device).await?;
    assert!(frozen.parameters().is_err());
    let reopened = frozen.forward(&audio, prefix, Logits::All).await?;
    assert!(!reopened.requires_grad());
    assert_eq!(to_le_bytes(&reopened).await?, after);
    Ok(())
}

fn tokens(values: &[u32]) -> Result<Vec<U24>> {
    values
        .iter()
        .map(|&value| U24::checked(value).context("fixture token exceeds U24 capacity"))
        .collect()
}
async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn compare(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    ensure!(
        actual.dtype() == DType::F32 && expected.dtype() == DType::F32,
        "{name}: F32 storage changed"
    );
    ensure!(
        actual.shape() == expected.shape(),
        "{name}: {:?} != {:?}",
        actual.shape(),
        expected.shape()
    );
    let actual = values(actual).await?;
    let expected = values(expected).await?;
    let mut mismatches = 0;
    let mut maximum = 0f32;
    for (&a, &b) in actual.iter().zip(&expected) {
        ensure!(a.is_finite() && b.is_finite(), "{name}: non-finite output");
        let error = (a - b).abs();
        maximum = maximum.max(error);
        mismatches += usize::from(error > 3e-5 + 3e-5 * b.abs());
    }
    println!(
        "WHISPER_PARITY {name}: mismatch={mismatches}/{} max_abs={maximum:.9}",
        actual.len()
    );
    ensure!(mismatches == 0, "{name}: strict F32 element comparison failed");
    Ok(())
}

async fn check_references(device: Device, backend: &str) -> Result<()> {
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("reference-f32-{backend}.json")))?)?;
    ensure!(
        reference.recipe == 2 && reference.cases.len() == 5,
        "incomplete Whisper fixture recipe"
    );
    let mut answers = SourceArchive::open(fixture().join(reference.tensor_file)).await?;
    let model = Model::load(fixture(), device.clone()).await?;
    let mut outputs = BTreeMap::new();
    for case in &reference.cases {
        let features = answers.load_tensor(&case.input_features, &device).await?;
        let tokens = tokens(&case.tokens)?;
        let mut observed = Vec::new();
        let output = model
            .forward_observed(&features, &tokens, Logits::All, |name, value| {
                observed.push((name.to_owned(), value.clone()));
            })
            .await?;
        let expected_names: BTreeSet<_> = case.trace.iter().cloned().collect();
        let actual_names: BTreeSet<_> = observed.iter().map(|(name, _)| name.clone()).collect();
        assert_eq!(
            actual_names, expected_names,
            "{}: every independently observed stage",
            case.name
        );
        assert_eq!(observed.len(), actual_names.len(), "unique observations");
        for (name, actual) in observed {
            let name = format!("{}.{name}", case.name);
            let expected = answers.load_tensor(&name, &device).await?;
            compare(&actual, &expected, &name).await?;
        }
        assert_eq!(output.shape(), [tokens.len(), model.config().vocab_size]);
        assert!(!output.requires_grad());
        outputs.insert(case.name.clone(), output);
        assert_eq!(model.placement().stats()?.active_leases, 0);
    }
    compare(
        &outputs["a7"].narrow(0, 0, 3)?,
        &outputs["a7_changed_tail"].narrow(0, 0, 3)?,
        "causal_suffix_isolation",
    )
    .await?;
    let a = values(&outputs["a7"]).await?;
    let b = values(&outputs["b7"]).await?;
    ensure!(
        a.iter().zip(&b).any(|(a, b)| (a - b).abs() > 3e-4),
        "encoder conditioning did not affect logits"
    );
    let case = reference
        .cases
        .iter()
        .find(|case| case.name == "a7")
        .context("missing a7 case")?;
    let features = answers.load_tensor(&case.input_features, &device).await?;
    let tokens = tokens(&case.tokens)?;
    let encoder = model.encode(&features).await?;
    assert_eq!(
        encoder.shape(),
        [model.config().max_source_positions, model.config().d_model]
    );
    let split = model.decode(&encoder, &tokens, Logits::All).await?;
    compare(&split, &outputs["a7"], "split_encoder_decoder_and_request_isolation").await?;
    let last = model.decode(&encoder, &tokens, Logits::Last).await?;
    compare(&last, &split.narrow(0, tokens.len() - 1, 1)?, "last_only_projection").await?;
    let prepared = model.prepare_decoder(&encoder).await?;
    for length in [1, tokens.len()] {
        let prefix = &tokens[..length];
        let actual = prepared.decode(prefix, Logits::Last).await?;
        let expected = model.decode(&encoder, prefix, Logits::Last).await?;
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
    }
    let unpadded = features.transpose(0, 1)?.contiguous().await?.transpose(0, 1)?;
    compare(&model.encode(&unpadded).await?, &encoder, "strided_mel_input").await?;
    check_invalid_inputs(&model, &features, &encoder, &tokens).await?;
    check_declared_tied_weights(&model).await?;
    let unpacked = Model::load_with_options(
        fixture(),
        device.clone(),
        LoadOptions {
            resident: clumsy_transformer::ResidentOptions {
                weight_block_bytes: None,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .await?;
    compare(
        &unpacked.forward(&features, &tokens, Logits::Last).await?,
        &last,
        "unpacked_file_loading",
    )
    .await?;
    if !matches!(device, Device::Cpu) {
        let foreign = features.to_device(&Device::Cpu).await?;
        assert!(
            model.encode(&foreign).await.is_err(),
            "reject inputs from a different device owner"
        );
        let foreign = encoder.to_device(&Device::Cpu).await?;
        assert!(model.decode(&foreign, &tokens, Logits::Last).await.is_err());
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}

async fn check_invalid_inputs(model: &Model, features: &Tensor, encoder: &Tensor, tokens: &[U24]) -> Result<()> {
    for invalid in [
        features.narrow(0, 0, 1)?,
        features.narrow(1, 0, features.layout().dim(1) - 1)?,
        features.to_dtype(DType::BF16).await?,
        features.with_grad()?,
    ] {
        assert!(model.encode(&invalid).await.is_err());
        assert!(model.forward(&invalid, tokens, Logits::Last).await.is_err());
    }
    for invalid in [
        encoder.narrow(0, 0, 1)?,
        encoder.transpose(0, 1)?,
        encoder.to_dtype(DType::BF16).await?,
        encoder.with_grad()?,
    ] {
        assert!(model.decode(&invalid, tokens, Logits::Last).await.is_err());
    }
    for invalid in [
        Vec::new(),
        vec![U24::new(1); model.config().max_target_positions + 1],
        vec![U24::new(model.config().vocab_size as u32)],
        vec![U24::new(U24::MAX)],
    ] {
        assert!(model.decode(encoder, &invalid, Logits::Last).await.is_err());
        assert!(model.forward(features, &invalid, Logits::Last).await.is_err());
    }
    let maximum = vec![U24::new(1); model.config().max_target_positions];
    let result = model.decode(encoder, &maximum, Logits::Last).await?;
    assert_eq!(result.shape(), [1, model.config().vocab_size]);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}

async fn check_declared_tied_weights(model: &Model) -> Result<()> {
    let source = SourceArchive::open(fixture()).await?;
    let expected: BTreeSet<_> = source.tensors().keys().cloned().collect();
    ensure!(
        !expected.contains("proj_out.weight"),
        "fixture must omit the duplicate tied projection payload"
    );
    let report = model.placement().report()?;
    let declared: BTreeSet<_> = report
        .groups
        .iter()
        .flat_map(|group| group.members.iter().cloned())
        .collect();
    assert_eq!(
        declared, expected,
        "declare every checkpoint tensor under its canonical name"
    );
    let tied: Vec<_> = report
        .groups
        .iter()
        .filter(|group| {
            group
                .members
                .iter()
                .any(|name| name.as_ref() == "model.decoder.embed_tokens.weight")
        })
        .collect();
    assert_eq!(tied.len(), 1, "one canonical tied embedding group");
    assert_eq!(&*tied[0].members, &["model.decoder.embed_tokens.weight".into()]);
    let payload: u64 = source.tensors().values().map(|tensor| tensor.length as u64).sum();
    assert_eq!(
        report.weight_bytes.values().sum::<u64>(),
        payload,
        "tied projection does not duplicate physical weights"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires independently generated F32 HF Whisper fixture"]
async fn cpu_whisper_reference_strict() -> Result<()> {
    check_references(Device::Cpu, "cpu").await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and independently generated F32 HF Whisper fixture"]
async fn cuda_whisper_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_references(device, "cuda").await
}

#[clumsy_compute_macros::test]
#[ignore = "requires independently generated F32 HF Whisper fixture"]
async fn archive_errors_leave_retryable_loading() -> Result<()> {
    let config = Config::from_json(serde_json::from_slice(&std::fs::read(fixture().join("config.json"))?)?)?;
    let bytes = std::fs::read(fixture().join("model.safetensors"))?;
    let archive = safetensors::SafeTensors::deserialize(&bytes)?;
    let views = archive
        .names()
        .into_iter()
        .filter(|name| *name != "model.decoder.embed_tokens.weight")
        .map(|name| Ok((name, archive.tensor(name)?)))
        .collect::<Result<Vec<_>>>()?;
    let missing = safetensors::serialize(views, None)?;
    assert!(
        Model::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&missing)?,
            Device::Cpu,
            LoadOptions::default()
        )
        .await
        .is_err()
    );
    assert!(
        Model::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            Device::Cpu,
            LoadOptions {
                resident: clumsy_transformer::ResidentOptions {
                    weight_budget: 1,
                    ..Default::default()
                },
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    let model = Model::from_archive(
        config,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        LoadOptions::default(),
    )
    .await?;
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_whisper_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_references(device, "cuda").await
}
