//! Independent BF16 references and trained Q8 retrieval checks.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    SourceArchive,
    Tensor,
    U24,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::{
    PretrainedOptions,
    qwen::qwen3_embedding::{
        Config,
        Embedder,
        LoadOptions,
        Model,
        TrainingWeights,
        WeightSource,
    },
};
use serde::Deserialize;
use std::path::PathBuf;
#[path = "support/lora.rs"]
mod lora;
#[path = "support/peft.rs"]
mod peft;
#[path = "support/replay.rs"]
mod replay;
mod support;

#[clumsy_compute_macros::test]
#[ignore = "requires a tiny dense BF16 Qwen3 embedding checkpoint"]
async fn pooled_embedding_adapter() -> Result<()> {
    check_pooled_adapter(None).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires a Q8_0 embedding GGUF and matching Qwen3 config"]
async fn gguf_pooled_embedding_adapter() -> Result<()> {
    check_pooled_adapter(Some(path("CLUMSY_EMBEDDING_GGUF")?.as_path())).await
}

#[cfg(feature = "hf-hub")]
fn cached_metadata(name: &str, config: &serde_json::Value) -> Result<(peft::Directory, PathBuf, PretrainedOptions)> {
    let cache = peft::Directory(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("embedding-hub-{name}-{}", std::process::id())),
    );
    let revision = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let snapshot = clumsy_transformer::pretrained::HubCache::model(&cache.0, "clumsy-test/embedding")
        .snapshots
        .join(revision);
    std::fs::create_dir_all(&snapshot)?;
    std::fs::write(snapshot.join("config.json"), serde_json::to_vec(config)?)?;
    std::fs::write(
        snapshot.join("tokenizer.json"),
        br#"{"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
    )?;
    // The snapshot has no default weights; the override must be sufficient.
    let options = PretrainedOptions {
        cache_dir: Some(cache.0.clone()),
        revision: Some(revision.into()),
        local_files_only: true,
        ..Default::default()
    };
    Ok((cache, snapshot, options))
}

#[cfg(feature = "hf-hub")]
#[clumsy_compute_macros::test]
async fn embedding_uses_override_instead_of_fetching_default_weights() -> Result<()> {
    let (cache, _, options) = cached_metadata("dense", &tiny_config())?;
    let weights = cache.0.join("override.safetensors");
    std::fs::write(&weights, tiny_weights()?)?;
    let source = WeightSource::Local(weights.clone());
    Embedder::resolve("clumsy-test/embedding", Some(&source), options.clone()).await?;
    let error = Embedder::resolve(weights.to_str().unwrap(), None, options)
        .await
        .err()
        .context("accepted a file instead of a directory")?;
    assert!(
        error.to_string().contains("expected a checkpoint directory"),
        "{error:#}"
    );
    Ok(())
}

#[cfg(all(feature = "hf-hub", feature = "ggml"))]
#[clumsy_compute_macros::test]
#[ignore = "requires a matching embedding GGUF and config; no network access"]
async fn cached_config_and_explicit_gguf_match_packed_embedding() -> Result<()> {
    let weights = path("CLUMSY_EMBEDDING_GGUF")?;
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path("CLUMSY_EMBEDDING_MODEL")?.join("config.json"))?)?;
    let (_cache, snapshot, options) = cached_metadata("gguf", &config)?;
    let selected = WeightSource::Local(weights.clone());
    let embedder = Embedder::resolve("clumsy-test/embedding", Some(&selected), options.clone()).await?;
    let device = Device::from_env()?;
    let packed = Model::from_archive(
        Config::from_json(config.clone())?,
        clumsy_nn::GgufArchive::open(weights)
            .await?
            .into_inference_weight_source()?,
        device.clone(),
        LoadOptions::default(),
    )
    .await?;
    let ids = [1, 7, 11, 63].map(U24::new).to_vec();
    let expected = packed.embedding(&ids, None).await?;
    drop(packed);
    assert_eq!(
        embedder.embed(&[ids], None, device, LoadOptions::default()).await?,
        [expected]
    );
    config["rope_parameters"] = serde_json::json!({"rope_theta":embedder.config().rope.rope_theta * 2.});
    std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&config)?)?;
    let error = Embedder::resolve("clumsy-test/embedding", Some(&selected), options)
        .await
        .err()
        .context("mismatched RoPE must be rejected")?;
    ensure!(error.to_string().contains("GGUF disagrees with config"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a tiny dense BF16 Qwen3 embedding checkpoint"]
async fn pooled_embedding_block_replay_matches_eager() -> Result<()> {
    check_block_replay(None).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires a Q8_0 embedding GGUF and matching Qwen3 config"]
async fn gguf_pooled_embedding_block_replay_matches_eager() -> Result<()> {
    check_block_replay(Some(path("CLUMSY_EMBEDDING_GGUF")?.as_path())).await
}

/// Replaying each decoder layer reproduces eager adapter training of the pooled embedding.
async fn check_block_replay(weights: Option<&std::path::Path>) -> Result<()> {
    let directory = PathBuf::from(std::env::var("CLUMSY_EMBEDDING_MODEL")?);
    let device = Device::from_env()?;
    let ids = [1, 2, 3, 63].map(U24::new);
    let run = async |replayed| -> Result<Vec<Vec<u8>>> {
        let adapters = clumsy_nn::LoraConfig {
            targets: ["layers.0.self_attn.q_proj", "layers.0.mlp.down_proj"]
                .map(Box::<str>::from)
                .into(),
            rank: 4,
            alpha: 8.,
        };
        let mut model =
            Model::load_for_training(&directory, weights, device.clone(), TrainingWeights::Lora(adapters)).await?;
        model.set_activation_checkpointing(replayed)?;
        let mut names = Vec::new();
        model
            .encode_observed(&ids, |name, _| names.push(name.to_owned()))
            .await?;
        replay::observed(&names, "layers.0", &[], replayed)?;
        replay::trajectory(model.parameters()?, &device, async || {
            let output = model.encode(&ids).await?;
            // A feature slice: the squared norm of the whole RMS-normalized state is nearly constant.
            let slice = output.narrow(0, 0, 16)?.to_dtype(clumsy_nn::DType::F32).await?;
            let loss = slice.mul(&slice).await?.mean(.., false).await?;
            Ok((output, loss))
        })
        .await
    };
    replay::same(&run(false).await?, &run(true).await?)?;
    ensure!(
        Model::load(&directory, weights, device)
            .await?
            .set_activation_checkpointing(true)
            .is_err(),
        "an inference load has no replayed layers"
    );
    Ok(())
}

async fn check_pooled_adapter(weights: Option<&std::path::Path>) -> Result<()> {
    const SCOPE: &str = "layers.0.self_attn.q_proj";
    let directory = PathBuf::from(std::env::var("CLUMSY_EMBEDDING_MODEL")?);
    let device = Device::from_env()?;
    let ids = [1, 2, 3, 63].map(U24::new);
    // Train on a feature slice, not the approximately constant squared norm of
    // the entire RMS-normalized hidden state.
    let forward = async |model: &Model| model.encode(&ids).await?.narrow(0, 0, 16);
    let base = Model::load(&directory, weights, device.clone()).await?;
    let baseline = base.encode(&ids).await?;
    drop(base);
    let model =
        Model::load_for_training(directory, weights, device, TrainingWeights::Lora(lora::config(SCOPE))).await?;
    if weights.is_some() {
        let bundle = model.placement().resource_bundle()?;
        let query = bundle
            .backings
            .iter()
            .flat_map(|b| &b.members)
            .find(|w| w.name.as_ref() == "blk.0.attn_q.weight")
            .context("missing resident GGUF query projection")?;
        ensure!(query.encoding == Some(clumsy_compute::encoding::QuantizedFormat::Q8_0));
    }
    let frozen = to_le_bytes(&baseline).await?;
    ensure!(to_le_bytes(&model.encode(&ids).await?).await? == frozen);
    lora::qualify(SCOPE, model.parameters()?, &baseline.narrow(0, 0, 16)?, async || {
        forward(&model).await
    })
    .await?;
    ensure!(to_le_bytes(&model.encode(&ids).await?).await? == frozen);
    Ok(())
}

fn tiny_config() -> serde_json::Value {
    serde_json::json!({"model_type":"qwen3","vocab_size":64,"hidden_size":32,"intermediate_size":96,
        "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        "max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":1000000.,"hidden_act":"silu"})
}
#[test]
fn rope_document_matches_the_qwen3_checkpoint_oracle() -> Result<()> {
    let reference: serde_json::Value = serde_json::from_str(include_str!("fixtures/rope_oracle.json"))?;
    for (name, probe) in reference["probes"]["qwen3"].as_object().context("Qwen3 probes")? {
        let mut json = tiny_config();
        let object = json.as_object_mut().unwrap();
        object.remove("rope_theta");
        object.extend(probe["members"].as_object().unwrap().clone());
        let config = Config::from_json(json)?;
        let saved = serde_json::to_value(&config)?;
        assert!(
            saved.get("rope_theta").is_none() && saved.get("rope_scaling").is_none(),
            "{name}"
        );
        assert_eq!(
            saved["rope_parameters"]["rope_theta"].as_f64(),
            probe["rope_parameters"]["rope_theta"].as_f64(),
            "{name}"
        );
        assert_eq!(saved["rope_parameters"]["rope_type"], probe["rope_type"], "{name}");
        use clumsy_transformer::rotary::{
            Frequencies,
            RopeClass,
        };
        let f = Frequencies::from_config(&RopeClass::TEXT, &config.rope, config.backbone.head_dim)?;
        let bits: Vec<u32> = serde_json::from_value(probe["inv_freq"].clone())?;
        assert_eq!(f.inverse.len(), bits.len());
        for (actual, expected) in f.inverse.iter().zip(bits.into_iter().map(f32::from_bits)) {
            assert!((actual - expected).abs() <= expected * 1e-5, "{name}");
        }
        assert_eq!(Config::from_json(saved)?, config);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn geometry_preserves_explicit_head_width_and_model_capacity() -> Result<()> {
    let mut config = Config::from_json(tiny_config())?;
    assert_ne!(
        config.backbone.head_dim,
        config.embedding.hidden_size / config.backbone.num_attention_heads
    );
    assert_eq!(config.dimensions(None)?, 32);
    assert!(config.dimensions(Some(31)).is_err());
    assert!(config.dimensions(Some(33)).is_err());
    config.edit_hf(|doc| doc["hidden_size"] = 48.into())?;
    assert_eq!((config.embedding.hidden_size, config.backbone.hidden_size), (48, 48));
    let flat = serde_json::to_value(&config)?;
    assert_eq!(flat["hidden_size"], 48);
    assert!(flat.get("backbone").is_none() && flat.get("embedding").is_none());
    assert_eq!(Config::from_json(flat.clone())?, config);
    config.edit_hf(|doc| doc["head_dim"] = 15.into())?;
    assert_eq!(serde_json::to_value(&config)?["head_dim"], 15);
    config.backbone.hidden_size += 1;
    assert!(serde_json::to_value(&config).is_err());
    let bytes = tiny_weights()?;
    for (key, value, reason) in [
        ("model_type", serde_json::json!("qwen3_moe"), "expected a dense Qwen3"),
        ("use_sliding_window", serde_json::json!(true), "full causal attention"),
        ("rope_scaling", serde_json::json!({"type":"linear"}), "rope_type Linear"),
    ] {
        let mut input = tiny_config();
        input[key] = value;
        let config = Config::from_json(input)?;
        let error = Model::from_archive(
            config,
            SourceArchive::from_bytes(&bytes)?,
            Device::Cpu,
            LoadOptions::default(),
        )
        .await
        .err()
        .context("unsupported model loaded")?;
        assert!(format!("{error:#}").contains(reason), "{key}: {error:#}");
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn vocabulary_keeps_the_u24_sentinel_out_of_the_token_table() -> Result<()> {
    let bytes = tiny_weights()?;
    for vocab in [U24::MAX as usize + 1, 0] {
        let mut input = tiny_config();
        input["vocab_size"] = vocab.into();
        // The size is data until a token table is built from it.
        let config = Config::from_json(input)?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let Err(error) = Model::from_archive(config, source, Device::Cpu, LoadOptions::default()).await else {
            panic!("a token table of {vocab} rows must be refused");
        };
        assert!(
            format!("{error:#}").contains("U24 token IDs reserve"),
            "{vocab}: {error:#}"
        );
    }
    Ok(())
}
fn tiny_weights() -> Result<Vec<u8>> {
    let mut tensors = Vec::new();
    let mut seed = 37u32;
    let mut add = |name: String, shape: Vec<usize>| {
        let bytes = (0..shape.iter().product::<usize>())
            .flat_map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = if name.contains("norm") {
                    1.
                } else {
                    (seed as i32 as f32) * (0.15 / i32::MAX as f32)
                };
                clumsy_nn::BF16::from_f32(v).to_bits().to_le_bytes()
            })
            .collect::<Vec<_>>();
        tensors.push((name, shape, bytes));
    };
    add("embed_tokens.weight".into(), vec![64, 32]);
    add("norm.weight".into(), vec![32]);
    for index in 0..2 {
        for (name, shape) in [
            ("input_layernorm", vec![32]),
            ("post_attention_layernorm", vec![32]),
            ("self_attn.q_norm", vec![16]),
            ("self_attn.k_norm", vec![16]),
            ("self_attn.q_proj", vec![64, 32]),
            ("self_attn.k_proj", vec![32, 32]),
            ("self_attn.v_proj", vec![32, 32]),
            ("self_attn.o_proj", vec![32, 64]),
            ("mlp.gate_proj", vec![96, 32]),
            ("mlp.up_proj", vec![96, 32]),
            ("mlp.down_proj", vec![32, 96]),
        ] {
            add(format!("layers.{index}.{name}.weight"), shape);
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            Ok((
                name.as_str(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, shape.clone(), bytes)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(safetensors::serialize(views, None)?)
}

#[clumsy_compute_macros::test]
async fn archive_loading_admits_retained_peer_backing() -> Result<()> {
    use clumsy_nn::resource::{
        Arena,
        Bundle,
        Denied,
        MemoryPolicy,
    };
    let config = Config::from_json(tiny_config())?;
    let bytes = tiny_weights()?;
    let source = SourceArchive::from_bytes(&bytes)?;
    let options = LoadOptions {
        resident: clumsy_transformer::ResidentOptions {
            phase_memory: MemoryPolicy {
                host_bytes: Some(1024 * 1024),
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let model = Model::from_archive(config.clone(), source.fork(), Device::Cpu, options.clone()).await?;
    assert_eq!(model.placement().stats()?.source.requested_bytes, 65984);
    drop(model);

    let mut peer = Bundle::default();
    let backing = peer.backing("retained_peer", Arena::Host { pinned: false }, 2 * 1024 * 1024);
    peer.component("retained_peer", [backing])?;
    let progress = clumsy_transformer::progress::LoadProgress::default();
    let options = LoadOptions {
        retained_resources: peer,
        resident: clumsy_transformer::ResidentOptions {
            progress: Some(progress.clone()),
            ..options.resident
        },
        ..options
    };
    let Err(error) = Model::from_archive(config, source, Device::Cpu, options).await else {
        panic!("retained peer backing must be admitted by the public archive loader");
    };
    assert!(error.downcast_ref::<Denied>().is_some(), "{error:#}");
    let snapshot = progress.snapshot();
    assert!(!snapshot.memory_admission.context("combined admission report")?.accepted);
    assert_eq!(snapshot.allocated_weight_bytes.values().sum::<u64>(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dense_contrastive_update_reloads_pooled_vector() -> Result<()> {
    contrastive_roundtrip(TrainingWeights::Dense, None).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn qat_contrastive_update_reloads_pooled_vector() -> Result<()> {
    let scope = "layers.0.self_attn.o_proj";
    contrastive_roundtrip(
        TrainingWeights::Qat {
            scopes: [scope.into()].into(),
            format: clumsy_tensor::QuantizedFormat::Q8_0,
        },
        Some("layers.0.self_attn.o_proj.weight"),
    )
    .await
}

async fn contrastive_roundtrip(train: TrainingWeights, selected: Option<&str>) -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        DType,
        VarBuilder,
        VarStore,
    };
    let dir = peft::Directory(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "embedding-{}-{}",
        selected.unwrap_or("dense"),
        std::process::id()
    )));
    std::fs::create_dir(&dir.0)?;
    let bytes = tiny_weights()?;
    std::fs::write(dir.0.join("config.json"), tiny_config().to_string())?;
    std::fs::write(dir.0.join("model.safetensors"), &bytes)?;
    let device = Device::from_env()?;
    let query = [1, 7, 11, 63].map(U24::new);
    let positive = [3, 7, 11, 63].map(U24::new);
    let negative = [4, 13, 9, 63].map(U24::new);
    let model = Model::load_for_training(&dir.0, None, device.clone(), train).await?;
    let before = model.embedding(&query, None).await?;
    let params = model.parameters()?;
    let mut source = SourceArchive::from_bytes(&bytes)?;
    assert_eq!(
        params.len(),
        if selected.is_some() { 1 } else { source.tensors().len() }
    );
    let watched = params
        .get(selected.unwrap_or("embed_tokens.weight"))?
        .variable()
        .tensor()
        .clone();
    let original = to_le_bytes(&watched).await?;
    let unit = async |ids: &[U24]| {
        let x = model.encode(ids).await?.to_dtype(DType::F32).await?;
        x.div(&x.mul(&x).await?.sum(.., false).await?.sqrt().await?).await
    };
    let q = unit(&query).await?;
    // Two-document contrastive loss: -log softmax([q·positive, q·negative])[0].
    let gap = unit(&negative).await?.sub(&unit(&positive).await?).await?;
    let loss = q.mul(&gap).await?.sum(.., false).await?.exp().await?.log1p().await?;
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    for param in params.iter() {
        assert!(
            grads.get(param.variable().tensor())?.is_some(),
            "no gradient for {}",
            param.variable().name()
        );
    }
    let count = params.len();
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.025,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(optimizer.step(&grads).await?, count);
    assert_ne!(original, to_le_bytes(&watched).await?);
    let after = model.embedding(&query, None).await?;
    assert_ne!(before, after);

    let file = dir.0.join("trained.safetensors");
    model.save_weights(&file).await?;
    if let Some(name) = selected {
        let mut saved = SourceArchive::open(&file).await?;
        let state = saved.inspect_state()?;
        assert_eq!(state.state.len(), source.tensors().len());
        for entry in state.state {
            if entry.name.as_ref() == name {
                assert_eq!(entry.encoding, Some(clumsy_tensor::QuantizedFormat::Q8_0));
            } else {
                let read = async |archive: &mut SourceArchive<'_>| -> Result<Vec<u8>> {
                    let range = archive.range(&entry.name)?;
                    let mut payload = vec![0; range.len()];
                    archive.read_range(&range, &mut payload).await?;
                    Ok(payload)
                };
                assert_eq!(
                    read(&mut saved).await?,
                    read(&mut source).await?,
                    "modified frozen weight {}",
                    entry.name
                );
            }
        }
        let err = Model::load_for_training(&dir.0, Some(&file), device.clone(), TrainingWeights::Dense)
            .await
            .err()
            .context("packed weights admitted for full training")?;
        assert!(
            err.to_string().contains("dense training cannot update packed weight"),
            "{err:#}"
        );
    }
    let inference = Model::load(&dir.0, Some(&file), device).await?;
    assert!(inference.parameters().is_err());
    assert_eq!(after, inference.embedding(&query, None).await?);
    Ok(())
}
#[derive(Deserialize)]
struct Case {
    name: String,
    input: String,
    tokens: Vec<u32>,
}
#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}
fn path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("set {name}"))
}
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
    dot / (a.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>() * b.iter().map(|&b| f64::from(b).powi(2)).sum::<f64>())
        .sqrt()
}
async fn check(device: Device, quantized: bool) -> Result<()> {
    let root = path("CLUMSY_EMBEDDING_REFERENCE")?;
    let directory = path("CLUMSY_EMBEDDING_MODEL")?;
    let weights = quantized.then(|| path("CLUMSY_EMBEDDING_GGUF")).transpose()?;
    let reference: Reference = serde_json::from_slice(&std::fs::read(root.join("reference.json"))?)?;
    let mut expected = SourceArchive::open(root.join("reference.safetensors")).await?;
    let model = Model::load(&directory, weights.as_deref(), device.clone()).await?;
    let mut results = Vec::new();
    let mut inputs = Vec::new();
    for case in &reference.cases {
        let tokens = case
            .tokens
            .iter()
            .map(|&id| U24::checked(id).context("fixture token exceeds U24"))
            .collect::<Result<Vec<_>>>()?;
        let vector = model.embedding(&tokens, None).await?;
        let reference_vector = expected
            .load_tensor(&format!("{}.embedding", case.name), &Device::Cpu)
            .await?;
        let reference_values = reference_vector.as_slice::<f32>()?;
        let similarity = cosine(&vector, &reference_values);
        println!("EMBEDDING {} quantized={quantized} cosine={similarity:.9}", case.name);
        ensure!(
            (vector.iter().map(|v| v * v).sum::<f32>() - 1.).abs() < 1e-5,
            "vector is not normalized"
        );
        if quantized {
            ensure!(
                similarity >= 0.99,
                "Q8 embedding direction differs materially from BF16 reference"
            );
        } else {
            let hidden = model.encode(&tokens).await?;
            let expected_hidden = expected.load_tensor(&format!("{}.hidden", case.name), &device).await?;
            let comparison = support::numerics::compare(&hidden, &expected_hidden).await?;
            println!("EMBEDDING_HIDDEN {}: {comparison}", case.name);
            ensure!(comparison.passed(), "hidden-state reference mismatch");
            let actual = Tensor::from_slice_on(&vector, &[vector.len()], &Device::Cpu).await?;
            let comparison = support::numerics::compare_with(
                &actual,
                &reference_vector,
                support::numerics::Budget::Bf16DerivedReference,
            )
            .await?;
            println!("EMBEDDING_VECTOR {}: {comparison}", case.name);
            ensure!(comparison.passed(), "embedding reference mismatch");
            let reduced = model.embedding(&tokens, Some(32)).await?;
            let actual = Tensor::from_slice_on(&reduced, &[32], &Device::Cpu).await?;
            let expected = expected
                .load_tensor(&format!("{}.reduced", case.name), &Device::Cpu)
                .await?;
            ensure!(
                support::numerics::compare_with(&actual, &expected, support::numerics::Budget::Bf16DerivedReference)
                    .await?
                    .passed(),
                "reduced embedding mismatch"
            );
        }
        inputs.push(tokens);
        results.push(vector);
    }
    drop(model);
    let override_weights = weights.map(WeightSource::Local);
    let embedder = Embedder::resolve(
        directory.to_str().context("model path")?,
        override_weights.as_ref(),
        PretrainedOptions {
            local_files_only: true,
            ..Default::default()
        },
    )
    .await?;
    for (case, tokens) in reference.cases.iter().zip(&inputs) {
        assert_eq!(embedder.tokenize(&case.input)?, *tokens);
    }
    assert!(embedder.tokenize("").is_err());
    let batched = embedder
        .embed(&inputs, None, device.clone(), LoadOptions::default())
        .await?;
    assert_eq!(batched, results, "batch members must be independent and preserve order");
    let progress = clumsy_transformer::progress::LoadProgress::default();
    let options = LoadOptions {
        resident: clumsy_transformer::ResidentOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
        ..Default::default()
    };
    let resident = embedder
        .load_for_batch(&inputs, None, device.clone(), options.clone())
        .await?;
    let loaded = resident.placement().stats()?;
    for _ in 0..2 {
        assert_eq!(resident.embed(&inputs, None, options.clone()).await?, results);
        assert_eq!(
            resident.placement().stats()?.source.requested_bytes,
            loaded.source.requested_bytes,
            "a warm request must not read weights again"
        );
    }
    let short = resident.embed(&inputs[..1], None, options.clone()).await?;
    let short_host = progress
        .snapshot()
        .memory_admission
        .context("warm admission")?
        .peak_host_bytes;
    let long = vec![vec![
        inputs[0][0];
        resident
            .config()
            .backbone
            .max_position_embeddings
            .min(inputs[0].len() * 2 + 1)
    ]];
    let limited = LoadOptions {
        resident: clumsy_transformer::ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(short_host),
                ..Default::default()
            },
            ..options.resident.clone()
        },
        ..options.clone()
    };
    assert!(
        resident
            .embed(&long, None, limited)
            .await
            .unwrap_err()
            .downcast_ref::<clumsy_nn::resource::Denied>()
            .is_some(),
        "warm batches must recheck their own working set"
    );
    assert_eq!(resident.embed(&inputs[..1], None, options).await?, short);
    assert_eq!(
        resident.placement().stats()?.source.requested_bytes,
        loaded.source.requested_bytes
    );
    println!(
        "EMBEDDING_RESIDENCY repeated batches reuse {} source bytes and recover after a denied larger batch",
        loaded.source.requested_bytes
    );
    drop(resident);
    if reference.cases.len() == 5 {
        for query in [3, 4] {
            let scores = results[..3]
                .iter()
                .map(|doc| cosine(&results[query], doc))
                .collect::<Vec<_>>();
            println!("EMBEDDING_RETRIEVAL query={query} scores={scores:?}");
            ensure!(
                scores[0] > scores[1] && scores[0] > scores[2],
                "controlled passage did not rank first"
            );
        }
    }
    device.synchronize().await?;
    Ok(())
}
#[clumsy_tensor::test]
#[ignore = "requires the independent generated BF16 reference; see MANUAL_TESTS.md"]
async fn bf16_reference_and_independent_batch() -> Result<()> {
    check(Device::from_env()?, false).await
}

#[clumsy_tensor::test]
#[ignore = "requires the official Q8 GGUF and trained BF16 reference; see MANUAL_TESTS.md"]
async fn q8_reference_and_retrieval() -> Result<()> {
    check(Device::from_env()?, true).await
}

#[clumsy_tensor::test]
#[ignore = "requires optional stage references for numerical diagnosis"]
async fn stage_reference() -> Result<()> {
    let root = path("CLUMSY_EMBEDDING_REFERENCE")?;
    let reference: Reference = serde_json::from_slice(&std::fs::read(root.join("reference.json"))?)?;
    let mut expected = SourceArchive::open(root.join("stages.safetensors")).await?;
    let device = Device::from_env()?;
    let tokens = reference.cases[0]
        .tokens
        .iter()
        .map(|&id| U24::checked(id).context("token"))
        .collect::<Result<Vec<_>>>()?;
    let directory = path("CLUMSY_EMBEDDING_MODEL")?;
    let model = if let Some(adapter) = std::env::var_os("CLUMSY_EMBEDDING_ADAPTER") {
        let source = Embedder::resolve(directory.to_str().context("model path")?, None, Default::default()).await?;
        source
            .with_adapter(clumsy_nn::peft::AdapterFile::open(adapter).await?)?
            .load_for_batch(std::slice::from_ref(&tokens), None, device.clone(), Default::default())
            .await?
    } else {
        Model::load(directory, None, device.clone()).await?
    };
    let mut stages = Vec::new();
    model
        .encode_observed(&tokens, |name, value| stages.push((name.to_owned(), value.clone())))
        .await?;
    let mut failures = 0;
    for (name, actual) in stages {
        if expected.tensor(&name).is_err() {
            continue;
        }
        let expected = expected.load_tensor(&name, &device).await?;
        let comparison = support::numerics::compare(&actual, &expected).await?;
        println!("EMBEDDING_STAGE {name}: {comparison}");
        failures += usize::from(!comparison.passed());
    }
    device.synchronize().await?;
    ensure!(failures == 0, "{failures} stage comparisons failed");
    Ok(())
}
