use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Result,
    SourceArchive,
    Tensor,
    U24,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::decoder::{
    Admission,
    CacheBudget,
    DecoderConfig,
    FinishReason,
    KvFormat,
    LaneInput,
    LaneResidency,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    TransformerConfig,
    TransformerModel,
    smollm::smollm3,
};
use std::num::NonZeroUsize;
use std::{
    collections::BTreeMap,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

mod fixtures;
use fixtures::fixture;

fn config_fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
        .join("config.json")
}

#[test]
fn qwen_and_gemma_edit_shared_text_settings_in_checkpoint_coordinates() -> Result<()> {
    use clumsy_transformer::{
        gemma::gemma4,
        qwen::qwen3_5,
    };
    use serde_json::json;

    let mut qwen: qwen3_5::Config = serde_json::from_slice(&fs::read(config_fixture("qwen3_5"))?)?;
    qwen.edit_hf(|doc| {
        doc["hidden_size"] = json!(48);
        doc["rms_norm_eps"] = json!(0.125);
    })?;
    assert_eq!(
        [
            qwen.embedding.hidden_size,
            qwen.attention.hidden_size,
            qwen.delta.hidden_size,
            qwen.norm.hidden_size,
            qwen.mlp.hidden_size.get()
        ],
        [48; 5]
    );
    assert_eq!(
        [
            qwen.norm.rms_norm_eps,
            qwen.attention.rms_norm_eps,
            qwen.delta.rms_norm_eps
        ],
        [0.125; 3]
    );
    let flat = serde_json::to_value(&qwen)?;
    assert_eq!(flat["rope_parameters"]["partial_rotary_factor"], 0.5);
    assert!(flat.get("delta").is_none() && flat.get("attention").is_none());
    assert_eq!(qwen3_5::Config::from_json(flat.clone())?, qwen);
    qwen.edit_hf(|doc| doc["linear_num_key_heads"] = json!(0))?;
    assert_eq!(qwen.delta.linear_num_key_heads, 0);
    qwen.delta.hidden_size += 1;
    assert!(serde_json::to_value(qwen).is_err());

    let mut gemma: gemma4::Config = serde_json::from_slice(&fs::read(config_fixture("gemma4"))?)?;
    gemma.edit_hf(|doc| doc["hidden_size"] = json!(48))?;
    assert_eq!(
        [
            gemma.embedding.hidden_size,
            gemma.norm.hidden_size,
            gemma.mlp.hidden_size
        ],
        [48; 3]
    );
    let flat = serde_json::to_value(&gemma)?;
    assert_eq!(flat["per_layer_config"]["1"]["head_dim"], 16);
    assert_eq!(flat["rope_parameters"]["full_attention"]["rope_type"], "proportional");
    assert!(flat.get("ple").is_none() && flat.get("mlp").is_none());
    assert_eq!(gemma4::Config::from_json(flat.clone())?, gemma);
    gemma.edit_hf(|doc| doc["num_kv_shared_layers"] = json!(4))?;
    assert_eq!(gemma.attention.num_kv_shared_layers, 4);
    gemma.norm.hidden_size += 1;
    assert!(serde_json::to_value(gemma).is_err());
    Ok(())
}
fn lanes() -> DecoderConfig {
    DecoderConfig {
        max_seq_len: 32,
        ..Default::default()
    }
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 MTP fixture: see clumsy-transformer/MANUAL_TESTS.md"]
async fn qwen_auto_streaming_keeps_the_resident_base_without_drafting() -> Result<()> {
    use clumsy_transformer::{
        Drafter,
        WeightSource,
        WeightStreaming,
    };
    let path = fixture("qwen3_5_mtp");
    let device = Device::from_env()?;
    let mut resident = AutoTransformerModel::load(&path, device.clone(), lanes()).await?;
    let has_mtp = |model: &AutoTransformerModel| -> Result<bool> {
        Ok(model
            .placement()
            .report()?
            .groups
            .iter()
            .flat_map(|g| &g.members)
            .any(|name| name.starts_with("mtp.")))
    };
    assert!(has_mtp(&resident)?);
    let mut options = ModelLoadOptions {
        lanes: Some(lanes()),
        weight_streaming: Some(WeightStreaming {
            budget_bytes: 1 << 20,
            slots: 2,
            source: WeightSource::Disk,
        }),
        ..Default::default()
    };
    let mut streamed = AutoTransformerModel::load_with_options(&path, device.clone(), options.clone()).await?;
    assert!(!has_mtp(&streamed)?);
    let placement = streamed.placement().report()?;
    assert_eq!(placement.weight_budgets["model"], 1 << 20);
    for group in &placement.groups {
        assert_eq!(
            group.residency == clumsy_nn::Residency::Streamed,
            group.kind.as_ref() == "decoder_layer"
        );
    }
    let tokens = [1, 3, 7, 2].map(U24::new);
    let mut actual = streamed.session(0)?;
    let mut expected = resident.session(0)?;
    for chunk in [&tokens[..3], &tokens[3..]] {
        close(&actual.forward(chunk).await?, &expected.forward(chunk).await?).await?;
    }
    assert_eq!(streamed.placement().stats()?.cache.staging_bytes, 2 * (16 << 20));
    options.drafting.drafter = Drafter::Mtp;
    let error = AutoTransformerModel::load_with_options(&path, device, options)
        .await
        .err()
        .expect("rolling accepted explicit MTP");
    assert!(error.to_string().contains("explicit drafting"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn smollm3_mtp_rejects_overflow_before_projection_lookup() -> Result<()> {
    let mut config = smollm3::Config::from_json(serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?)?;
    config.edit_hf(|doc| doc["hidden_size"] = usize::MAX.into())?;
    let mut options = ModelLoadOptions {
        lanes: Some(lanes()),
        ..Default::default()
    };
    options.drafting.drafter = clumsy_transformer::Drafter::Mtp;
    let archive = SourceArchive::from_bytes(b"\x08\0\0\0\0\0\0\0{}      ")?;
    let error = AutoTransformerModel::from_archive(config.into(), archive, Device::Cpu, options)
        .await
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("MTP input width overflow"), "{error:#}");
    Ok(())
}

struct Directory(PathBuf);
#[clumsy_compute_macros::test]
#[ignore = "generated SmolLM3 fixture: see clumsy-transformer/MANUAL_TESTS.md"]
async fn shared_byte_budget_matches_independent_generation() -> Result<()> {
    use clumsy_transformer::decoder::{
        CapacityError,
        GenerationLimits,
    };
    let device = Device::from_env()?;
    let path = fixture("smollm3");
    let config = DecoderConfig {
        max_seq_len: 8,
        block_size: 2,
        ..Default::default()
    };
    let options = ModelLoadOptions {
        lanes: Some(config),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let reference = AutoTransformerModel::load_with_options(&path, device.clone(), options.clone()).await?;
    let usage = reference.cache_usage()?;
    let budget = usage.allocated_bytes / usage.capacity_blocks as u64 * 3;
    let mut reference = reference.into_generator(NonZeroUsize::new(2).unwrap())?;
    let prompts = [[1, 2, 3], [4, 5, 6]].map(|values| values.map(U24::new).to_vec());
    let forced = [[7, 8, 9], [10, 11, 12]].map(|values| values.map(U24::new));
    let mut expected = vec![Vec::new(), Vec::new()];
    for index in 0..2 {
        let id = reference.submit(Submission::new(prompts[index].clone(), 4))?;
        reference.force_tokens(id, &forced[index])?;
        while !reference.is_idle() {
            let step = reference.step().await?;
            assert!(step.failed.is_empty());
            expected[index].extend(step.tokens.into_iter().map(|event| event.token));
        }
    }
    let model = AutoTransformerModel::load_with_options(
        &path,
        device.clone(),
        ModelLoadOptions {
            lanes: Some(DecoderConfig {
                lane_count: 4,
                max_cache_bytes: budget,
                ..config
            }),
            ..options
        },
    )
    .await?;
    assert_eq!(model.cache_usage()?.allocated_bytes, budget);
    assert_eq!(model.cache_usage()?.capacity_blocks, 3);
    let mut batcher = model.into_generator(NonZeroUsize::new(2).unwrap())?;
    batcher.set_limits(GenerationLimits {
        max_batch_tokens: 2,
        ..Default::default()
    })?;
    let ids = [
        batcher.submit(Submission::new(prompts[0].clone(), 4))?,
        batcher.submit(Submission::new(prompts[1].clone(), 4))?,
    ];
    for index in 0..2 {
        batcher.force_tokens(ids[index], &forced[index])?;
    }
    assert!(matches!(
        batcher
            .submit(Submission::new(vec![U24::new(1); 7], 1))
            .unwrap_err()
            .downcast_ref::<CapacityError>(),
        Some(CapacityError::Impossible { .. })
    ));
    let mut actual = vec![Vec::new(), Vec::new()];
    for _ in 0..20 {
        if batcher.is_idle() {
            break;
        }
        let step = batcher.step().await?;
        assert!((1..=2).contains(&step.processed_tokens));
        assert!(step.failed.is_empty());
        for event in step.tokens {
            actual[usize::from(event.request == ids[1])].push(event.token);
        }
        assert!(batcher.cache_usage().live_blocks + batcher.generation_usage().reserved_blocks <= 3);
    }
    assert!(batcher.is_idle());
    assert_eq!(actual, expected);
    assert!(batcher.generation_usage().pressure_waits > 0);
    assert_eq!(batcher.cache_usage().host_bytes, 0);
    println!("KV_SHARED_BUDGET device={device:?} bytes={budget} pages=3 lanes=4 output={actual:?}");
    Ok(())
}
impl Directory {
    fn new() -> Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!("auto-fixture-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
async fn close(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    let a = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let b = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    for (&a, &b) in a.as_slice::<f32>()?.iter().zip(b.as_slice::<f32>()?.iter()) {
        anyhow::ensure!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 3e-5 + 3e-5 * b.abs(),
            "Auto/direct mismatch: {a} != {b}"
        );
    }
    Ok(())
}

#[test]
fn configuration_routes_architectures_and_legacy_types() -> Result<()> {
    for (name, kind, architecture) in [
        ("smollm3", "smollm3", "SmolLM3ForCausalLM"),
        ("qwen3_5", "qwen3_5_text", "Qwen3_5ForCausalLM"),
        ("gemma4", "gemma4_text", "Gemma4ForCausalLM"),
    ] {
        let mut json: serde_json::Value = serde_json::from_slice(&fs::read(config_fixture(name))?)?;
        assert_eq!(TransformerConfig::from_json(json.clone())?.model_type(), kind);
        assert_eq!(
            TransformerConfig::from_json(serde_json::json!({"text_config":json.clone()}))?.model_type(),
            kind
        );
        for names in [
            serde_json::Value::Null,
            serde_json::json!([]),
            serde_json::json!(["UnknownArchitecture", architecture]),
            serde_json::json!([
                architecture,
                "SmolLM3ForCausalLM",
                "Qwen3_5ForCausalLM",
                "Gemma4ForCausalLM"
            ]),
        ] {
            json["architectures"] = names;
            let config = TransformerConfig::from_json(json.clone())?;
            assert_eq!(config.architecture(), architecture);
            assert_eq!(config.model_type(), kind);
            assert_eq!(config.vocab_size(), json["vocab_size"].as_u64().unwrap() as usize);
            assert_eq!(
                config.max_seq_len(),
                json["max_position_embeddings"].as_u64().unwrap() as usize
            );
            assert!(config.capabilities().generation);
            assert!(config.capabilities().training);
            assert!(config.capabilities().pretrained);
            assert_eq!(config.evaluation_bos()?, (name == "gemma4").then_some(U24::new(2)));
        }
        assert_eq!(
            TransformerConfig::from_json(serde_json::json!({"text_config":json.clone()}))?.architecture(),
            architecture
        );
        if name != "smollm3" {
            let alias = architecture.replace("ForCausalLM", "ForConditionalGeneration");
            let config = TransformerConfig::from_json(serde_json::json!({"architectures":[alias],"text_config":json}))?;
            assert_eq!(config.architecture(), alias);
            assert_eq!(config.model_type(), kind);
        }
    }
    let mut text: serde_json::Value = serde_json::from_str(include_str!("fixtures/qwen3_5/config.json"))?;
    text.as_object_mut().unwrap().remove("tie_word_embeddings");
    let mut wrapped = serde_json::json!({"architectures":["Qwen3_5ForConditionalGeneration"],"tie_word_embeddings":true,"text_config":text});
    let config = TransformerConfig::from_json(wrapped.clone())?;
    assert!(
        config
            .downcast_ref::<clumsy_transformer::qwen::qwen3_5::Config>()
            .unwrap()
            .decoder
            .tie_word_embeddings
    );
    assert_eq!(
        config
            .downcast_ref::<clumsy_transformer::qwen::qwen3_5::Config>()
            .unwrap()
            .decoder
            .eos_token_id,
        2
    );
    wrapped["text_config"]["tie_word_embeddings"] = false.into();
    let config = TransformerConfig::from_json(wrapped)?;
    assert!(
        !config
            .downcast_ref::<clumsy_transformer::qwen::qwen3_5::Config>()
            .unwrap()
            .decoder
            .tie_word_embeddings
    );
    assert!(
        TransformerConfig::from_json(
            serde_json::json!({"model_type":"unknown","architectures":["SmolLM3ForCausalLM"]})
        )
        .is_err()
    );
    assert!(TransformerConfig::from_json(serde_json::json!({"architectures":["SmolLM3ForCausalLM"]})).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn qwen_and_gemma_reject_eos_after_binding_the_token_table() -> Result<()> {
    use clumsy_transformer::{
        gemma::gemma4,
        qwen::qwen3_5,
    };
    for family in ["qwen3_5", "gemma4"] {
        let mut json: serde_json::Value = serde_json::from_slice(&fs::read(config_fixture(family))?)?;
        let vocab = json["vocab_size"].as_u64().unwrap() as usize;
        let width = json["hidden_size"].as_u64().unwrap() as usize;
        json["eos_token_id"] = vocab.into();
        json["tie_word_embeddings"] = true.into();
        if family == "qwen3_5" {
            json["num_hidden_layers"] = 1.into();
            json["layer_types"] = serde_json::json!(["full_attention"]);
        }
        let data = vec![0; vocab * width * 2];
        let bytes = safetensors::serialize(
            [(
                "model.embed_tokens.weight",
                safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![vocab, width], &data)?,
            )],
            None,
        )?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let err = if family == "qwen3_5" {
            qwen3_5::Model::from_archive(qwen3_5::Config::from_json(json)?, source, Device::Cpu, u64::MAX, None)
                .await
                .err()
        } else {
            gemma4::Model::from_archive(gemma4::Config::from_json(json)?, source, Device::Cpu, u64::MAX, None)
                .await
                .err()
        }
        .expect("EOS must identify a row in the token table");
        assert!(
            err.to_string().contains("EOS token is outside the vocabulary"),
            "{family}: {err:#}"
        );
    }
    Ok(())
}

#[test]
fn malformed_nested_text_config_returns_error() -> Result<()> {
    for text in [
        serde_json::json!([]),
        serde_json::json!("invalid"),
        serde_json::json!(1),
        serde_json::json!(true),
        serde_json::Value::Null,
    ] {
        let json = serde_json::json!({"architectures":["Qwen3_5ForConditionalGeneration"],"tie_word_embeddings":true,"text_config":text});
        assert!(TransformerConfig::from_json(json.clone()).is_err());
        assert!(clumsy_transformer::qwen::qwen3_5::Config::from_json(json).is_err());
    }
    Ok(())
}

#[test]
fn explicit_architecture_does_not_silently_fall_back() -> Result<()> {
    let mut json: serde_json::Value = serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?;
    for names in [
        serde_json::json!(["SmolLM3ForSequenceClassification"]),
        serde_json::json!(["unknown"]),
        serde_json::json!("SmolLM3ForCausalLM"),
        serde_json::json!(["SmolLM3ForCausalLM", 123]),
    ] {
        json["architectures"] = names;
        assert!(
            TransformerConfig::from_json(json.clone())
                .unwrap_err()
                .to_string()
                .contains("architectures")
        );
    }
    json["architectures"] = serde_json::json!(["SmolLM3ForCausalLM"]);
    let wrapper = serde_json::json!({"architectures":["unknown"],"text_config":json.clone()});
    assert!(TransformerConfig::from_json(wrapper).is_err());
    // The named architecture wins the routing; its loader refuses the other model type.
    json["model_type"] = "qwen3_5_text".into();
    assert_eq!(TransformerConfig::from_json(json)?.architecture(), "SmolLM3ForCausalLM");
    let typed = smollm3::Config::from_json(serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?)?;
    let config: TransformerConfig = typed.into();
    assert_eq!(config.architecture(), "SmolLM3ForCausalLM");
    assert!(config.downcast_ref::<smollm3::Config>().is_some());
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated text fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn shared_lanes_q8_storage_and_continuation() -> Result<()> {
    let device = Device::from_env()?;
    let lanes = DecoderConfig {
        max_seq_len: 8,
        block_size: 2,
        cache_mode: clumsy_transformer::decoder::CacheMode::Host,
        ..Default::default()
    };
    let tokens = [1, 3, 10, 17, 6, 9, 4].map(U24::new);
    // All three seeded fixtures have two KV heads of at most 32 channels:
    // each head stores one 34-byte Q8_0 block for K and another for V.
    let bytes_per_token = 2 * 2 * 34;
    for (name, full, sliding, recurrent) in [("smollm3", 4, 0, 0), ("qwen3_5", 1, 0, 1), ("gemma4", 1, 1, 0)] {
        let options = ModelLoadOptions {
            lanes: Some(lanes),
            kv_format: Some(KvFormat::Q8_0),
            ..Default::default()
        };
        let mut model = AutoTransformerModel::load_with_options(fixture(name), device.clone(), options.clone()).await?;
        // The ggml build defaults to Q8_0 for Smol and Qwen, but not Gemma.
        let mut control = AutoTransformerModel::load_with_options(
            fixture(name),
            device.clone(),
            ModelLoadOptions {
                kv_format: (name == "gemma4").then_some(KvFormat::Q8_0),
                ..options
            },
        )
        .await?;
        // Gemma's four-token window retains three past rows. Shared consumers
        // own no additional history. Qwen's initialized recurrent state is fixed-size.
        let history_bytes = |end: usize| ((full * end + sliding * end.min(3)) * bytes_per_token) as u64;
        let mut before = model.info(0)?;
        for (start, end) in [(0, 1), (1, 2), (2, 5), (5, 7)] {
            if start == 5 {
                model.offload(0).await?;
                let host = model.info(0)?;
                assert_eq!(host.residency, LaneResidency::Host, "{name}");
                assert_eq!(host.host_bytes, before.active_bytes, "{name} snapshot bytes");
                model.restore(0).await?;
                // Continue from the restored pages alone, even if the lane retained a backup.
                model.evict_host(0)?;
                assert_eq!(model.info(0)?, before, "{name} restore");
            }
            let input = [LaneInput {
                lane: 0,
                tokens: &tokens[start..end],
            }];
            let actual = model.append(&input, Logits::All).await?;
            close(&actual, &control.append(&input, Logits::All).await?).await?;
            let after = model.info(0)?;
            assert_eq!(after.seq_len as usize, end, "{name}");
            assert_eq!(after.history_groups, full + sliding, "{name} KV producers");
            assert_eq!(after.initialized_recurrent_groups, recurrent, "{name}");
            if start > 0 || recurrent == 0 {
                assert_eq!(
                    after.active_bytes - before.active_bytes,
                    history_bytes(end) - history_bytes(start),
                    "{name} Q8_0 bytes at {start}..{end}"
                );
            }
            assert_eq!(control.info(0)?, after, "{name} uninterrupted lane");
            before = after;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn directory_and_index_loading_share_forward_without_tokenizers() -> Result<()> {
    let device = Device::from_env()?;
    let path = fixture("smollm3");
    let mut auto = AutoTransformerModel::load(&path, device.clone(), lanes()).await?;
    let direct = smollm3::Model::load(&path, device.clone()).await?;
    let config = direct.config();
    let dim = config.attention.head_dim();
    let vector_bytes = if cfg!(feature = "ggml") {
        dim.div_ceil(32) * 34
    } else {
        dim * 2
    };
    assert_eq!(
        auto.cache_usage()?.allocated_bytes as usize,
        config.decoder.num_hidden_layers
            * 2
            * lanes().max_seq_len as usize
            * config.attention.num_key_value_heads.get()
            * vector_bytes
    );
    let tokens = [1, 2, 3, 4, 5, 6].map(U24::new);
    let expected = direct.forward(&tokens, Logits::All).await?;
    let all = clumsy_nn::no_grad(auto.forward(&tokens, Logits::All)).await?;
    assert!(!all.requires_grad());
    close(&all, &expected).await?;
    close(
        &auto.forward(&tokens, Logits::Last).await?,
        &expected.narrow(0, tokens.len() - 1, 1)?,
    )
    .await?;
    assert_eq!(auto.config().vocab_size(), direct.config().embedding.vocab_size);
    assert_eq!(
        auto.config().max_seq_len(),
        direct.config().decoder.max_position_embeddings
    );
    assert!(auto.training_state().is_none());
    assert!(auto.parameters().is_err());
    assert!(auto.forward(&[], Logits::All).await.is_err());
    let mut session = auto.session(0)?;
    let mut native = direct.session(tokens.len())?;
    for chunk in tokens.chunks(2) {
        close(&session.forward(chunk).await?, &native.forward(chunk).await?).await?;
    }
    assert_eq!(session.len(), tokens.len());
    session.reset();
    assert!(session.is_empty());
    let value = session.forward(&tokens).await?;
    close(&value, &auto.forward(&tokens, Logits::Last).await?).await?;
    assert!(
        AutoTransformerModel::load(path.join("model.safetensors"), device.clone(), lanes())
            .await
            .is_err()
    );

    let directory = Directory::new()?;
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(path.join("config.json"))?)?;
    config["architectures"] = serde_json::json!(["SmolLM3ForCausalLM"]);
    fs::write(directory.0.join("config.json"), serde_json::to_vec(&config)?)?;
    let bytes = fs::read(path.join("model.safetensors"))?;
    let file = safetensors::SafeTensors::deserialize(&bytes)?;
    let mut names = file.names();
    names.sort();
    let mut index = BTreeMap::new();
    for (part, names) in names.chunks(names.len().div_ceil(2)).enumerate() {
        let name = format!("part-{part}.safetensors");
        let views = names
            .iter()
            .map(|key| Ok((*key, file.tensor(key)?)))
            .collect::<Result<Vec<_>>>()?;
        fs::write(directory.0.join(&name), safetensors::serialize(views, None)?)?;
        for key in names {
            index.insert(*key, name.clone());
        }
    }
    fs::write(
        directory.0.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map":index}))?,
    )?;
    let sharded = AutoTransformerModel::load_with_options(
        &directory.0,
        device.clone(),
        ModelLoadOptions {
            lanes: Some(lanes()),
            weight_block_bytes: None,
            ..Default::default()
        },
    )
    .await?;
    close(&sharded.forward(&tokens, Logits::All).await?, &expected).await?;
    let progress = clumsy_transformer::progress::LoadProgress::default();
    let mut packed = AutoTransformerModel::load_with_options(
        &directory.0,
        device.clone(),
        ModelLoadOptions {
            lanes: Some(lanes()),
            weight_block_bytes: Some(256 * 1024),
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await?;
    let report = packed.placement().report()?;
    let individual = sharded.placement().report()?;
    assert_eq!(report.weight_bytes, individual.weight_bytes);
    assert!(report.blocks.len() < individual.blocks.len());
    assert!(
        report
            .blocks
            .iter()
            .all(|block| block.bytes == block.payload_bytes && (block.bytes <= 256 * 1024 || block.members.len() == 1))
    );
    let names = report
        .blocks
        .iter()
        .flat_map(|block| block.members.keys())
        .collect::<Vec<_>>();
    assert_eq!(
        names
            .iter()
            .filter(|name| name.as_ref() == "model.embed_tokens.weight")
            .count(),
        1
    );
    assert!(!names.iter().any(|name| name.as_ref() == "lm_head.weight"));
    assert_eq!(
        packed.placement().stats()?.source.payload_bytes,
        sharded.placement().stats()?.source.payload_bytes
    );
    close(&packed.forward(&tokens, Logits::All).await?, &expected).await?;
    let mut session = packed.session(0)?;
    let mut native = direct.session(tokens.len())?;
    for chunk in tokens.chunks(2) {
        close(&session.forward(chunk).await?, &native.forward(chunk).await?).await?;
    }
    let status = progress.snapshot();
    assert_eq!(status.stage, clumsy_transformer::progress::LoadStage::Ready);
    assert_eq!(status.completed_groups, status.total_groups);
    assert_eq!(
        status.allocated_weight_bytes,
        packed.placement().stats()?.resident_weight_bytes
    );
    let config = TransformerConfig::from_json(serde_json::from_slice(&fs::read(path.join("config.json"))?)?)?;
    let explicit = AutoTransformerModel::from_archive(
        config,
        SourceArchive::from_bytes(&bytes)?,
        device,
        ModelLoadOptions {
            lanes: Some(lanes()),
            ..Default::default()
        },
    )
    .await?;
    close(&explicit.forward(&tokens, Logits::All).await?, &expected).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn native_aliases_preserve_decoder_scope_and_delta_dtypes() -> Result<()> {
    for family in ["qwen3_5", "gemma4"] {
        check_native_decoder_aliases(family).await?;
    }
    Ok(())
}
async fn check_native_decoder_aliases(family: &str) -> Result<()> {
    let path = fixture(family);
    let mut source = SourceArchive::open(&path).await?;
    let store = clumsy_nn::VarStore::new();
    let names = source.tensors().keys().cloned().collect::<Vec<_>>();
    for (index, name) in names.iter().enumerate() {
        let canonical = format!("state.{index}");
        let value = source.load_tensor(name, &Device::Cpu).await?;
        insert_dense(&store, name, &canonical, value).await?;
        let logical = name.strip_prefix("model.").map_or_else(
            || name.clone(),
            |suffix| format!("model.language_model.{suffix}").into(),
        );
        store.alias(logical, &canonical)?;
    }
    let bytes = store.to_safetensors().await?;
    let archive = SourceArchive::from_bytes(&bytes)?;
    let inventory = archive.inspect_state()?;
    assert_eq!(inventory.reads.payload_bytes, 0);
    assert_eq!(inventory.aliases.len(), names.len());
    if family == "qwen3_5" {
        let delta = "model.language_model.layers.0.linear_attn.A_log";
        assert!(archive.tensor(delta).is_err());
        assert_eq!(
            inventory.state_info(delta)?.dtype,
            source.tensor("model.layers.0.linear_attn.A_log")?.tensor_dtype()?
        );
    }
    let config = TransformerConfig::from_json(serde_json::from_slice(&fs::read(path.join("config.json"))?)?)?;
    let device = Device::from_env()?;
    let bf16 = ModelLoadOptions {
        lanes: Some(lanes()),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let mut model = AutoTransformerModel::from_archive(config, archive, device.clone(), bf16.clone()).await?;
    assert_eq!(
        model.placement().stats()?.source.payload_bytes,
        inventory.physical_bytes
    );
    let mut reference = AutoTransformerModel::load_with_options(&path, device.clone(), bf16.clone()).await?;
    let tokens = [1, 2, 3, 4].map(U24::new);
    close(
        &model.forward(&tokens, Logits::All).await?,
        &reference.forward(&tokens, Logits::All).await?,
    )
    .await?;
    for chunk in tokens.chunks(2) {
        close(
            &model.session(0)?.forward(chunk).await?,
            &reference.session(0)?.forward(chunk).await?,
        )
        .await?;
    }
    assert_eq!(
        model.placement().stats()?.source.payload_bytes,
        inventory.physical_bytes
    );
    let directory = Directory::new()?;
    model
        .export(
            &directory.0,
            clumsy_transformer::TransformerExport::Shards(clumsy_nn::ExportOptions {
                shard_bytes: 4096,
                buffer_bytes: 17,
            }),
        )
        .await?;
    assert!(!directory.0.join("config.json").exists());
    let exported = SourceArchive::open(&directory.0).await?;
    assert!(exported.index_metadata().contains_key(clumsy_nn::STATE_METADATA_KEY));
    assert!(
        !exported
            .shards()
            .iter()
            .any(|shard| shard.metadata.contains_key(clumsy_nn::STATE_METADATA_KEY))
    );
    let mut reloaded = AutoTransformerModel::load_with_options(&directory.0, device, bf16).await?;
    close(
        &reloaded.forward(&tokens, Logits::All).await?,
        &model.forward(&tokens, Logits::All).await?,
    )
    .await?;
    reference.reset_kv_cache(KvFormat::Bf16).await?;
    for chunk in tokens.chunks(2) {
        close(
            &reloaded.session(0)?.forward(chunk).await?,
            &reference.session(0)?.forward(chunk).await?,
        )
        .await?;
    }
    assert_eq!(
        reloaded.placement().stats()?.source.payload_bytes,
        inventory.physical_bytes
    );
    Ok(())
}

async fn insert_dense(store: &clumsy_nn::VarStore, logical: &str, canonical: &str, value: Tensor) -> Result<()> {
    if logical.ends_with(".layer_scalar") {
        store.insert_constant(canonical, value)?;
    } else {
        store.insert_parameter(canonical, clumsy_nn::TensorMut::copy(&value).await?)?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn pretrained_mixed_weights_select_compute_and_reset() -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 2, 3, 4].map(U24::new);
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let path = fixture(name);
        let config = TransformerConfig::from_json(serde_json::from_slice(&fs::read(path.join("config.json"))?)?)?;
        let mut source = SourceArchive::open(&path).await?;
        let store = clumsy_nn::VarStore::new();
        let names = source.tensors().keys().cloned().collect::<Vec<_>>();
        for name in names {
            let value = source.load_tensor(&name, &Device::Cpu).await?;
            if name.as_ref() == "model.layers.0.mlp.gate_proj.weight" {
                store.insert_quantized_parameter(
                    &name,
                    clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E4M3FN>(
                        &value,
                        clumsy_nn::Fp8Scale::AbsMax,
                    )
                    .await?,
                )?;
            } else if name.as_ref() == "model.layers.0.mlp.up_proj.weight" {
                store.insert_quantized_parameter(
                    &name,
                    clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E5M2>(
                        &value,
                        clumsy_nn::Fp8Scale::AbsMax,
                    )
                    .await?,
                )?;
            } else {
                insert_dense(&store, &name, &name, value).await?;
            }
        }
        assert!(
            store
                .get("model.layers.0.mlp.gate_proj.weight")?
                .quantization()
                .is_some()
        );
        assert!(store.get("model.layers.0.mlp.up_proj.weight")?.quantization().is_some());
        assert!(!store.get("model.embed_tokens.weight")?.quantization().is_some());
        let bytes = store.to_safetensors().await?;
        let options = ModelLoadOptions {
            lanes: Some(lanes()),
            ..Default::default()
        };
        let reference = AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options.clone(),
        )
        .await?;
        let directory = Directory::new()?;
        let checkpoint = directory.0.join("native.safetensors");
        store.put_metadata("test.owner", "preserved")?;
        let save_config = if name == "qwen3_5" {
            // Native state may already have been requantized; HF import hints
            // must not reinterpret it, and the selected text alias must survive.
            TransformerConfig::from_json(serde_json::json!({
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": serde_json::from_slice::<serde_json::Value>(&fs::read(path.join("config.json"))?)?,
                "quantization_config": {
                    "quant_method":"fp8", "activation_scheme":"dynamic", "weight_block_size":[128,128]
                }
            }))?
        } else {
            config.clone()
        };
        save_config.save_with_state(&store, &checkpoint).await?;
        assert!(!directory.0.join("config.json").exists());
        let native = AutoTransformerModel::load(&checkpoint, device.clone(), lanes()).await?;
        assert_eq!(native.architecture(), save_config.architecture());
        assert_eq!(native.config().vocab_size(), config.vocab_size());
        assert_eq!(native.config().max_seq_len(), config.max_seq_len());
        assert_eq!(native.config().evaluation_bos()?, config.evaluation_bos()?);
        close(
            &native.forward(&tokens, Logits::All).await?,
            &reference.forward(&tokens, Logits::All).await?,
        )
        .await?;
        let saved = fs::read(&checkpoint)?;
        let archive = SourceArchive::from_bytes(&saved)?;
        assert_eq!(archive.state_metadata()?["test.owner"].as_ref(), "preserved");
        let record: serde_json::Value = serde_json::from_str(&archive.state_metadata()?["clumsy.transformer.v1"])?;
        assert!(record["config"].get("quantization_config").is_none());
        assert_eq!(archive.stats().payload_bytes, 0);
        if name == "smollm3" {
            let borrowed = AutoTransformerModel::from_checkpoint(archive, device.clone(), options).await?;
            close(
                &borrowed.forward(&tokens, Logits::All).await?,
                &native.forward(&tokens, Logits::All).await?,
            )
            .await?;
        }
        fs::copy(path.join("config.json"), directory.0.join("config.json"))?;
        fs::write(directory.0.join("model.safetensors"), &bytes)?;
        let mut fp8 = AutoTransformerModel::from_pretrained(directory.0.to_str().unwrap(), device.clone(), lanes())
            .await?
            .without_native_replay();
        close(
            &fp8.forward(&tokens, Logits::All).await?,
            &reference.forward(&tokens, Logits::All).await?,
        )
        .await?;
        fp8.reset_kv_cache(KvFormat::Bf16).await?;
        let payload_bytes = fp8.placement().stats()?.source.payload_bytes;
        let cached = fp8.session(0)?.forward(&tokens).await?;
        fp8.reset_kv_cache(KvFormat::Bf16).await?;
        close(&fp8.session(0)?.forward(&tokens).await?, &cached).await?;
        assert_eq!(fp8.placement().stats()?.source.payload_bytes, payload_bytes);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixture: gemma4"]
async fn native_gemma_assistant_reloads_without_the_donor() -> Result<()> {
    use safetensors::{
        Dtype,
        SafeTensors,
        tensor::TensorView,
    };
    use serde_json::json;

    // Borrow layer zero and the tied table for a one-layer shared-KV assistant.
    let donor = Directory::new()?;
    let mut text: serde_json::Value = fixtures::json("gemma4/config.json")?;
    text["num_hidden_layers"] = 1.into();
    text["num_kv_shared_layers"] = 1.into();
    text["layer_types"] = json!(["sliding_attention"]);
    text["per_layer_config"] = json!({});
    text["hidden_size_per_layer_input"] = 0.into();
    text["vocab_size_per_layer_input"] = 0.into();
    text["use_double_wide_mlp"] = false.into();
    let config = json!({
        "architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant",
        "backbone_hidden_size": 24, "num_centroids": 32, "centroid_intermediate_top_k": 1,
        "use_ordered_embeddings": true, "text_config": text
    });
    fs::write(donor.0.join("config.json"), config.to_string())?;
    let bytes = fixtures::read("gemma4/model.safetensors")?;
    let target = SafeTensors::deserialize(&bytes)?;
    let mut weights = target.tensors();
    let order: Vec<_> = (0..32_i64).flat_map(i64::to_le_bytes).collect();
    weights.extend([
        (
            "pre_projection.weight".into(),
            target.tensor("model.layers.0.mlp.down_proj.weight")?,
        ),
        (
            "post_projection.weight".into(),
            TensorView::new(Dtype::BF16, vec![24, 24], &[0; 24 * 24 * 2])?,
        ),
        (
            "masked_embedding.centroids.weight".into(),
            target.tensor("model.embed_tokens.weight")?,
        ),
        (
            "masked_embedding.token_ordering".into(),
            TensorView::new(Dtype::I64, vec![32], &order)?,
        ),
    ]);
    safetensors::serialize_to_file(weights, None, &donor.0.join("model.safetensors"))?;
    let options = ModelLoadOptions {
        lanes: Some(lanes()),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let model = AutoTransformerModel::load_with_options(
        fixture("gemma4"),
        Device::Cpu,
        ModelLoadOptions {
            draft_model: Some(donor.0.clone()),
            ..options.clone()
        },
    )
    .await?;
    let output = Directory::new()?;
    let exported = model
        .export(
            &output.0,
            clumsy_transformer::TransformerExport::Shards(Default::default()),
        )
        .await?;
    drop(model);
    drop(donor);
    let archive = SourceArchive::open(&exported.index).await?;
    assert!(archive.metadata().document("clumsy.gemma4_assistant.config").is_some());
    drop(archive);
    let mut fp8 = options.clone();
    fp8.kv_format = Some(KvFormat::Fp8);
    let error = AutoTransformerModel::load_with_options(&exported.index, Device::Cpu, fp8)
        .await
        .err()
        .expect("FP8 must not admit the attached assistant");
    assert!(error.to_string().contains("independent KV row scales"), "{error:#}");
    let auto = AutoTransformerModel::load_with_options(exported.index, Device::Cpu, options).await?;
    assert!(
        auto.placement()
            .groups()?
            .iter()
            .any(|g| g.kind.as_ref() == "gemma_assistant")
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 MTP fixture: see clumsy-transformer/MANUAL_TESTS.md"]
async fn qwen_auto_exports_no_part_of_an_unsupported_mtp_head() -> Result<()> {
    let path = fixture("qwen3_5_mtp");
    let config = TransformerConfig::from_json(serde_json::from_slice(&fs::read(path.join("config.json"))?)?)?;
    let mut source = SourceArchive::open(&path).await?;
    // The target supports MTP, but this head carries a second decoder layer.
    let added = source.adopt(source.fork(), |name| {
        name.strip_prefix("mtp.layers.0.")
            .map(|key| format!("mtp.layers.1.{key}").into())
    })?;
    assert!(added > 0);
    let options = ModelLoadOptions {
        lanes: Some(lanes()),
        ..Default::default()
    };
    let model = AutoTransformerModel::from_archive(config, source, Device::Cpu, options.clone()).await?;
    let directory = Directory::new()?;
    let exported = model
        .export(
            &directory.0,
            clumsy_transformer::TransformerExport::Shards(Default::default()),
        )
        .await?;
    let source = SourceArchive::open(exported.index).await?;
    AutoTransformerModel::from_checkpoint(source.fork(), Device::Cpu, options).await?;
    assert!(!source.tensors().keys().any(|name| name.starts_with("mtp.")));
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: qwen3-5 and qwen3-5-dspark"]
async fn native_dspark_follows_the_loaded_head() -> Result<()> {
    use clumsy_transformer::Drafter;

    let options = ModelLoadOptions {
        lanes: Some(lanes()),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let donor = fixture("qwen3_5_dspark");
    let model = AutoTransformerModel::load_with_options(
        fixture("qwen3_5"),
        Device::Cpu,
        ModelLoadOptions {
            draft_model: Some(donor.clone()),
            ..options.clone()
        },
    )
    .await?;
    let directory = Directory::new()?;
    let exported = model
        .export(
            &directory.0,
            clumsy_transformer::TransformerExport::Shards(Default::default()),
        )
        .await?;
    let source = SourceArchive::open(&exported.index).await?;
    let key = "clumsy.dspark.config";
    assert!(!source.index_metadata().contains_key(key));
    assert_eq!(
        source.deserialize_metadata::<serde_json::Value>(key)?,
        serde_json::from_slice::<serde_json::Value>(&fs::read(donor.join("config.json"))?)?
    );
    let auto = AutoTransformerModel::from_checkpoint(source.fork(), Device::Cpu, options.clone()).await?;
    assert!(
        auto.placement()
            .groups()?
            .iter()
            .any(|g| g.kind.as_ref() == "dspark_markov")
    );

    let mut disabled = options;
    disabled.drafting.drafter = Drafter::None;
    let plain = AutoTransformerModel::from_checkpoint(source, Device::Cpu, disabled).await?;
    let stripped = Directory::new()?;
    let exported = plain
        .export(
            &stripped.0,
            clumsy_transformer::TransformerExport::Shards(Default::default()),
        )
        .await?;
    let source = SourceArchive::open(exported.index).await?;
    assert!(source.metadata().document(key).is_none());
    assert!(!source.tensors().keys().any(|name| name.starts_with("dspark.")));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn model_config_is_one_document_for_sidecars_and_native_records() -> Result<()> {
    use clumsy_nn::MetadataError;
    use clumsy_transformer::TransformerConfig;
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct Geometry {
        hidden_size: u32,
        eos_token_id: u32,
    }
    let key = TransformerConfig::MODEL_CONFIG;
    // An empty stock safetensors header, with no Clumsy state manifest.
    let mut plain = SourceArchive::from_bytes(b"\x08\0\0\0\0\0\0\0{}      ")?;
    assert!(matches!(
        plain.deserialize_metadata::<Geometry>(key),
        Err(MetadataError::Missing { .. })
    ));
    let config = serde_json::json!({"hidden_size":128, "eos_token_id":7});
    plain.attach_metadata(key, config.clone())?;
    assert!(matches!(
        plain.attach_metadata(key, config.clone()),
        Err(MetadataError::Conflict { .. })
    ));
    let store = clumsy_nn::VarStore::new();
    store.put_metadata(
        "clumsy.transformer.v1",
        serde_json::json!({
            "format_version":1, "config":config, "generation_eos":[11,12]
        })
        .to_string(),
    )?;
    let bytes = store.to_safetensors().await?;
    let mut native = SourceArchive::from_bytes(&bytes)?;
    assert!(matches!(
        native.attach_metadata("model_config", serde_json::json!({"hidden_size":1})),
        Err(MetadataError::Conflict { .. })
    ));
    assert!(matches!(
        native.attach_metadata(key, config),
        Err(MetadataError::Conflict { .. })
    ));
    for archive in [plain.fork().into_owned(), native.into_owned()] {
        assert_eq!(
            archive.deserialize_metadata::<Geometry>(key)?,
            Geometry {
                hidden_size: 128,
                eos_token_id: 7
            }
        );
        assert!(matches!(
            archive.deserialize_metadata::<bool>(key),
            Err(MetadataError::Invalid { .. })
        ));
        assert_eq!(archive.stats().payload_bytes, 0);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn checkpoint_metadata_rejects_missing_malformed_and_unsupported_configuration() -> Result<()> {
    let store = clumsy_nn::VarStore::new();
    let options = ModelLoadOptions {
        lanes: Some(lanes()),
        ..Default::default()
    };
    let config: serde_json::Value = serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?;
    let missing = store.to_safetensors().await?;
    let error =
        AutoTransformerModel::from_checkpoint(SourceArchive::from_bytes(&missing)?, Device::Cpu, options.clone())
            .await
            .err()
            .unwrap();
    assert!(error.to_string().contains("missing model_config metadata"), "{error:#}");
    let valid = serde_json::json!({"format_version":1,"config":config});
    let mut unsupported = valid.clone();
    unsupported["format_version"] = 2.into();
    let mut geometry = valid.clone();
    geometry["config"]["hidden_size"] = 0.into();
    let mut biased = valid.clone();
    biased["config"]["mlp_bias"] = true.into();
    let mut model_type = valid.clone();
    model_type["config"]["architectures"] = serde_json::json!(["SmolLM3ForCausalLM"]);
    model_type["config"]["model_type"] = "qwen3_5_text".into();
    let mut architecture = valid.clone();
    architecture["config"]["architectures"] = serde_json::json!(["UnknownArchitecture"]);
    let mut eos = valid.clone();
    eos["generation_eos"] = serde_json::json!([config["vocab_size"]]);
    let mut unknown = valid.clone();
    unknown["typo"] = true.into();
    for (record, message) in [
        ("not json".to_owned(), "parse transformer checkpoint metadata"),
        (unsupported.to_string(), "unsupported transformer checkpoint version 2"),
        (geometry.to_string(), "expected a nonzero usize"),
        (biased.to_string(), "biased SmolLM3 projections are not supported"),
        (model_type.to_string(), "expected model_type=smollm3"),
        (architecture.to_string(), "unsupported transformer architectures"),
        (eos.to_string(), "checkpoint EOS is outside the vocabulary"),
        (unknown.to_string(), "unknown field"),
    ] {
        store.put_metadata("clumsy.transformer.v1", record)?;
        let bytes = store.to_safetensors().await?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let error = AutoTransformerModel::from_checkpoint(source, Device::Cpu, options.clone())
            .await
            .err()
            .unwrap();
        assert!(
            format!("{error:#}").contains(message),
            "expected {message:?}: {error:#}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn resident_layer_groups_pack_through_the_shared_policy() -> Result<()> {
    let tokens = [1, 2, 3, 4].map(U24::new);
    let limit = 1024 * 1024;
    let device = Device::from_env()?;
    for name in ["qwen3_5", "gemma4"] {
        let default = AutoTransformerModel::load(fixture(name), device.clone(), lanes()).await?;
        let report = default.placement().report()?;
        let members: usize = report.blocks.iter().map(|block| block.members.len()).sum();
        assert_eq!(report.blocks.len() == members, cfg!(feature = "unpacked-weights"));
        let mut ordinary = AutoTransformerModel::load_with_options(
            fixture(name),
            device.clone(),
            ModelLoadOptions {
                lanes: Some(lanes()),
                weight_block_bytes: None,
                ..Default::default()
            },
        )
        .await?;
        let progress = clumsy_transformer::progress::LoadProgress::default();
        let mut packed = AutoTransformerModel::load_with_options(
            fixture(name),
            device.clone(),
            ModelLoadOptions {
                lanes: Some(lanes()),
                weight_block_bytes: Some(limit),
                progress: Some(progress.clone()),
                ..Default::default()
            },
        )
        .await?;
        let report = packed.placement().report()?;
        let individual = ordinary.placement().report()?;
        assert_eq!(report.weight_bytes, individual.weight_bytes);
        assert!(report.blocks.len() < individual.blocks.len());
        assert!(
            report
                .blocks
                .iter()
                .all(|block| block.bytes == block.payload_bytes && block.bytes <= limit)
        );
        let layers = report
            .groups
            .iter()
            .filter(|group| group.kind.as_ref() == "decoder_layer")
            .collect::<Vec<_>>();
        assert!(!layers.is_empty());
        for layer in layers {
            assert!(
                report
                    .blocks
                    .iter()
                    .any(|block| layer.members.iter().all(|name| block.members.contains_key(name))),
                "split layer {}",
                layer.id
            );
        }
        assert_eq!(
            packed.placement().stats()?.source.payload_bytes,
            ordinary.placement().stats()?.source.payload_bytes
        );
        close(
            &default.forward(&tokens, Logits::All).await?,
            &ordinary.forward(&tokens, Logits::All).await?,
        )
        .await?;
        close(
            &packed.forward(&tokens, Logits::All).await?,
            &ordinary.forward(&tokens, Logits::All).await?,
        )
        .await?;
        for chunk in tokens.chunks(2) {
            close(
                &packed.session(0)?.forward(chunk).await?,
                &ordinary.session(0)?.forward(chunk).await?,
            )
            .await?;
        }
        let status = progress.snapshot();
        assert_eq!(status.stage, clumsy_transformer::progress::LoadStage::Ready);
        assert_eq!(status.completed_groups, status.total_groups);
        assert_eq!(
            status.allocated_weight_bytes,
            packed.placement().stats()?.resident_weight_bytes
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn auto_generation_reuses_the_loaded_decoder_and_reports_actual_prefix_hits() -> Result<()> {
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 12,
        block_size: 2,
        ..Default::default()
    };
    let mut model = AutoTransformerModel::load(fixture("smollm3"), Device::Cpu, config).await?;
    let prompt = (1..=7).map(U24::new).collect::<Vec<_>>();
    let expected = extreme_index(
        &model.forward(&prompt[..5], Logits::Last).await?,
        1,
        Extremum::Max,
        true,
    )?
    .to_device(&Device::Cpu)
    .await?
    .as_slice::<u32>()?[0];
    model.session(0)?.forward(&prompt[..4]).await?;
    model.reset(0)?;
    let before = model.cache_usage()?;
    assert_eq!(before.cached_blocks, 2);
    let mut generator = model.into_generator(NonZeroUsize::new(2).unwrap())?;
    assert_eq!(generator.cache_usage().allocated_bytes, before.allocated_bytes);
    assert_eq!(generator.cache_usage().cached_blocks, before.cached_blocks);
    let active = generator.submit(Submission::new(prompt.clone(), 4))?;
    let queued = generator.submit(Submission::new(prompt.clone(), 4))?;
    assert!(generator.cancel(queued));
    let first = generator.step().await?;
    assert_eq!(
        first.admitted,
        [Admission {
            request: active,
            lane: 0,
            cached_tokens: 4
        }]
    );
    assert_eq!(first.processed_tokens, 2);
    assert!(first.tokens.is_empty());
    assert!(generator.cancel(active));
    assert!(!generator.cancel(active));
    assert!(generator.is_idle());
    assert_eq!(generator.cache_usage().live_blocks, 0);
    let request = generator.submit(Submission::new(prompt[..5].to_vec(), 2))?;
    let first = generator.step().await?;
    assert_eq!(
        first.admitted,
        [Admission {
            request,
            lane: 0,
            cached_tokens: 4
        }]
    );
    assert_eq!(first.tokens[0].token.get(), expected);
    while !generator.is_idle() {
        generator.step().await?;
    }
    assert_eq!(generator.cache_usage().live_blocks, 0);
    assert_eq!(generator.cache_usage().allocated_bytes, before.allocated_bytes);

    // Compare the same seeded request alone and beside a cancelled greedy lane.
    let sampling = clumsy_transformer::decoder::Sampling::new(1., 0.9, Some(17))?;
    let mut solo = Vec::new();
    generator.submit(Submission::new(prompt[..5].to_vec(), 4).with_sampling(sampling))?;
    while !generator.is_idle() {
        solo.extend(generator.step().await?.tokens.into_iter().map(|event| event.token));
    }
    let greedy = generator.submit(Submission::new(prompt[..5].to_vec(), 4))?;
    let seeded = generator.submit(Submission::new(prompt[..5].to_vec(), 4).with_sampling(sampling))?;
    let mut mixed = Vec::new();
    while !generator.is_idle() {
        for event in generator.step().await?.tokens {
            if event.request == greedy {
                assert_eq!(event.token.get(), expected);
                if event.finish.is_none() {
                    assert!(generator.cancel(greedy));
                }
            } else {
                assert_eq!(event.request, seeded);
                mixed.push(event.token);
            }
        }
    }
    assert_eq!(mixed, solo);
    let mut dirty = AutoTransformerModel::load(fixture("smollm3"), Device::Cpu, config).await?;
    dirty.session(0)?.forward(&prompt[..1]).await?;
    assert!(dirty.into_generator(NonZeroUsize::new(2).unwrap()).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn hybrid_auto_generation_stops_at_eos_and_cancellation_resets_only_its_lane() -> Result<()> {
    for (name, architecture) in [
        ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
        ("gemma4", "Gemma4ForConditionalGeneration"),
    ] {
        check_generation_lifecycle(name, architecture).await?;
    }
    Ok(())
}

async fn check_generation_lifecycle(name: &str, architecture: &str) -> Result<()> {
    let lanes = DecoderConfig {
        lane_count: 2,
        max_seq_len: 12,
        block_size: 2,
        ..Default::default()
    };
    let prompts = [
        [1, 3, 10, 17, 24].map(U24::new).to_vec(),
        [31, 6, 13].map(U24::new).to_vec(),
    ];
    let bf16 = ModelLoadOptions {
        lanes: Some(lanes),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let reference = AutoTransformerModel::load_with_options(fixture(name), Device::Cpu, bf16.clone()).await?;
    let mut expected = [Vec::new(), Vec::new()];
    // Independent full-sequence forwards avoid sharing the generator's cached state.
    for (prompt, expected) in prompts.iter().zip(&mut expected) {
        let mut tokens = prompt.clone();
        for _ in 0..2 {
            let token = U24::new(
                extreme_index(&reference.forward(&tokens, Logits::Last).await?, 1, Extremum::Max, true)?
                    .as_slice::<u32>()?[0],
            );
            expected.push(token);
            tokens.push(token);
        }
    }
    let load = async |eos: u32| {
        let mut text: serde_json::Value = serde_json::from_slice(&fs::read(fixture(name).join("config.json"))?)?;
        text["eos_token_id"] = eos.into();
        let config = TransformerConfig::from_json(serde_json::json!({
            "architectures": [architecture], "text_config": text,
        }))?;
        AutoTransformerModel::from_archive(
            config,
            SourceArchive::open(fixture(name)).await?,
            Device::Cpu,
            bf16.clone(),
        )
        .await
    };
    let mut generator = load(expected[0][0].get())
        .await?
        .into_generator(NonZeroUsize::new(2).unwrap())?;
    let allocated = generator.cache_usage().allocated_bytes;
    for _ in 0..2 {
        let request = generator.submit(Submission::new(prompts[0].clone(), 4))?;
        for chunk in 0..2 {
            let step = generator.step().await?;
            assert_eq!(step.processed_tokens, 2);
            assert!(step.tokens.is_empty());
            if chunk == 0 {
                assert_eq!(
                    step.admitted,
                    [Admission {
                        request,
                        lane: 0,
                        cached_tokens: 0
                    }]
                );
            }
        }
        let step = generator.step().await?;
        assert_eq!(step.processed_tokens, 1);
        assert_eq!(step.tokens.len(), 1);
        assert_eq!(step.tokens[0].request, request);
        assert_eq!(step.tokens[0].token, expected[0][0]);
        assert_eq!(step.tokens[0].finish, Some(FinishReason::Eos));
        assert!(generator.is_idle());
        assert_eq!(generator.cache_usage().live_blocks, 0);
        assert_eq!(generator.cache_usage().allocated_bytes, allocated);
    }

    // Keep both requests decoding while cancelling a partially prefilled lane.
    let eos = (0..reference.config().vocab_size() as u32)
        .map(U24::new)
        .find(|token| expected.iter().all(|tokens| !tokens.contains(token)))
        .unwrap();
    let mut generator = load(eos.get()).await?.into_generator(NonZeroUsize::new(2).unwrap())?;
    let cancelled = generator.submit(Submission::new(prompts[0].clone(), 2))?;
    let survivor = generator.submit(Submission::new(prompts[1].clone(), 2))?;
    let queued = generator.submit(Submission::new(prompts[0].clone(), 2))?;
    assert!(generator.cancel(queued));
    let step = generator.step().await?;
    assert_eq!(
        step.admitted,
        [
            Admission {
                request: cancelled,
                lane: 0,
                cached_tokens: 0
            },
            Admission {
                request: survivor,
                lane: 1,
                cached_tokens: 0
            },
        ]
    );
    assert_eq!(step.processed_tokens, 4);
    assert!(step.tokens.is_empty());
    assert!(generator.cancel(cancelled));
    assert!(!generator.cancel(cancelled));
    let restarted = generator.submit(Submission::new(prompts[0].clone(), 2))?;
    let mut actual = Vec::new();
    for tick in 0..4 {
        let step = generator.step().await?;
        if tick == 0 {
            assert_eq!(
                step.admitted,
                [Admission {
                    request: restarted,
                    lane: 0,
                    cached_tokens: 0
                }]
            );
        }
        actual.extend(
            step.tokens
                .into_iter()
                .map(|event| (event.request, event.token, event.finish)),
        );
    }
    assert_eq!(
        actual,
        [
            (survivor, expected[1][0], None),
            (survivor, expected[1][1], Some(FinishReason::TokenLimit)),
            (restarted, expected[0][0], None),
            (restarted, expected[0][1], Some(FinishReason::TokenLimit)),
        ]
    );
    assert!(generator.is_idle());
    assert_eq!(generator.cache_usage().live_blocks, 0);
    assert_eq!(generator.cache_usage().allocated_bytes, allocated);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unsupported_kv_formats_are_rejected_before_opening_weights() -> Result<()> {
    let directory = Directory::new()?;
    fs::copy(config_fixture("qwen3_5"), directory.0.join("config.json"))?;
    for (format, mode, message) in [
        (
            KvFormat::TurboQuant { k: 0, v: 4 },
            LoadMode::Inference,
            "widths must be in 1..=8",
        ),
        (KvFormat::Q8_0, LoadMode::Training, "encoded KV is not supported"),
        #[cfg(not(feature = "ggml"))]
        (KvFormat::Q8_0, LoadMode::Inference, "Q8_0 KV requires the ggml feature"),
    ] {
        let options = ModelLoadOptions {
            mode,
            lanes: Some(lanes()),
            kv_format: Some(format),
            ..Default::default()
        };
        let error = AutoTransformerModel::load_with_options(&directory.0, Device::Cpu, options)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains(message), "{error:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unsupported_packing_is_rejected_before_opening_weights() -> Result<()> {
    let directory = Directory::new()?;
    for (name, mode, bytes) in [
        ("smollm3", LoadMode::Inference, 0),
        ("smollm3", LoadMode::Inference, u64::MAX),
    ] {
        fs::copy(config_fixture(name), directory.0.join("config.json"))?;
        let options = ModelLoadOptions {
            mode,
            weight_block_bytes: Some(bytes),
            lanes: Some(lanes()),
            ..Default::default()
        };
        let error = AutoTransformerModel::load_with_options(&directory.0, Device::Cpu, options)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("weight_block_bytes"), "{error:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn native_replay_rejects_unqualified_models_and_training() -> Result<()> {
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let model = AutoTransformerModel::load(fixture(name), Device::Cpu, lanes()).await?;
        assert!(model.with_native_replay().await.is_err());
    }
    {
        let options = ModelLoadOptions {
            mode: LoadMode::Training,
            ..Default::default()
        };
        let model = AutoTransformerModel::load_with_options(fixture("smollm3"), Device::Cpu, options).await?;
        let error = model.with_native_replay().await.err().unwrap();
        assert!(error.to_string().contains("inference loads"), "{error:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn graph_capture_environment() -> Result<()> {
    // Each child owns its environment; the test process never mutates it.
    if let Ok(value) = std::env::var("_CLUMSY_TEST_GRAPH_CAPTURE") {
        let device = Device::from_env()?;
        let direct = smollm3::Model::load(fixture("smollm3"), device.clone()).await;
        let auto = AutoTransformerModel::load(fixture("smollm3"), device.clone(), lanes()).await;
        if value == "invalid" {
            assert!(direct.err().unwrap().to_string().contains("CLUMSY_GRAPH_CAPTURE"));
            assert!(auto.err().unwrap().to_string().contains("CLUMSY_GRAPH_CAPTURE"));
            if matches!(device, Device::Cpu) {
                for name in ["qwen3_5", "gemma4"] {
                    AutoTransformerModel::load(fixture(name), Device::Cpu, lanes()).await?;
                }
            }
            return Ok(());
        }
        let disabled = matches!(value.as_str(), "0" | "false");
        let direct = direct?;
        let mut auto = auto?;
        // The process opt-out overrides explicit enable requests as well.
        let direct = if disabled { direct.with_native_replay()? } else { direct };
        if disabled {
            auto = auto.with_native_replay().await?;
        }
        let tokens = [1, 2, 3, 4].map(U24::new);
        let mut direct = direct.session(8)?;
        let mut auto = auto.session(0)?;
        for input in [&tokens[..2], &tokens[2..3], &tokens[3..]] {
            close(&direct.forward(input).await?, &auto.forward(input).await?).await?;
        }
        let native = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => true,
            #[cfg(feature = "hip")]
            Device::Hip(_) => true,
            _ => false,
        };
        let expected = if native && !disabled {
            smollm3::ReplayStats {
                captures: 1,
                replays: 1,
            }
        } else {
            smollm3::ReplayStats::default()
        };
        assert_eq!(direct.replay_stats(), expected);
        assert_eq!(auto.replay_stats(), expected);
        return Ok(());
    }
    for value in [None, Some("0"), Some("false"), Some("1"), Some("true"), Some("invalid")] {
        let mut command = std::process::Command::new(std::env::current_exe()?);
        command
            .args(["--exact", "graph_capture_environment", "--include-ignored"])
            .env("_CLUMSY_TEST_GRAPH_CAPTURE", value.unwrap_or("default"))
            .env_remove("CLUMSY_GRAPH_CAPTURE");
        if let Some(value) = value {
            command.env("CLUMSY_GRAPH_CAPTURE", value);
        }
        let output = command.output()?;
        assert!(
            output.status.success(),
            "{value:?}: {}{}",
            clumsy_simd::utf8::from_utf8_lossy(&output.stdout),
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn lane_allocation_and_host_limits_fail_without_discarding_state() -> Result<()> {
    let invalid = DecoderConfig {
        lane_count: 0,
        ..lanes()
    };
    assert!(invalid.cache_layout().is_err());
    assert!(
        DecoderConfig {
            lane_count: u32::MAX,
            max_seq_len: 32,
            ..lanes()
        }
        .cache_layout()
        .is_err()
    );
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let error = AutoTransformerModel::load(
            fixture(name),
            Device::Cpu,
            DecoderConfig {
                max_cache_bytes: 0,
                ..lanes()
            },
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("cache budget"), "{error:#}");
    }
    let mut model = AutoTransformerModel::load(
        fixture("qwen3_5"),
        Device::Cpu,
        DecoderConfig {
            max_host_bytes: CacheBudget::Bytes(0),
            ..lanes()
        },
    )
    .await?;
    model.session(0)?.forward(&[U24::new(1)]).await?;
    let before = model.info(0)?;
    assert!(model.offload(0).await.is_err());
    assert_eq!(model.info(0)?, before);
    assert_eq!(model.cache_usage()?.host_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn detached_qwen_text_checkpoint_reloads_bf16_and_q8_recurrent_state() -> Result<()> {
    use clumsy_transformer::decoder::ResumeContext;
    async fn finish(generator: &mut clumsy_transformer::AutoGenerator) -> Result<(Vec<U24>, Vec<u32>)> {
        let mut tokens = Vec::new();
        let mut cached = Vec::new();
        while !generator.is_idle() {
            let step = generator.step().await?;
            anyhow::ensure!(step.failed.is_empty(), "generation failed");
            tokens.extend(step.tokens.into_iter().map(|event| event.token));
            cached.extend(step.admitted.into_iter().map(|event| event.cached_tokens));
        }
        Ok((tokens, cached))
    }
    let device = Device::from_env()?;
    let formats = [KvFormat::Bf16, KvFormat::Q8_0, KvFormat::TurboQuant { k: 6, v: 4 }];
    for format in formats.into_iter().filter(|format| format.is_compiled()) {
        let options = ModelLoadOptions {
            lanes: Some(DecoderConfig {
                max_seq_len: 64,
                block_size: 2,
                cache_mode: clumsy_transformer::decoder::CacheMode::Host,
                ..Default::default()
            }),
            kv_format: Some(format),
            ..Default::default()
        };
        let plan = clumsy_transformer::PretrainedSource::resolve(
            fixture("qwen3_5").to_string_lossy(),
            clumsy_transformer::PretrainedOptions::default(),
        )
        .await?
        .model_load_plan(options.clone())
        .await?;
        let prompt = [1, 4, 7, 3].map(U24::new).to_vec();
        let mut reference =
            AutoTransformerModel::load_with_options(fixture("qwen3_5"), device.clone(), options.clone())
                .await?
                .into_generator(NonZeroUsize::new(2).unwrap())?;
        let (_, reference_context) = reference.submit_retained(Submission::new(prompt.clone(), 4))?;
        let reference_first = finish(&mut reference).await?.0;
        let checkpoint = {
            let mut source = plan
                .load(device.clone())
                .await?
                .into_generator(NonZeroUsize::new(2).unwrap())?;
            let (_, context) = source.submit_retained(Submission::new(prompt, 4).with_checkpoint(Some(3)))?;
            assert_eq!(finish(&mut source).await?.0, reference_first);
            source.export_context(context).await?.unwrap()
        };
        device.synchronize().await?;
        let mut unrelated =
            AutoTransformerModel::load_with_options(fixture("qwen3_5"), device.clone(), options.clone())
                .await?
                .into_generator(NonZeroUsize::new(2).unwrap())?;
        assert!(
            unrelated
                .import_context(&checkpoint)
                .await
                .unwrap_err()
                .to_string()
                .contains("namespace")
        );
        drop(unrelated);
        let mut destination = plan.load(device.clone()).await?;
        destination.download(0).await?; // An empty backup must not survive successful import.
        let mut restored = destination.into_generator(NonZeroUsize::new(2).unwrap())?;
        let context = restored.import_context(&checkpoint).await?;
        let roundtrip = restored.export_context(context).await?.unwrap();
        assert_eq!(roundtrip.tokens(), checkpoint.tokens());
        assert_eq!(roundtrip.host_bytes(), checkpoint.host_bytes());
        assert!(checkpoint.host_bytes() > 0);
        let mut continuation = checkpoint.tokens().to_vec();
        continuation.extend([U24::new(6), U24::new(11)]);
        assert!(matches!(
            restored.resume_context(context, Submission::new(continuation.clone(), 6))?,
            ResumeContext::Submitted(_)
        ));
        reference.resume_context(reference_context, Submission::new(continuation, 6))?;
        let actual = finish(&mut restored).await?;
        let expected = finish(&mut reference).await?;
        assert_eq!(actual, expected, "{format}");
        assert_eq!(actual.1, vec![checkpoint.tokens().len() as u32]);

        // A rewritten assistant suffix needs the earlier recurrence as well as KV.
        restored.release_context(context);
        reference.release_context(reference_context);
        let context = restored.import_context(&checkpoint).await?;
        let rewritten = [1, 4, 7, 6, 11].map(U24::new).to_vec();
        assert!(matches!(
            restored.resume_context(context, Submission::new(rewritten.clone(), 4).with_checkpoint(Some(4)))?,
            ResumeContext::Submitted(_)
        ));
        reference.submit(Submission::new(rewritten, 4))?;
        let (actual, cached) = finish(&mut restored).await?;
        assert_eq!(actual, finish(&mut reference).await?.0, "{format}");
        assert_eq!(cached, [3]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn shared_lanes_transfer_reset_and_checkpoint() -> Result<()> {
    let device = Device::from_env()?;
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 12,
        block_size: 2,
        cache_mode: clumsy_transformer::decoder::CacheMode::Host,
        ..Default::default()
    };
    let prompt = (1..=11).map(U24::new).collect::<Vec<_>>();
    let other = (1..=12).rev().map(U24::new).collect::<Vec<_>>();
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let options = ModelLoadOptions {
            lanes: Some(config),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        };
        let mut model = AutoTransformerModel::load_with_options(fixture(name), device.clone(), options.clone()).await?;
        let mut reference = AutoTransformerModel::load_with_options(fixture(name), device.clone(), options).await?;
        let allocated = model.cache_usage()?.allocated_bytes;
        assert!(allocated > 0);
        let empty = model.info(0)?;
        assert_eq!(empty.seq_len, 0);
        assert_eq!(empty.active_bytes, 0);
        assert_eq!(empty.initialized_recurrent_groups, 0);
        assert_eq!(empty.recurrent_groups > 0, name == "qwen3_5");
        // Allocation must not make a virgin recurrent lane look initialized.
        let first = model.session(0)?.forward(&prompt[..1]).await?;
        close(&first, &reference.forward(&prompt[..1], Logits::Last).await?).await?;
        model.reset(0)?;
        assert_eq!(model.info(0)?, empty);
        let prefix = model.session(0)?.forward(&prompt).await?;
        close(&prefix, &reference.session(0)?.forward(&prompt).await?).await?;
        model.session(1)?.forward(&other[..11]).await?;
        assert_eq!(model.info(0)?.seq_len, 11);
        assert_eq!(model.info(1)?.seq_len, 11);
        let live = model.info(0)?;
        assert!(live.active_bytes > 0);
        assert_eq!(live.initialized_recurrent_groups, live.recurrent_groups);
        model.download(0).await?;
        assert_eq!(model.info(0)?.host_bytes, live.active_bytes);
        model.evict_host(0)?;
        assert_eq!(model.info(0)?.host_bytes, 0);
        model.set_enabled(0, false)?;
        assert!(model.session(0)?.forward(&prompt[..1]).await.is_err());
        model.offload(0).await?;
        assert_eq!(model.info(0)?.residency, LaneResidency::Host);
        assert_eq!(model.info(0)?.seq_len, 11);
        assert!(model.evict_host(0).is_err()); // Last valid copy cannot be evicted.
        // Fill the other lane after reset so released physical pages are reused.
        model.reset(1)?;
        model.session(1)?.forward(&other).await?;
        model.restore(0).await?;
        // Restoration turns the last copy into an evictable backup.
        assert_eq!(model.info(0)?.host_bytes, live.active_bytes, "{name}");
        model.evict_host(0)?;
        assert_eq!(model.info(0)?.host_bytes, 0);
        assert!(!model.info(0)?.enabled);
        model.set_enabled(0, true)?;
        let restored = model.session(0)?.forward(&prompt[..1]).await?;
        close(&restored, &reference.session(0)?.forward(&prompt[..1]).await?).await?;
        assert_eq!(model.info(1)?.seq_len, 12);
        assert_eq!(model.cache_usage()?.allocated_bytes, allocated);
        // A whole-state checkpoint also resumes in a different recurrent slot.
        model.clear()?;
        reference.clear()?;
        model.session(0)?.forward(&prompt[..5]).await?;
        reference.session(0)?.forward(&prompt[..5]).await?;
        model.offload(0).await?;
        model.fork(0, 1).await?;
        model.reset(0)?;
        model.session(0)?.forward(&other[..3]).await?;
        let forked = model.session(1)?.forward(&prompt[5..7]).await?;
        close(&forked, &reference.session(0)?.forward(&prompt[5..7]).await?).await?;
        assert_eq!(model.info(0)?.seq_len, 3);
        assert_eq!(model.info(1)?.seq_len, 7);
        model.download(1).await?;
        let inputs = [
            LaneInput {
                lane: 1,
                tokens: &prompt[7..8],
            },
            LaneInput {
                lane: 0,
                tokens: &other[3..5],
            },
        ];
        let batched = model.append(&inputs, Logits::All).await?;
        assert!(batched.layout().dims().eq([3, model.config().vocab_size()]));
        assert_eq!(model.info(1)?.host_bytes, 0);
        assert_eq!(model.info(0)?.seq_len, 5);
        close(
            &batched.narrow(0, 0, 1)?,
            &reference.session(0)?.forward(&prompt[7..8]).await?,
        )
        .await?;
        model.reset(1)?;
        assert_eq!(model.info(1)?, empty);
        assert_eq!(model.info(0)?.seq_len, 5);
        model.offload(0).await?;
        let before = model.placement().stats()?;
        let resolved = model.lane_config()?;
        assert_eq!(
            resolved,
            DecoderConfig {
                max_host_bytes: CacheBudget::Bytes(config.host_capacity(allocated)?),
                ..config
            }
        );
        model.reset_kv_cache(KvFormat::Bf16).await?;
        assert_eq!(model.lane_config()?, resolved);
        assert_eq!(model.info(0)?, empty);
        assert_eq!(model.info(1)?, empty);
        let usage = model.cache_usage()?;
        assert_eq!((usage.live_blocks, usage.cached_blocks, usage.host_bytes), (0, 0, 0));
        assert_eq!(usage.allocated_bytes, allocated);
        assert_eq!(
            model.placement().stats()?.source.payload_bytes,
            before.source.payload_bytes
        );
        reference.clear()?;
        close(
            &model.session(0)?.forward(&prompt).await?,
            &reference.session(0)?.forward(&prompt).await?,
        )
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn gemma_shared_histories_use_the_requested_codec_after_reset() -> Result<()> {
    let device = Device::from_env()?;
    let encoded = KvFormat::TurboQuant { k: 6, v: 4 };
    let load = |format| {
        AutoTransformerModel::load_with_options(
            fixture("gemma4"),
            device.clone(),
            ModelLoadOptions {
                lanes: Some(lanes()),
                kv_format: Some(format),
                ..Default::default()
            },
        )
    };
    let mut model = load(encoded).await?;
    let tokens = (1..=18).map(U24::new).collect::<Vec<_>>();
    model.session(0)?.forward(&tokens[..5]).await?;
    for format in [KvFormat::Bf16, encoded] {
        model.reset_kv_cache(format).await?;
        let mut fresh = load(format).await?;
        assert_eq!(model.cache_usage()?, fresh.cache_usage()?);
        for chunk in [&tokens[..16], &tokens[16..]] {
            close(
                &model.session(0)?.forward(chunk).await?,
                &fresh.session(0)?.forward(chunk).await?,
            )
            .await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn host_budget_after_format_reset_matches_fresh_allocation() -> Result<()> {
    use clumsy_transformer::decoder::CacheMode;
    // Enough BF16 history for automatic sizing to exceed the 64 MiB host floor.
    let config = DecoderConfig {
        cache_mode: CacheMode::Host,
        lane_count: 4608,
        max_seq_len: 64,
        ..Default::default()
    };
    let load = |format, max_host_bytes| {
        AutoTransformerModel::load_with_options(
            fixture("smollm3"),
            Device::Cpu,
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_host_bytes,
                    ..config
                }),
                kv_format: Some(format),
                ..Default::default()
            },
        )
    };
    let mut model = load(KvFormat::Bf16, CacheBudget::Automatic).await?;
    let original = model.lane_config()?;
    model.session(0)?.forward(&[U24::new(1)]).await?;
    model.offload(0).await?;
    assert!(model.cache_usage()?.host_bytes > 0);
    for format in [KvFormat::Fp8, KvFormat::Bf16, KvFormat::Fp8] {
        model.reset_kv_cache(format).await?;
        assert_eq!(model.cache_usage()?.host_bytes, 0);
        let fresh = load(format, CacheBudget::Automatic).await?;
        let expected = fresh.lane_config()?;
        if format == KvFormat::Fp8 {
            assert_ne!(expected.max_host_bytes, original.max_host_bytes);
        }
        assert_eq!(model.lane_config()?, expected);
    }
    let expected = config.host_capacity(model.cache_usage()?.allocated_bytes)?;
    let generator = model.into_generator(NonZeroUsize::MIN)?;
    assert_eq!(generator.backing_store().host_usage().capacity_bytes, expected);
    let mut fixed = load(KvFormat::Bf16, CacheBudget::Bytes(0)).await?;
    fixed.reset_kv_cache(KvFormat::Fp8).await?;
    assert_eq!(fixed.lane_config()?.max_host_bytes, CacheBudget::Bytes(0));
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn kv_format_reset_retains_weights_and_matches_fresh_lanes() -> Result<()> {
    let device = Device::from_env()?;
    let options = ModelLoadOptions {
        lanes: Some(lanes()),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let mut model = AutoTransformerModel::load_with_options(fixture("smollm3"), device.clone(), options.clone())
        .await?
        .without_native_replay();
    let tokens = (1..=18).map(U24::new).collect::<Vec<_>>();
    let full = model.forward(&tokens, Logits::All).await?;
    let held = model
        .append(
            &[LaneInput {
                lane: 0,
                tokens: &tokens,
            }],
            Logits::All,
        )
        .await?;
    let snapshot = held.copy().await?;
    let state = model.info(0)?;
    let usage = model.cache_usage()?;
    assert!(model.reset_kv_cache(KvFormat::TurboQuant { k: 0, v: 8 }).await.is_err());
    assert_eq!(model.info(0)?, state);
    assert_eq!(model.cache_usage()?, usage);
    let before = model.placement().stats()?;
    let formats = [
        KvFormat::Fp8,
        #[cfg(feature = "ggml")]
        KvFormat::Q8_0,
        KvFormat::Bf16,
    ];
    for format in formats {
        model.reset_kv_cache(format).await?;
        assert_eq!(model.info(0)?.seq_len, 0);
        let usage = model.cache_usage()?;
        assert_eq!((usage.live_blocks, usage.cached_blocks, usage.reused_tokens), (0, 0, 0));
        assert_eq!(model.session(0)?.replay_stats(), smollm3::ReplayStats::default());
        let mut fresh = AutoTransformerModel::load_with_options(
            fixture("smollm3"),
            device.clone(),
            ModelLoadOptions {
                kv_format: Some(format),
                ..options.clone()
            },
        )
        .await?
        .without_native_replay();
        assert_eq!(model.lane_config()?, fresh.lane_config()?);
        assert_eq!(model.cache_usage()?, fresh.cache_usage()?);
        // Cross a page boundary, including FP8's replacement-page accounting.
        for chunk in [&tokens[..16], &tokens[16..]] {
            close(
                &model
                    .append(&[LaneInput { lane: 0, tokens: chunk }], Logits::All)
                    .await?,
                &fresh
                    .append(&[LaneInput { lane: 0, tokens: chunk }], Logits::All)
                    .await?,
            )
            .await?;
        }
        close(&held, &snapshot).await?;
        close(&model.forward(&tokens, Logits::All).await?, &full).await?;
        let after = model.placement().stats()?;
        assert_eq!(after.source.payload_bytes, before.source.payload_bytes);
        assert_eq!(after.resident_weight_bytes, before.resident_weight_bytes);
        model.reset(0)?;
        assert!(model.cache_usage()?.cached_blocks > 0);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA or HIP and selected model operation images"]
async fn native_auto_decode_replay_preserves_state_and_prepared_weights() -> Result<()> {
    let device = Device::from_env()?;
    let mut eager = AutoTransformerModel::load(fixture("smollm3"), device.clone(), lanes())
        .await?
        .without_native_replay();
    let mut captured = AutoTransformerModel::load(fixture("smollm3"), device.clone(), lanes()).await?;
    let placement = captured.placement().clone();
    let tokens = (1..=18).map(U24::new).collect::<Vec<_>>();
    close(
        &captured.forward(&tokens[..3], Logits::All).await?,
        &eager.forward(&tokens[..3], Logits::All).await?,
    )
    .await?;
    let mut actual = captured.session(0)?;
    let mut expected = eager.session(0)?;
    close(
        &actual.forward(&tokens[..14]).await?,
        &expected.forward(&tokens[..14]).await?,
    )
    .await?;
    assert_eq!(actual.replay_stats(), smollm3::ReplayStats::default());
    let before = placement.stats()?;
    let mut snapshots = Vec::new();
    for (index, (captures, replays)) in [(1, 0), (1, 1), (1, 2), (1, 3)].into_iter().enumerate() {
        let input = &tokens[14 + index..15 + index];
        let value = actual.forward(input).await?;
        let reference = expected.forward(input).await?;
        assert!(!value.requires_grad());
        close(&value, &reference).await?;
        assert_eq!(actual.replay_stats(), smollm3::ReplayStats { captures, replays });
        assert_eq!(actual.len(), expected.len());
        let stats = placement.stats()?;
        assert_eq!(stats.active_leases, 0);
        assert_eq!(stats.source.payload_bytes, before.source.payload_bytes);
        snapshots.push((value, reference));
    }
    for (value, reference) in snapshots {
        close(&value, &reference).await?;
    }
    let stats = actual.replay_stats();
    assert!(actual.forward(&[U24::new(U24::MAX)]).await.is_err());
    assert_eq!(actual.replay_stats(), stats);
    assert_eq!(actual.len(), 18);
    actual.reset();
    expected.reset();
    assert!(actual.is_empty());
    assert_eq!(actual.replay_stats(), stats);
    close(
        &actual.forward(&tokens[..1]).await?,
        &expected.forward(&tokens[..1]).await?,
    )
    .await?;
    assert_eq!(
        actual.replay_stats(),
        smollm3::ReplayStats {
            captures: stats.captures,
            replays: stats.replays + 1
        }
    );
    assert_eq!(placement.stats()?.active_leases, 0);
    for format in [KvFormat::Fp8, KvFormat::Bf16] {
        captured.reset_kv_cache(format).await?;
        eager.reset_kv_cache(format).await?;
        assert_eq!(captured.session(0)?.replay_stats(), smollm3::ReplayStats::default());
        close(
            &captured.session(0)?.forward(&tokens[..14]).await?,
            &eager.session(0)?.forward(&tokens[..14]).await?,
        )
        .await?;
        for index in 14..16 {
            close(
                &captured.session(0)?.forward(&tokens[index..index + 1]).await?,
                &eager.session(0)?.forward(&tokens[index..index + 1]).await?,
            )
            .await?;
        }
        assert_eq!(
            captured.session(0)?.replay_stats(),
            smollm3::ReplayStats {
                captures: 1,
                replays: 1
            }
        );
        assert_eq!(eager.session(0)?.replay_stats(), smollm3::ReplayStats::default());
        assert_eq!(placement.stats()?.source.payload_bytes, before.source.payload_bytes);
    }
    let options = ModelLoadOptions {
        placement: "model.layers.[2..4]=cpu".into(),
        lanes: Some(lanes()),
        ..Default::default()
    };
    let mut mixed = AutoTransformerModel::load_with_options(fixture("smollm3"), device, options).await?;
    let mut request = mixed.session(0)?;
    drop(request.forward(&tokens[..2]).await?);
    drop(request.forward(&tokens[2..3]).await?);
    assert_eq!(request.replay_stats(), smollm3::ReplayStats::default());
    Ok(())
}

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
async fn native_compressed_replay_capacity(format: KvFormat) -> Result<()> {
    use clumsy_nn::{
        EncodedCodec,
        EncodedLayout,
        attention_capacity_limit,
    };
    let device = Device::from_env()?;
    let native = match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => true,
        #[cfg(feature = "hip")]
        Device::Hip(_) => true,
        _ => false,
    };
    anyhow::ensure!(native, "native replay qualification requires CUDA or HIP");
    let path = fixture("smollm3");
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(path.join("config.json"))?)?;
    let model = smollm3::Config::from_json(json.clone())?;
    let codec = match format {
        KvFormat::Q8_0 => EncodedCodec::Q8,
        KvFormat::TurboQuant { k, v } => EncodedCodec::TurboQuant { bits: [k, v] },
        _ => unreachable!(),
    };
    // Keep page allocation independent of the attention tile boundary. The
    // seeded fixture's weights are unchanged; only its context is extended.
    let block_size = 7;
    let layout = EncodedLayout {
        version: 1,
        codec,
        block_size,
        heads: model.attention.num_key_value_heads.get(),
        dim: model.attention.head_dim(),
    };
    let boundary = attention_capacity_limit(&device, layout, 1)?;
    anyhow::ensure!((4..=512).contains(&boundary), "unexpected test capacity {boundary}");
    let max_seq_len = boundary + 2;
    json["max_position_embeddings"] = max_seq_len.into();
    let config = TransformerConfig::from_json(json)?;
    let lanes = DecoderConfig {
        lane_count: 2,
        block_size,
        max_seq_len,
        ..Default::default()
    };
    let options = ModelLoadOptions {
        lanes: Some(lanes),
        kv_format: Some(format),
        ..Default::default()
    };
    let mut captured = AutoTransformerModel::from_archive(
        config.clone(),
        SourceArchive::open(&path).await?,
        device.clone(),
        options.clone(),
    )
    .await?;
    let admitted_lanes = captured.lane_config()?;
    let mut eager =
        AutoTransformerModel::from_archive(config, SourceArchive::open(&path).await?, device.clone(), options)
            .await?
            .without_native_replay();
    let tokens = [
        (0..max_seq_len).map(|i| U24::new(1 + i * 7 % 15)).collect::<Vec<_>>(),
        (0..max_seq_len).map(|i| U24::new(16 + i * 11 % 16)).collect::<Vec<_>>(),
    ];
    for (lane, prompt) in tokens.iter().enumerate() {
        close(
            &captured
                .session(lane as u32)?
                .forward(&prompt[..boundary as usize - 2])
                .await?,
            &eager
                .session(lane as u32)?
                .forward(&prompt[..boundary as usize - 2])
                .await?,
        )
        .await?;
    }
    assert_eq!(captured.session(0)?.replay_stats(), smollm3::ReplayStats::default());
    assert_eq!(
        captured.cache_usage()?.live_blocks,
        2 * (boundary - 2).div_ceil(block_size) as usize
    );
    let mut snapshots: Vec<(Tensor, Tensor)> = Vec::new();
    let counts = [[(1, 0), (1, 1)], [(1, 2), (1, 3)], [(2, 3), (2, 4)], [(2, 5), (2, 6)]];
    for (index, end) in (boundary - 1..=max_seq_len).enumerate() {
        let capacity = attention_capacity_limit(&device, layout, end)?.min(max_seq_len);
        assert_eq!(capacity, if end <= boundary { boundary } else { max_seq_len });
        for (lane, prompt) in tokens.iter().enumerate() {
            // Distinct live prefixes occupy different pages. Switching the
            // active lane must rebind the same graph to its current history.
            let input = &prompt[end as usize - 1..end as usize];
            let value = captured.session(lane as u32)?.forward(input).await?;
            let reference = eager.session(lane as u32)?.forward(input).await?;
            close(&value, &reference).await?;
            assert!(snapshots.iter().all(|(held, _)| !held.shares_storage(&value)));
            assert!(!value.requires_grad());
            let (captures, replays) = counts[index][lane];
            assert_eq!(
                captured.session(lane as u32)?.replay_stats(),
                smollm3::ReplayStats { captures, replays }
            );
            assert_eq!(captured.info(lane as u32)?.seq_len, end);
            snapshots.push((value, reference));
        }
        assert_eq!(
            captured.cache_usage()?.live_blocks,
            2 * end.div_ceil(block_size) as usize
        );
        println!(
            "AUTO_COMPRESSED_REPLAY {format:?} end={end} capacity={capacity} stats={:?}",
            captured.session(0)?.replay_stats()
        );
    }
    // Reset from the upper bucket must return to the original capacity and
    // capture again, then reuse that new graph on the next short decode.
    for lane in 0..2 {
        captured.reset(lane)?;
        eager.reset(lane)?;
    }
    for end in 1..=2 {
        close(
            &captured.session(0)?.forward(&tokens[0][end - 1..end]).await?,
            &eager.session(0)?.forward(&tokens[0][end - 1..end]).await?,
        )
        .await?;
        assert_eq!(
            captured.session(0)?.replay_stats(),
            smollm3::ReplayStats {
                captures: 3,
                replays: 5 + end as u64
            }
        );
    }
    for replacement in [KvFormat::Bf16, format] {
        captured.reset_kv_cache(replacement).await?;
        eager.reset_kv_cache(replacement).await?;
        assert_eq!(captured.lane_config()?, admitted_lanes);
        assert_eq!(captured.info(0)?.seq_len, 0);
        assert_eq!(captured.cache_usage()?.live_blocks, 0);
        assert_eq!(captured.session(0)?.replay_stats(), smollm3::ReplayStats::default());
        for input in [&tokens[0][..2], &tokens[0][2..3], &tokens[0][3..4]] {
            close(
                &captured.session(0)?.forward(input).await?,
                &eager.session(0)?.forward(input).await?,
            )
            .await?;
        }
        assert_eq!(
            captured.session(0)?.replay_stats(),
            smollm3::ReplayStats {
                captures: 1,
                replays: 1
            }
        );
    }
    for (value, reference) in snapshots {
        close(&value, &reference).await?;
    }
    assert_eq!(eager.session(0)?.replay_stats(), smollm3::ReplayStats::default());
    Ok(())
}

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA or HIP and the generated SmolLM3 fixture"]
async fn native_auto_q8_replay_crosses_attention_capacity() -> Result<()> {
    native_compressed_replay_capacity(KvFormat::Q8_0).await
}

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA or HIP and the generated SmolLM3 fixture"]
async fn native_auto_turboquant_k6_v4_replay_crosses_attention_capacity() -> Result<()> {
    native_compressed_replay_capacity(KvFormat::TurboQuant { k: 6, v: 4 }).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires both CUDA and HIP devices"]
async fn mixed_owner_native_replay_is_rejected_before_acquiring_groups() -> Result<()> {
    let options = ModelLoadOptions {
        placement: "model.layers.[2..4]=hip(0)".into(),
        lanes: Some(lanes()),
        ..Default::default()
    };
    let model = AutoTransformerModel::load_with_options(fixture("smollm3"), Device::cuda(0)?, options).await?;
    let placement = model.placement().clone();
    let before = placement.stats()?;
    let error = model.with_native_replay().await.err().unwrap();
    assert!(error.to_string().contains("one execution owner"), "{error:#}");
    let after = placement.stats()?;
    assert_eq!(after.active_leases, 0);
    assert_eq!(after.source.payload_bytes, before.source.payload_bytes);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "full model: python clumsy-transformer/tests/fixture.py https://huggingface.co/Qwen/Qwen3.5-0.8B"]
async fn external_checkpoint_default_loading() -> Result<()> {
    let directory = fixtures::fixture("Qwen/Qwen3.5-0.8B");
    let checkpoint = directory.clone();
    let device = Device::from_env()?;
    anyhow::ensure!(
        !matches!(device, Device::Cpu),
        "native loading qualification requires a GPU"
    );
    let config = TransformerConfig::from_json(serde_json::from_slice(&fs::read(directory.join("config.json"))?)?)?;
    let source = SourceArchive::open(&checkpoint).await?;
    let options = ModelLoadOptions {
        lanes: Some(lanes()),
        ..Default::default()
    };
    let packed = options.weight_block_bytes.is_some();
    let started = std::time::Instant::now();
    let model = AutoTransformerModel::from_archive(config, source, device, options).await?;
    let seconds = started.elapsed().as_secs_f64();
    let placement = model.placement();
    let report = placement.report()?;
    let before = placement.stats()?;
    let mut allocations = BTreeMap::<Box<str>, u64>::new();
    for block in &report.blocks {
        *allocations.entry(block.compute.as_ref().into()).or_default() += block.bytes;
    }
    assert_eq!(before.resident_weight_bytes, allocations);
    assert!(
        report
            .groups
            .iter()
            .all(|group| group.residency == clumsy_nn::Residency::Resident)
    );
    assert_eq!(before.active_leases, 0);
    assert!(before.failure.is_none());
    let members: usize = report.blocks.iter().map(|block| block.members.len()).sum();
    if packed {
        assert!(report.blocks.len() < members);
    } else {
        assert_eq!(report.blocks.len(), members);
    }
    let loading = {
        let stats = placement
            .loading_stats()?
            .expect("default native file loading must use the concurrent loader");
        assert_eq!(stats.staging_bytes, vec![32 * 1024 * 1024]);
        assert_eq!(stats.staging_in_use, vec![0]);
        assert_eq!(stats.pending_replicas, 0);
        assert_eq!(before.cache.staging_bytes, 32 * 1024 * 1024);
        serde_json::to_value(stats)?
    };
    let logits = model.forward(&[U24::new(2)], Logits::Last).await?;
    let logits = logits.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    assert!(logits.as_slice::<f32>()?.iter().all(|value| value.is_finite()));
    let after = placement.stats()?;
    assert_eq!(after.source.payload_bytes, before.source.payload_bytes);
    assert_eq!(after.loaded_groups, before.loaded_groups);
    assert_eq!(after.cache.reloads, 0);
    println!(
        "MODEL_LOAD_PASS {}",
        serde_json::json!({"checkpoint":checkpoint,"seconds":seconds,"packed":packed,
        "blocks":report.blocks.len(),"members":members,"loading":loading,"placement":report,"before":before,"after":after})
    );
    Ok(())
}
