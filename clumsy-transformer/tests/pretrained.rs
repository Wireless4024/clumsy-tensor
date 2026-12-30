use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Result,
    U24,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_transformer::ModelLoadOptions;
use clumsy_transformer::decoder::DecoderConfig;
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::progress::AssetState;
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    PretrainedOptions,
    PretrainedSource,
};
use std::num::NonZeroUsize;
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};

#[cfg(all(feature = "hf-hub", unix))]
#[path = "pretrained/network.rs"]
mod network;
#[cfg(all(feature = "hf-hub", unix))]
#[path = "support/peft.rs"]
mod peft;

mod fixtures;
#[path = "pretrained/preparation.rs"]
mod preparation;
#[path = "pretrained/recognition.rs"]
mod recognition;
#[cfg(feature = "ggml")]
#[path = "pretrained/split_gguf.rs"]
mod split_gguf;
use fixtures::fixture;
fn lanes() -> DecoderConfig {
    DecoderConfig {
        max_seq_len: 32,
        ..Default::default()
    }
}

async fn check_direct_text(family: &str, path: &Path, tokens: &[U24], expected: &[u8]) -> Result<()> {
    use clumsy_transformer::{
        TransformerModel,
        gemma::gemma4,
        qwen::qwen3_5,
        smollm::smollm3,
    };
    let device = Device::from_env()?;
    let actual = match family {
        "gemma4" => {
            gemma4::Model::load(path, device)
                .await?
                .forward(tokens, Logits::All)
                .await?
        }
        "qwen3_5" => {
            let rolling = qwen3_5::Model::load_rolling(
                path,
                device.clone(),
                u64::MAX,
                qwen3_5::RollingOptions {
                    source: clumsy_transformer::WeightSource::Disk,
                    ..qwen3_5::RollingOptions::new(0)
                },
            )
            .await?;
            assert!(rolling.streaming_report().is_some());
            assert!(
                to_le_bytes(&rolling.forward(tokens, Logits::All).await?).await? == expected,
                "rolling {path:?}"
            );
            qwen3_5::Model::load(path, device)
                .await?
                .forward(tokens, Logits::All)
                .await?
        }
        "smollm3" => {
            smollm3::Model::load(path, device)
                .await?
                .forward(tokens, Logits::All)
                .await?
        }
        _ => unreachable!(),
    };
    assert!(to_le_bytes(&actual).await? == expected, "{family} {path:?}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn direct_text_loaders_match_stock_and_sidecar_free_native() -> Result<()> {
    let tokens = [1, 3, 7, 2].map(U24::new);
    for family in ["gemma4", "qwen3_5", "smollm3"] {
        let stock = fixture(family);
        let model = AutoTransformerModel::load(&stock, Device::from_env()?, lanes()).await?;
        let expected = to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?;
        let dir = Directory::new()?;
        let native = model
            .export(
                &dir.0,
                clumsy_transformer::TransformerExport::Shards(Default::default()),
            )
            .await?
            .index;
        drop(model);
        for path in [&stock, &native] {
            check_direct_text(family, path, &tokens, &expected).await?;
        }
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma and Qwen GGUF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn direct_text_loaders_use_supported_gguf_only() -> Result<()> {
    let tokens = [1, 3, 7, 2].map(U24::new);
    for (family, env) in [
        ("gemma4", "CLUMSY_GEMMA_LORA_GGUF"),
        ("qwen3_5", "CLUMSY_QWEN_YARN_GGUF"),
    ] {
        let path = PathBuf::from(std::env::var(env)?);
        let model = AutoTransformerModel::load(&path, Device::from_env()?, lanes()).await?;
        let expected = to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?;
        check_direct_text(family, &path, &tokens, &expected).await?;
        let err = clumsy_transformer::smollm::smollm3::Model::load(&path, Device::Cpu)
            .await
            .err()
            .expect("wrong GGUF architecture accepted as SmolLM3");
        assert!(
            err.to_string().contains("expected GGUF architecture smollm3"),
            "{err:#}"
        );
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_SMOL_GGUF to the converted SmolLM3 fixture (MANUAL_TESTS.md)"]
async fn smollm3_gguf_preserves_hf_logits() -> Result<()> {
    let path = PathBuf::from(std::env::var("CLUMSY_SMOL_GGUF")?);
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let device = Device::from_env()?;
    let stock = AutoTransformerModel::load(fixture("smollm3"), device.clone(), lanes()).await?;
    let expected = to_le_bytes(&stock.forward(&tokens, Logits::All).await?).await?;
    let gguf = AutoTransformerModel::load(&path, device, lanes()).await?;
    assert!(to_le_bytes(&gguf.forward(&tokens, Logits::All).await?).await? == expected);
    check_direct_text("smollm3", &path, &tokens, &expected).await
}

#[clumsy_compute_macros::test]
async fn local_archive_config_needs_no_runtime_registration() -> Result<()> {
    use clumsy_transformer::{
        ArchiveConfig,
        TransformerConfig,
        open_archive,
    };
    #[derive(serde::Deserialize)]
    struct MyConfig {
        channels: u32,
    }
    impl ArchiveConfig for MyConfig {
        fn from_archive(source: &clumsy_nn::SourceArchive<'_>) -> Result<Self> {
            Ok(source.deserialize_metadata(TransformerConfig::MODEL_CONFIG)?)
        }
    }
    let dir = Directory::new()?;
    let directory = dir.0.join("stock.gguf");
    fs::create_dir(&directory)?;
    fs::write(directory.join("config.json"), r#"{"channels":7}"#)?;
    fs::write(directory.join("model.safetensors"), b"\x08\0\0\0\0\0\0\0{}      ")?;
    let (config, weights) = open_archive::<MyConfig>(&directory).await?;
    assert_eq!(config.channels, 7);
    assert!(weights.is_file_backed());
    assert_eq!(weights.stats().payload_bytes, 0);
    Ok(())
}
/// A pretrained load refuses a model its family does not implement from the
/// config, before it looks for weights.
#[clumsy_compute_macros::test]
async fn an_unimplemented_configuration_is_refused_before_weights() -> Result<()> {
    let directory = Directory::new()?;
    for (key, value, message) in [
        (
            "mlp_bias",
            serde_json::json!(true),
            "biased SmolLM3 projections are not supported",
        ),
        (
            "attention_bias",
            serde_json::json!(true),
            "biased attention projections are not supported",
        ),
        (
            "rope_parameters",
            serde_json::json!({"rope_type": "linear"}),
            "is not implemented for this model",
        ),
    ] {
        let mut config: serde_json::Value = serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?;
        config[key] = value;
        fs::write(directory.0.join("config.json"), serde_json::to_vec(&config)?)?;
        let error = AutoTransformerModel::load(&directory.0, Device::Cpu, lanes())
            .await
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains(message), "{key}: {error:#}");
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn sidecar_limits_apply_to_whole_files_before_parsing() -> Result<()> {
    let directory = Directory::new()?;
    let identifier = directory.0.to_str().unwrap();
    let path = directory.0.join("config.json");
    let mut config = include_bytes!("fixtures/smollm3/config.json").to_vec();
    config.resize(1024 * 1024, b' ');
    fs::write(&path, &config)?;
    PretrainedSource::resolve(identifier, Default::default()).await?;
    config.push(b' ');
    fs::write(&path, config)?;
    let error = PretrainedSource::resolve(identifier, Default::default())
        .await
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("config.json exceeds 1048576 bytes"),
        "{error:#}"
    );

    // Optional tokenizer metadata is not an invitation to ignore a read error.
    chat_assets(&directory.0)?;
    fs::File::create(directory.0.join("tokenizer_config.json"))?.set_len(4 * 1024 * 1024 + 1)?;
    let error = clumsy_transformer::chat::ChatAssets::load(&directory.0).err().unwrap();
    assert!(
        format!("{error:#}").contains("tokenizer_config.json exceeds 4194304 bytes"),
        "{error:#}"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn sampling_hints_are_optional_checkpoint_values_not_request_defaults() -> Result<()> {
    let directory = Directory::new()?;
    fs::write(
        directory.0.join("config.json"),
        include_str!("fixtures/smollm3/config.json"),
    )?;
    let source = PretrainedSource::resolve(directory.0.to_str().unwrap(), Default::default()).await?;
    assert!(source.load_sampling_hints().await?.is_none());
    fs::write(
        directory.0.join("generation_config.json"),
        r#"{"temperature":0.8,"top_p":null,"do_sample":false,"eos_token_id":[1,2]}"#,
    )?;
    let hints = source.load_sampling_hints().await?.unwrap();
    assert_eq!(hints.do_sample, Some(false));
    assert_eq!(hints.temperature, Some(0.8));
    assert_eq!(hints.top_p, None);
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated SmolLM3 fixture: see clumsy-transformer/MANUAL_TESTS.md"]
async fn native_sampling_hints_survive_export_and_reload_without_sidecars() -> Result<()> {
    let stock = Directory::new()?;
    for name in ["config.json", "model.safetensors"] {
        fs::copy(fixture("smollm3").join(name), stock.0.join(name))?;
    }
    for do_sample in [None, Some(false)] {
        if let Some(value) = do_sample {
            fs::write(
                stock.0.join("generation_config.json"),
                serde_json::to_vec(&serde_json::json!({"do_sample":value, "temperature":0.75, "top_p":0.9}))?,
            )?;
        }
        let model = AutoTransformerModel::load(&stock.0, Device::Cpu, lanes()).await?;
        let native = Directory::new()?;
        let index = model
            .export(
                &native.0,
                clumsy_transformer::TransformerExport::Shards(Default::default()),
            )
            .await?
            .index;
        let source = PretrainedSource::resolve(index.to_str().unwrap(), Default::default()).await?;
        let expected = do_sample.map(|value| clumsy_transformer::SamplingHints {
            do_sample: Some(value),
            temperature: Some(0.75),
            top_p: Some(0.9),
        });
        assert_eq!(source.load_sampling_hints().await?, expected);
        let plan = source
            .model_load_plan(ModelLoadOptions {
                lanes: Some(lanes()),
                ..Default::default()
            })
            .await?;
        let reloaded = plan.load(Device::Cpu).await?;
        let exported = Directory::new()?;
        let index = reloaded
            .export(
                &exported.0,
                clumsy_transformer::TransformerExport::Shards(Default::default()),
            )
            .await?
            .index;
        fs::write(exported.0.join("generation_config.json"), "not HF")?;
        let source = PretrainedSource::resolve(index.to_str().unwrap(), Default::default()).await?;
        assert_eq!(source.load_sampling_hints().await?, expected);
    }
    Ok(())
}
struct Directory(PathBuf);
impl Directory {
    fn new() -> Result<Self> {
        use std::sync::atomic::{
            AtomicUsize,
            Ordering,
        };
        // Parallel tests can start on the same clock tick. Never let one
        // Directory's Drop remove another test's live snapshot.
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pretrained-{}-{id}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn chat_assets(directory: &Path) -> Result<clumsy_transformer::chat::ChatAssets> {
    let vocab = std::iter::once(("[UNK]".to_owned(), 0))
        .chain((1..32).map(|id| (format!("t{id}"), id)))
        .collect::<std::collections::BTreeMap<_, _>>();
    fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
            "normalizer":null, "pre_tokenizer":{"type":"WhitespaceSplit"},
            "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"[UNK]"}
        }))?,
    )?;
    fs::write(
        directory.join("tokenizer_config.json"),
        r#"{"bos_token":{"content":"t2"},"eos_token":"t3"}"#,
    )?;
    fs::write(
        directory.join("chat_template.jinja"),
        "{% generation %}{{ bos_token }} {% for message in messages %}{{ message.content }} {% endfor %}{% endgeneration %}",
    )?;
    clumsy_transformer::chat::ChatAssets::load(directory)
}

#[clumsy_compute_macros::test]
async fn hf_text_tokenizer_leaves_sequence_lengths_to_the_caller() -> Result<()> {
    let dir = Directory::new()?;
    fs::write(dir.0.join("config.json"), include_str!("fixtures/smollm3/config.json"))?;
    chat_assets(&dir.0)?;
    let path = dir.0.join("tokenizer.json");
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    json["truncation"] =
        serde_json::json!({"max_length":2, "strategy":"LongestFirst", "stride":0, "direction":"Right"});
    json["padding"] = serde_json::json!({"strategy":{"Fixed":2}, "direction":"Right",
        "pad_to_multiple_of":null, "pad_id":0, "pad_type_id":0, "pad_token":"[UNK]"});
    fs::write(path, serde_json::to_vec(&json)?)?;
    let source = PretrainedSource::resolve(dir.0.to_str().unwrap(), Default::default()).await?;
    let tokenizer = source.load_text_tokenizer().await?;
    for (text, expected) in [("t1", &[1][..]), ("t1 t2 t3", &[1, 2, 3])] {
        let encoded = tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
        assert_eq!(encoded.get_ids(), expected);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn attaching_dspark_rejects_duplicate_layer_fields() -> Result<()> {
    let dir = Directory::new()?;
    let draft = dir.0.join("draft");
    fs::create_dir(&draft)?;
    fs::write(dir.0.join("config.json"), include_str!("fixtures/smollm3/config.json"))?;
    for root in [&dir.0, &draft] {
        fs::write(root.join("model.safetensors"), b"\x08\0\0\0\0\0\0\0{}      ")?;
    }
    fs::write(
        draft.join("config.json"),
        r#"{
        "speculators_model_type":"dspark", "aux_hidden_state_layer_ids":[1], "block_size":2,
        "mask_token_id":7, "markov_rank":4, "markov_head_type":"vanilla", "sample_from_anchor":true,
        "transformer_layer_config":{
            "model_type":"qwen3", "vocab_size":32, "hidden_size":32, "intermediate_size":48,
            "num_hidden_layers":1, "num_attention_heads":4, "num_key_value_heads":2,
            "head_dim":4, "head_dim":8, "max_position_embeddings":128, "rms_norm_eps":1e-6,
            "rope_parameters":{"rope_theta":10000.0, "partial_rotary_factor":1.0}, "hidden_act":"silu",
            "layer_types":["sliding_attention"], "sliding_window":6
        }
    }"#,
    )?;
    let source = PretrainedSource::resolve(dir.0.to_str().unwrap(), Default::default()).await?;
    let error = source
        .model_load_plan(ModelLoadOptions {
            draft_model: Some(draft),
            lanes: Some(lanes()),
            ..Default::default()
        })
        .await
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("duplicate field `head_dim`"), "{error:#}");
    Ok(())
}

async fn same(model: &AutoTransformerModel, name: &str) -> Result<()> {
    let reference = AutoTransformerModel::load(fixture(name), Device::Cpu, lanes()).await?;
    let tokens = [1, 2, 3, 4].map(U24::new);
    let actual = model.forward(&tokens, Logits::All).await?;
    let expected = reference.forward(&tokens, Logits::All).await?;
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    let actual = actual.to_dtype(DType::F32).await?;
    let expected = expected.to_dtype(DType::F32).await?;
    for (&a, &b) in actual.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 3e-5 + 3e-5 * b.abs(),
            "loaded logits differ: {a} != {b}"
        );
    }
    Ok(())
}

#[cfg(unix)]
#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn reload_plan_keeps_opened_files_configuration_and_eos() -> Result<()> {
    let directory = Directory::new()?;
    for name in ["config.json", "model.safetensors"] {
        fs::copy(fixture("smollm3").join(name), directory.0.join(name))?;
    }
    let prompt = [1, 3, 10].map(U24::new).to_vec();
    let reference = AutoTransformerModel::load(fixture("smollm3"), Device::Cpu, lanes()).await?;
    let next =
        extreme_index(&reference.forward(&prompt, Logits::Last).await?, 1, Extremum::Max, true)?.as_slice::<u32>()?[0];
    drop(reference);
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(directory.0.join("config.json"))?)?;
    config["eos_token_id"] = ((next + 1) % config["vocab_size"].as_u64().unwrap() as u32).into();
    fs::write(directory.0.join("config.json"), serde_json::to_vec(&config)?)?;
    fs::write(
        directory.0.join("generation_config.json"),
        serde_json::to_vec(&serde_json::json!({"eos_token_id":[next]}))?,
    )?;
    let source = PretrainedSource::resolve(directory.0.to_str().unwrap(), PretrainedOptions::default()).await?;
    let plan = source
        .model_load_plan(ModelLoadOptions {
            lanes: Some(lanes()),
            ..Default::default()
        })
        .await?;
    let first = plan.load(Device::Cpu).await?;
    same(&first, "smollm3").await?;
    drop(first);
    // Path replacement cannot change the source selected by an admitted request.
    fs::rename(
        directory.0.join("model.safetensors"),
        directory.0.join("original.safetensors"),
    )?;
    fs::write(
        directory.0.join("model.safetensors"),
        b"replacement is not a checkpoint",
    )?;
    fs::write(directory.0.join("config.json"), b"changed configuration")?;
    fs::write(directory.0.join("generation_config.json"), b"changed generation policy")?;
    let second = plan.load(Device::Cpu).await?;
    same(&second, "smollm3").await?;
    let mut generator = second.into_generator(NonZeroUsize::new(8).unwrap())?;
    let request = generator.submit(Submission::new(prompt, 2))?;
    let step = generator.step().await?;
    assert_eq!(step.tokens.len(), 1);
    assert_eq!(step.tokens[0].request, request);
    assert_eq!(step.tokens[0].token.get(), next);
    assert_eq!(
        step.tokens[0].finish,
        Some(clumsy_transformer::decoder::FinishReason::Eos)
    );
    drop(generator);
    // Mutating the actual opened generation remains an error, not a new variant.
    fs::write(directory.0.join("original.safetensors"), b"truncated source")?;
    assert!(plan.load(Device::Cpu).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn local_model_loading_is_independent_of_tokenizer_assets() -> Result<()> {
    let progress = clumsy_transformer::progress::LoadProgress::default();
    let source = PretrainedSource::resolve(
        fixture("smollm3").to_str().unwrap(),
        PretrainedOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await?;
    let model = source
        .load_model(
            Device::Cpu,
            clumsy_transformer::ModelLoadOptions {
                lanes: Some(lanes()),
                ..Default::default()
            },
        )
        .await?;
    let status = progress.snapshot();
    assert_eq!(status.stage, clumsy_transformer::progress::LoadStage::Ready);
    assert_eq!(status.completed_groups, status.total_groups);
    assert!(status.total_groups > 0);
    assert!(
        status
            .assets
            .iter()
            .any(|asset| asset.name == "model.safetensors.index.json" && asset.state == AssetState::Absent)
    );
    assert!(
        status
            .assets
            .iter()
            .any(|asset| asset.name == "model.safetensors" && asset.state == AssetState::Ready)
    );
    same(&model, "smollm3").await?;
    for name in ["qwen3_5", "gemma4"] {
        let model =
            AutoTransformerModel::from_pretrained(fixture(name).to_str().unwrap(), Device::Cpu, lanes()).await?;
        same(&model, name).await?;
    }
    let directory = Directory::new()?;
    fs::copy(fixture("gemma4").join("config.json"), directory.0.join("config.json"))?;
    let progress = clumsy_transformer::progress::LoadProgress::default();
    let error = AutoTransformerModel::from_pretrained_with_options(
        directory.0.to_str().unwrap(),
        Device::Cpu,
        ModelLoadOptions {
            mode: LoadMode::Training,
            images: Some(Default::default()),
            ..Default::default()
        },
        PretrainedOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await
    .err()
    .unwrap();
    assert!(
        error
            .to_string()
            .contains("image training requires a supported resident dense visual configuration"),
        "{error:#}"
    );
    assert!(
        progress
            .snapshot()
            .assets
            .iter()
            .all(|asset| asset.name == "config.json")
    );
    for subfolder in ["../escape", "/absolute", "bad\\path"] {
        assert!(
            PretrainedSource::resolve(
                fixture("smollm3").to_str().unwrap(),
                PretrainedOptions {
                    subfolder: Some(subfolder.into()),
                    ..Default::default()
                }
            )
            .await
            .is_err()
        );
    }
    Ok(())
}

#[cfg(not(feature = "hf-hub"))]
#[clumsy_compute_macros::test]
async fn hub_ids_report_the_optional_feature() -> Result<()> {
    let error = PretrainedSource::resolve("clumsy-test/smollm3", PretrainedOptions::default())
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("hf-hub feature"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn stock_sidecar_coexists_with_unrelated_native_metadata() -> Result<()> {
    let directory = Directory::new()?;
    let stock = fixture("smollm3");
    fs::copy(stock.join("config.json"), directory.0.join("config.json"))?;
    let mut original = clumsy_nn::SourceArchive::open(&stock).await?;
    let store = clumsy_nn::VarStore::new();
    for name in original.tensors().keys().cloned().collect::<Vec<_>>() {
        let value = original.load_tensor(&name, &Device::Cpu).await?;
        store.insert_parameter(&name, clumsy_nn::TensorMut::copy(&value).await?)?;
    }
    store.put_metadata("test.owner", "preserved")?;
    store.save(directory.0.join("model.safetensors")).await?;

    let (config, weights) =
        clumsy_transformer::open_archive::<clumsy_transformer::TransformerConfig>(&directory.0).await?;
    assert_eq!(config.model_type(), "smollm3");
    assert_eq!(weights.state_metadata()?["test.owner"].as_ref(), "preserved");
    let source = PretrainedSource::resolve(directory.0.to_str().unwrap(), Default::default()).await?;
    assert_eq!(source.prepare().await?.model_type, "smollm3");
    let model = source
        .load_model(
            Device::Cpu,
            ModelLoadOptions {
                lanes: Some(lanes()),
                ..Default::default()
            },
        )
        .await?;
    same(&model, "smollm3").await?;

    // The same weights and JSON are not a native transformer checkpoint without its versioned record.
    let literal_only = directory.0.join("literal.safetensors");
    store.put_metadata("model_config", fs::read_to_string(stock.join("config.json"))?)?;
    store.save(&literal_only).await?;
    let Err(error) = PretrainedSource::resolve(literal_only.to_str().unwrap(), Default::default()).await else {
        panic!("bare model_config admitted as a native checkpoint");
    };
    assert!(format!("{error:#}").contains("clumsy.transformer.v1"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn native_sources_resolve_without_sidecars_and_keep_hf_directory_precedence() -> Result<()> {
    let directory = Directory::new()?;
    let model = AutoTransformerModel::load(fixture("smollm3"), Device::Cpu, lanes()).await?;
    let report = model
        .export(
            &directory.0,
            clumsy_transformer::TransformerExport::Shards(clumsy_nn::ExportOptions::default()),
        )
        .await?;
    let store = clumsy_nn::VarStore::load(&report.index, Device::Cpu, LoadMode::Inference).await?;
    let single = directory.0.join("native.safetensors");
    model.config().save_with_state(&store, &single).await?;
    let (stock, weights) =
        clumsy_transformer::open_archive::<clumsy_transformer::smollm::smollm3::Config>(fixture("smollm3")).await?;
    let (native, indexed) =
        clumsy_transformer::open_archive::<clumsy_transformer::TransformerConfig>(&report.index).await?;
    assert_eq!(stock.embedding.vocab_size, native.vocab_size());
    assert_eq!(
        stock.decoder.hidden_size,
        native
            .downcast_ref::<clumsy_transformer::smollm::smollm3::Config>()
            .unwrap()
            .decoder
            .hidden_size
    );
    assert!(weights.is_file_backed() && indexed.is_file_backed());
    assert_eq!((weights.stats().payload_bytes, indexed.stats().payload_bytes), (0, 0));
    for path in [&single, &report.index, &directory.0] {
        let source = PretrainedSource::resolve(path.to_str().unwrap(), PretrainedOptions::default()).await?;
        assert_eq!(source.config().architecture(), model.architecture());
        assert_eq!(source.config().max_seq_len(), model.config().max_seq_len());
        assert!(source.resolved_revision().is_none());
        assert!(source.load_chat_tokenizer().await.is_err());
        let prepared = source.prepare().await?;
        assert!(prepared.weight_bytes > 0);
        assert!(prepared.weight_files > 0);
        assert_eq!(prepared.model_type, "smollm3");
        let loaded = source
            .load_model(
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
            )
            .await?;
        same(&loaded, "smollm3").await?;
    }
    fs::copy(fixture("qwen3_5").join("config.json"), directory.0.join("config.json"))?;
    let source = PretrainedSource::resolve(directory.0.to_str().unwrap(), PretrainedOptions::default()).await?;
    assert_eq!(source.config().model_type(), "qwen3_5_text");
    let conflict = source.prepare().await.unwrap_err();
    assert!(matches!(
        conflict.downcast_ref::<clumsy_nn::MetadataError>(),
        Some(clumsy_nn::MetadataError::Conflict { .. })
    ));
    let source = PretrainedSource::resolve(report.index.to_str().unwrap(), PretrainedOptions::default()).await?;
    assert_eq!(source.config().model_type(), "smollm3");
    assert!(
        PretrainedSource::resolve(
            single.to_str().unwrap(),
            PretrainedOptions {
                subfolder: Some("nested".into()),
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    assert!(
        PretrainedSource::resolve(
            fixture("smollm3").join("model.safetensors").to_str().unwrap(),
            PretrainedOptions::default(),
        )
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn portable_bundles_keep_config_chat_and_weights_without_source_assets() -> Result<()> {
    use clumsy_transformer::chat::{
        ChatTokenizer,
        Message,
        Role,
    };
    for name in ["smollm3", "qwen3_5", "gemma4"] {
        let directory = Directory::new()?;
        let original = directory.0.join("source");
        fs::create_dir(&original)?;
        for file in ["config.json", "model.safetensors"] {
            fs::copy(fixture(name).join(file), original.join(file))?;
        }
        let assets = chat_assets(&original)?;
        let source = PretrainedSource::resolve(original.to_str().unwrap(), PretrainedOptions::default()).await?;
        let tokenizer = source.load_chat_tokenizer().await?;
        let messages = [Message {
            role: Role::User,
            content: "t1".into(),
        }];
        let expected = tokenizer.render(&messages, false, "16 November 2026".parse()?)?;
        assert_eq!(expected, "t2 t1 ");
        let tokens = tokenizer.encode(&expected)?;
        assert_eq!(tokens.iter().map(|id| id.get()).collect::<Vec<_>>(), [2, 1]);
        let model = source
            .load_model(
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
            )
            .await?;
        let output = directory.0.join("export.safetensors");
        let report = model
            .export(
                &output,
                clumsy_transformer::TransformerExport::Bundle {
                    assets: &assets,
                    buffer_bytes: 17,
                    encoding: None,
                    observer: None,
                },
            )
            .await?;
        assert_eq!(report.shards, 1);
        assert_eq!(report.buffer_bytes, 17);
        let archive = clumsy_nn::SourceArchive::open(&output).await?;
        let metadata = archive.state_metadata()?;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&metadata["clumsy.chat.v1"])?,
            serde_json::to_value(&assets)?
        );
        let saved: serde_json::Value = serde_json::from_str(&metadata["clumsy.transformer.v1"])?;
        assert_eq!(
            saved["config"]["architectures"],
            serde_json::json!([model.architecture()])
        );
        drop(archive);
        drop(model);
        fs::remove_dir_all(&original)?;
        let moved = directory.0.join("moved");
        fs::create_dir(&moved)?;
        let bundle = moved.join("only.safetensors");
        fs::rename(output, &bundle)?;
        assert_eq!(fs::read_dir(&moved)?.count(), 1);
        // Explicit native bundles ignore unrelated or invalid neighboring HF assets.
        fs::write(moved.join("config.json"), "invalid")?;
        fs::write(moved.join("tokenizer.json"), "invalid")?;
        fs::write(moved.join("chat_template.jinja"), "{% invalid %}")?;
        let source = PretrainedSource::resolve(
            bundle.to_str().unwrap(),
            PretrainedOptions {
                local_files_only: true,
                ..Default::default()
            },
        )
        .await?;
        let embedded = source.load_chat_assets().await?;
        assert!(source.prepare().await?.weight_bytes > 0);
        let tokenizer = ChatTokenizer::from_assets(&embedded)?;
        assert_eq!(
            tokenizer.render(&messages, false, "16 November 2026".parse()?)?,
            expected
        );
        assert_eq!(tokenizer.encode(&expected)?, tokens);
        let reloaded = source
            .load_model(
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
            )
            .await?;
        same(&reloaded, name).await?;
        if name == "smollm3" {
            let store = clumsy_nn::VarStore::load(&bundle, Device::Cpu, LoadMode::Inference).await?;
            // Valid sidecars must not conceal an invalid embedded record.
            chat_assets(&moved)?;
            let mut invalid = serde_json::to_value(&assets)?;
            invalid["format_version"] = 2.into();
            for json in ["{".to_owned(), invalid.to_string()] {
                store.put_metadata("clumsy.chat.v1", json)?;
                let bad = moved.join("bad.safetensors");
                store.save(&bad).await?;
                let source = PretrainedSource::resolve(bad.to_str().unwrap(), PretrainedOptions::default()).await?;
                assert!(source.load_chat_tokenizer().await.is_err());
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn generation_metadata_overrides_model_eos_and_rejects_invalid_ids_before_weights() -> Result<()> {
    use clumsy_transformer::decoder::FinishReason;
    let directory = Directory::new()?;
    let assets = chat_assets(&directory.0)?;
    let prompt = [1, 3, 10].map(U24::new).to_vec();
    let reference = AutoTransformerModel::load(fixture("gemma4"), Device::Cpu, lanes()).await?;
    let next =
        extreme_index(&reference.forward(&prompt, Logits::Last).await?, 1, Extremum::Max, true)?.as_slice::<u32>()?[0];
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(fixture("gemma4").join("config.json"))?)?;
    let other = (next + 1) % config["vocab_size"].as_u64().unwrap() as u32;
    config["eos_token_id"] = other.into();
    fs::write(directory.0.join("config.json"), serde_json::to_vec(&config)?)?;
    fs::copy(
        fixture("gemma4").join("model.safetensors"),
        directory.0.join("model.safetensors"),
    )?;
    for (eos, finish) in [
        (serde_json::json!(next), FinishReason::Eos),
        (serde_json::json!([other, next]), FinishReason::Eos),
        (serde_json::Value::Null, FinishReason::TokenLimit),
        (serde_json::json!([]), FinishReason::TokenLimit),
    ] {
        config["eos_token_id"] = if eos == serde_json::json!([]) { next } else { other }.into();
        fs::write(directory.0.join("config.json"), serde_json::to_vec(&config)?)?;
        fs::write(
            directory.0.join("generation_config.json"),
            serde_json::to_vec(&serde_json::json!({"eos_token_id":eos}))?,
        )?;
        let model = AutoTransformerModel::load(&directory.0, Device::Cpu, lanes()).await?;
        let checkpoint = Directory::new()?;
        let report = model
            .export(
                &checkpoint.0,
                clumsy_transformer::TransformerExport::Shards(clumsy_nn::ExportOptions::default()),
            )
            .await?;
        let reloaded = AutoTransformerModel::from_checkpoint(
            clumsy_nn::SourceArchive::open(&report.index).await?,
            Device::Cpu,
            ModelLoadOptions {
                lanes: Some(lanes()),
                ..Default::default()
            },
        )
        .await?;
        let bundle = checkpoint.0.join("bundle.safetensors");
        model
            .export(
                &bundle,
                clumsy_transformer::TransformerExport::Bundle {
                    assets: &assets,
                    buffer_bytes: 17,
                    encoding: None,
                    observer: None,
                },
            )
            .await?;
        let bundled = AutoTransformerModel::load(&bundle, Device::Cpu, lanes()).await?;
        // Explicit native sources use embedded EOS/configuration, not neighboring HF sidecars.
        fs::write(checkpoint.0.join("config.json"), "not json")?;
        fs::write(
            checkpoint.0.join("generation_config.json"),
            r#"{"eos_token_id":999999}"#,
        )?;
        let pretrained =
            AutoTransformerModel::from_pretrained(report.index.to_str().unwrap(), Device::Cpu, lanes()).await?;
        for model in [model, reloaded, pretrained, bundled] {
            let mut generator = model.into_generator(NonZeroUsize::new(8).unwrap())?;
            let request = generator.submit(Submission::new(prompt.clone(), 1))?;
            let step = generator.step().await?;
            assert_eq!(step.tokens.len(), 1);
            assert_eq!(step.tokens[0].request, request);
            assert_eq!(step.tokens[0].token.get(), next);
            assert_eq!(step.tokens[0].finish, Some(finish));
            assert!(generator.is_idle());
            assert_eq!(generator.cache_usage().live_blocks, 0);
        }
    }
    fs::remove_file(directory.0.join("model.safetensors"))?;
    for eos in [serde_json::json!([32]), serde_json::json!(-1), serde_json::json!("1")] {
        fs::write(
            directory.0.join("generation_config.json"),
            serde_json::to_vec(&serde_json::json!({"eos_token_id":eos}))?,
        )?;
        let progress = clumsy_transformer::progress::LoadProgress::default();
        assert!(
            AutoTransformerModel::load_with_options(
                &directory.0,
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    progress: Some(progress.clone()),
                    ..Default::default()
                }
            )
            .await
            .is_err()
        );
        assert!(
            progress
                .snapshot()
                .assets
                .iter()
                .all(|asset| !asset.name.contains("safetensors"))
        );
    }
    Ok(())
}

#[cfg(all(feature = "hf-hub", unix))]
mod hub {
    use super::*;
    use std::collections::BTreeMap;
    const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const OTHER: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const FOLDER: &str = "nested/text";
    fn pointer(root: &Path, name: &str, bytes: &[u8], blob: usize) -> Result<()> {
        let repo = root.join("models--clumsy-test--smollm3");
        let blob = repo.join("blobs").join(format!("fixture-{blob}"));
        fs::create_dir_all(blob.parent().unwrap())?;
        fs::write(&blob, bytes)?;
        let link = repo.join("snapshots").join(COMMIT).join(FOLDER).join(name);
        fs::create_dir_all(link.parent().unwrap())?;
        std::os::unix::fs::symlink(&blob, &link)?;
        Ok(())
    }
    fn cache(root: &Path, sharded: bool, name: &str) -> Result<()> {
        let refs = root.join("models--clumsy-test--smollm3/refs");
        fs::create_dir_all(&refs)?;
        fs::write(refs.join("main"), COMMIT)?;
        pointer(root, "config.json", &fs::read(fixture(name).join("config.json"))?, 0)?;
        let tokenizer = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"t1":1},"unk_token":"[UNK]"}});
        pointer(root, "tokenizer.json", &serde_json::to_vec(&tokenizer)?, 5)?;
        pointer(root, "chat_template.jinja", b"{{ messages[0].content }}", 6)?;
        pointer(root, "tokenizer_config.json", br#"{"bos_token":{"content":"t1"}}"#, 7)?;
        pointer(root, "generation_config.json", br#"{"eos_token_id":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]}"#, 8)?;
        let bytes = fs::read(fixture(name).join("model.safetensors"))?;
        // Keep a monolith even in the sharded fixture: an incomplete found index
        // must fail instead of quietly selecting this other representation.
        pointer(root, "model.safetensors", &bytes, 1)?;
        if sharded {
            let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
            let mut names = tensors.names();
            names.sort();
            let mut index = BTreeMap::new();
            for (part, names) in names.chunks(names.len().div_ceil(2)).enumerate() {
                let filename = format!("weights/part-{part}.safetensors");
                let views = names
                    .iter()
                    .map(|name| Ok((*name, tensors.tensor(name)?)))
                    .collect::<Result<Vec<_>>>()?;
                pointer(root, &filename, &safetensors::serialize(views, None)?, part + 2)?;
                for name in names {
                    index.insert(*name, filename.clone());
                }
            }
            pointer(
                root,
                "model.safetensors.index.json",
                &serde_json::to_vec(&serde_json::json!({"weight_map":index}))?,
                4,
            )?;
        }
        Ok(())
    }
    fn options(root: &Path) -> PretrainedOptions {
        PretrainedOptions {
            cache_dir: Some(root.to_owned()),
            subfolder: Some(FOLDER.into()),
            local_files_only: true,
            endpoint: Some("http://127.0.0.1:1".into()),
            ..Default::default()
        }
    }
    #[clumsy_compute_macros::test]
    #[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
    async fn cached_shards_follow_snapshot_links_and_pin_the_resolved_commit() -> Result<()> {
        let directory = Directory::new()?;
        cache(&directory.0, true, "smollm3")?;
        let source = PretrainedSource::resolve("clumsy-test/smollm3", options(&directory.0)).await?;
        assert_eq!(source.resolved_revision(), Some(COMMIT));
        fs::write(directory.0.join("models--clumsy-test--smollm3/refs/main"), OTHER)?;
        let tokenizer = source.load_chat_tokenizer().await?;
        assert_eq!(tokenizer.encode("t1")?, [U24::new(1)]);
        let prepared = source.prepare().await?;
        assert_eq!(prepared.weight_files, 2);
        assert_eq!(prepared.resolved_revision.as_deref(), Some(COMMIT));
        let model = source
            .load_model(
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
            )
            .await?;
        same(&model, "smollm3").await?;
        // A cached snapshot is also an ordinary local model directory, with no
        // Hub options needed to follow its config, index and shard symlinks.
        let snapshot = directory
            .0
            .join("models--clumsy-test--smollm3/snapshots")
            .join(COMMIT)
            .join(FOLDER);
        let local = AutoTransformerModel::from_pretrained(snapshot.to_str().unwrap(), Device::Cpu, lanes()).await?;
        same(&local, "smollm3").await?;
        let mut pinned = options(&directory.0);
        pinned.revision = Some(COMMIT.into());
        let source = PretrainedSource::resolve("clumsy-test/smollm3", pinned).await?;
        fs::remove_file(
            directory
                .0
                .join("models--clumsy-test--smollm3/snapshots")
                .join(COMMIT)
                .join(FOLDER)
                .join("weights/part-1.safetensors"),
        )?;
        assert!(format!("{:#}", source.prepare().await.unwrap_err()).contains("part-1.safetensors"));
        let error = source
            .load_model(
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
            )
            .await
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("part-1.safetensors"), "{error:#}");
        Ok(())
    }
    #[clumsy_compute_macros::test]
    #[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
    async fn cache_only_monolith_does_not_require_a_cached_index() -> Result<()> {
        for name in ["smollm3", "qwen3_5", "gemma4"] {
            let directory = Directory::new()?;
            cache(&directory.0, false, name)?;
            // The config, not the repository ID, selects the architecture.
            let model = AutoTransformerModel::from_pretrained_with_options(
                "clumsy-test/smollm3",
                Device::Cpu,
                ModelLoadOptions {
                    lanes: Some(lanes()),
                    ..Default::default()
                },
                options(&directory.0),
            )
            .await?;
            same(&model, name).await?;
            let mut generator = model.into_generator(NonZeroUsize::new(8).unwrap())?;
            generator.submit(Submission::new(vec![U24::new(1)], 4))?;
            let step = generator.step().await?;
            assert_eq!(
                step.tokens[0].finish,
                Some(clumsy_transformer::decoder::FinishReason::Eos)
            );
            assert!(generator.is_idle());
        }
        Ok(())
    }
}
