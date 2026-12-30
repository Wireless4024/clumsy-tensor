#![cfg(feature = "ggml")]

use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_transformer::decoder::Submission;
#[path = "support/metrics.rs"]
mod metrics;
#[path = "support/peft.rs"]
mod peft;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    GgufArchive,
    Module,
    Placement,
    PlacementOwner,
    SourceArchive,
    linear_b,
};
use clumsy_transformer::{
    AdapterSource,
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    PretrainedSource,
    U24,
};
use metrics::{
    Divergence,
    Perplexity,
};
use std::num::NonZeroUsize;

async fn rank_one_peft(target: &str, output: usize, [column, row]: [usize; 2]) -> Result<peft::Directory> {
    use clumsy_nn::Tensor;
    let mut a = [0f32; 32];
    let mut b = vec![0f32; output];
    a[column] = 4.;
    b[row] = 4.;
    let factors = peft::factors(
        target,
        &Tensor::from_slice(&a, &[1, 32])?,
        &Tensor::from_slice(&b, &[output, 1])?,
        DType::F32,
    )
    .await?;
    peft::directory(
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")),
        &peft::config(1, 1., serde_json::json!({})),
        &factors,
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_YARN_GGUF and CLUMSY_SMOL_QAT_GGUF to their tiny converted fixtures (MANUAL_TESTS.md)"]
async fn hf_peft_checks_gguf_projection_coordinates() -> Result<()> {
    use std::path::Path;
    let qwen = std::env::var("CLUMSY_QWEN_YARN_GGUF")?;
    let smol = std::env::var("CLUMSY_SMOL_QAT_GGUF")?;
    let device = Device::from_env()?;
    let logits = async |base: &Path, adapter: Option<AdapterSource>| -> Result<Vec<u8>> {
        let model = PretrainedSource::resolve(base.to_str().context("fixture path")?, Default::default())
            .await?
            .load_model(
                device.clone(),
                ModelLoadOptions {
                    adapter,
                    ..qat_inference()
                },
            )
            .await?;
        to_le_bytes(&model.forward(&[1, 3, 4, 7].map(U24::new), Logits::All).await?).await
    };
    // A single nonzero A column and B row select one input/output coordinate.
    // Qwen HF head 1 starts at channel 8 (GGUF: 16); Smol HF channel 1 maps to GGUF channel 2.
    let qwen_cases = [
        (
            "language_model.layers.0.linear_attn.in_proj_z",
            32,
            [0, 8],
            Some("value-head order"),
        ),
        (
            "model.layers.0.linear_attn.out_proj",
            32,
            [8, 0],
            Some("value-head order"),
        ),
        ("model.layers.1.self_attn.o_proj", 32, [0, 1], None),
    ];
    let smol_cases = [
        ("model.layers.0.self_attn.q_proj", 32, [0, 1], Some("Q/K channel order")),
        ("model.layers.0.self_attn.k_proj", 16, [0, 1], Some("Q/K channel order")),
        ("model.layers.0.self_attn.v_proj", 16, [0, 1], None),
    ];
    for (gguf, hf, cases) in [
        (
            Path::new(&qwen),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/qwen3_5_yarn"),
            qwen_cases,
        ),
        (Path::new(&smol), Path::new(&smol).with_file_name("hf"), smol_cases),
    ] {
        let hf_base = logits(&hf, None).await?;
        let gguf_base = logits(gguf, None).await?;
        for (target, output, coordinate, refusal) in cases {
            let dir = rank_one_peft(target, output, coordinate).await?;
            let adapter = AdapterSource::resolve(dir.path(), Default::default()).await?;
            assert_ne!(
                logits(&hf, Some(adapter.clone())).await?,
                hf_base,
                "inactive HF update: {target}"
            );
            let loaded = logits(gguf, Some(adapter)).await;
            if let Some(reason) = refusal {
                let error = format!(
                    "{:#}",
                    loaded.expect_err("HF coordinates accepted on a reordered GGUF projection")
                );
                ensure!(
                    error.contains(target.trim_start_matches("language_model.")) && error.contains(reason),
                    "unexpected rejection of {target}: {error}"
                );
            } else {
                assert_ne!(
                    loaded?, gguf_base,
                    "inactive coordinate-compatible GGUF update: {target}"
                );
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_SMOL_QAT_GGUF and generate the tiny qwen3_5_dspark drafter (MANUAL_TESTS.md)"]
async fn smollm3_gguf_accepts_dense_drafter_peft() -> Result<()> {
    let target = "dspark.layers.0.self_attn.q_proj";
    let dir = rank_one_peft(target, 32, [0, 1]).await?;
    let adapter = AdapterSource::resolve(dir.path(), Default::default()).await?;
    let draft = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/qwen3_5_dspark");
    let model = PretrainedSource::resolve(std::env::var("CLUMSY_SMOL_QAT_GGUF")?, Default::default())
        .await?
        .load_model(
            Device::from_env()?,
            ModelLoadOptions {
                draft_model: Some(draft),
                adapter: Some(adapter),
                ..qat_inference()
            },
        )
        .await?;
    assert_eq!(
        model
            .placement()
            .lora_config()
            .context("missing drafter adapter")?
            .targets
            .as_ref(),
        [Box::<str>::from(target)]
    );
    Ok(())
}

async fn train_selected<const N: usize>(
    base: &str,
    device: &Device,
    scopes: [&str; N],
    names: [&str; N],
    missing: &str,
    tokens: &[U24],
) -> Result<(AutoTransformerModel, Vec<u8>)> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        LoadMode,
        VarBuilder,
        VarStore,
        no_grad,
    };
    use clumsy_transformer::causal_lm_loss;
    let training = ModelLoadOptions {
        mode: LoadMode::Training,
        ..Default::default()
    };
    let adapters = PretrainedSource::resolve(base, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                lora: Some(clumsy_nn::LoraConfig {
                    targets: scopes.map(Box::<str>::from).into(),
                    rank: 4,
                    alpha: 8.,
                }),
                ..training.clone()
            },
        )
        .await?;
    let factors = adapters.parameters()?;
    assert_eq!(factors.len(), 2 * scopes.len());
    for scope in scopes {
        for factor in ["a", "b"] {
            factors.get(&format!("{scope}.lora.{factor}.weight"))?;
        }
    }
    drop(factors);
    drop(adapters);
    let invalid = PretrainedSource::resolve(base, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                weight_qat: [Box::from(scopes[0]), Box::from(missing)].into(),
                ..training.clone()
            },
        )
        .await;
    let err = invalid.err().context("nonexistent QAT projection accepted")?;
    ensure!(
        format!("{err:#}").contains(missing),
        "unexpected QAT rejection: {err:#}"
    );
    let model = PretrainedSource::resolve(base, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                weight_qat: scopes.map(Box::from).into(),
                ..training
            },
        )
        .await?;
    let params = model.parameters()?;
    assert_eq!(params.len(), N);
    let mut masters = Vec::new();
    for name in names {
        let master = params.get(name)?.variable().tensor();
        assert_eq!(master.dtype(), DType::BF16);
        masters.push((name, master.clone(), to_le_bytes(master).await?));
    }
    let before = to_le_bytes(&no_grad(model.forward(tokens, Logits::All)).await?).await?;
    let mut opt = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.02,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    for name in names {
        assert_eq!(opt.encoded_moments(name)?.first.dtype(), DType::U8);
    }
    let loss = causal_lm_loss(&model.forward(tokens, Logits::All).await?, tokens).await?;
    assert_eq!(
        opt.step(&backward(&loss, None, BackwardMode::Detached).await?).await?,
        N
    );
    for (name, master, before) in masters {
        assert_ne!(to_le_bytes(&master).await?, before, "unchanged QAT master {name}");
    }
    let expected = to_le_bytes(&no_grad(model.forward(tokens, Logits::All)).await?).await?;
    assert_ne!(before, expected);
    Ok((model, expected))
}

fn qat_inference() -> ModelLoadOptions {
    ModelLoadOptions {
        // Compare the exported weights, not a change from training's BF16 KV to Q8_0.
        kv_format: Some(clumsy_transformer::decoder::KvFormat::Bf16),
        lanes: Some(clumsy_transformer::decoder::DecoderConfig {
            max_seq_len: 16,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_LORA_GGUF to the seeded Q8_0 Gemma fixture (MANUAL_TESTS.md)"]
async fn gemma_selective_qat_reloads_decoder_logits() -> Result<()> {
    q8_qat_roundtrip(
        "CLUMSY_GEMMA_LORA_GGUF",
        "model.layers.0.self_attn.o_proj",
        "blk.0.attn_output.weight",
        "model.layers.99.self_attn.o_proj",
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_LORA_GGUF and CLUMSY_GEMMA_SCOPED_GGUF to matching tiny fixtures (MANUAL_TESTS.md)"]
async fn gemma_exact_embedding_scopes_match_stock_logits() -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4].map(U24::new);
    let logits = async |var| -> Result<_> {
        let model = PretrainedSource::resolve(&std::env::var(var)?, Default::default())
            .await?
            .load_model(device.clone(), qat_inference())
            .await?;
        to_le_bytes(&model.forward(&tokens, Logits::All).await?).await
    };
    assert_eq!(
        logits("CLUMSY_GEMMA_LORA_GGUF").await?,
        logits("CLUMSY_GEMMA_SCOPED_GGUF").await?
    );
    let (model, expected) = train_selected(
        &std::env::var("CLUMSY_GEMMA_SCOPED_GGUF")?,
        &device,
        ["model.language_model.layers.0.self_attn.o_proj"],
        ["blk.0.attn_output.weight"],
        "model.language_model.layers.99.self_attn.o_proj",
        &tokens,
    )
    .await?;
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("scoped-gemma-{}.safetensors", std::process::id()));
    model
        .export(
            &file,
            clumsy_transformer::TransformerExport::Qat(clumsy_nn::QatExport::Full),
        )
        .await?;
    drop(model);
    let loaded =
        AutoTransformerModel::from_checkpoint(SourceArchive::open(&file).await?, device, qat_inference()).await?;
    assert_eq!(
        to_le_bytes(&loaded.forward(&tokens, Logits::All).await?).await?,
        expected
    );
    std::fs::remove_file(file)?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_PLE_GGUF to the seeded Q8_0 PLE fixture (MANUAL_TESTS.md)"]
async fn gemma_ple_qat_reloads_decoder_logits() -> Result<()> {
    q8_qat_roundtrip(
        "CLUMSY_GEMMA_PLE_GGUF",
        "model.per_layer_model_projection",
        "per_layer_model_proj.weight",
        "model.embed_tokens",
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_SMOL_QAT_GGUF to the seeded Q8_0 SmolLM3 Q/K fixture (MANUAL_TESTS.md)"]
async fn smollm3_selective_qat_reloads_decoder_logits() -> Result<()> {
    q8_qat_roundtrip(
        "CLUMSY_SMOL_QAT_GGUF",
        "model.layers.0.self_attn.q_proj",
        "blk.0.attn_q.weight",
        "model.layers.9.self_attn.q_proj",
    )
    .await
}

async fn q8_qat_roundtrip(env: &str, scope: &str, name: &str, invalid: &str) -> Result<()> {
    use clumsy_nn::QatExport;
    let base = std::env::var(env)?;
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let (model, expected) = train_selected(&base, &device, [scope], [name], invalid, &tokens).await?;
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("q8-qat-{name}-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let patch = dir.join("selected.safetensors");
    let full = dir.join("full.safetensors");
    assert_eq!(
        model
            .export(
                &patch,
                clumsy_transformer::TransformerExport::Qat(QatExport::TrainableOnly)
            )
            .await?
            .tensors,
        1
    );
    model
        .export(&full, clumsy_transformer::TransformerExport::Qat(QatExport::Full))
        .await?;
    drop(model);
    let mut original = GgufArchive::open(&base).await?.into_inference_weight_source()?;
    let mut complete = SourceArchive::open(&full).await?;
    for (key, tensor) in original.tensors().clone() {
        let mut before = vec![0; tensor.length];
        let mut after = vec![0; tensor.length];
        original.read_range(&original.range(&key)?, &mut before).await?;
        complete.read_range(&complete.range(&key)?, &mut after).await?;
        assert_eq!(before != after, key.as_ref() == name, "packed or frozen payload {key}");
    }
    assert_eq!(
        SourceArchive::open(&patch)
            .await?
            .inspect_state()?
            .state_info(name)?
            .encoding,
        Some(clumsy_tensor::QuantizedFormat::Q8_0)
    );
    let replaced = PretrainedSource::resolve(&base, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                qat_replacements: Some(patch),
                ..qat_inference()
            },
        )
        .await?;
    assert_eq!(
        to_le_bytes(&replaced.forward(&tokens, Logits::All).await?).await?,
        expected
    );
    drop(replaced);
    let loaded =
        AutoTransformerModel::from_checkpoint(SourceArchive::open(&full).await?, device, qat_inference()).await?;
    assert_eq!(
        to_le_bytes(&loaded.forward(&tokens, Logits::All).await?).await?,
        expected
    );
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_QAT_GGUF to the mixed decoder fixture (MANUAL_TESTS.md)"]
async fn selective_qat_both_exports_reload_decoder_logits() -> Result<()> {
    use clumsy_nn::QatExport;
    use clumsy_tensor::QuantizedFormat::{
        Q4_K,
        Q8_0,
    };
    let base = std::env::var("CLUMSY_QWEN_QAT_GGUF")?;
    let device = Device::from_env()?;
    let names = ["blk.1.attn_k.weight", "blk.1.attn_v.weight"];
    let scopes = ["model.layers.1.self_attn.k_proj", "model.layers.1.self_attn.v_proj"];
    let tokens = [1, 3, 10, 17, 24, 2].map(U24::new);
    let inference = qat_inference();
    // Layer 0 uses linear attention and has no k_proj.
    let (model, expected) = train_selected(
        &base,
        &device,
        scopes,
        names,
        "model.layers.0.self_attn.k_proj",
        &tokens,
    )
    .await?;
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("selective-qat-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let full = dir.join("full.safetensors");
    let patch = dir.join("selected.safetensors");
    model
        .export(&full, clumsy_transformer::TransformerExport::Qat(QatExport::Full))
        .await?;
    assert_eq!(
        model
            .export(
                &patch,
                clumsy_transformer::TransformerExport::Qat(QatExport::TrainableOnly)
            )
            .await?
            .tensors,
        2
    );
    let config = model.config().clone();
    drop(model);
    let mut complete = SourceArchive::open(&full).await?;
    let mut update = SourceArchive::open(&patch).await?;
    let mut source = GgufArchive::open(&base).await?.into_inference_weight_source()?;
    let replaced = source.fork().with_gguf_replacements(update.fork()).await?;
    let err = AutoTransformerModel::from_archive(
        config,
        replaced,
        device.clone(),
        ModelLoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            weight_qat: scopes.map(Box::from).into(),
            ..Default::default()
        },
    )
    .await
    .err()
    .context("QAT accepted a GGUF with replacements already applied")?;
    let message = format!("{err:#}");
    ensure!(
        message.contains("original GGUF") && message.contains(scopes[0]),
        "{message}"
    );
    assert_eq!(
        complete.tensors().keys().collect::<Vec<_>>(),
        source.tensors().keys().collect::<Vec<_>>()
    );
    let descriptor = complete.inspect_state()?;
    for (name, format) in names.into_iter().zip([Q4_K, Q8_0]) {
        assert_eq!(descriptor.state_info(name)?.encoding, Some(format));
    }
    for (name, tensor) in source.tensors().clone() {
        let mut a = vec![0; tensor.length];
        let mut b = vec![0; tensor.length];
        complete.read_range(&complete.range(&name)?, &mut a).await?;
        if names.contains(&name.as_ref()) {
            update.read_range(&update.range(&name)?, &mut b).await?;
        } else {
            source.read_range(&source.range(&name)?, &mut b).await?;
        }
        assert_eq!(a, b, "payload {name}");
    }
    // Same names, shapes and codecs, but a different frozen embedding.
    let mut wrong = std::fs::read(&base)?;
    wrong[usize::try_from(source.range("token_embd.weight")?.offset())?] ^= 1;
    let mismatch = GgufArchive::from_bytes(&wrong)?
        .into_inference_weight_source()?
        .with_gguf_replacements(update)
        .await;
    assert!(mismatch.err().is_some_and(|e| e.to_string().contains("different base")));
    // Compare the whole GGUF, including header and alignment padding.
    let original = std::path::Path::new(&base);
    let copied = dir.join("updated.gguf");
    let inplace = dir.join("offline.gguf");
    let base_bytes = std::fs::read(original)?;
    let mut wanted = base_bytes.clone();
    let mut replacements = SourceArchive::open(&patch).await?;
    for name in names {
        let tensor = source.tensor(name)?;
        let start = usize::try_from(tensor.offset)?;
        replacements
            .read_range(&replacements.range(name)?, &mut wanted[start..start + tensor.length])
            .await?;
    }
    assert_ne!(wanted, base_bytes);
    assert_eq!(
        GgufArchive::write_patched(original, &patch, &copied).await?,
        names.len()
    );
    assert_eq!(std::fs::read(&copied)?, wanted);
    assert_eq!(std::fs::read(original)?, base_bytes);
    assert!(GgufArchive::write_patched(original, &patch, &copied).await.is_err());
    std::fs::write(&inplace, &wrong)?;
    assert!(GgufArchive::patch_in_place(&inplace, &patch).await.is_err());
    assert_eq!(std::fs::read(&inplace)?, wrong);
    std::fs::copy(original, &inplace)?;
    assert!(GgufArchive::patch_in_place(&inplace, &full).await.is_err());
    assert_eq!(std::fs::read(&inplace)?, base_bytes);
    assert_eq!(GgufArchive::patch_in_place(&inplace, &patch).await?, names.len());
    assert_eq!(std::fs::read(&inplace)?, wanted);
    let plain = PretrainedSource::resolve(copied.to_string_lossy().as_ref(), Default::default())
        .await?
        .load_model(device.clone(), inference.clone())
        .await?;
    let logits = plain.forward(&tokens, Logits::All).await?;
    assert_eq!(to_le_bytes(&logits).await?.len(), expected.len());
    drop(plain);
    let loaded =
        AutoTransformerModel::from_checkpoint(SourceArchive::open(&full).await?, device.clone(), inference.clone())
            .await?;
    assert_eq!(
        expected,
        to_le_bytes(&loaded.forward(&tokens, Logits::All).await?).await?
    );
    drop(loaded);
    let base_plan = PretrainedSource::resolve(&base, Default::default())
        .await?
        .model_load_plan(inference.clone())
        .await?;
    let options = ModelLoadOptions {
        qat_replacements: Some(patch.clone()),
        ..inference
    };
    let resolve = |options| async {
        PretrainedSource::resolve(&base, Default::default())
            .await?
            .model_load_plan(options)
            .await
    };
    let plan = resolve(options.clone()).await?;
    assert_ne!(
        base_plan.disk_cache_identity().await?,
        plan.disk_cache_identity().await?
    );
    // Plan assembly only: a donor tensor is enough to exercise source adoption,
    // without constructing a complete speculative decoder.
    let draft = dir.join("draft.safetensors");
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![1], &[0, 0])?;
    safetensors::serialize_to_file([("mtp.test", view)], None, &draft)?;
    let drafted = resolve(ModelLoadOptions {
        draft_model: Some(draft),
        ..options
    })
    .await?;
    assert_ne!(plan.disk_cache_identity().await?, drafted.disk_cache_identity().await?);
    std::fs::rename(&patch, dir.join("moved.safetensors"))?;
    let loaded = plan.load(device).await?;
    assert_eq!(
        expected,
        to_le_bytes(&loaded.forward(&tokens, Logits::All).await?).await?
    );
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GGUF_REFERENCE to the seeded Qwen Q8_0 and Q4_K fixtures"]
async fn gguf_text_sft_adapters() -> Result<()> {
    use clumsy_tensor::QuantizedFormat::{
        Q4_K,
        Q8_0,
    };
    for format in [Q8_0, Q4_K] {
        check_text_sft_adapters(format)
            .await
            .with_context(|| format!("{format:?} adapter training"))?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GGUF_REFERENCE to the seeded Qwen Q8_0 fixture"]
async fn gguf_block_checkpoint_matches_eager() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("CLUMSY_GGUF_REFERENCE")?).join("Q8_0.gguf");
    check_block_checkpoint(
        &path,
        ["model.layers.0.linear_attn.out_proj", "model.layers.1.self_attn.o_proj"],
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_LORA_GGUF to the seeded Gemma 4 Q8_0 fixture"]
async fn gemma_gguf_block_checkpoint_matches_eager() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("CLUMSY_GEMMA_LORA_GGUF")?);
    // A producer V affects its own attention and the shared sliding layer; the
    // final full-attention consumer also has an independently trainable output.
    check_block_checkpoint(
        &path,
        [
            "model.layers.0.self_attn.v_proj",
            "model.layers.3.self_attn.o_proj",
            "model.layers.3.mlp.down_proj",
        ],
    )
    .await
}

async fn check_block_checkpoint<const N: usize>(path: &std::path::Path, targets: [&str; N]) -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        LoadMode,
        LoraConfig,
        VarBuilder,
        VarStore,
    };
    use clumsy_transformer::{
        ModelLoadOptions,
        causal_lm_loss,
    };
    let tokens = [1, 3, 10, 17, 24, 2].map(U24::new);
    let mut labels = tokens;
    labels[..3].fill(U24::new(U24::MAX));
    let run = async |checkpoint| -> Result<Vec<Vec<u8>>> {
        let device = Device::from_env()?;
        let model = PretrainedSource::resolve(path.to_str().context("fixture path")?, Default::default())
            .await?
            .load_model(
                device.clone(),
                ModelLoadOptions {
                    mode: LoadMode::Training,
                    activation_checkpointing: checkpoint,
                    lora: Some(LoraConfig {
                        targets: targets.map(Box::<str>::from).into(),
                        rank: 4,
                        alpha: 8.,
                    }),
                    ..Default::default()
                },
            )
            .await?;
        let params = model.parameters()?;
        let factors: Vec<_> = params.iter().map(|p| p.variable().tensor().clone()).collect();
        ensure!(factors.len() == 2 * N, "only LoRA factors should be trainable");
        for scope in targets {
            params.get(&format!("{scope}.lora.a.weight"))?;
            params.get(&format!("{scope}.lora.b.weight"))?;
        }
        let mut opt = AdamW::new(
            params,
            AdamWConfig::default(),
            VarBuilder::from_store(VarStore::new(), DType::F32, device),
        )
        .await?;
        let mut observed = Vec::new();
        for _ in 0..2 {
            let logits = model.forward(&tokens, Logits::All).await?;
            observed.push(to_le_bytes(&logits).await?);
            let grads = backward(&causal_lm_loss(&logits, &labels).await?, None, BackwardMode::Detached).await?;
            for factor in &factors {
                observed.push(to_le_bytes(grads.get(factor)?.context("missing A/B gradient")?).await?);
            }
            ensure!(opt.step(&grads).await? == factors.len());
            for factor in &factors {
                observed.push(to_le_bytes(factor).await?);
            }
        }
        Ok(observed)
    };
    let eager = run(false).await?;
    for (i, (a, b)) in eager.iter().zip(run(true).await?).enumerate() {
        ensure!(a == &b, "checkpoint mismatch at observation {i}");
    }
    Ok(())
}

async fn check_text_sft_adapters(format: clumsy_tensor::QuantizedFormat) -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        LoadMode,
        LoraConfig,
        VarBuilder,
        VarStore,
    };
    use clumsy_transformer::{
        AutoTransformerModel,
        ModelLoadOptions,
        TransformerConfig,
        causal_lm_loss,
    };
    let path = std::path::PathBuf::from(std::env::var("CLUMSY_GGUF_REFERENCE")?).join(format!("{format:?}.gguf"));
    let file = path.to_str().context("non-UTF8 fixture path")?;
    let device = Device::from_env()?;
    let tokens = [1, 3, 10, 17, 24, 2].map(U24::new);
    let mut labels = tokens;
    labels[..3].fill(U24::new(U24::MAX));
    let baseline = {
        // A zero-initialized adapter must reproduce the frozen inference base.
        let (config, archive) = clumsy_transformer::open_archive::<TransformerConfig>(&path).await?;
        let model = AutoTransformerModel::from_archive(
            config,
            archive,
            device.clone(),
            ModelLoadOptions {
                lanes: Some(clumsy_transformer::decoder::DecoderConfig {
                    max_seq_len: 16,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await?;
        to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?
    };
    let training = ModelLoadOptions {
        mode: LoadMode::Training,
        ..Default::default()
    };
    ensure!(
        PretrainedSource::resolve(file, Default::default())
            .await?
            .model_load_plan(training.clone())
            .await
            .is_err(),
        "GGUF base must not become trainable"
    );
    let scope = "model.layers.1.self_attn.o_proj";
    let model = PretrainedSource::resolve(file, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                lora: Some(LoraConfig {
                    targets: Box::new([scope.into()]),
                    rank: 4,
                    alpha: 8.,
                }),
                ..training
            },
        )
        .await?;
    let params = model.parameters()?;
    let a = params.get(&format!("{scope}.lora.a.weight"))?.variable().clone();
    let b = params.get(&format!("{scope}.lora.b.weight"))?.variable().clone();
    ensure!(params.len() == 2);
    let bundle = model.placement().resource_bundle()?;
    let base = bundle
        .backings
        .iter()
        .flat_map(|g| &g.members)
        .find(|w| w.name.as_ref() == "blk.1.attn_output.weight")
        .context("missing resident GGUF projection")?;
    ensure!(base.encoding == Some(format));
    let mut opt = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device),
    )
    .await?;
    for step in 0..2 {
        let logits = model.forward(&tokens, Logits::All).await?;
        if step == 0 {
            ensure!(to_le_bytes(&logits).await? == baseline);
        }
        let loss = causal_lm_loss(&logits, &labels).await?;
        ensure!(loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0].is_finite());
        let grads = backward(&loss, None, BackwardMode::Detached).await?;
        for (factor, active) in [(&a, step > 0), (&b, true)] {
            let g = grads
                .get(factor.tensor())?
                .context("missing adapter gradient")?
                .to_device(&Device::Cpu)
                .await?;
            let v = g.as_slice::<f32>()?;
            ensure!(
                v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.) == active,
                "invalid gradient for {}",
                factor.name()
            );
        }
        ensure!(opt.step(&grads).await? == 2);
    }
    let adapted = to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?;
    ensure!(adapted != baseline);

    // The trained factors on an inference load of the same GGUF reproduce the adapted
    // logits, and generation emits the same tokens with and without decode replay.
    // On a native device run this test alone or with `--test-threads=1`: with parallel
    // test threads in one process, decode-step capture fails intermittently on CUDA.
    let mut factors = clumsy_nn::LoraFactors::new();
    factors.insert(scope, a.tensor(), b.tensor()).await?;
    let serving = |adapter: bool| ModelLoadOptions {
        lora: adapter.then(|| LoraConfig {
            targets: Box::new([scope.into()]),
            rank: 4,
            alpha: 8.,
        }),
        lora_factors: adapter.then(|| factors.clone()),
        lanes: Some(clumsy_transformer::decoder::DecoderConfig {
            max_seq_len: 16,
            ..Default::default()
        }),
        ..Default::default()
    };
    let owner = b.tensor().device().to_owned();
    let load = async |options| {
        PretrainedSource::resolve(file, Default::default())
            .await?
            .load_model(owner.clone(), options)
            .await
    };
    let generate = async |model: AutoTransformerModel| -> Result<(Vec<U24>, clumsy_transformer::decoder::ReplayStats)> {
        let mut generator = model
            .without_eos_stops()
            .into_generator(NonZeroUsize::new(16).unwrap())?;
        generator.submit(Submission::new(tokens[..2].to_vec(), 6))?;
        let mut generated = Vec::new();
        while !generator.is_idle() {
            let step = generator.step().await?;
            ensure!(step.failed.is_empty(), "generation failed");
            generated.extend(step.tokens.into_iter().map(|token| token.token));
        }
        Ok((generated, generator.replay_stats()))
    };
    let frozen = load(serving(true)).await?;
    ensure!(
        to_le_bytes(&frozen.forward(&tokens, Logits::All).await?).await? == adapted,
        "saved factors on an inference load differ from the trained model"
    );
    let (replayed, stats) = generate(frozen).await?;
    let (eager, _) = generate(load(serving(true)).await?.without_native_replay()).await?;
    let (plain, plain_stats) = generate(load(serving(false)).await?).await?;
    println!("{format:?} frozen adapter: generated {replayed:?}, base {plain:?}, replay {stats:?}");
    // Replay must reproduce the eager tokens. The base model emits other tokens from the
    // third on, so the compared sequences are ones the adapter decides.
    ensure!(replayed == eager, "replayed {replayed:?}, eager {eager:?}");
    ensure!(
        replayed[2..] != plain[2..],
        "the adapter left the generated tokens unchanged"
    );
    ensure!(stats == plain_stats, "adapter replay {stats:?}, base {plain_stats:?}");
    ensure!(
        matches!(owner, Device::Cpu) || stats.replays > 0,
        "a GGUF base replays decode steps on a native device: {stats:?}"
    );
    use clumsy_transformer::qwen::qwen3_5::peft;
    let directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../target/qwen-peft-{}-{format:?}", std::process::id()));
    peft::save(&model, &directory, "tiny-qwen-text", peft::HfTextTower::CausalLm).await?;
    b.mutable().set(&creation::full_like(b.tensor(), 0.).await?).await?;
    ensure!(to_le_bytes(&model.forward(&tokens, Logits::All).await?).await? == baseline);
    drop((model, opt));
    // The written directory names the decoder as the standalone HF text model does. A
    // training load continues from its factors and an inference load applies them.
    let adapter = clumsy_transformer::AdapterSource::resolve(directory.to_string_lossy(), Default::default()).await?;
    let restored = load(ModelLoadOptions {
        mode: LoadMode::Training,
        adapter: Some(adapter.clone()),
        ..Default::default()
    })
    .await?;
    ensure!(restored.parameters()?.len() == 2);
    ensure!(to_le_bytes(&restored.forward(&tokens, Logits::All).await?).await? == adapted);
    drop(restored);
    let served = load(ModelLoadOptions {
        adapter: Some(adapter),
        ..serving(false)
    })
    .await?;
    ensure!(
        served.training_state().is_none()
            && to_le_bytes(&served.forward(&tokens, Logits::All).await?).await? == adapted,
        "the PEFT directory on an inference load differs from the trained model"
    );
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[cfg(unix)]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GGUF_REFERENCE to generated monolithic and split Q4_K fixtures"]
async fn split_gguf_matches_monolith_and_reloads_opened_sources() -> Result<()> {
    use clumsy_transformer::{
        AutoTransformerModel,
        ModelLoadOptions,
        decoder::{
            DecoderConfig,
            KvFormat,
        },
    };
    use std::{
        fs,
        path::PathBuf,
    };

    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    async fn values(tensor: clumsy_nn::Tensor) -> Result<Vec<f32>> {
        let tensor = tensor.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        let values = tensor.as_slice::<f32>()?.to_vec();
        ensure!(values.iter().all(|value| value.is_finite()), "non-finite logits");
        Ok(values)
    }
    async fn observe(model: &mut AutoTransformerModel, tokens: &[U24]) -> Result<Vec<Vec<f32>>> {
        let vocab = model.config().vocab_size();
        let full = clumsy_nn::no_grad(model.forward(tokens, Logits::All)).await?;
        assert_eq!(full.shape(), [tokens.len(), vocab]);
        let mut result = vec![values(full).await?];
        model.reset(0)?;
        let mut session = model.session(0)?;
        let mut offset = 0;
        for count in [5, 1, 2] {
            let logits = clumsy_nn::no_grad(session.forward(&tokens[offset..offset + count])).await?;
            assert_eq!(logits.shape(), [1, vocab]);
            result.push(values(logits).await?);
            offset += count;
            assert_eq!(session.len(), offset);
        }
        Ok(result)
    }

    let reference = PathBuf::from(std::env::var("CLUMSY_GGUF_REFERENCE")?);
    let tokens = serde_json::from_slice::<Vec<u32>>(&fs::read(reference.join("Q4_K.json"))?)?
        .into_iter()
        .take(8)
        .map(U24::new)
        .collect::<Vec<_>>();
    assert_eq!(tokens.len(), 8);
    let options = || ModelLoadOptions {
        lanes: Some(DecoderConfig {
            max_seq_len: tokens.len() as u32,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let device = Device::from_env()?;
    let monolith = reference.join("Q4_K.gguf");
    let source =
        PretrainedSource::resolve(monolith.to_str().context("non-UTF8 fixture path")?, Default::default()).await?;
    let mut model = source
        .load_model(device.clone(), options())
        .await?
        .without_native_replay();
    let expected = observe(&mut model, &tokens).await?;
    drop(model);

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let directory = Directory(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!("split-reload-{}-{stamp}", std::process::id())),
    );
    fs::create_dir(&directory.0)?;
    let mut parts = Vec::new();
    for index in 1..=2 {
        let name = format!("Q4_K-{index:05}-of-00002.gguf");
        let path = directory.0.join(&name);
        fs::copy(reference.join("split").join(name), &path)?;
        parts.push(path);
    }
    let source =
        PretrainedSource::resolve(parts[1].to_str().context("non-UTF8 fixture path")?, Default::default()).await?;
    assert_eq!(source.prepare().await?.weight_files, 2);
    let plan = source.model_load_plan(options()).await?;
    for reload in [false, true] {
        if reload {
            // Neither pathname still names the files captured by the plan.
            for (index, path) in parts.iter().enumerate() {
                fs::rename(path, directory.0.join(format!("retained-{index}.gguf")))?;
                fs::write(path, b"replacement is not a checkpoint")?;
            }
        }
        let mut model = plan.load(device.clone()).await?.without_native_replay();
        assert_eq!(observe(&mut model, &tokens).await?, expected);
    }
    // Changing an actual opened member must still invalidate the retained plan.
    fs::write(directory.0.join("retained-1.gguf"), b"truncated source")?;
    assert!(plan.load(device.clone()).await.is_err());
    println!("{device:?}: split fixed-token/cached logits and retained reload match the monolith exactly");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GGUF_REFERENCE to the generated Q4_K/Q2_K fixture directory"]
async fn external_same_weight_fixed_tokens() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("CLUMSY_GGUF_REFERENCE")?);
    for kind in ["Q4_K", "Q2_K"] {
        let path = dir.join(format!("{kind}.gguf"));
        let device = Device::Cpu;
        let tokens = serde_json::from_slice::<Vec<u32>>(&std::fs::read(path.with_extension("json"))?)?
            .into_iter()
            .map(U24::new)
            .collect::<Vec<_>>();
        let mut reference = SourceArchive::open(path.with_extension("safetensors")).await?;
        let inventory = GgufArchive::open(&path).await?;
        let format = inventory.tensor("blk.0.ffn_gate.weight")?.source_format;
        ensure!(
            format
                == clumsy_tensor::StorageFormat::Encoded(match kind {
                    "Q4_K" => clumsy_tensor::QuantizedFormat::Q4_K,
                    _ => clumsy_tensor::QuantizedFormat::Q2_K,
                })
        );
        let source = inventory.into_inference_weight_source()?;
        assert_eq!(source.stats().payload_bytes, 0);
        let placement = Placement::from_archive(source, vec![PlacementOwner::new("model", device.clone(), u64::MAX)])?;
        let input = reference.load_tensor("input", &device).await?;
        let mut projections = Vec::new();
        for name in ["blk.0.ffn_gate", "blk.0.attn_qkv"] {
            let expected = reference.load_tensor(&format!("{name}.weight"), &device).await?;
            let linear = linear_b(
                256,
                expected.shape()[1],
                false,
                placement.builder(DType::BF16)?.pp(name),
            )
            .await?;
            assert_eq!(
                linear
                    .weight()
                    .quantization()
                    .map(clumsy_tensor::StorageFormat::Encoded),
                Some(format)
            );
            projections.push((name, linear, expected));
        }
        placement.resolve(None)?;
        placement.materialize_resident().await?;
        for (name, linear, expected) in projections {
            let actual = linear.forward_single(&input).await?.to_dtype(DType::F32).await?;
            let expected = expected.to_dtype(DType::F32).await?;
            let max = actual
                .as_slice::<f32>()?
                .iter()
                .zip(expected.as_slice::<f32>()?.iter())
                .map(|(a, b)| (a - b).abs())
                .collect::<Vec<_>>();
            ensure!(max.iter().all(|x| x.is_finite()), "non-finite projection");
            let max = max.into_iter().fold(0f32, f32::max);
            println!("{kind} {name}: max abs vs HF CUDA {max}");
            ensure!(max <= 0.016, "{kind} {name}: projection mismatch ({max})");
        }
        let source =
            PretrainedSource::resolve(path.to_str().context("non-UTF8 fixture path")?, Default::default()).await?;
        let model = source
            .load_model(
                device.clone(),
                clumsy_transformer::ModelLoadOptions {
                    lanes: Some(clumsy_transformer::decoder::DecoderConfig {
                        max_seq_len: tokens.len() as u32,
                        ..Default::default()
                    }),
                    kv_format: Some(clumsy_transformer::decoder::KvFormat::Bf16),
                    ..Default::default()
                },
            )
            .await?;
        let actual = clumsy_nn::no_grad(model.forward(&tokens, Logits::All)).await?;
        let same = reference.load_tensor("logits", &device).await?;
        let bf16 = reference.load_tensor("bf16_logits", &device).await?;
        assert_eq!(actual.shape(), same.shape());
        let next = (1..=tokens.len()).map(|i| tokens.get(i).copied()).collect::<Vec<_>>();
        let ppl = async |logits: &clumsy_nn::Tensor| -> Result<f64> {
            let mut metric = Perplexity::default();
            metric.add(logits, &next).await?;
            Ok(metric.value())
        };
        let (ours, hf, base) = (ppl(&actual).await?, ppl(&same).await?, ppl(&bf16).await?);
        let mut kl = Divergence::default();
        kl.add(&same, &actual).await?;
        println!(
            "{kind}: Clumsy CPU PPL {ours:.6}, same-weight HF CUDA {hf:.6}, BF16 HF CUDA {base:.6}; {}",
            kl.report()
        );
        ensure!(
            (ours / hf - 1.).abs() <= 0.01,
            "{kind}: same-weight perplexity drift exceeds 1%"
        );
    }
    Ok(())
}
