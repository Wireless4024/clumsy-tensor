//! Selective SFT through the public resident model loader.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_transformer::decoder::Submission;
mod fixtures;
#[path = "support/peft.rs"]
mod peft;
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
    LoadMode,
    LoraConfig,
    LoraFactors,
    Result,
    Rng,
    SourceArchive,
    U24,
    VarBuilder,
    VarStore,
};
use clumsy_transformer::{
    AdapterSource,
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    PretrainedOptions,
    PretrainedSource,
    TransformerConfig,
    WeightSource,
    WeightStreaming,
    causal_lm_loss,
    decoder::{
        DecoderConfig,
        KvFormat,
        LaneInput,
        ReplayStats,
    },
    smollm::smollm3,
};
use std::num::NonZeroUsize;

const SMOL: &str = "model.layers.0.self_attn.v_proj";
const QWEN: &str = "model.layers.1.self_attn.o_proj";
const GEMMA: &str = "model.layers.0.self_attn.o_proj";

async fn fixture(packed: bool) -> Result<(TransformerConfig, Vec<u8>)> {
    let value = serde_json::json!({
        "model_type":"smollm3", "hidden_size":32, "intermediate_size":32,
        "num_hidden_layers":1, "num_attention_heads":4, "num_key_value_heads":2,
        "vocab_size":32, "max_position_embeddings":32, "rms_norm_eps":1e-6,
        "rope_theta":10000., "hidden_act":"silu", "tie_word_embeddings":true, "eos_token_id":31,
        "layer_types":["full_attention"], "no_rope_layers":[1]
    });
    let dense = VarStore::new();
    let _base = smollm3::Model::from_variables(
        smollm3::Config::from_json(value.clone())?,
        VarBuilder::from_store(dense.clone(), DType::BF16, Device::Cpu).with_rng(Rng::new(42)),
    )
    .await?;
    let config = TransformerConfig::from_json(value)?;
    if !packed {
        return Ok((config, dense.to_safetensors().await?));
    }
    #[cfg(feature = "ggml")]
    {
        let store = VarStore::new();
        for info in dense.info() {
            let t = dense.get(&info.name)?;
            if info.name.ends_with("_proj.weight") {
                store.insert_quantized_parameter(
                    &info.name,
                    clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q8_0>(&t).await?,
                )?;
            } else {
                store.insert_parameter(&info.name, clumsy_nn::TensorMut::copy(&t).await?)?;
            }
        }
        Ok((config, store.to_safetensors().await?))
    }
    #[cfg(not(feature = "ggml"))]
    anyhow::bail!("Q8 fixture requires ggml")
}

fn inference_options() -> ModelLoadOptions {
    ModelLoadOptions {
        kv_format: Some(KvFormat::Bf16),
        lanes: Some(DecoderConfig {
            max_seq_len: 16,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[clumsy_compute_macros::test]
async fn full_rank_load_tracks_only_the_named_matrix() -> Result<()> {
    let (config, bytes) = fixture(false).await?;
    let model = AutoTransformerModel::from_archive(
        config,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        ModelLoadOptions {
            mode: LoadMode::Training,
            full_rank: Some(clumsy_nn::FullRank {
                matrices: [SMOL.into()].into(),
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .await?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let logits = model.forward(&tokens, Logits::All).await?;
    let gradients = backward(&causal_lm_loss(&logits, &tokens).await?, None, BackwardMode::Detached).await?;
    let params = model.parameters()?;
    assert_eq!(params.active_len(), 1);
    assert!(params.len() > 1);
    let target = format!("{SMOL}.weight");
    let store = model.training_state().unwrap();
    for p in &params {
        let value = p.variable().tensor();
        let selected = p.name() == target;
        assert_eq!(p.options().enabled, selected);
        assert_eq!(store.named_parameter(p.name())?.policy().enabled, selected);
        assert_eq!(value.requires_grad(), selected);
        assert_eq!(gradients.get(value)?.is_some(), selected);
    }
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig::default(),
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    assert_eq!(optimizer.step(&gradients).await?, 1);
    assert_eq!(optimizer.parameter_update_count(&target)?, 1);
    Ok(())
}

fn text_fixture(family: &str) -> Result<(TransformerConfig, Vec<u8>)> {
    Ok((
        TransformerConfig::from_json(fixtures::json(&format!("{family}/config.json"))?)?,
        fixtures::read(&format!("{family}/model.safetensors"))?,
    ))
}

#[cfg(feature = "ggml")]
async fn packed_text_fixture(family: &str) -> Result<(TransformerConfig, Vec<u8>)> {
    packed_fixture(family, |name| name.ends_with(".self_attn.o_proj.weight")).await
}

/// The family's checkpoint with the selected weights stored as Q8_0.
#[cfg(feature = "ggml")]
async fn packed_fixture(family: &str, packed: fn(&str) -> bool) -> Result<(TransformerConfig, Vec<u8>)> {
    let (config, dense) = text_fixture(family)?;
    let model = AutoTransformerModel::from_archive(
        config.clone(),
        SourceArchive::from_bytes(&dense)?,
        Device::Cpu,
        inference_options(),
    )
    .await?;
    // Tests of one process share a family, so each export gets its own file.
    static EXPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "{family}-lora-{}-{}.safetensors",
        std::process::id(),
        EXPORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    model
        .placement()
        .export(
            &path,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &Default::default(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: clumsy_nn::QuantizedFormat::Q8_0,
                    select: packed,
                },
                observer: None,
            },
        )
        .await?;
    let bytes = std::fs::read(&path);
    std::fs::remove_file(path)?;
    Ok((config, bytes?))
}

async fn adapter_step((config, bytes): (TransformerConfig, Vec<u8>), target: &str, packed: bool) -> Result<()> {
    let device = Device::from_env()?;
    check_adapter(&device, target, &format!("{target}.weight"), packed, async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    })
    .await
}

async fn check_adapter(
    device: &Device,
    target: &str,
    physical_weight: &str,
    packed: bool,
    load: impl AsyncFn(ModelLoadOptions) -> Result<AutoTransformerModel>,
) -> Result<()> {
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let base = load(inference_options()).await?;
    let baseline = to_le_bytes(&base.forward(&tokens, Logits::All).await?).await?;
    drop(base);
    let model = load(ModelLoadOptions {
        mode: LoadMode::Training,
        lora: Some(LoraConfig {
            targets: Box::new([target.into()]),
            rank: 4,
            alpha: 8.,
        }),
        ..Default::default()
    })
    .await?;
    let store = model.training_state().unwrap();
    let bundle = model.placement().resource_bundle()?;
    let weight = bundle
        .backings
        .iter()
        .flat_map(|b| &b.members)
        .find(|m| m.name.as_ref() == physical_weight)
        .expect("resident target weight");
    assert_eq!(
        weight.encoding,
        packed.then_some(clumsy_compute::encoding::QuantizedFormat::Q8_0)
    );
    let (a_name, b_name) = (format!("{target}.lora.a.weight"), format!("{target}.lora.b.weight"));
    let params = model.parameters()?;
    assert_eq!(
        params.iter().map(|v| v.name()).collect::<Vec<_>>(),
        [a_name.as_str(), b_name.as_str()]
    );
    let a = store.get(&a_name)?;
    let b = store.get(&b_name)?;
    let zero_b = to_le_bytes(&b).await?;
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    for step in 0..2 {
        let logits = model.forward(&tokens, Logits::All).await?;
        if step == 0 {
            assert_eq!(to_le_bytes(&logits).await?, baseline);
        }
        let gradients = backward(&causal_lm_loss(&logits, &tokens).await?, None, BackwardMode::Detached).await?;
        for (factor, active) in [(&a, step != 0), (&b, true)] {
            let g = gradients
                .get(factor)?
                .expect("adapter gradient")
                .to_device(&Device::Cpu)
                .await?;
            let values = g.as_slice::<f32>()?;
            assert!(values.iter().all(|v| v.is_finite()));
            assert_eq!(values.iter().any(|v| *v != 0.), active);
        }
        assert_eq!(optimizer.step(&gradients).await?, 2);
    }
    assert_ne!(to_le_bytes(&b).await?, zero_b);
    assert_ne!(
        to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?,
        baseline
    );
    // Disable the learned residual. The live model must still reproduce the original base exactly.
    store
        .set(
            &b_name,
            &from_le_bytes(&zero_b, DType::F32, &b.layout().dims().collect::<Vec<_>>(), device).await?,
        )
        .await?;
    assert_eq!(
        to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?,
        baseline
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn smollm3_dense_lora_step() -> Result<()> {
    adapter_step(fixture(false).await?, SMOL, false).await
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn smollm3_q8_lora_step() -> Result<()> {
    adapter_step(fixture(true).await?, SMOL, true).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn dense_qat_reloads_selected_projection() -> Result<()> {
    use clumsy_nn::QatExport;
    use clumsy_tensor::QuantizedFormat::Q8_0;
    let (config, bytes) = fixture(false).await?;
    let device = Device::from_env()?;
    let name = format!("{SMOL}.weight");
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let qat = load(ModelLoadOptions {
        mode: LoadMode::Training,
        weight_qat: [Box::from(SMOL)].into(),
        weight_qat_format: Some(Q8_0),
        ..Default::default()
    })
    .await?;
    let params = qat.parameters()?;
    assert_eq!(params.len(), 1);
    let master = params.get(&name)?.variable().tensor().clone();
    let before = to_le_bytes(&master).await?;
    let dense = load(inference_options()).await?.forward(&tokens, Logits::All).await?;
    let logits = qat.forward(&tokens, Logits::All).await?;
    assert_ne!(
        to_le_bytes(&logits).await?,
        to_le_bytes(&dense).await?,
        "dense forward bypassed QAT"
    );
    let grads = backward(&causal_lm_loss(&logits, &tokens).await?, None, BackwardMode::Detached).await?;
    assert_eq!(
        grads.get(&master)?.expect("missing master gradient").dtype(),
        DType::F32
    );
    let mut opt = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.05,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(opt.step(&grads).await?, 1);
    assert_ne!(before, to_le_bytes(&master).await?);
    let expected = to_le_bytes(&qat.forward(&tokens, Logits::All).await?).await?;
    assert_ne!(expected, to_le_bytes(&logits).await?);
    let directory = peft::Directory(scratch("dense-qat"));
    std::fs::create_dir(&directory.0)?;
    let full = directory.0.join("deploy.safetensors");
    assert!(
        qat.export(
            &full,
            clumsy_transformer::TransformerExport::Qat(QatExport::TrainableOnly)
        )
        .await
        .is_err()
    );
    let partial = qat.save_training_state(directory.0.join("masters.safetensors")).await;
    assert!(format!("{:#}", partial.unwrap_err()).contains("TransformerExport::Qat"));
    assert_eq!(
        qat.export(&full, clumsy_transformer::TransformerExport::Qat(QatExport::Full))
            .await?
            .quantized_tensors,
        1
    );
    let mut exported = SourceArchive::open(&full).await?;
    assert!(!exported.uses_gguf_layout()?);
    assert_eq!(exported.inspect_state()?.state_info(&name)?.encoding, Some(Q8_0));
    let mut original = SourceArchive::from_bytes(&bytes)?;
    for entry in exported.inspect_state()?.state {
        let range = exported.range(&entry.name)?;
        let mut payload = vec![0; range.len()];
        exported.read_range(&range, &mut payload).await?;
        if entry.name.as_ref() == name {
            assert_eq!(
                payload,
                clumsy_tensor::quantized::encoded_bytes(
                    &clumsy_tensor::quantized::quantize_weight_training(&master.detach(), Q8_0).await?
                )
                .await?
            );
        } else {
            let source = original.range(&entry.name)?;
            let mut frozen = vec![0; source.len()];
            original.read_range(&source, &mut frozen).await?;
            assert_eq!(payload, frozen, "changed frozen weight {}", entry.name);
        }
    }
    // Payload inspection and inference select their own I/O policies.
    let reloaded =
        AutoTransformerModel::from_checkpoint(SourceArchive::open(&full).await?, device, inference_options()).await?;
    assert_eq!(
        to_le_bytes(&reloaded.forward(&tokens, Logits::All).await?).await?,
        expected
    );
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn explicit_qat_on_a_native_packed_projection_does_not_fall_back_to_sft() -> Result<()> {
    let (config, bytes) = fixture(true).await?;
    let error = AutoTransformerModel::from_archive(
        config,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        ModelLoadOptions {
            mode: LoadMode::Training,
            weight_qat: [Box::from(SMOL)].into(),
            ..Default::default()
        },
    )
    .await
    .err()
    .expect("native Q8 base accepted for GGUF QAT");
    let reason = format!("{error:#}");
    assert!(reason.contains(SMOL) && reason.contains("original GGUF"), "{reason}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn activation_checkpointing_rejects_a_model_without_block_replay() -> Result<()> {
    let (config, bytes) = fixture(false).await?;
    let error = AutoTransformerModel::from_archive(
        config,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        ModelLoadOptions {
            mode: LoadMode::Training,
            lora: Some(LoraConfig {
                targets: Box::new([SMOL.into()]),
                rank: 4,
                alpha: 8.,
            }),
            activation_checkpointing: true,
            ..Default::default()
        },
    )
    .await
    .err()
    .expect("SmolLM3 has no checkpointed blocks");
    assert!(
        format!("{error:#}").contains("activation checkpointing requires resident LoRA training"),
        "{error:#}"
    );
    Ok(())
}

fn lora_options(target: &str) -> ModelLoadOptions {
    ModelLoadOptions {
        mode: LoadMode::Training,
        lora: Some(LoraConfig {
            targets: Box::new([target.into()]),
            rank: 4,
            alpha: 8.,
        }),
        ..Default::default()
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()))
}

async fn values(tensor: &clumsy_nn::Tensor) -> Result<Vec<f32>> {
    let host = tensor.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
    Ok(host.as_slice::<f32>()?.to_vec())
}

/// Train one adapter for two steps, export it merged, and reload the result as
/// an ordinary inference model with no adapter state. Returns the exported schema.
async fn merged_export(
    (config, bytes): (TransformerConfig, Vec<u8>),
    target: &str,
    name: &str,
) -> Result<Vec<clumsy_nn::StateInfo>> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let base = values(&load(inference_options()).await?.forward(&tokens, Logits::All).await?).await?;
    let model = load(lora_options(target)).await?;
    let mut optimizer = AdamW::new(
        model.parameters()?,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    for _ in 0..2 {
        let logits = model.forward(&tokens, Logits::All).await?;
        optimizer
            .step(&backward(&causal_lm_loss(&logits, &tokens).await?, None, BackwardMode::Detached).await?)
            .await?;
    }
    let adapted = values(&model.forward(&tokens, Logits::All).await?).await?;
    let directory = scratch(name);
    let report = model
        .export(
            &directory,
            clumsy_transformer::TransformerExport::Merge(clumsy_nn::ExportOptions {
                shard_bytes: 4096,
                buffer_bytes: 17,
            }),
        )
        .await?;
    assert_eq!(report.merged.len(), 1);
    let measured = &report.merged[0];
    println!(
        "{name}: {} update norm {:.6}, rounding norm {:.6}, ratio {:?}",
        measured.name,
        measured.update_norm,
        measured.rounding_norm,
        measured.rounding_ratio()
    );
    // The source model keeps its adapters and its output.
    assert_eq!(values(&model.forward(&tokens, Logits::All).await?).await?, adapted);
    drop(model);
    let exported = SourceArchive::open(&directory).await?;
    let state = exported.inspect_state()?.state;
    assert!(state.iter().all(|info| !info.name.contains(".lora.")));
    drop(exported);
    let merged = AutoTransformerModel::load_with_options(&directory, device.clone(), inference_options()).await?;
    let merged = values(&merged.forward(&tokens, Logits::All).await?).await?;
    std::fs::remove_dir_all(&directory)?;
    let distance = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (learned, error) = (distance(&adapted, &base), distance(&merged, &adapted));
    println!("{name}: adapter moved the logits by {learned:.6}, merged differs by {error:.6}");
    assert!(learned > 0.);
    // The merged weight is rounded once to BF16 or packed again; the live adapter adds its update after the
    // base projection.
    assert!(
        error <= 0.05 * learned,
        "merged logits differ by {error}; the adapter moved them by {learned}"
    );
    Ok(state)
}

#[clumsy_compute_macros::test]
async fn smollm3_merged_export_matches_adapted_logits() -> Result<()> {
    merged_export(fixture(false).await?, SMOL, "smollm3-merged").await?;
    Ok(())
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn smollm3_q8_merged_export_matches_adapted_logits() -> Result<()> {
    let state = merged_export(fixture(true).await?, SMOL, "smollm3-q8-merged").await?;
    // The merged projection is stored packed, as its base was.
    let merged = state
        .iter()
        .find(|info| *info.name == format!("{SMOL}.weight"))
        .expect("merged projection");
    assert_eq!(merged.encoding, Some(clumsy_compute::encoding::QuantizedFormat::Q8_0));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn merged_export_names_the_base_it_cannot_merge() -> Result<()> {
    let refused = async |(config, bytes): (TransformerConfig, Vec<u8>), options, name: &str| -> Result<String> {
        let model =
            AutoTransformerModel::from_archive(config, SourceArchive::from_bytes(&bytes)?, Device::Cpu, options)
                .await?;
        let directory = scratch(name);
        let error = model
            .export(
                &directory,
                clumsy_transformer::TransformerExport::Merge(clumsy_nn::ExportOptions::default()),
            )
            .await
            .expect_err("merge must be refused");
        assert!(!directory.exists(), "a refused merge must not publish anything");
        Ok(format!("{error:#}"))
    };
    // The tied output head and the token table are two layers reading one stored tensor.
    let tied = refused(fixture(false).await?, lora_options("model.embed_tokens"), "merge-tied").await?;
    assert!(
        tied.contains("2 layers share weight model.embed_tokens.weight"),
        "{tied}"
    );
    let plain = refused(fixture(false).await?, inference_options(), "merge-plain").await?;
    assert!(plain.contains("merged export requires a LoRA load"), "{plain}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_merged_export_matches_adapted_logits() -> Result<()> {
    merged_export(text_fixture("qwen3_5")?, QWEN, "qwen35-merged").await?;
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 text checkpoint"]
async fn gemma4_merged_export_matches_adapted_logits() -> Result<()> {
    merged_export(text_fixture("gemma4")?, GEMMA, "gemma4-merged").await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_dense_lora_step() -> Result<()> {
    adapter_step(text_fixture("qwen3_5")?, QWEN, false).await
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_q8_lora_step() -> Result<()> {
    adapter_step(packed_text_fixture("qwen3_5").await?, QWEN, true).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 text checkpoint"]
async fn gemma4_dense_lora_step() -> Result<()> {
    adapter_step(text_fixture("gemma4")?, GEMMA, false).await
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 text checkpoint"]
async fn gemma4_q8_lora_step() -> Result<()> {
    adapter_step(packed_text_fixture("gemma4").await?, GEMMA, true).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 GGUF with a Q8_0 attention output projection"]
async fn gemma4_gguf_lora_step() -> Result<()> {
    use clumsy_transformer::PretrainedSource;
    let file = std::env::var("CLUMSY_GEMMA_LORA_GGUF")?;
    let device = Device::from_env()?;
    let load = async |options| {
        PretrainedSource::resolve(&file, Default::default())
            .await?
            .load_model(device.clone(), options)
            .await
    };
    let err = load(ModelLoadOptions {
        mode: LoadMode::Training,
        ..Default::default()
    })
    .await
    .err()
    .expect("full-base GGUF training must remain rejected");
    assert!(
        format!("{err:#}").contains("GGUF base weights cannot be trained"),
        "{err:#}"
    );
    check_adapter(&device, GEMMA, "blk.0.attn_output.weight", true, load).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_LORA_GGUF, CLUMSY_SFT_TOKENS and CLUMSY_SFT_CHECKPOINT for a paired run"]
async fn gemma4_checkpoint_measure() -> Result<()> {
    let file = std::env::var("CLUMSY_GEMMA_LORA_GGUF")?;
    let device = Device::from_env()?;
    let checkpoint = match std::env::var("CLUMSY_SFT_CHECKPOINT")?.as_str() {
        "0" => false,
        "1" => true,
        _ => anyhow::bail!("expected CLUMSY_SFT_CHECKPOINT=0 or 1"),
    };
    let n: usize = std::env::var("CLUMSY_SFT_TOKENS")?.parse()?;
    let source = clumsy_transformer::PretrainedSource::resolve(&file, Default::default()).await?;
    let config = source
        .config()
        .downcast_ref::<clumsy_transformer::gemma::gemma4::Config>()
        .expect("Gemma fixture");
    anyhow::ensure!(
        n >= 4
            && n <= config.decoder.max_position_embeddings
            && config.embedding.vocab_size.min(config.ple.vocab_size_per_layer_input) >= 32
    );
    let tokens: Vec<_> = [1, 7, 13, 4, 9, 2].map(U24::new).into_iter().cycle().take(n).collect();
    let mut labels = tokens.clone();
    labels[..n - 3].fill(U24::new(U24::MAX));
    let model = source
        .load_model(
            device.clone(),
            ModelLoadOptions {
                mode: LoadMode::Training,
                activation_checkpointing: checkpoint,
                lora: Some(LoraConfig {
                    targets: Box::new([GEMMA.into()]),
                    rank: 16,
                    alpha: 32.,
                }),
                ..Default::default()
            },
        )
        .await?;
    let params = model.parameters()?;
    assert_eq!(params.len(), 2);
    let b = params.get(&format!("{GEMMA}.lora.b.weight"))?.variable().clone();
    let mut opt = AdamW::new(
        params,
        AdamWConfig::default(),
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    eprintln!(
        "Gemma checkpoint={checkpoint} tokens={n} pid={} (step 0 warms up)",
        std::process::id()
    );
    for step in 0..4 {
        device.synchronize().await?;
        let start = std::time::Instant::now();
        let logits = model.forward(&tokens, Logits::All).await?;
        let loss = causal_lm_loss(&logits, &labels).await?;
        let grads = backward(&loss, None, BackwardMode::Detached).await?;
        assert_eq!(opt.step(&grads).await?, 2);
        device.synchronize().await?;
        let seconds = start.elapsed().as_secs_f64();
        let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
        assert!(value.is_finite());
        eprintln!("step={step} seconds={seconds:.6} loss={value}");
    }
    let b = b.tensor().to_device(&Device::Cpu).await?;
    assert!(b.as_slice::<f32>()?.iter().all(|v| v.is_finite()) && b.as_slice::<f32>()?.iter().any(|v| *v != 0.));
    Ok(())
}

/// Every Linear projection in the decoder layers of the two-layer Qwen3.5 fixture: the
/// recurrent layer, the full-attention layer and both MLPs. The output head is not one of them.
const QWEN_PROJECTIONS: [&str; 15] = [
    "model.layers.0.linear_attn.in_proj_a",
    "model.layers.0.linear_attn.in_proj_b",
    "model.layers.0.linear_attn.in_proj_qkv",
    "model.layers.0.linear_attn.in_proj_z",
    "model.layers.0.linear_attn.out_proj",
    "model.layers.0.mlp.down_proj",
    "model.layers.0.mlp.gate_proj",
    "model.layers.0.mlp.up_proj",
    "model.layers.1.mlp.down_proj",
    "model.layers.1.mlp.gate_proj",
    "model.layers.1.mlp.up_proj",
    "model.layers.1.self_attn.k_proj",
    "model.layers.1.self_attn.o_proj",
    "model.layers.1.self_attn.q_proj",
    "model.layers.1.self_attn.v_proj",
];

fn selection(targets: &[&str]) -> LoraConfig {
    LoraConfig {
        targets: targets.iter().copied().map(Box::from).collect(),
        rank: 4,
        alpha: 8.,
    }
}

/// A host F32 matrix with a fixed nonzero pattern.
async fn factor(shape: [usize; 2], scale: f32) -> Result<clumsy_nn::Tensor> {
    let bytes = (0..shape[0] * shape[1])
        .flat_map(|index| (scale * ((index % 7) as f32 - 3.)).to_le_bytes())
        .collect::<Vec<_>>();
    from_le_bytes(&bytes, DType::F32, &shape, &Device::Cpu).await
}

/// Two AdamW steps on the trainable factors of `model`. Returns the logits afterwards.
async fn train(model: &AutoTransformerModel, device: &Device, tokens: &[U24]) -> Result<Vec<u8>> {
    let mut optimizer = AdamW::new(
        model.parameters()?,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    for _ in 0..2 {
        let logits = model.forward(tokens, Logits::All).await?;
        optimizer
            .step(&backward(&causal_lm_loss(&logits, tokens).await?, None, BackwardMode::Detached).await?)
            .await?;
    }
    to_le_bytes(&model.forward(tokens, Logits::All).await?).await
}

/// Train `targets` for two steps. Returns the adapted logits and host copies of the trained factors.
async fn trained_factors(
    load: &impl AsyncFn(ModelLoadOptions) -> Result<AutoTransformerModel>,
    device: &Device,
    targets: &[&str],
    tokens: &[U24],
) -> Result<(Vec<u8>, LoraFactors)> {
    let model = load(ModelLoadOptions {
        mode: LoadMode::Training,
        lora: Some(selection(targets)),
        ..Default::default()
    })
    .await?;
    let adapted = train(&model, device, tokens).await?;
    let store = model.training_state().unwrap();
    let mut factors = LoraFactors::new();
    for target in targets {
        let a = store.get(&format!("{target}.lora.a.weight"))?;
        let b = store.get(&format!("{target}.lora.b.weight"))?;
        factors.insert(*target, &a, &b).await?;
    }
    Ok((adapted, factors))
}

// A prefill emits the first token, capture the second and replays the rest.
async fn generate(model: AutoTransformerModel, prompt: &[U24]) -> Result<(Vec<U24>, ReplayStats)> {
    let mut generator = model
        .without_eos_stops()
        .into_generator(NonZeroUsize::new(16).unwrap())?;
    generator.submit(Submission::new(prompt.to_vec(), 6))?;
    let mut generated = Vec::new();
    while !generator.is_idle() {
        let step = generator.step().await?;
        assert!(step.failed.is_empty());
        generated.extend(step.tokens.into_iter().map(|token| token.token));
    }
    assert_eq!(generated.len(), 6);
    Ok((generated, generator.replay_stats()))
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn smollm3_q8_generation_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    let (config, bytes) = fixture(true).await?;
    let load = async || {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            inference_options(),
        )
        .await
    };
    let model = load().await?;
    let bundle = model.placement().resource_bundle()?;
    assert!(
        bundle
            .backings
            .iter()
            .flat_map(|b| &b.members)
            .any(|m| m.encoding.is_some())
    );
    let prompt = [1, 7].map(U24::new);
    let (tokens, stats) = generate(model, &prompt).await?;
    let (eager, disabled) = generate(load().await?.without_native_replay(), &prompt).await?;
    assert_eq!(disabled, ReplayStats::default());
    assert_eq!(stats.replays > 0, !matches!(device, Device::Cpu), "{stats:?}");
    assert_eq!(tokens, eager);
    println!("SmolLM3 Q8_0: {tokens:?}, {stats:?}");
    Ok(())
}

/// Saved factors on an inference load: the uncached forward reproduces the trained model
/// bit for bit, cached decoding matches a training load that carries the same factors, and
/// generation emits the adapter's tokens with and without decode replay. `packed` is the
/// number of weights the base stores encoded, and `replays` says whether this base engages
/// decode replay on a native device.
///
/// On a native device run this target with `--test-threads=1`. With parallel test threads in
/// one process, decode-step capture fails intermittently on CUDA with
/// `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, with or without an adapter.
async fn frozen_adapter(
    (config, bytes): (TransformerConfig, Vec<u8>),
    targets: &[&str],
    packed: usize,
    replays: bool,
) -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let (adapted, factors) = trained_factors(&load, &device, targets, &tokens).await?;
    let serving = || ModelLoadOptions {
        lora: Some(selection(targets)),
        lora_factors: Some(factors.clone()),
        ..inference_options()
    };
    let mut base = load(inference_options()).await?;
    let mut frozen = load(serving()).await?;
    assert!(frozen.training_state().is_none() && frozen.parameters().is_err());
    assert_ne!(adapted, to_le_bytes(&base.forward(&tokens, Logits::All).await?).await?);
    assert_eq!(
        adapted,
        to_le_bytes(&frozen.forward(&tokens, Logits::All).await?).await?
    );

    // The factors are resident backing of the load, one member per factor, beside a base
    // that keeps its stored encoding.
    let bundle = frozen.placement().resource_bundle()?;
    let encoded = bundle.backings.iter().flat_map(|backing| &backing.members);
    assert_eq!(encoded.filter(|member| member.encoding.is_some()).count(), packed);
    let backing = bundle
        .backings
        .iter()
        .find(|backing| backing.name.starts_with("adapter/"))
        .expect("adapter backing");
    assert_eq!(backing.members.len(), 2 * targets.len());
    assert_eq!(
        backing.bytes,
        backing.members.iter().map(|member| member.payload_bytes).sum::<u64>()
    );

    // A training load that starts from the same factors is the reference for cached decoding.
    let mut resumed = load(ModelLoadOptions {
        mode: LoadMode::Training,
        ..serving()
    })
    .await?;
    assert_eq!(resumed.parameters()?.len(), 2 * targets.len());
    assert_eq!(
        adapted,
        to_le_bytes(&resumed.forward(&tokens, Logits::All).await?).await?
    );
    let prompt = [LaneInput {
        lane: 0,
        tokens: &tokens[..3],
    }];
    let cached = frozen.append(&prompt, Logits::All).await?;
    assert!(!cached.requires_grad());
    let cached = to_le_bytes(&cached).await?;
    assert_eq!(cached, to_le_bytes(&resumed.append(&prompt, Logits::All).await?).await?);
    assert_ne!(cached, to_le_bytes(&base.append(&prompt, Logits::All).await?).await?);
    for token in &tokens[3..] {
        let step = [LaneInput {
            lane: 0,
            tokens: std::slice::from_ref(token),
        }];
        let decoded = to_le_bytes(&frozen.append(&step, Logits::Last).await?).await?;
        assert_eq!(decoded, to_le_bytes(&resumed.append(&step, Logits::Last).await?).await?);
        assert_ne!(decoded, to_le_bytes(&base.append(&step, Logits::Last).await?).await?);
    }
    drop((base, frozen, resumed));

    let prompt = &tokens[..2];
    let (plain, plain_stats) = generate(load(inference_options()).await?, prompt).await?;
    let (replayed, stats) = generate(load(serving()).await?, prompt).await?;
    let (eager, eager_stats) = generate(load(serving()).await?.without_native_replay(), prompt).await?;
    // Replay must reproduce the eager tokens. The base model emits other tokens from the
    // third on, so the compared sequences are ones the adapter decides.
    assert_eq!(replayed, eager);
    assert_ne!(replayed[2..], plain[2..], "adapter {replayed:?}, base {plain:?}");
    assert_eq!(eager_stats, ReplayStats::default());
    assert_eq!(stats, plain_stats);
    let native = !matches!(device, Device::Cpu);
    assert_eq!(stats.replays > 0, replays && native, "{stats:?}");
    println!(
        "frozen adapter: {} targets, generated {replayed:?}, base {plain:?}, replay {stats:?}",
        targets.len()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_frozen_adapter_matches_trained_model() -> Result<()> {
    frozen_adapter(text_fixture("qwen3_5")?, &QWEN_PROJECTIONS, 0, true).await
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_q8_frozen_adapter_matches_trained_model() -> Result<()> {
    // Thirteen of the adapted projections sit on packed weights. The two MLP down
    // projections have rows of 48 values, which Q8_0's blocks of 32 cannot hold.
    let fixture = packed_fixture("qwen3_5", |name| {
        QWEN_PROJECTIONS
            .iter()
            .any(|scope| !scope.ends_with(".mlp.down_proj") && name.strip_suffix(".weight") == Some(scope))
    })
    .await?;
    frozen_adapter(fixture, &QWEN_PROJECTIONS, 13, false).await
}

/// The load the model server keeps: its disk KV identity separates the base from each
/// adapter, and every load from the plan applies the same factors.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_load_plan_carries_the_adapter() -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let plan = async |options: ModelLoadOptions| {
        PretrainedSource::resolve(
            fixtures::fixture("qwen3_5").to_string_lossy(),
            PretrainedOptions::default(),
        )
        .await?
        .model_load_plan(options)
        .await
    };
    // The attention projections of the fixture all map 32 features to 32.
    let adapter = async |scope: &str, rank: usize, scale: f32, alpha: f64| -> Result<ModelLoadOptions> {
        let mut factors = LoraFactors::new();
        factors
            .insert(
                scope,
                &factor([rank, 32], scale).await?,
                &factor([32, rank], scale).await?,
            )
            .await?;
        Ok(ModelLoadOptions {
            lora: Some(LoraConfig {
                targets: Box::new([scope.into()]),
                rank,
                alpha,
            }),
            lora_factors: Some(factors),
            ..inference_options()
        })
    };
    let base = plan(inference_options()).await?;
    let adapted = plan(adapter(QWEN, 4, 0.05, 8.).await?).await?;
    let identity = adapted.disk_cache_identity().await?;
    assert_ne!(identity, base.disk_cache_identity().await?);
    assert_eq!(
        identity,
        plan(adapter(QWEN, 4, 0.05, 8.).await?)
            .await?
            .disk_cache_identity()
            .await?
    );
    // Other values, another alpha, another rank and another target are other adapters.
    for other in [
        adapter(QWEN, 4, 0.06, 8.).await?,
        adapter(QWEN, 4, 0.05, 4.).await?,
        adapter(QWEN, 2, 0.05, 8.).await?,
        adapter("model.layers.1.self_attn.q_proj", 4, 0.05, 8.).await?,
    ] {
        assert_ne!(identity, plan(other).await?.disk_cache_identity().await?);
    }

    let plain = base.load(device.clone()).await?;
    let plain = to_le_bytes(&plain.forward(&tokens, Logits::All).await?).await?;
    let first = adapted.load(device.clone()).await?;
    let logits = to_le_bytes(&first.forward(&tokens, Logits::All).await?).await?;
    drop(first);
    assert_ne!(logits, plain);
    let again = adapted.load(device).await?;
    assert_eq!(logits, to_le_bytes(&again.forward(&tokens, Logits::All).await?).await?);
    Ok(())
}

/// A training load that receives saved factors continues the run that produced them.
async fn resumes((config, bytes): (TransformerConfig, Vec<u8>), target: &str) -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let (adapted, factors) = trained_factors(&load, &device, &[target], &tokens).await?;
    let resumed = load(ModelLoadOptions {
        lora_factors: Some(factors),
        ..lora_options(target)
    })
    .await?;
    assert_eq!(
        adapted,
        to_le_bytes(&resumed.forward(&tokens, Logits::All).await?).await?
    );
    // The saved values are the trainable parameters of the resumed load.
    assert_eq!(resumed.parameters()?.len(), 2);
    assert_ne!(adapted, train(&resumed, &device, &tokens).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn smollm3_training_resumes_from_saved_factors() -> Result<()> {
    resumes(fixture(false).await?, SMOL).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 text checkpoint"]
async fn gemma4_training_resumes_from_saved_factors() -> Result<()> {
    resumes(text_fixture("gemma4")?, GEMMA).await
}

#[clumsy_compute_macros::test]
async fn saved_factors_are_refused_by_name() -> Result<()> {
    let (config, bytes) = fixture(false).await?;
    const OTHER: &str = "model.layers.0.self_attn.q_proj";
    // SmolLM3's value projection maps 32 features to two heads of 8.
    let factors = async |scopes: &[&str], rank: usize, input: usize| -> Result<LoraFactors> {
        let mut factors = LoraFactors::new();
        for scope in scopes {
            factors
                .insert(
                    *scope,
                    &factor([rank, input], 0.01).await?,
                    &factor([16, rank], 0.01).await?,
                )
                .await?;
        }
        Ok(factors)
    };
    let inference = |lora: bool, factors: Option<LoraFactors>| ModelLoadOptions {
        lora: lora.then(|| selection(&[SMOL])),
        lora_factors: factors,
        ..inference_options()
    };
    let training = |factors| ModelLoadOptions {
        lora_factors: Some(factors),
        ..lora_options(SMOL)
    };
    for (options, refusal) in [
        (inference(true, None), "LoRA on an inference load needs saved factors"),
        (
            inference(false, Some(factors(&[SMOL], 4, 32).await?)),
            "saved LoRA factors need a LoRA selection",
        ),
        (
            training(factors(&[OTHER], 4, 32).await?),
            "no saved LoRA factors for target model.layers.0.self_attn.v_proj",
        ),
        (
            training(factors(&[SMOL, OTHER], 4, 32).await?),
            "saved LoRA factors for model.layers.0.self_attn.q_proj, which is not a LoRA target",
        ),
        (
            training(factors(&[SMOL], 2, 32).await?),
            "saved LoRA factors of model.layers.0.self_attn.v_proj have rank 2; the configuration selects 4",
        ),
        (
            training(factors(&[SMOL], 4, 16).await?),
            "a saved LoRA factor of model.layers.0.self_attn.v_proj has shape [4, 16]; the projection needs [4, 32]",
        ),
    ] {
        let error = AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            Device::Cpu,
            options,
        )
        .await
        .err()
        .expect(refusal);
        assert!(format!("{error:#}").contains(refusal), "{error:#}");
    }

    // A set of factors refuses values a load could not install.
    let mut set = factors(&[SMOL], 4, 32).await?;
    let a = factor([4, 32], 0.01).await?;
    for (scope, a, b, refusal) in [
        (
            SMOL,
            a.clone(),
            factor([16, 4], 0.01).await?,
            "duplicate LoRA factors for",
        ),
        (OTHER, a.clone(), factor([16, 2], 0.01).await?, "disagree on the rank"),
        (
            OTHER,
            a.to_dtype(DType::BF16).await?,
            factor([16, 4], 0.01).await?,
            "LoRA factor A of model.layers.0.self_attn.q_proj must be an F32 matrix",
        ),
    ] {
        let error = set.insert(scope, &a, &b).await.expect_err(refusal);
        assert!(format!("{error:#}").contains(refusal), "{error:#}");
    }
    assert_eq!(set.iter().count(), 1);
    Ok(())
}

/// An inference adapter must fit the constructed projections and use resident weights.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 and Gemma4 text checkpoints"]
async fn inference_adapters_are_refused_by_name() -> Result<()> {
    let adapter = async |scope: &str, input: usize| -> Result<ModelLoadOptions> {
        let mut factors = LoraFactors::new();
        factors
            .insert(scope, &factor([4, input], 0.01).await?, &factor([32, 4], 0.01).await?)
            .await?;
        Ok(ModelLoadOptions {
            lora: Some(selection(&[scope])),
            lora_factors: Some(factors),
            ..inference_options()
        })
    };
    for (family, options, refusal) in [
        (
            "qwen3_5",
            adapter(QWEN, 16).await?,
            "a saved LoRA factor of model.layers.1.self_attn.o_proj has shape [4, 16]; the projection needs [4, 32]",
        ),
        (
            "qwen3_5",
            adapter("model.visual.merger.linear_fc2", 32).await?,
            "LoRA target \"model.visual.merger.linear_fc2\" was not constructed as an adapter-capable projection",
        ),
        (
            "qwen3_5",
            ModelLoadOptions {
                weight_streaming: Some(WeightStreaming {
                    budget_bytes: 1 << 20,
                    slots: 2,
                    source: WeightSource::Disk,
                }),
                ..adapter(QWEN, 32).await?
            },
            "LoRA requires resident base weights",
        ),
        (
            "gemma4",
            adapter("model.embed_vision.embedding_projection", 32).await?,
            "LoRA target \"model.embed_vision.embedding_projection\" was not constructed as an adapter-capable projection",
        ),
    ] {
        let (config, bytes) = text_fixture(family)?;
        let error =
            AutoTransformerModel::from_archive(config, SourceArchive::from_bytes(&bytes)?, Device::Cpu, options)
                .await
                .err()
                .expect(refusal);
        assert!(format!("{error:#}").contains(refusal), "{error:#}");
    }
    let a = factor([4, 32], 0.01).await?;
    let b = factor([24, 4], 0.01).await?;
    let mut tensors = peft::factors(GEMMA, &a, &b, DType::F32).await?;
    tensors.extend(peft::factors("model.layers.0.self_attn.nope", &a, &b, DType::F32).await?);
    let directory = peft::directory(scratch_root(), &peft::config(4, 8., serde_json::json!({})), &tensors).await?;
    let (config, bytes) = text_fixture("gemma4")?;
    let error = AutoTransformerModel::from_archive(
        config,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        ModelLoadOptions {
            adapter: Some(resolve(&directory).await?),
            ..inference_options()
        },
    )
    .await
    .err()
    .expect("a valid decoder projection cannot mask an unknown one");
    assert!(
        format!("{error:#}").contains("LoRA target \"model.layers.0.self_attn.nope\""),
        "{error:#}"
    );
    Ok(())
}

/// The tensors of a PEFT adapter holding `factors`, with every scope renamed by `module`
/// to the HF module path the adapter would carry.
async fn peft_tensors(
    factors: &LoraFactors,
    module: impl Fn(&str) -> String,
    dtype: DType,
) -> Result<Vec<(String, clumsy_nn::Tensor)>> {
    let mut tensors = Vec::new();
    for (scope, a, b) in factors.iter() {
        tensors.extend(peft::factors(&module(scope), a, b, dtype).await?);
    }
    Ok(tensors)
}

fn scratch_root() -> &'static std::path::Path {
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
}

async fn resolve(directory: &peft::Directory) -> Result<AdapterSource> {
    AdapterSource::resolve(directory.path(), PretrainedOptions::default()).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_exported_attention_and_mlp_match_training() -> Result<()> {
    let device = Device::from_env()?;
    let (config, bytes) = text_fixture("qwen3_5")?;
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    check_qwen_export(&load, &device, "qwen-safetensors-export").await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GGUF_REFERENCE to the seeded Qwen Q8_0 fixture"]
async fn qwen35_gguf_exported_attention_and_mlp_match_training() -> Result<()> {
    let device = Device::from_env()?;
    let path = std::path::PathBuf::from(std::env::var("CLUMSY_GGUF_REFERENCE")?).join("Q8_0.gguf");
    let load = async |options| {
        PretrainedSource::resolve(path.to_string_lossy(), Default::default())
            .await?
            .load_model(device.clone(), options)
            .await
    };
    check_qwen_export(&load, &device, "qwen-gguf-export").await
}

async fn check_qwen_export(
    load: &impl AsyncFn(ModelLoadOptions) -> Result<AutoTransformerModel>,
    device: &Device,
    scratch_name: &str,
) -> Result<()> {
    use clumsy_transformer::qwen::qwen3_5::peft::{
        HfTextTower,
        save,
    };
    let targets: Vec<_> = QWEN_PROJECTIONS
        .into_iter()
        .filter(|s| !s.contains(".linear_attn."))
        .collect();
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let training = load(ModelLoadOptions {
        mode: LoadMode::Training,
        lora: Some(selection(&targets)),
        ..Default::default()
    })
    .await?;
    let trained = train(&training, device, &tokens).await?;
    let bare = load(inference_options()).await?.forward(&tokens, Logits::All).await?;
    assert_ne!(trained, to_le_bytes(&bare).await?);
    for (tower, prefix) in [
        (HfTextTower::CausalLm, "model.layers."),
        (HfTextTower::ConditionalGeneration, "model.language_model.layers."),
    ] {
        let directory = peft::Directory(scratch(scratch_name));
        save(&training, &directory.0, "tiny-qwen", tower).await?;
        let adapter = resolve(&directory).await?;
        let expected: Vec<_> = targets
            .iter()
            .map(|s| s.replacen("model.layers.", prefix, 1).into_boxed_str())
            .collect();
        assert_eq!(adapter.file().modules(), expected);
        assert_eq!((adapter.file().rank(), adapter.file().alpha()), (4, 8.));
        let frozen = load(ModelLoadOptions {
            adapter: Some(adapter),
            ..inference_options()
        })
        .await?;
        assert_eq!(
            trained,
            to_le_bytes(&frozen.forward(&tokens, Logits::All).await?).await?
        );
    }
    Ok(())
}

/// A PEFT directory on an inference load reproduces the model that trained its factors,
/// whichever of the four HF decoder paths the adapter was saved under.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_peft_adapter_matches_trained_model() -> Result<()> {
    let device = Device::from_env()?;
    let (config, bytes) = text_fixture("qwen3_5")?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let (adapted, factors) = trained_factors(&load, &device, &QWEN_PROJECTIONS, &tokens).await?;
    let logits = async |options: ModelLoadOptions| -> Result<Vec<u8>> {
        let model = load(options).await?;
        assert!(model.training_state().is_none());
        to_le_bytes(&model.forward(&tokens, Logits::All).await?).await
    };
    let serving = |adapter: AdapterSource| ModelLoadOptions {
        adapter: Some(adapter),
        ..inference_options()
    };
    // The fixture is a text-only checkpoint, whose decoder scopes start with `model.layers`.
    // An adapter names the decoder as the HF model it was trained on does: the text model
    // or the multimodal one, under a task head's `model` or bare.
    let standalone = |scope: &str| scope.to_owned();
    let multimodal = |scope: &str| scope.replacen("model.layers.", "model.language_model.layers.", 1);
    let bare_text = |scope: &str| scope.replacen("model.layers.", "layers.", 1);
    let bare_multimodal = |scope: &str| scope.replacen("model.layers.", "language_model.layers.", 1);
    for module in [
        &standalone as &dyn Fn(&str) -> String,
        &multimodal,
        &bare_text,
        &bare_multimodal,
    ] {
        let directory = peft::directory(
            scratch_root(),
            &peft::config(4, 8., serde_json::json!({})),
            &peft_tensors(&factors, module, DType::F32).await?,
        )
        .await?;
        let adapter = resolve(&directory).await?;
        assert_eq!((adapter.file().rank(), adapter.file().alpha()), (4, 8.));
        assert_eq!(adapter.file().modules().len(), QWEN_PROJECTIONS.len());
        assert_eq!(adapter.resolved_revision(), None);
        assert_eq!(adapted, logits(serving(adapter)).await?);
        // The factor file names the adapter as well as its directory does.
        let file = directory.0.join("adapter_model.safetensors");
        let adapter = AdapterSource::resolve(file.to_string_lossy(), PretrainedOptions::default()).await?;
        assert_eq!(adapted, logits(serving(adapter)).await?);
    }

    // rsLoRA scales by alpha / sqrt(r): alpha 4 at rank 4 is the scale the factors were trained with.
    let rslora = peft::directory(
        scratch_root(),
        &peft::config(4, 4., serde_json::json!({"use_rslora": true})),
        &peft_tensors(&factors, standalone, DType::F32).await?,
    )
    .await?;
    let adapter = resolve(&rslora).await?;
    assert_eq!(adapter.file().alpha(), 8.);
    assert_eq!(adapted, logits(serving(adapter)).await?);

    // A training load starts from the adapter's values.
    let resumed = load(ModelLoadOptions {
        mode: LoadMode::Training,
        adapter: Some(resolve(&rslora).await?),
        ..Default::default()
    })
    .await?;
    assert_eq!(resumed.parameters()?.len(), 2 * QWEN_PROJECTIONS.len());
    assert_eq!(
        adapted,
        to_le_bytes(&resumed.forward(&tokens, Logits::All).await?).await?
    );
    Ok(())
}

/// Half-precision factors are widened without rounding: the load equals one given the same
/// values as F32 factors.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_half_precision_peft_adapter_is_widened_exactly() -> Result<()> {
    let device = Device::from_env()?;
    let (config, bytes) = text_fixture("qwen3_5")?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    // Multiples of 1/64 up to 3/64 are exact in F16 and BF16.
    let (a, b) = (factor([4, 32], 1. / 64.).await?, factor([32, 4], 1. / 64.).await?);
    let mut factors = LoraFactors::new();
    factors.insert(QWEN, &a, &b).await?;
    let logits = async |options: ModelLoadOptions| -> Result<Vec<u8>> {
        to_le_bytes(
            &AutoTransformerModel::from_archive(
                config.clone(),
                SourceArchive::from_bytes(&bytes)?,
                device.clone(),
                options,
            )
            .await?
            .forward(&tokens, Logits::All)
            .await?,
        )
        .await
    };
    let expected = logits(ModelLoadOptions {
        lora: Some(selection(&[QWEN])),
        lora_factors: Some(factors.clone()),
        ..inference_options()
    })
    .await?;
    assert_ne!(expected, logits(inference_options()).await?);
    for dtype in [DType::BF16, DType::F16] {
        let tensors = peft_tensors(&factors, str::to_owned, dtype).await?;
        for (name, stored) in &tensors {
            assert_eq!(stored.dtype(), dtype);
            let source = if name.ends_with("lora_A.weight") { &a } else { &b };
            assert_eq!(
                to_le_bytes(&stored.to_dtype(DType::F32).await?).await?,
                to_le_bytes(source).await?,
                "{name} is not exact in {dtype:?}"
            );
        }
        let directory = peft::directory(scratch_root(), &peft::config(4, 8., serde_json::json!({})), &tensors).await?;
        let adapted = logits(ModelLoadOptions {
            adapter: Some(resolve(&directory).await?),
            ..inference_options()
        })
        .await?;
        assert_eq!(expected, adapted, "{dtype:?}");
    }
    Ok(())
}

/// The load the model server keeps, given an adapter source: the disk KV identity separates
/// the base from each adapter, and every load from the plan reads the same factors again.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 text checkpoint"]
async fn qwen35_load_plan_reads_the_peft_adapter() -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let plan = async |adapter: Option<&peft::Directory>| {
        let adapter = match adapter {
            Some(directory) => Some(resolve(directory).await?),
            None => None,
        };
        PretrainedSource::resolve(
            fixtures::fixture("qwen3_5").to_string_lossy(),
            PretrainedOptions::default(),
        )
        .await?
        .model_load_plan(ModelLoadOptions {
            adapter,
            ..inference_options()
        })
        .await
    };
    let mut factors = LoraFactors::new();
    factors
        .insert(QWEN, &factor([4, 32], 0.05).await?, &factor([32, 4], 0.05).await?)
        .await?;
    let tensors = peft_tensors(&factors, str::to_owned, DType::F32).await?;
    let directory = peft::directory(scratch_root(), &peft::config(4, 8., serde_json::json!({})), &tensors).await?;
    let base = plan(None).await?;
    let adapted = plan(Some(&directory)).await?;
    let identity = adapted.disk_cache_identity().await?;
    assert_ne!(identity, base.disk_cache_identity().await?);
    assert_eq!(identity, plan(Some(&directory)).await?.disk_cache_identity().await?);
    // The same factor bytes in another file are another adapter.
    let copied = peft::directory(scratch_root(), &peft::config(4, 8., serde_json::json!({})), &tensors).await?;
    assert_ne!(identity, plan(Some(&copied)).await?.disk_cache_identity().await?);
    // So is the same factor file under another alpha: only the configuration changes here.
    std::fs::write(
        directory.0.join("adapter_config.json"),
        serde_json::to_vec_pretty(&peft::config(4, 16., serde_json::json!({})))?,
    )?;
    assert_ne!(identity, plan(Some(&directory)).await?.disk_cache_identity().await?);

    let direct = PretrainedSource::resolve(
        fixtures::fixture("qwen3_5").to_string_lossy(),
        PretrainedOptions::default(),
    )
    .await?
    .load_model(
        device.clone(),
        ModelLoadOptions {
            lora: Some(selection(&[QWEN])),
            lora_factors: Some(factors),
            ..inference_options()
        },
    )
    .await?;
    let expected = to_le_bytes(&direct.forward(&tokens, Logits::All).await?).await?;
    drop(direct);
    let plain = base.load(device.clone()).await?;
    assert_ne!(
        expected,
        to_le_bytes(&plain.forward(&tokens, Logits::All).await?).await?
    );
    drop(plain);
    for _ in 0..2 {
        let model = adapted.load(device.clone()).await?;
        assert_eq!(
            expected,
            to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?
        );
    }

    // A factor file that changed after the plan resolved it is refused, not read.
    std::io::Write::write_all(
        &mut std::fs::OpenOptions::new()
            .append(true)
            .open(directory.0.join("adapter_model.safetensors"))?,
        &[0],
    )?;
    let error = adapted.load(device).await.err().expect("a changed factor file");
    assert!(
        format!("{error:#}").contains("the adapter file changed after it was resolved"),
        "{error:#}"
    );
    Ok(())
}

/// A training load continues from a PEFT directory whose module paths are the model's
/// projection scopes, which is what a model without its own naming expects.
async fn resumes_from_peft((config, bytes): (TransformerConfig, Vec<u8>), target: &str) -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let (adapted, factors) = trained_factors(&load, &device, &[target], &tokens).await?;
    let directory = peft::directory(
        scratch_root(),
        &peft::config(4, 8., serde_json::json!({})),
        &peft_tensors(&factors, str::to_owned, DType::F32).await?,
    )
    .await?;
    let resumed = load(ModelLoadOptions {
        mode: LoadMode::Training,
        adapter: Some(resolve(&directory).await?),
        ..Default::default()
    })
    .await?;
    assert_eq!(resumed.parameters()?.len(), 2);
    assert_eq!(
        adapted,
        to_le_bytes(&resumed.forward(&tokens, Logits::All).await?).await?
    );
    assert_ne!(adapted, train(&resumed, &device, &tokens).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn smollm3_training_resumes_from_a_peft_adapter() -> Result<()> {
    resumes_from_peft(fixture(false).await?, SMOL).await
}

async fn peft_inference(
    (config, bytes): (TransformerConfig, Vec<u8>),
    targets: &[&str],
    file_names: &[fn(&str) -> String],
) -> Result<()> {
    let device = Device::from_env()?;
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let load = async |options| {
        AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            device.clone(),
            options,
        )
        .await
    };
    let (adapted, factors) = trained_factors(&load, &device, targets, &tokens).await?;
    let base = load(inference_options()).await?;
    assert_ne!(to_le_bytes(&base.forward(&tokens, Logits::All).await?).await?, adapted);

    let mut resumed = load(ModelLoadOptions {
        mode: LoadMode::Training,
        lora: Some(selection(targets)),
        lora_factors: Some(factors.clone()),
        ..inference_options()
    })
    .await?;
    let steps = [&tokens[..5], &tokens[5..]].map(|tokens| [LaneInput { lane: 0, tokens }]);
    let mut cached = Vec::new();
    for step in &steps {
        cached.push(to_le_bytes(&resumed.append(step, Logits::All).await?).await?);
    }
    for &module in file_names {
        let directory = peft::directory(
            scratch_root(),
            &peft::config(4, 8., serde_json::json!({})),
            &peft_tensors(&factors, module, DType::F32).await?,
        )
        .await?;
        let mut frozen = load(ModelLoadOptions {
            adapter: Some(resolve(&directory).await?),
            ..inference_options()
        })
        .await?;
        assert!(frozen.training_state().is_none() && frozen.parameters().is_err());
        assert_eq!(
            to_le_bytes(&frozen.forward(&tokens, Logits::All).await?).await?,
            adapted
        );
        for (step, expected) in steps.iter().zip(&cached) {
            assert_eq!(&to_le_bytes(&frozen.append(step, Logits::All).await?).await?, expected);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn smollm3_peft_inference_matches_training() -> Result<()> {
    peft_inference(
        fixture(false).await?,
        &[SMOL, "model.layers.0.mlp.down_proj"],
        &[str::to_owned],
    )
    .await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn smollm3_q8_peft_inference_matches_training() -> Result<()> {
    peft_inference(
        fixture(true).await?,
        &[SMOL, "model.layers.0.mlp.down_proj"],
        &[str::to_owned],
    )
    .await
}

const GEMMA_WRAPPED: &str = "model.language_model.layers.0.self_attn.o_proj";
// Both files hold the same factors; only the name saved by the PEFT task head differs.
const GEMMA_FILES: &[fn(&str) -> String] = &[|_| GEMMA.to_owned(), |_| GEMMA_WRAPPED.to_owned()];

#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 standalone and wrapped text checkpoints"]
async fn gemma4_text_peft_matches_training() -> Result<()> {
    peft_inference(text_fixture("gemma4")?, &[GEMMA], GEMMA_FILES).await?;
    peft_inference(text_fixture("gemma4-image-smoke")?, &[GEMMA_WRAPPED], GEMMA_FILES).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 text checkpoint"]
async fn gemma4_q8_text_peft_matches_training() -> Result<()> {
    peft_inference(packed_text_fixture("gemma4").await?, &[GEMMA], GEMMA_FILES).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated Gemma4 text checkpoint"]
async fn gemma4_training_resumes_from_a_peft_adapter() -> Result<()> {
    resumes_from_peft(text_fixture("gemma4")?, GEMMA).await
}

/// What is refused when an adapter is resolved, before any base model is involved, and what
/// the receiving model refuses when it loads.
#[clumsy_compute_macros::test]
async fn peft_adapters_are_refused_by_name() -> Result<()> {
    let (a, b) = (factor([4, 32], 0.01).await?, factor([16, 4], 0.01).await?);
    let pair = async |module: &str| peft::factors(module, &a, &b, DType::F32).await;
    let plain = peft::config(4, 8., serde_json::json!({}));
    let named =
        |suffix: &str, tensor: &clumsy_nn::Tensor| (format!("base_model.model.{SMOL}.{suffix}"), tensor.clone());

    let mut with_magnitude = pair(SMOL).await?;
    with_magnitude.push(named("lora_magnitude_vector", &factor([1, 16], 0.01).await?));
    let embedding = vec![named("lora_embedding_A", &a), named("lora_embedding_B", &b)];
    let half = vec![named("lora_A.weight", &a)];
    let wide = vec![
        named("lora_A.weight", &a.to_dtype(DType::F64).await?),
        named("lora_B.weight", &b),
    ];
    let convolution = vec![
        named("lora_A.weight", &a.reshape(&[4, 32, 1, 1])?),
        named("lora_B.weight", &b.reshape(&[16, 4, 1, 1])?),
    ];
    for (config, tensors, refusal) in [
        (
            peft::config(4, 8., serde_json::json!({"use_dora": true})),
            pair(SMOL).await?,
            "adapter_config.json sets use_dora = true",
        ),
        (
            peft::config(4, 8., serde_json::json!({"init_lora_weights": "pissa"})),
            pair(SMOL).await?,
            "init_lora_weights = \"pissa\", which rewrites the base weights",
        ),
        (
            peft::config(4, 8., serde_json::json!({"modules_to_save": ["lm_head"]})),
            pair(SMOL).await?,
            "adapter_config.json sets modules_to_save",
        ),
        (
            peft::config(4, 8., serde_json::json!({"peft_type": "IA3"})),
            pair(SMOL).await?,
            "peft_type is \"IA3\"; only LORA adapters are read",
        ),
        (
            plain.clone(),
            with_magnitude,
            "lora_magnitude_vector is not a LoRA factor of a Linear module",
        ),
        (
            plain.clone(),
            embedding,
            "lora_embedding_A is not a LoRA factor of a Linear module",
        ),
        (
            plain.clone(),
            half,
            "adapter module model.layers.0.self_attn.v_proj needs both lora_A and lora_B",
        ),
        (
            peft::config(8, 8., serde_json::json!({})),
            pair(SMOL).await?,
            "adapter_config.json sets r = 8, and per-module ranks are not read",
        ),
        (plain.clone(), wide, "lora_A.weight is stored as F64"),
        (
            plain.clone(),
            convolution,
            "has shape [4, 32, 1, 1]; only the matrix factors of Linear modules are read",
        ),
    ] {
        let directory = peft::directory(scratch_root(), &config, &tensors).await?;
        let error = resolve(&directory).await.expect_err(refusal);
        assert!(format!("{error:#}").contains(refusal), "{error:#}");
    }

    // The configuration and the safetensors file are both required.
    let directory = peft::directory(scratch_root(), &plain, &pair(SMOL).await?).await?;
    let weights = directory.0.join("adapter_model.safetensors");
    std::fs::rename(directory.0.join("adapter_config.json"), directory.0.join("kept.json"))?;
    for source in [directory.path(), weights.to_string_lossy().into_owned()] {
        let error = AdapterSource::resolve(source, PretrainedOptions::default())
            .await
            .expect_err("no configuration");
        assert!(
            format!("{error:#}").contains("a PEFT adapter needs its adapter_config.json beside the factors"),
            "{error:#}"
        );
    }
    std::fs::rename(directory.0.join("kept.json"), directory.0.join("adapter_config.json"))?;
    let pickle = directory.0.join("adapter_model.bin");
    std::fs::rename(&weights, &pickle)?;
    for (source, refusal) in [
        (directory.path(), "adapter_model.safetensors is missing"),
        (
            pickle.to_string_lossy().into_owned(),
            "adapter_model.bin is not a .safetensors file",
        ),
    ] {
        let error = AdapterSource::resolve(source, PretrainedOptions::default())
            .await
            .expect_err("pickle only");
        let error = format!("{error:#}");
        assert!(
            error.contains(refusal) && error.contains("a pickled adapter_model.bin is not read"),
            "{error}"
        );
    }
    std::fs::rename(&pickle, &weights)?;
    // A directory takes a subfolder like a model source does.
    let nested = AdapterSource::resolve(
        scratch_root().to_string_lossy(),
        PretrainedOptions {
            subfolder: Some(directory.0.file_name().unwrap().to_string_lossy().into()),
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(nested.file().modules(), [Box::<str>::from(SMOL)]);
    // Without the Hub client, a repository ID says what it needs.
    #[cfg(not(feature = "hf-hub"))]
    {
        let error = AdapterSource::resolve("someone/adapter", PretrainedOptions::default())
            .await
            .expect_err("no Hub client");
        assert!(
            format!("{error:#}").contains("Hub adapter IDs require the hf-hub feature"),
            "{error:#}"
        );
    }
    let error = AdapterSource::resolve("./no-such-adapter", PretrainedOptions::default())
        .await
        .expect_err("missing path");
    assert!(
        format!("{error:#}").contains("local adapter path does not exist: ./no-such-adapter"),
        "{error:#}"
    );

    // What resolves is still the receiving model's to refuse.
    let (config, bytes) = fixture(false).await?;
    let fitting = peft::directory(scratch_root(), &plain, &pair(SMOL).await?).await?;
    let mut mixed = pair(SMOL).await?;
    mixed.extend(pair("model.layers.0.self_attn.nope").await?);
    let unknown = peft::directory(scratch_root(), &plain, &mixed).await?;
    let narrow = peft::directory(
        scratch_root(),
        &plain,
        &peft::factors(SMOL, &factor([4, 16], 0.01).await?, &b, DType::F32).await?,
    )
    .await?;
    let training = async |directory: &peft::Directory| -> Result<ModelLoadOptions> {
        Ok(ModelLoadOptions {
            mode: LoadMode::Training,
            adapter: Some(resolve(directory).await?),
            ..Default::default()
        })
    };
    for (options, refusal) in [
        (
            training(&unknown).await?,
            "LoRA target \"model.layers.0.self_attn.nope\" was not constructed as an adapter-capable projection",
        ),
        (
            training(&narrow).await?,
            "a saved LoRA factor of model.layers.0.self_attn.v_proj has shape [4, 16]; the projection needs [4, 32]",
        ),
        (
            ModelLoadOptions {
                adapter: Some(resolve(&unknown).await?),
                ..inference_options()
            },
            "LoRA target \"model.layers.0.self_attn.nope\" was not constructed as an adapter-capable projection",
        ),
        (
            ModelLoadOptions {
                lora: Some(selection(&[SMOL])),
                ..training(&fitting).await?
            },
            "set either the adapter or lora",
        ),
    ] {
        let error = AutoTransformerModel::from_archive(
            config.clone(),
            SourceArchive::from_bytes(&bytes)?,
            Device::Cpu,
            options,
        )
        .await
        .err()
        .expect(refusal);
        assert!(format!("{error:#}").contains(refusal), "{error:#}");
    }
    Ok(())
}
