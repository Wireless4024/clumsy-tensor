//! A single labeled still image through Qwen3.5's shared training-sample API.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::TransformerModel;
#[path = "support/peft.rs"]
mod peft;
use anyhow::{
    Context,
    Result,
    anyhow,
    ensure,
};
use clumsy_data_loader::Dataset;
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
    LoadMode,
    LoraFactors,
    SourceArchive,
    VarBuilder,
    VarStore,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    PreparedLaneInput,
    U24,
    image::{
        ImageRequestLimits,
        RgbImage,
    },
    training::{
        CausalLmPreparer,
        PreparationConfig,
        TrainingExample,
        Truncation,
    },
};
use std::{
    collections::BTreeSet,
    path::PathBuf,
};
use tokenizers::Tokenizer;
#[path = "support/numerics.rs"]
mod numerics;
#[path = "support/paired_image.rs"]
mod paired_image;
#[path = "support/replay.rs"]
mod replay;

#[derive(serde::Deserialize)]
struct Sample {
    prompt: String,
    answer: String,
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 still-image checkpoint"]
async fn qwen35_visual_merger_adapter_reaches_image_logits() -> Result<()> {
    const TARGET: &str = "model.visual.merger.linear_fc2";
    let device = Device::from_env()?;
    let model = AutoTransformerModel::load_with_options(
        PathBuf::from(std::env::var("CLUMSY_QWEN_IMAGE_FIXTURE")?).join("qwen"),
        device.clone(),
        ModelLoadOptions {
            mode: LoadMode::Training,
            images: Some(Default::default()),
            lora: Some(clumsy_nn::LoraConfig {
                targets: Box::new([TARGET.into()]),
                rank: 2,
                alpha: 4.,
            }),
            ..Default::default()
        },
    )
    .await?;
    let owner = model.image_input().context("missing visual component")?;
    let mut tokens = vec![U24::new(1)];
    tokens.extend(owner.placeholder_tokens());
    tokens.extend([U24::new(7), U24::new(9)]);
    let image = RgbImage::new([24, 24], (0..24 * 24 * 3).map(|i| i as u8).collect())?;
    let limits = ImageRequestLimits {
        max_images: 1,
        max_patch_rows: 256,
        max_context_tokens: model.config().max_seq_len(),
        max_output_bytes: 2 << 20,
    };
    let plan = owner.plan(tokens, &[image.size()], limits)?;
    let forward = async || {
        let features = owner.encode(&plan, std::slice::from_ref(&image)).await?;
        model
            .forward_prepared(&owner.prepare(plan.clone(), &features)?, Logits::All)
            .await
    };
    let before = forward().await?;
    let grads = backward(
        &clumsy_transformer::causal_lm_loss(&before, plan.tokens()).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    let params = model.parameters()?;
    assert_eq!(params.len(), 2);
    let b = params.get(&format!("{TARGET}.lora.b.weight"))?.variable().tensor();
    let grad = grads
        .get(b)?
        .context("visual merger B gradient")?
        .to_device(&Device::Cpu)
        .await?;
    let values = grad.as_slice::<f32>()?;
    assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|v| *v != 0.));
    let mut opt = clumsy_nn::AdamW::new(
        params,
        clumsy_nn::AdamWConfig {
            learning_rate: 0.1,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device),
    )
    .await?;
    assert_eq!(opt.step(&grads).await?, 2);
    assert_ne!(to_le_bytes(&before).await?, to_le_bytes(&forward().await?).await?);
    Ok(())
}

/// Image rows are decoder rows: replaying the decoder blocks reproduces eager adapter
/// training for adapters in both mixer kinds and for one upstream of every replayed block.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 still-image checkpoint"]
async fn qwen35_image_block_replay_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    let checkpoint = PathBuf::from(std::env::var("CLUMSY_QWEN_IMAGE_FIXTURE")?).join("qwen");
    let image = RgbImage::new([24, 24], (0..24 * 24 * 3).map(|i| i as u8).collect())?;
    let run = async |replayed| -> Result<Vec<Vec<u8>>> {
        let model = AutoTransformerModel::load_with_options(
            &checkpoint,
            device.clone(),
            ModelLoadOptions {
                mode: LoadMode::Training,
                images: Some(Default::default()),
                activation_checkpointing: replayed,
                lora: Some(clumsy_nn::LoraConfig {
                    targets: [
                        "model.visual.merger.linear_fc2",
                        "model.language_model.layers.0.linear_attn.out_proj",
                        "model.language_model.layers.1.self_attn.o_proj",
                    ]
                    .map(Box::<str>::from)
                    .into(),
                    rank: 4,
                    alpha: 8.,
                }),
                ..Default::default()
            },
        )
        .await?;
        let owner = model.image_input().context("missing visual component")?;
        let mut tokens = vec![U24::new(1)];
        tokens.extend(owner.placeholder_tokens());
        tokens.extend([7, 9, 13].map(U24::new));
        let plan = owner.plan(
            tokens,
            &[image.size()],
            ImageRequestLimits {
                max_images: 1,
                max_patch_rows: 256,
                max_context_tokens: model.config().max_seq_len(),
                max_output_bytes: 2 << 20,
            },
        )?;
        // Only the text after the image is supervised.
        let mut labels = plan.tokens().to_vec();
        let text = labels.len() - 3;
        labels[..text].fill(U24::new(U24::MAX));
        replay::trajectory(model.parameters()?, &device, async || {
            let features = owner.encode(&plan, std::slice::from_ref(&image)).await?;
            let logits = model
                .forward_prepared(&owner.prepare(plan.clone(), &features)?, Logits::All)
                .await?;
            let loss = clumsy_transformer::causal_lm_loss(&logits, &labels).await?;
            Ok((logits, loss))
        })
        .await
    };
    replay::same(&run(false).await?, &run(true).await?)
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 still-image checkpoint"]
async fn qwen35_visual_qat_reloads_answer_logits() -> Result<()> {
    let checkpoint = PathBuf::from(std::env::var("CLUMSY_QWEN_IMAGE_FIXTURE")?).join("qwen");
    let image = RgbImage::new([24, 24], (0..24 * 24 * 3).map(|i| i as u8).collect())?;
    paired_image::qat_round_trip(&checkpoint, "model.visual.merger.linear_fc2", &image, 1, &[7, 9, 13]).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 still-image checkpoint"]
async fn qwen35_paired_training_rejects_prepacked_merger() -> Result<()> {
    use clumsy_transformer::image::{
        ImageAssets,
        ImageLoadOptions,
    };
    use safetensors::{
        Dtype,
        SafeTensors,
        tensor::TensorView,
    };
    const MODULE: &str = "model.visual.merger.linear_fc1";
    let checkpoint = PathBuf::from(std::env::var("CLUMSY_QWEN_IMAGE_FIXTURE")?).join("qwen");
    let config = clumsy_transformer::qwen::qwen3_5::Config::from_json(serde_json::from_slice(&std::fs::read(
        checkpoint.join("config.json"),
    )?)?)?;
    let assets = ImageAssets::new(std::fs::read_to_string(checkpoint.join("preprocessor_config.json"))?)?;

    // A caller can pair the archive before passing it in with the concrete model
    // config. Keep the whole checkpoint valid and replace just this Linear.
    let bytes = std::fs::read(checkpoint.join("model.safetensors"))?;
    let file = SafeTensors::deserialize(&bytes)?;
    let name = format!("{MODULE}.weight");
    let [rows, cols] = <[usize; 2]>::try_from(file.tensor(&name)?.shape())?;
    let codes = vec![0; rows * cols];
    let scales = vec![127; rows * (cols / 32)];
    let mut tensors: std::collections::BTreeMap<_, _> = file.tensors().into_iter().collect();
    tensors.insert(name.clone(), TensorView::new(Dtype::F8_E4M3, vec![rows, cols], &codes)?);
    tensors.insert(
        format!("{MODULE}.weight_scale"),
        TensorView::new(Dtype::U8, vec![rows, cols / 32], &scales)?,
    );
    let bytes = safetensors::serialize(tensors, None)?;
    let fp8 = clumsy_nn::HfFp8Config::from_model_json(&serde_json::json!({"quantization_config": {
        "quant_method": "compressed-tensors", "format": "mxfp8-quantized", "quantization_status": "compressed",
        "config_groups": {"vision": {"targets": [MODULE], "weights": {
            "num_bits": 8, "type": "float", "symmetric": true, "group_size": 32, "strategy": "group", "dynamic": false
        }}}
    }}))?
    .context("missing MXFP8 config")?;
    let result = AutoTransformerModel::from_archive(
        config.into(),
        SourceArchive::from_bytes(&bytes)?.with_hf_fp8(&fp8)?,
        Device::from_env()?,
        ModelLoadOptions {
            mode: LoadMode::Training,
            images: Some(ImageLoadOptions { assets: Some(assets) }),
            ..Default::default()
        },
    )
    .await;
    let err = result.err().context("paired training admitted a packed merger")?;
    ensure!(
        format!("{err:#}").contains(&format!("paired training requires dense weights; {name} is encoded")),
        "{err:#}"
    );
    Ok(())
}

/// Saved factors on an inference load with the image tower: a merger adapter and decoder
/// adapters in both mixer kinds reproduce the trained model's image logits, and the cached
/// prefill of the prepared prompt matches a training load that carries the same factors.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 still-image checkpoint"]
async fn qwen35_frozen_adapter_matches_trained_image_logits() -> Result<()> {
    let device = Device::from_env()?;
    let checkpoint = PathBuf::from(std::env::var("CLUMSY_QWEN_IMAGE_FIXTURE")?).join("qwen");
    let image = RgbImage::new([24, 24], (0..24 * 24 * 3).map(|i| i as u8).collect())?;
    let lora = clumsy_nn::LoraConfig {
        targets: [
            "model.visual.merger.linear_fc2",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.1.self_attn.o_proj",
        ]
        .map(Box::<str>::from)
        .into(),
        rank: 4,
        alpha: 8.,
    };
    let load = async |options| AutoTransformerModel::load_with_options(&checkpoint, device.clone(), options).await;
    let prepare = async |model: &AutoTransformerModel| paired_image::prompt(model, &image, 1, &[7, 9, 13]).await;
    let logits = async |model: &AutoTransformerModel| -> Result<Vec<u8>> {
        let prompt = prepare(model).await?;
        to_le_bytes(&model.forward_prepared(&prompt, Logits::All).await?).await
    };

    let trained = load(ModelLoadOptions {
        mode: LoadMode::Training,
        images: Some(Default::default()),
        lora: Some(lora.clone()),
        ..Default::default()
    })
    .await?;
    let mut optimizer = AdamW::new(
        trained.parameters()?,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    for _ in 0..2 {
        let prompt = prepare(&trained).await?;
        let output = trained.forward_prepared(&prompt, Logits::All).await?;
        let loss = clumsy_transformer::causal_lm_loss(&output, prompt.tokens()).await?;
        assert_eq!(
            optimizer
                .step(&backward(&loss, None, BackwardMode::Detached).await?)
                .await?,
            6
        );
    }
    let adapted = logits(&trained).await?;
    let store = trained.training_state().context("adapter training state")?;
    let mut factors = LoraFactors::new();
    for target in &lora.targets {
        let a = store.get(&format!("{target}.lora.a.weight"))?;
        let b = store.get(&format!("{target}.lora.b.weight"))?;
        factors.insert(target.as_ref(), &a, &b).await?;
    }

    let serving = || ModelLoadOptions {
        lora: Some(lora.clone()),
        lora_factors: Some(factors.clone()),
        ..paired_image::inference_options()
    };
    let mut frozen = load(serving()).await?;
    let mut base = load(paired_image::inference_options()).await?;
    assert!(frozen.training_state().is_none());
    assert_eq!(adapted, logits(&frozen).await?);
    assert_ne!(adapted, logits(&base).await?);

    // The same factors as a PEFT directory. One decoder module carries the standalone text
    // model's path and the other the multimodal model's; this checkpoint nests its decoder,
    // so both address `model.language_model`. The merger is named as the bare multimodal
    // model names it, without the task head's `model`.
    let mut tensors = Vec::new();
    for (scope, a, b) in factors.iter() {
        let module = if scope.contains(".layers.0.") {
            scope.replacen("model.language_model.", "model.", 1)
        } else if scope.contains(".visual.") {
            scope.replacen("model.", "", 1)
        } else {
            scope.to_owned()
        };
        tensors.extend(peft::factors(&module, a, b, DType::F32).await?);
    }
    let names: Vec<_> = tensors.iter().map(|(name, _)| name.as_str()).collect();
    assert!(names[0].starts_with("base_model.model.model.layers.0."), "{names:?}");
    assert!(names[4].starts_with("base_model.model.visual.merger."), "{names:?}");
    let directory = peft::directory(
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")),
        &peft::config(4, 8., serde_json::json!({})),
        &tensors,
    )
    .await?;
    let served = load(ModelLoadOptions {
        adapter: Some(clumsy_transformer::AdapterSource::resolve(directory.path(), Default::default()).await?),
        ..paired_image::inference_options()
    })
    .await?;
    assert!(served.training_state().is_none());
    assert_eq!(adapted, logits(&served).await?);
    drop(served);

    let mut resumed = load(ModelLoadOptions {
        mode: LoadMode::Training,
        ..serving()
    })
    .await?;
    let prefill = async |model: &mut AutoTransformerModel| -> Result<Vec<u8>> {
        let prompt = prepare(model).await?;
        to_le_bytes(
            &model
                .append_prepared(
                    &[PreparedLaneInput {
                        lane: 0,
                        input: prompt.full(),
                    }],
                    Logits::All,
                )
                .await?,
        )
        .await
    };
    let decoded = prefill(&mut frozen).await?;
    assert_eq!(decoded, prefill(&mut resumed).await?);
    assert_ne!(decoded, prefill(&mut base).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 still-image checkpoint and HF CUDA gradient reference"]
async fn qwen35_image_answer() -> Result<()> {
    let dir = PathBuf::from(std::env::var("CLUMSY_QWEN_IMAGE_FIXTURE")?);
    let checkpoint = dir.join("qwen");
    let device = Device::from_env()?;
    let model = AutoTransformerModel::load_with_options(
        &checkpoint,
        device.clone(),
        ModelLoadOptions {
            mode: LoadMode::Training,
            images: Some(Default::default()),
            ..Default::default()
        },
    )
    .await?;
    let row: Sample = serde_json::from_slice(&std::fs::read(dir.join("sample.json"))?)?;
    let tokenizer = Tokenizer::from_file(checkpoint.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    let owner = model.image_input().context("missing visual component")?;
    let mut prefix = vec![
        tokenizer
            .token_to_id("[BOS]")
            .and_then(U24::checked)
            .context("missing BOS token")?,
    ];
    prefix.extend(owner.placeholder_tokens());
    let mut reference = SourceArchive::open(dir.join("image-answer-cuda.safetensors")).await?;
    let rgb = reference.load_tensor("rgb24", &Device::Cpu).await?;
    let image = RgbImage::new([24, 24], rgb.as_slice::<u8>()?.to_vec())?;
    let limits = ImageRequestLimits {
        max_images: 1,
        max_patch_rows: 256,
        max_context_tokens: model.config().max_seq_len(),
        max_output_bytes: 2 << 20,
    };
    // Check the entire prompt against HF, separately from the sample's masked loss.
    {
        let text = tokenizer
            .encode(format!("{}{}", row.prompt, row.answer), false)
            .map_err(|e| anyhow!("{e}"))?;
        let rendered = prefix
            .iter()
            .copied()
            .chain(text.get_ids().iter().copied().map(U24::new))
            .collect();
        let plan = owner.plan(rendered, &[image.size()], limits)?;
        let ids = reference.load_tensor("input_ids", &Device::Cpu).await?;
        ensure!(
            plan.tokens()
                .iter()
                .map(|id| i64::from(id.get()))
                .eq(ids.as_slice::<i64>()?.iter().copied()),
            "expanded input IDs differ from HF"
        );
        let features = owner.encode(&plan, std::slice::from_ref(&image)).await?;
        let logits = model
            .forward_prepared(&owner.prepare(plan, &features)?, Logits::All)
            .await?;
        let expected = reference.load_tensor("logits", &Device::Cpu).await?.squeeze(0)?;
        let cmp = numerics::compare(&logits, &expected).await?;
        eprintln!("image-answer logits: {cmp}");
        ensure!(matches!(device, Device::Cpu) || cmp.passed(), "native logit mismatch");
    }
    let prep = CausalLmPreparer::new(
        tokenizer,
        PreparationConfig {
            vocab_size: model.config().vocab_size(),
            max_length: model.config().max_seq_len(),
            eos_token_id: None,
            truncation: Truncation::Error,
        },
    )?;
    let example = TrainingExample::ImageAnswer {
        image,
        prefix,
        prompt: row.prompt,
        answer: row.answer,
    };
    let mut dataset = prep.samples(Dataset::from_iter([Ok(example)]), 1)?;
    let sample = dataset.next().await.context("missing sample")??;
    ensure!(sample.supervised_tokens() == 1);
    let loss = sample.loss(&model, limits).await.context("image answer forward")?;
    let host = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    let gradients = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("image answer backward")?;
    let params = model.parameters()?;
    let expected_names: BTreeSet<_> = reference
        .tensors()
        .keys()
        .filter_map(|n| n.strip_prefix("grad."))
        .collect();
    ensure!(
        expected_names == params.iter().map(|p| p.name()).collect(),
        "trainable parameter names differ from HF"
    );
    let expected = reference.load_tensor("loss", &Device::Cpu).await?.as_slice::<f32>()?[0];
    let mut mismatches = Vec::new();
    for p in &params {
        let gradient = gradients
            .get(p.variable().tensor())?
            .with_context(|| format!("missing gradient {}", p.name()))?;
        let cpu = gradient.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        ensure!(
            cpu.as_slice::<f32>()?.iter().all(|x| x.is_finite()),
            "nonfinite gradient {}",
            p.name()
        );
        let r = reference
            .load_tensor(&format!("grad.{}", p.name()), &Device::Cpu)
            .await?;
        let cmp = numerics::compare(gradient, &r).await?;
        if !cmp.passed() {
            mismatches.push(format!("{}: {cmp}", p.name()));
        }
    }
    let names = [
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.merger.linear_fc2.weight",
        "model.language_model.layers.1.self_attn.q_proj.weight",
    ];
    let mut before = Vec::new();
    for name in names {
        before.push(
            params
                .get(name)?
                .variable()
                .tensor()
                .detach()
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?,
        );
    }
    let mut opt = AdamW::new(
        params.clone(),
        AdamWConfig {
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    ensure!(opt.step(&gradients).await? == params.len());
    for (n, start) in names.into_iter().zip(before) {
        let end = params
            .get(n)?
            .variable()
            .tensor()
            .detach()
            .to_dtype(DType::F32)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        ensure!(
            start.as_slice::<f32>()? != end.as_slice::<f32>()?,
            "AdamW did not change {n}"
        );
    }
    eprintln!(
        "loss={host}, HF={expected}, finite gradients={}, AdamW updated all three, gradient mismatches={}\n{}",
        params.len(),
        mismatches.len(),
        mismatches.join("\n")
    );
    ensure!(
        ((host - expected).exp() - 1.).abs() <= 0.01,
        "answer perplexity mismatch"
    );
    ensure!(
        matches!(device, Device::Cpu) || mismatches.is_empty(),
        "native gradient mismatch"
    );
    Ok(())
}
