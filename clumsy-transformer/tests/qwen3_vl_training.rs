//! One still image and a loss on the final, unnormalized prompt row.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    SourceArchive,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_transformer::{
    U24,
    image::RgbImage,
    qwen::qwen3_vl::{
        TextEncoder,
        vision::{
            ImageProcessor,
            VisionEncoder,
        },
    },
};
use std::{
    collections::BTreeSet,
    path::PathBuf,
};
#[path = "support/metrics.rs"]
mod metrics;
#[path = "support/numerics.rs"]
mod numerics;
#[path = "support/peft.rs"]
mod peft;
#[path = "support/replay.rs"]
mod replay;

async fn pixels(
    ck: &std::path::Path,
    device: &Device,
) -> Result<clumsy_transformer::qwen::qwen3_vl::vision::PreparedImages> {
    let proc = ImageProcessor::from_json(serde_json::from_slice(&std::fs::read(
        ck.join("preprocessor_config.json"),
    )?)?)?;
    let rgb = RgbImage::new([8, 8], (0..192).map(|i| ((i * 7 + 3) % 251) as u8).collect())?;
    proc.prepare(&[rgb], device, 1 << 20).await
}

fn prompt() -> [U24; 9] {
    [1, 28, 30, 30, 30, 30, 29, 4, 5].map(U24::new)
}

async fn conditioning_loss(hidden: &clumsy_nn::Tensor) -> Result<clumsy_nn::Tensor> {
    let row = hidden.narrow(0, 8, 1)?.to_dtype(DType::F32).await?;
    row.mul(&row).await?.mean(.., false).await
}

/// A text-only native checkpoint with local layer scopes and a tied embedding alias.
async fn local_text_checkpoint(ck: &std::path::Path, prefix: &str) -> Result<peft::Directory> {
    let dir = peft::Directory(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("vl-local-{prefix}-{}", std::process::id())),
    );
    std::fs::create_dir(&dir.0)?;
    std::fs::copy(ck.join("config.json"), dir.0.join("config.json"))?;
    let mut source = SourceArchive::open(ck).await?;
    let store = clumsy_nn::VarStore::new();
    for name in source.tensors().keys().cloned().collect::<Vec<_>>() {
        let Some(local) = name.strip_prefix("model.language_model.") else {
            continue;
        };
        let value = clumsy_nn::TensorMut::copy(&source.load_tensor(&name, &Device::Cpu).await?).await?;
        let target = format!("{prefix}{local}");
        if local == "embed_tokens.weight" {
            let table = format!("{prefix}tied_table.weight");
            store.insert_parameter(&table, value)?;
            store.alias(target, &table)?;
        } else {
            store.insert_parameter(&target, value)?;
        }
    }
    store.save(dir.0.join("model.safetensors")).await?;
    Ok(dir)
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-VL conditioning-gradient fixture"]
async fn still_image_conditioning_gradients() -> Result<()> {
    let dir = PathBuf::from(std::env::var("CLUMSY_VL_FIXTURE")?);
    let ck = dir.join("checkpoint");
    let device = Device::from_env()?;
    let vision = VisionEncoder::load_for_training(&ck, device.clone(), None).await?;
    let text = TextEncoder::load_for_training(&ck, None, device.clone(), None).await?;
    let px = pixels(&ck, &device).await?;
    let features = vision.encode(&px).await.context("encode trainable vision features")?;
    let ids = prompt();
    let inference = TextEncoder::load(&ck, device.clone()).await?;
    let error = inference
        .encode_visuals(&ids, std::slice::from_ref(&(2..6)), std::slice::from_ref(&features))
        .await
        .err()
        .context("inference accepted tracked visual projections")?;
    ensure!(
        error
            .to_string()
            .contains("tracked visual projections require a training text encoder"),
        "{error:#}"
    );
    let hidden = text
        .encode_visuals(&ids, std::slice::from_ref(&(2..6)), std::slice::from_ref(&features))
        .await
        .context("text/DeepStack forward")?;
    let loss = conditioning_loss(&hidden).await?;
    let gradients = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("conditioning backward")?;
    let mut oracle = SourceArchive::open(dir.join("hf-hidden.safetensors")).await?;
    let expected = oracle.load_tensor("hidden", &Device::Cpu).await?;
    let hidden_cmp = numerics::compare(&hidden, &expected).await?;
    // The final norm and vocabulary head belong to the HF wrapper, not the
    // trainable conditioning objective. Use them only for the BF16 perplexity gate.
    let mut weights = SourceArchive::open(&ck).await?;
    let norm = weights.load_tensor("model.language_model.norm.weight", &device).await?;
    let head = weights.load_tensor("lm_head.weight", &device).await?;
    let normalized =
        clumsy_nn::normalization::rms_norm(&hidden.detach(), &norm, f64::from(text.config().layer.rms_norm_eps))
            .await?;
    let logits = normalized.matmul(&head.permute(&[1, 0])?, None).await?;
    let labels = ids
        .iter()
        .skip(1)
        .enumerate()
        .map(|(i, &id)| (!(2..6).contains(&(i + 1))).then_some(id))
        .chain([None])
        .collect::<Vec<_>>();
    let (mut ours, mut theirs) = (metrics::Perplexity::default(), metrics::Perplexity::default());
    ours.add(&logits, &labels).await?;
    theirs
        .add(&oracle.load_tensor("logits", &Device::Cpu).await?, &labels)
        .await?;
    ensure!(
        (ours.value() / theirs.value() - 1.).abs() <= 0.01,
        "conditioning perplexity mismatch"
    );
    let visual_params = vision.parameters()?;
    let text_params = text.parameters()?;
    let params = || visual_params.iter().chain(text_params.iter());
    let names: BTreeSet<_> = params().map(|p| p.name()).collect();
    ensure!(
        names
            == oracle
                .tensors()
                .keys()
                .filter_map(|k| k.strip_prefix("grad."))
                .collect(),
        "trainable weights differ from HF"
    );
    let mut mismatches = Vec::new();
    for p in params() {
        let name = p.name();
        let grad = gradients
            .get(p.variable().tensor())?
            .with_context(|| format!("missing gradient {name}"))?;
        let values = grad.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        let values = values.as_slice::<f32>()?;
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite gradient {name}");
        if matches!(
            name,
            "model.visual.merger.linear_fc2.weight"
                | "model.visual.deepstack_merger_list.0.linear_fc2.weight"
                | "model.language_model.layers.1.self_attn.q_proj.weight"
        ) {
            ensure!(values.iter().any(|v| *v != 0.), "zero gradient {name}");
        }
        let expected = oracle.load_tensor(&format!("grad.{name}"), &Device::Cpu).await?;
        let cmp = numerics::compare(grad, &expected).await?;
        if !cmp.passed() {
            mismatches.push(format!("{name}: {cmp}"));
        }
    }
    let actual_loss = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    let expected_loss = oracle.load_tensor("loss", &Device::Cpu).await?.as_slice::<f32>()?[0];
    eprintln!(
        "conditioning loss={actual_loss}, HF={expected_loss}; hidden={hidden_cmp}; gradients={}, mismatches={}\n{}",
        names.len(),
        mismatches.len(),
        mismatches.join("\n")
    );
    ensure!(actual_loss.is_finite());
    ensure!(
        matches!(device, Device::Cpu) || (hidden_cmp.passed() && mismatches.is_empty()),
        "native conditioning reference mismatch"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-VL conditioning-gradient fixture"]
async fn still_image_conditioner_adapters() -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        LoraConfig,
        VarBuilder,
        VarStore,
    };
    const VISION: &str = "model.visual.merger.linear_fc2";
    const TEXT: &str = "layers.1.self_attn.q_proj";
    let ck = PathBuf::from(std::env::var("CLUMSY_VL_FIXTURE")?).join("checkpoint");
    let device = Device::from_env()?;
    let px = pixels(&ck, &device).await?;
    let forward = async |vision: &VisionEncoder, text: &TextEncoder| {
        text.encode_visuals(
            &prompt(),
            std::slice::from_ref(&(2..6)),
            std::slice::from_ref(&vision.encode(&px).await?),
        )
        .await
    };
    let baseline = {
        let vision = VisionEncoder::load(&ck, device.clone(), Default::default()).await?;
        let text = TextEncoder::load(&ck, device.clone()).await?;
        to_le_bytes(&forward(&vision, &text).await?).await?
    };
    let config = |scope: &str| {
        Some(LoraConfig {
            targets: Box::new([scope.into()]),
            rank: 4,
            alpha: 8.,
        })
    };
    let vision = VisionEncoder::load_for_training(&ck, device.clone(), config(VISION)).await?;
    let local = local_text_checkpoint(&ck, "").await?;
    let text = TextEncoder::load_for_training(&local.0, None, device.clone(), config(TEXT)).await?;
    // Update one owner at a time, with the other residual zero, to attribute
    // the change in end-to-end conditioning to the selected projection.
    for (scope, params) in [(VISION, vision.parameters()?), (TEXT, text.parameters()?)] {
        ensure!(params.len() == 2, "{scope}: expected only A and B");
        let a = params.get(&format!("{scope}.lora.a.weight"))?.variable().clone();
        let b = params.get(&format!("{scope}.lora.b.weight"))?.variable().clone();
        let mut opt = AdamW::new(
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
            let hidden = forward(&vision, &text).await?;
            if step == 0 {
                ensure!(
                    to_le_bytes(&hidden).await? == baseline,
                    "{scope}: initial conditioning differs"
                );
            }
            let grads = backward(&conditioning_loss(&hidden).await?, None, BackwardMode::Detached).await?;
            for (factor, active) in [(&a, step != 0), (&b, true)] {
                let g = grads
                    .get(factor.tensor())?
                    .with_context(|| format!("missing {}", factor.name()))?
                    .to_device(&Device::Cpu)
                    .await?;
                let values = g.as_slice::<f32>()?;
                ensure!(
                    values.iter().all(|x| x.is_finite()) && values.iter().any(|x| *x != 0.) == active,
                    "gradient {} step {step}",
                    factor.name()
                );
            }
            ensure!(opt.step(&grads).await? == 2, "{scope}: optimizer count");
        }
        let trained = to_le_bytes(&forward(&vision, &text).await?).await?;
        ensure!(trained != baseline, "{scope}: update did not change conditioning");
        if scope == TEXT {
            let config = text.placement().lora_config().context("missing text LoRA config")?;
            let factors = clumsy_nn::LoraFactors::from_parameters(&config, &text.parameters()?).await?;
            let dir = local.0.join("adapter");
            clumsy_nn::peft::save(&dir, &config, &factors, None, None).await?;
            let frozen = TextEncoder::from_archive_with_adapter(
                text.config().clone(),
                SourceArchive::open(&local.0).await?,
                device.clone(),
                Default::default(),
                &clumsy_nn::peft::AdapterFile::open(dir).await?,
            )
            .await?;
            let bare_vision = VisionEncoder::load(&ck, device.clone(), Default::default()).await?;
            let actual = forward(&bare_vision, &frozen).await?;
            assert!(!actual.requires_grad());
            assert_eq!(to_le_bytes(&actual).await?, trained);
        }
        b.mutable().set(&creation::full_like(b.tensor(), 0.).await?).await?;
        ensure!(
            to_le_bytes(&forward(&vision, &text).await?).await? == baseline,
            "{scope}: reset did not restore base"
        );
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-VL conditioning-gradient fixture"]
async fn still_image_conditioner_qat() -> Result<()> {
    const TARGET: &str = "model.language_model.layers.1.self_attn.q_proj";
    let ck = PathBuf::from(std::env::var("CLUMSY_VL_FIXTURE")?).join("checkpoint");
    let device = Device::from_env()?;
    let format = clumsy_tensor::QuantizedFormat::Q8_0;
    let vision = VisionEncoder::load(&ck, device.clone(), Default::default()).await?;
    let features = vision.encode(&pixels(&ck, &device).await?).await?;
    let local = local_text_checkpoint(&ck, "language_model.").await?;
    let text = TextEncoder::load_for_qat(&local.0, device.clone(), TARGET, format).await?;
    let hidden = async |m: &TextEncoder| {
        m.encode_visuals(
            &prompt(),
            std::slice::from_ref(&(2..6)),
            std::slice::from_ref(&features),
        )
        .await
    };
    let params = text.parameters()?;
    assert_eq!(params.len(), 1);
    let name = "language_model.layers.1.self_attn.q_proj.weight";
    let master = params.get(name)?.variable().tensor().clone();
    assert_eq!(master.dtype(), DType::BF16);
    let initial = to_le_bytes(&master).await?;
    let rows = hidden(&text).await?;
    let before = to_le_bytes(&rows).await?;
    let grads = backward(&conditioning_loss(&rows).await?, None, BackwardMode::Detached).await?;
    let mut opt = clumsy_nn::AdamW::new(
        params,
        clumsy_nn::AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        clumsy_nn::VarBuilder::from_store(clumsy_nn::VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(opt.step(&grads).await?, 1);
    assert_ne!(to_le_bytes(&master).await?, initial);
    let after = to_le_bytes(&hidden(&text).await?).await?;
    assert_ne!(after, before);

    let dir =
        peft::Directory(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("vl-text-qat-{}", std::process::id())));
    std::fs::create_dir(&dir.0)?;
    let file = dir.0.join("conditioner.safetensors");
    text.placement()
        .export(
            &file,
            clumsy_nn::ExportRequest::Qat {
                mode: clumsy_nn::QatExport::Full,
                metadata: &Default::default(),
            },
        )
        .await?;
    let mut saved = SourceArchive::open(&file).await?;
    let mut base = SourceArchive::open(&local.0).await?;
    let state = saved.inspect_state()?;
    assert_eq!(state.state_info(name)?.encoding, Some(format));
    for entry in state.state {
        assert!(entry.name.starts_with("language_model."));
        if entry.name.as_ref() != name {
            assert!(entry.encoding.is_none());
            let bytes = async |a: &mut SourceArchive<'_>| -> Result<Vec<u8>> {
                let range = a.range(&entry.name)?;
                let mut data = vec![0; range.len()];
                a.read_range(&range, &mut data).await?;
                Ok(data)
            };
            assert_eq!(bytes(&mut saved).await?, bytes(&mut base).await?, "{}", entry.name);
        }
    }
    let frozen = TextEncoder::from_archive(
        text.config().clone(),
        SourceArchive::open(file).await?,
        device,
        Default::default(),
    )
    .await?;
    assert!(frozen.parameters().is_err());
    let loaded = hidden(&frozen).await?;
    assert!(!loaded.requires_grad());
    assert_eq!(to_le_bytes(&loaded).await?, after);
    Ok(())
}

/// Replaying each text layer reproduces eager adapter training of image-conditioned
/// hidden states, for text adapters and for the vision merger upstream of every layer.
#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-VL conditioning-gradient fixture"]
async fn still_image_block_replay_matches_eager() -> Result<()> {
    let ck = PathBuf::from(std::env::var("CLUMSY_VL_FIXTURE")?).join("checkpoint");
    let device = Device::from_env()?;
    let px = pixels(&ck, &device).await?;
    let adapters = |targets: &[&str]| {
        Some(clumsy_nn::LoraConfig {
            targets: targets.iter().copied().map(Box::from).collect(),
            rank: 4,
            alpha: 8.,
        })
    };
    let run = async |replayed| -> Result<Vec<Vec<u8>>> {
        let vision =
            VisionEncoder::load_for_training(&ck, device.clone(), adapters(&["model.visual.merger.linear_fc2"]))
                .await?;
        let mut text = TextEncoder::load_for_training(
            &ck,
            None,
            device.clone(),
            adapters(&[
                "model.language_model.layers.0.mlp.down_proj",
                "model.language_model.layers.1.self_attn.q_proj",
            ]),
        )
        .await?;
        text.set_activation_checkpointing(replayed)?;
        let mut names = Vec::new();
        text.encode_visuals_observed(
            &prompt(),
            std::slice::from_ref(&(2..6)),
            std::slice::from_ref(&vision.encode(&px).await?),
            |name, _| names.push(name.to_owned()),
        )
        .await?;
        // The DeepStack addition follows the layer; it is not part of the replayed region.
        replay::observed(&names, "layers.0", &["layers.0.deepstack"], replayed)?;
        let parameters = clumsy_nn::Parameters::from_vars(
            vision
                .parameters()?
                .iter()
                .chain(text.parameters()?.iter())
                .map(|parameter| parameter.variable().clone()),
        )?;
        replay::trajectory(parameters, &device, async || {
            let hidden = text
                .encode_visuals(
                    &prompt(),
                    std::slice::from_ref(&(2..6)),
                    std::slice::from_ref(&vision.encode(&px).await?),
                )
                .await?;
            let loss = conditioning_loss(&hidden).await?;
            Ok((hidden, loss))
        })
        .await
    };
    replay::same(&run(false).await?, &run(true).await?)?;
    anyhow::ensure!(
        TextEncoder::load(&ck, device)
            .await?
            .set_activation_checkpointing(true)
            .is_err(),
        "an inference load has no replayed layers"
    );
    Ok(())
}
