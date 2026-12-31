//! Teacher-forced transcript tokens and EOS after a single fixed audio prefix.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
    LoraConfig,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_transformer::{
    Logits,
    qwen::qwen3_asr::{
        LoadOptions,
        Model,
    },
};
use std::path::PathBuf;
#[path = "support/numerics.rs"]
mod numerics;
#[path = "support/peft.rs"]
mod peft;
#[path = "support/replay.rs"]
mod replay;

fn transcript_prompt() -> [U24; 11] {
    [4, 120, 120, 120, 120, 120, 120, 120, 5, 11, 12].map(U24::new)
}

async fn transcript_logits(model: &Model, audio: &Tensor) -> Result<Tensor> {
    let input = model.prepare_embeddings(&transcript_prompt(), audio).await?;
    model.forward_embeddings(&input, Logits::All).await?.narrow(0, 8, 3)
}

async fn transcript_loss(logits: &Tensor) -> Result<Tensor> {
    let targets = Tensor::from_slice_on(&[11, 12, 1].map(U24::new), &[3], &logits.device().to_owned()).await?;
    cross_entropy(&logits.to_dtype(DType::F32).await?, &targets, -1, Reduction::Mean).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-ASR transcript gradient fixture"]
async fn one_clip_projector_qat() -> Result<()> {
    const WEIGHT: &str = "model.multi_modal_projector.linear_2.weight";
    let root = PathBuf::from(std::env::var("CLUMSY_ASR_TRAINING_FIXTURE")?);
    let base = root.join("model");
    let device = Device::from_env()?;
    let format = clumsy_tensor::QuantizedFormat::Q8_0;
    let mel = SourceArchive::open(root.join("transcript.safetensors"))
        .await?
        .load_tensor("features", &device)
        .await?;
    let model = Model::load_with_options(
        &base,
        device.clone(),
        LoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            projector_qat: Some(format),
            ..Default::default()
        },
    )
    .await?;
    let params = model.parameters()?;
    assert_eq!(params.len(), 1);
    let master = params.get(WEIGHT)?.variable().tensor().clone();
    assert_eq!(master.dtype(), DType::BF16);
    let initial = to_le_bytes(&master).await?;
    let predict = async |m: &Model| transcript_logits(m, &m.encode(&mel, 50).await?).await;
    let logits = predict(&model).await?;
    let before = to_le_bytes(&logits).await?;
    let grads = backward(&transcript_loss(&logits).await?, None, BackwardMode::Detached).await?;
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
    assert_eq!(optimizer.step(&grads).await?, 1);
    assert_ne!(initial, to_le_bytes(&master).await?);
    let after = to_le_bytes(&predict(&model).await?).await?;
    assert_ne!(before, after);

    let dir =
        peft::Directory(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("asr-qat-{}", std::process::id())));
    std::fs::create_dir(&dir.0)?;
    std::fs::copy(base.join("config.json"), dir.0.join("config.json"))?;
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
    let mut source = SourceArchive::open(&base).await?;
    let state = saved.inspect_state()?;
    assert_eq!(state.state.len(), source.tensors().len());
    for entry in state.state {
        if entry.name.as_ref() == WEIGHT {
            assert_eq!(entry.encoding, Some(format));
        } else {
            let bytes = async |archive: &mut SourceArchive<'_>| -> Result<Vec<u8>> {
                let range = archive.range(&entry.name)?;
                let mut data = vec![0; range.len()];
                archive.read_range(&range, &mut data).await?;
                Ok(data)
            };
            assert_eq!(bytes(&mut saved).await?, bytes(&mut source).await?, "{}", entry.name);
        }
    }
    let frozen = Model::load(&file, device).await?;
    assert!(frozen.parameters().is_err());
    let actual = predict(&frozen).await?;
    assert!(!actual.requires_grad());
    assert_eq!(to_le_bytes(&actual).await?, after);
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-ASR transcript gradient fixture"]
async fn packed_projector_cannot_supply_an_acoustic_weight() -> Result<()> {
    const PROJECTOR: &str = "model.multi_modal_projector.linear_2.weight";
    const QUERY: &str = "model.audio_tower.layers.0.self_attn.q_proj.weight";
    let base = PathBuf::from(std::env::var("CLUMSY_ASR_TRAINING_FIXTURE")?).join("model");
    let config = clumsy_transformer::qwen::qwen3_asr::Config::from_json(serde_json::from_slice(&std::fs::read(
        base.join("config.json"),
    )?)?)?;
    let mut source = SourceArchive::open(&base).await?;
    assert_eq!(source.tensor(PROJECTOR)?.shape, source.tensor(QUERY)?.shape);
    let tied = VarStore::new();
    let weight = source.load_tensor(PROJECTOR, &Device::Cpu).await?;
    tied.insert_quantized_parameter(
        PROJECTOR,
        clumsy_tensor::quantized::quantize_weight_training(&weight, clumsy_tensor::QuantizedFormat::Q8_0).await?,
    )?;
    tied.alias(QUERY, PROJECTOR)?;
    let bytes = tied.to_safetensors().await?;
    let mut archive = SourceArchive::from_bytes(&bytes)?;
    archive.adopt(SourceArchive::open(base).await?, |name| {
        (!matches!(name.as_ref(), PROJECTOR | QUERY)).then(|| name.clone())
    })?;
    let err = Model::from_archive(config, archive, Device::Cpu, LoadOptions::default())
        .await
        .err()
        .context("ASR admitted a packed acoustic weight via the projector")?;
    ensure!(
        err.to_string().contains("must not be shared with another weight"),
        "{err:#}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-ASR transcript gradient fixture"]
async fn one_clip_transcript_gradients() -> Result<()> {
    let root = PathBuf::from(std::env::var("CLUMSY_ASR_TRAINING_FIXTURE")?);
    let device = Device::from_env()?;
    let model = Model::load_with_options(
        root.join("model"),
        device.clone(),
        LoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            ..Default::default()
        },
    )
    .await?;
    let mut reference = SourceArchive::open(root.join("transcript.safetensors")).await?;
    let mel = reference.load_tensor("features", &device).await?;
    let audio = model.encode(&mel, 50).await.context("encoding the fixed mel frames")?;
    let inference = Model::load(root.join("model"), device.clone()).await?;
    let rejection = inference
        .prepare_embeddings(&transcript_prompt(), &audio)
        .await
        .err()
        .context("inference accepted tracked audio")?;
    ensure!(
        rejection
            .to_string()
            .contains("inference requires untracked embeddings"),
        "{rejection:#}"
    );
    ensure!(
        model.session(16).await.is_err(),
        "training model admitted a mutable KV cache"
    );
    let logits = transcript_logits(&model, &audio)
        .await
        .context("teacher-forced decode")?;
    let loss = transcript_loss(&logits).await?;
    let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    let expected = reference.load_tensor("loss", &Device::Cpu).await?.as_slice::<f32>()?[0];
    eprintln!(
        "ASR loss={value}, HF={expected}; audio tracked={}, transcript loss tracked={}",
        audio.requires_grad(),
        loss.requires_grad()
    );
    ensure!(
        ((value - expected).exp() - 1.0).abs() <= 0.01,
        "transcript perplexity mismatch"
    );
    let cmp = numerics::compare(&logits, &reference.load_tensor("logits", &Device::Cpu).await?).await?;
    ensure!(
        matches!(device, Device::Cpu) || cmp.passed(),
        "native transcript logits: {cmp}"
    );
    let gradients = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("transcript backward")?;
    let params = model.parameters()?;
    ensure!(
        params.len() + 3 == reference.tensors().len(),
        "HF parameter set differs"
    );
    let mut mismatches = Vec::new();
    for p in &params {
        let name = p.name();
        let grad = gradients
            .get(p.variable().tensor())?
            .with_context(|| format!("missing gradient {name}"))?;
        let x = grad.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        let x = x.as_slice::<f32>()?;
        ensure!(x.iter().all(|v| v.is_finite()), "nonfinite gradient {name}");
        if matches!(
            name,
            "model.audio_tower.conv2d1.weight"
                | "model.multi_modal_projector.linear_2.weight"
                | "model.language_model.embed_tokens.weight"
        ) {
            ensure!(x.iter().any(|&v| v != 0.), "zero gradient {name}");
        }
        let want = reference.load_tensor(&format!("grad.{name}"), &Device::Cpu).await?;
        let cmp = numerics::compare(grad, &want).await?;
        if !cmp.passed() {
            mismatches.push(format!("{name}: {cmp}"));
        }
    }
    eprintln!(
        "finite named gradients={}, gradient mismatches={}\n{}",
        params.len(),
        mismatches.len(),
        mismatches.join("\n")
    );
    ensure!(
        matches!(device, Device::Cpu) || mismatches.is_empty(),
        "native transcript gradients differ"
    );
    Ok(())
}

/// Replaying each text decoder layer reproduces eager adapter training of the
/// transcript loss, for decoder adapters and for the projector upstream of them.
#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-ASR transcript gradient fixture"]
async fn one_clip_decoder_block_replay_matches_eager() -> Result<()> {
    let root = PathBuf::from(std::env::var("CLUMSY_ASR_TRAINING_FIXTURE")?);
    let device = Device::from_env()?;
    let mel = SourceArchive::open(root.join("transcript.safetensors"))
        .await?
        .load_tensor("features", &device)
        .await?;
    let run = async |replayed| -> Result<Vec<Vec<u8>>> {
        let adapters = LoraConfig {
            targets: [
                "model.multi_modal_projector.linear_2",
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.mlp.down_proj",
            ]
            .map(Box::<str>::from)
            .into(),
            rank: 4,
            alpha: 8.,
        };
        let mut model = Model::load_with_options(
            root.join("model"),
            device.clone(),
            LoadOptions {
                mode: clumsy_nn::LoadMode::Training,
                lora: Some(adapters),
                ..Default::default()
            },
        )
        .await?;
        model.set_activation_checkpointing(replayed)?;
        let input = model
            .prepare_embeddings(&transcript_prompt(), &model.encode(&mel, 50).await?)
            .await?;
        let mut names = Vec::new();
        model
            .forward_embeddings_observed(&input, Logits::All, |name, _| names.push(name.to_owned()))
            .await?;
        replay::observed(&names, "layers.0", &[], replayed)?;
        replay::trajectory(model.parameters()?, &device, async || {
            let logits = transcript_logits(&model, &model.encode(&mel, 50).await?).await?;
            let loss = transcript_loss(&logits).await?;
            Ok((logits, loss))
        })
        .await
    };
    replay::same(&run(false).await?, &run(true).await?)?;
    anyhow::ensure!(
        Model::load_with_options(
            root.join("model"),
            device,
            LoadOptions {
                mode: clumsy_nn::LoadMode::Training,
                ..Default::default()
            }
        )
        .await?
        .set_activation_checkpointing(true)
        .is_err(),
        "a full-weight training load has no replayed layers"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the seeded Qwen3-ASR transcript gradient fixture"]
async fn one_clip_projector_lora() -> Result<()> {
    const TARGET: &str = "model.multi_modal_projector.linear_2";
    let root = PathBuf::from(std::env::var("CLUMSY_ASR_TRAINING_FIXTURE")?);
    let device = Device::from_env()?;
    let mel = SourceArchive::open(root.join("transcript.safetensors"))
        .await?
        .load_tensor("features", &device)
        .await?;
    let baseline = {
        let base = Model::load(root.join("model"), device.clone()).await?;
        to_le_bytes(&transcript_logits(&base, &base.encode(&mel, 50).await?).await?).await?
    };
    let config = LoraConfig {
        targets: Box::new([TARGET.into()]),
        rank: 4,
        alpha: 8.,
    };
    let model = Model::load_with_options(
        root.join("model"),
        device.clone(),
        LoadOptions {
            mode: clumsy_nn::LoadMode::Training,
            lora: Some(config.clone()),
            ..Default::default()
        },
    )
    .await?;
    let params = model.parameters()?;
    assert_eq!(
        params.iter().map(|p| p.name()).collect::<Vec<_>>(),
        [format!("{TARGET}.lora.a.weight"), format!("{TARGET}.lora.b.weight")]
    );
    let factors = params.iter().map(|p| p.variable().clone()).collect::<Vec<_>>();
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
        let logits = transcript_logits(&model, &model.encode(&mel, 50).await?).await?;
        if step == 0 {
            assert_eq!(to_le_bytes(&logits).await?, baseline);
        }
        let grads = backward(&transcript_loss(&logits).await?, None, BackwardMode::Detached).await?;
        for (factor, active) in factors.iter().zip([step != 0, true]) {
            let g = grads
                .get(factor.tensor())?
                .with_context(|| format!("missing gradient {}", factor.name()))?
                .to_device(&Device::Cpu)
                .await?;
            let values = g.as_slice::<f32>()?;
            assert!(values.iter().all(|v| v.is_finite()), "{}", factor.name());
            assert_eq!(values.iter().any(|v| *v != 0.), active, "{}", factor.name());
        }
        assert_eq!(optimizer.step(&grads).await?, 2);
    }
    let trained = to_le_bytes(&transcript_logits(&model, &model.encode(&mel, 50).await?).await?).await?;
    assert_ne!(trained, baseline);
    let saved = clumsy_nn::LoraFactors::from_parameters(&config, &model.parameters()?).await?;
    let directory = peft::Directory(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("asr-projector-{}", std::process::id())),
    );
    clumsy_nn::peft::save(&directory.0, &config, &saved, None, None).await?;
    let frozen = Model::load_with_options(
        root.join("model"),
        device,
        LoadOptions {
            adapter: Some(clumsy_nn::peft::AdapterFile::open(&directory.0).await?),
            ..Default::default()
        },
    )
    .await?;
    assert!(frozen.parameters().is_err());
    let actual = transcript_logits(&frozen, &frozen.encode(&mel, 50).await?).await?;
    assert!(!actual.requires_grad());
    assert_eq!(to_le_bytes(&actual).await?, trained);
    let b = &factors[1];
    b.mutable().set(&creation::full_like(b.tensor(), 0.).await?).await?;
    assert_eq!(
        to_le_bytes(&transcript_logits(&model, &model.encode(&mel, 50).await?).await?).await?,
        baseline
    );
    Ok(())
}
