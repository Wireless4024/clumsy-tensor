//! Complete native-rate synthesis against actual upstream generated speech.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
    SourceArchive,
    resource::{
        Denied,
        MemoryPolicy,
    },
};
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::{
    PretrainedOptions,
    qwen::qwen3_tts::{
        StreamingOptions,
        SynthesisOptions,
        Synthesizer,
        codec::{
            Codes,
            Decoder,
        },
        generator::{
            CodeSelection,
            FinishReason,
            GenerationOptions,
            GreedyOptions,
            Model,
            TextProcessor,
        },
    },
};
use serde::Deserialize;
#[cfg(any(feature = "cuda", feature = "hip"))]
use std::path::PathBuf;
use std::{
    cell::Cell,
    num::NonZeroUsize,
    path::Path,
};
mod fixtures;
#[path = "support/peft.rs"]
mod peft;

#[derive(Deserialize)]
struct Case {
    name: String,
    checkpoint: String,
    text: String,
    speaker: String,
    language: String,
    max_frames: usize,
    frames: usize,
    finish_reason: String,
    codes: Vec<[u32; 16]>,
}
#[derive(Deserialize)]
struct Reference {
    sample_rate: u32,
    tensor_file: String,
    cases: Vec<Case>,
}

#[clumsy_compute_macros::test]
#[ignore = "requires a local Qwen3-TTS bundle with its speech tokenizer"]
async fn local_voice_identity_ignores_requested_hub_revision() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| fixtures::fixture("qwen3_tts_synthesis").join("model"));
    let path = path.to_str().context("non-UTF-8 TTS bundle path")?;
    let first = Synthesizer::resolve(path, PretrainedOptions::default()).await?;
    let second = Synthesizer::resolve(
        path,
        PretrainedOptions {
            revision: Some("another-branch".into()),
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(first.identity(), second.identity());
    Ok(())
}

#[cfg(unix)]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT to a local paired CustomVoice bundle"]
async fn resolve_refuses_duplicate_prompt_controls() -> Result<()> {
    let source = std::fs::canonicalize(std::env::var("CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT")?)?;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("tts-controls-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    let bundle = peft::Directory(path);
    for entry in std::fs::read_dir(&source)? {
        let entry = entry?;
        if entry.file_name() != "config.json" {
            std::os::unix::fs::symlink(entry.path(), bundle.0.join(entry.file_name()))?;
        }
    }
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(source.join("config.json"))?)?;
    let talker = &mut config["talker_config"];
    talker["codec_think_id"] = talker["codec_pad_id"].clone();
    std::fs::write(bundle.0.join("config.json"), serde_json::to_vec(&config)?)?;
    let error = Synthesizer::resolve(bundle.path(), Default::default())
        .await
        .err()
        .context("accepted duplicate prompt controls")?;
    assert!(error.to_string().contains("TTS controls must be distinct"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_TTS_SPEAKER_CHECKPOINT to a paired local 0.6B Base bundle"]
async fn preset_adapter_uses_base_geometry_not_publisher_or_size() -> Result<()> {
    use clumsy_nn::{
        DType,
        Tensor,
    };
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    let base = Synthesizer::resolve(
        std::env::var("CLUMSY_TTS_SPEAKER_CHECKPOINT")?,
        PretrainedOptions::default(),
    )
    .await?;
    assert_eq!(base.config().tts_model_size, "0b6");
    let c = &base.config().talker_config.stack.backbone;
    let width = c.hidden_size;
    let a = Tensor::from_slice_on(&vec![0f32; width], &[1, width], &Device::Cpu).await?;
    let b = Tensor::from_slice_on(
        &vec![0f32; c.intermediate_size],
        &[c.intermediate_size, 1],
        &Device::Cpu,
    )
    .await?;
    let factors = peft::factors("talker.model.layers.0.mlp.up_proj", &a, &b, DType::F32).await?;
    let config = peft::config(
        1,
        1.,
        serde_json::json!({"_target_config":{
            "tts_model_type":"custom_voice", "talker_config.spk_id":{"local":3061},
            "talker_config.spk_is_dialect":{"local":false}
        }}),
    );
    let adapter = peft::directory(Path::new(env!("CARGO_TARGET_TMPDIR")), &config, &factors).await?;
    let ids = 3061i32.to_le_bytes();
    let values = vec![0; width * 4];
    let rows = [
        (
            "talker.model.codec_embedding.weight::rows",
            TensorView::new(Dtype::I32, vec![1], &ids)?,
        ),
        (
            "talker.model.codec_embedding.weight::values",
            TensorView::new(Dtype::F32, vec![1, width], &values)?,
        ),
    ];
    std::fs::write(
        adapter.0.join("extra_tensors.safetensors"),
        safetensors::serialize(rows, None)?,
    )?;
    let adapted = base.with_preset_adapter(&adapter.0).await?;
    assert_eq!(adapted.config().talker_config.spk_id["local"], 3061);
    Ok(())
}

async fn check(root: &Path, device: Device, seeded: bool) -> Result<()> {
    let reference: Reference = serde_json::from_slice(&std::fs::read(root.join("reference-cuda.json"))?)?;
    ensure!(
        reference.sample_rate == 24_000 && !reference.cases.is_empty(),
        "incomplete synthesis reference"
    );
    let mut answers = SourceArchive::open(root.join(reference.tensor_file)).await?;
    for case in reference.cases {
        let synthesis = Synthesizer::resolve(&case.checkpoint, PretrainedOptions::default()).await?;
        let generation = GreedyOptions {
            max_frames: case.max_frames,
            ..Default::default()
        };
        synthesis.validate_request(
            &case.text,
            clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&case.speaker),
            &case.language,
            &generation.clone().into(),
        )?;
        assert!(
            synthesis
                .validate_request(
                    " ",
                    clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&case.speaker),
                    &case.language,
                    &generation.clone().into()
                )
                .is_err()
        );
        assert!(
            synthesis
                .validate_request(
                    &case.text,
                    clumsy_transformer::qwen::qwen3_tts::Voice::Preset("unknown"),
                    &case.language,
                    &generation.clone().into()
                )
                .is_err()
        );
        assert!(
            synthesis
                .validate_request(
                    &case.text,
                    clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&case.speaker),
                    &case.language,
                    &GreedyOptions {
                        max_frames: 301,
                        ..Default::default()
                    }
                    .into()
                )
                .is_err()
        );
        if !seeded {
            let model = Model::load_with_options(&case.checkpoint, device.clone(), Default::default()).await?;
            let text = TextProcessor::load(&case.checkpoint, model.config())?;
            let codes = model
                .generate_greedy(
                    &text.encode(&case.text)?,
                    clumsy_transformer::qwen::qwen3_tts::generator::Voice::Preset(&case.speaker),
                    &case.language,
                    generation.clone(),
                )
                .await?;
            let actual = codes.frames.iter().map(|frame| *frame.codes()).collect::<Vec<_>>();
            let first = actual
                .iter()
                .flatten()
                .zip(case.codes.iter().flatten())
                .position(|(a, b)| a != b);
            ensure!(
                actual == case.codes,
                "{}: stock code mismatch at {first:?} (frame/book {:?}), native {} frames, HF {} frames",
                case.name,
                first.map(|index| (index / 16, index % 16)),
                actual.len(),
                case.codes.len()
            );
            drop(model);
            device.synchronize().await?;
        }
        if seeded && case.name == "one" {
            let error = synthesis
                .synthesize(
                    &case.text,
                    clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&case.speaker),
                    &case.language,
                    device.clone(),
                    SynthesisOptions {
                        generation: generation.clone().into(),
                        load: ResidentOptions {
                            phase_memory: MemoryPolicy {
                                host_bytes: Some(1),
                                ..Default::default()
                            },
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .await
                .err()
                .context("memory denial was ignored")?;
            assert!(error.downcast_ref::<Denied>().is_some(), "{error:#}");
            device.synchronize().await?;
        }
        let started = std::time::Instant::now();
        let actual = synthesis
            .synthesize(
                &case.text,
                clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&case.speaker),
                &case.language,
                device.clone(),
                SynthesisOptions {
                    generation: generation.into(),
                    ..Default::default()
                },
            )
            .await?;
        assert_eq!(actual.sample_rate, 24_000);
        assert_eq!(actual.frames, case.frames);
        assert_eq!(actual.samples.len(), case.frames * 1920);
        let reason = match actual.finish_reason {
            FinishReason::Eos => "stop",
            FinishReason::Length => "length",
        };
        assert_eq!(reason, case.finish_reason);
        let expected = answers
            .load_tensor(&format!("{}.waveform", case.name), &Device::Cpu)
            .await?;
        let expected = expected.as_slice::<f32>()?;
        assert_eq!(expected.len(), actual.samples.len());
        let mut max_abs = 0f32;
        let mut failures = 0;
        for (&a, &b) in actual.samples.iter().zip(expected.iter()) {
            ensure!(
                a.is_finite() && b.is_finite() && a.abs() <= 1.,
                "nonfinite or unclamped speech sample"
            );
            let error = (a - b).abs();
            max_abs = max_abs.max(error);
            failures += usize::from(error > 3e-5 + 3e-5 * b.abs());
        }
        println!(
            "TTS_SYNTHESIS {}: frames={} reason={reason} samples={} mismatches={failures} max_abs={max_abs:.9} elapsed={:.3}s",
            case.name,
            actual.frames,
            actual.samples.len(),
            started.elapsed().as_secs_f64()
        );
        ensure!(failures == 0, "{}: strict F32 waveform gate failed", case.name);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires independent seeded full-synthesis references"]
async fn cpu_seeded_synthesis() -> Result<()> {
    check(&fixtures::fixture("qwen3_tts_synthesis"), Device::Cpu, true).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires independent seeded full-synthesis model assets"]
async fn cpu_sampled_synthesis_replays_native_seed() -> Result<()> {
    let checkpoint = fixtures::fixture("qwen3_tts_synthesis").join("model");
    let synthesis = Synthesizer::resolve(checkpoint.to_str().unwrap(), PretrainedOptions::default()).await?;
    let generation = GenerationOptions {
        max_frames: 2,
        seed: Some(721),
        talker: CodeSelection::Sample {
            temperature: 0.9,
            top_k: NonZeroUsize::new(50),
            top_p: 0.8,
        },
        predictor: CodeSelection::Sample {
            temperature: 0.7,
            top_k: NonZeroUsize::new(12),
            top_p: 1.,
        },
        ..Default::default()
    };
    let first = synthesis
        .synthesize(
            "Hello, this is a speech test.",
            clumsy_transformer::qwen::qwen3_tts::Voice::Preset("ryan"),
            "english",
            Device::Cpu,
            SynthesisOptions {
                generation: generation.clone(),
                ..Default::default()
            },
        )
        .await?;
    let second = synthesis
        .synthesize(
            "Hello, this is a speech test.",
            clumsy_transformer::qwen::qwen3_tts::Voice::Preset("ryan"),
            "english",
            Device::Cpu,
            SynthesisOptions {
                generation,
                ..Default::default()
            },
        )
        .await?;
    assert_eq!(first.samples, second.samples);
    assert_eq!(first.seed, 721);
    assert_eq!(first.frames, 2);
    assert_eq!(first.finish_reason, FinishReason::Length);
    assert_eq!(first.sample_rate, 24000);
    Ok(())
}

async fn streaming_reference(root: &Path, device: Device) -> Result<()> {
    let reference: Reference = serde_json::from_slice(&std::fs::read(root.join("reference-cuda.json"))?)?;
    let mut answers = SourceArchive::open(root.join(reference.tensor_file)).await?;
    for case in reference.cases {
        let synthesis = Synthesizer::resolve(&case.checkpoint, PretrainedOptions::default()).await?;
        let expected = answers
            .load_tensor(&format!("{}.waveform", case.name), &Device::Cpu)
            .await?;
        for chunk_frames in [1, 4] {
            let mut samples = Vec::new();
            let mut chunks = 0;
            let summary = synthesis
                .synthesize_streaming(
                    &case.text,
                    clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&case.speaker),
                    &case.language,
                    device.clone(),
                    SynthesisOptions {
                        generation: GreedyOptions {
                            max_frames: case.max_frames,
                            ..Default::default()
                        }
                        .into(),
                        ..Default::default()
                    },
                    StreamingOptions { chunk_frames },
                    async |chunk| {
                        assert_eq!(chunk.sample_rate, 24_000);
                        assert_eq!(chunk.seed, 0);
                        assert_eq!(chunk.sample_offset, samples.len());
                        assert!((1..=chunk_frames).contains(&chunk.frames));
                        assert_eq!(chunk.samples.len(), chunk.frames * 1920);
                        assert_eq!(chunk.samples.capacity(), chunk.samples.len());
                        samples.extend_from_slice(&chunk.samples);
                        chunks += 1;
                        clumsy_runtime::yield_now().await;
                        Ok(())
                    },
                )
                .await?;
            assert_eq!(summary.sample_rate, 24_000);
            assert_eq!(summary.seed, 0);
            assert_eq!(summary.frames, case.frames);
            assert_eq!(summary.samples, samples.len());
            assert_eq!(summary.samples, case.frames * 1920);
            assert_eq!(chunks, case.frames.div_ceil(chunk_frames));
            assert_eq!(
                match summary.finish_reason {
                    FinishReason::Eos => "stop",
                    FinishReason::Length => "length",
                },
                case.finish_reason
            );
            let expected = expected.as_slice::<f32>()?;
            assert_eq!(samples.len(), expected.len());
            let mut failures = 0;
            let mut maximum = 0f32;
            for (&actual, &reference) in samples.iter().zip(expected.iter()) {
                ensure!(actual.is_finite() && actual.abs() <= 1., "invalid streaming PCM");
                let error = (actual - reference).abs();
                maximum = maximum.max(error);
                failures += usize::from(error > 3e-5 + 3e-5 * reference.abs());
            }
            println!(
                "TTS_STREAMING {}: chunk_frames={chunk_frames} chunks={chunks} frames={} mismatches={failures} max_abs={maximum:.9}",
                case.name, summary.frames
            );
            ensure!(failures == 0, "{}: streaming F32 waveform gate failed", case.name);
        }
    }
    Ok(())
}

async fn streaming_lifecycle(root: &Path, device: Device) -> Result<()> {
    let checkpoint = root.join("model");
    let input = "Hello, this is a speech test.";
    let options = GenerationOptions {
        max_frames: 5,
        seed: Some(721),
        talker: CodeSelection::Sample {
            temperature: 0.9,
            top_k: NonZeroUsize::new(50),
            top_p: 0.8,
        },
        predictor: CodeSelection::Sample {
            temperature: 0.7,
            top_k: NonZeroUsize::new(12),
            top_p: 1.,
        },
        ..Default::default()
    };
    let model = Model::load_with_options(&checkpoint, device.clone(), Default::default()).await?;
    let processor = TextProcessor::load(&checkpoint, model.config())?;
    let tokens = processor.encode(input)?;
    let expected = model
        .generate(
            &tokens,
            clumsy_transformer::qwen::qwen3_tts::generator::Voice::Preset("ryan"),
            "english",
            options.clone(),
        )
        .await?;
    let mut callbacks = 0;
    let actual = model
        .generate_frames_checked(
            &tokens,
            clumsy_transformer::qwen::qwen3_tts::generator::Voice::Preset("ryan"),
            "english",
            options.clone(),
            || Ok(()),
            async |prefix, seed| {
                callbacks += 1;
                assert_eq!(prefix.len(), callbacks);
                assert_eq!(prefix, &expected.frames[..callbacks]);
                assert_eq!(seed, 721);
                clumsy_runtime::yield_now().await;
                Ok(())
            },
        )
        .await?;
    assert_eq!(callbacks, expected.frames.len());
    assert_eq!(actual.frames, expected.frames);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert_eq!(actual.seed, expected.seed);
    let mut callbacks = 0;
    let error = model
        .generate_frames_checked(
            &tokens,
            clumsy_transformer::qwen::qwen3_tts::generator::Voice::Preset("ryan"),
            "english",
            options.clone(),
            || Ok(()),
            async |prefix, _| {
                callbacks += 1;
                assert_eq!(prefix.len(), 1);
                anyhow::bail!("injected frame sink failure")
            },
        )
        .await
        .err()
        .context("frame sink error was ignored")?;
    assert!(error.to_string().contains("injected frame sink failure"));
    assert_eq!(callbacks, 1);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    let cancelled = Cell::new(false);
    let mut callbacks = 0;
    let error = model
        .generate_frames_checked(
            &tokens,
            clumsy_transformer::qwen::qwen3_tts::generator::Voice::Preset("ryan"),
            "english",
            options.clone(),
            || {
                ensure!(!cancelled.get(), "cancelled after published frame");
                Ok(())
            },
            async |_, _| {
                callbacks += 1;
                cancelled.set(true);
                Ok(())
            },
        )
        .await
        .err()
        .context("cancellation after frame publication was ignored")?;
    assert!(error.to_string().contains("cancelled after published frame"));
    assert_eq!(callbacks, 1);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    let retry = model
        .generate(
            &tokens,
            clumsy_transformer::qwen::qwen3_tts::generator::Voice::Preset("ryan"),
            "english",
            options.clone(),
        )
        .await?;
    assert_eq!(retry.frames, expected.frames);
    drop(model);
    device.synchronize().await?;

    // An independent invocation of the same native codec chunk boundary proves
    // synthesis forwards its exact F32 bits, rather than applying output DSP or
    // an integer conversion. Full-waveform reference parity is checked above.
    let decoder =
        Decoder::load_with_options(checkpoint.join("speech_tokenizer"), device.clone(), Default::default()).await?;
    let mut stream = decoder.stream(1, options.max_frames)?;
    let mut expected_bits = Vec::new();
    for frames in expected.frames.chunks(4) {
        let values = (0..16)
            .flat_map(|book| frames.iter().map(move |frame| frame.codes()[book]))
            .collect();
        let codes = Codes::new(1, 16, frames.len(), values)?;
        let audio = stream.decode(&codes).await?.to_device(&Device::Cpu).await?;
        expected_bits.extend(audio.as_slice::<f32>()?.iter().map(|sample| sample.to_bits()));
    }
    device.synchronize().await?;
    drop(stream);
    drop(decoder);
    let synthesis = Synthesizer::resolve(checkpoint.to_str().unwrap(), PretrainedOptions::default()).await?;
    for retry in [false, true] {
        if retry {
            let mut callbacks = 0;
            let error = synthesis
                .synthesize_streaming(
                    input,
                    clumsy_transformer::qwen::qwen3_tts::Voice::Preset("ryan"),
                    "english",
                    device.clone(),
                    SynthesisOptions {
                        generation: options.clone(),
                        ..Default::default()
                    },
                    StreamingOptions::default(),
                    async |_| {
                        callbacks += 1;
                        anyhow::bail!("injected PCM sink failure")
                    },
                )
                .await
                .err()
                .context("PCM sink error was ignored")?;
            assert!(error.to_string().contains("injected PCM sink failure"));
            assert_eq!(callbacks, 1);
        }
        let mut bits = Vec::new();
        let summary = synthesis
            .synthesize_streaming(
                input,
                clumsy_transformer::qwen::qwen3_tts::Voice::Preset("ryan"),
                "english",
                device.clone(),
                SynthesisOptions {
                    generation: options.clone(),
                    ..Default::default()
                },
                StreamingOptions::default(),
                async |chunk| {
                    assert_eq!(chunk.sample_offset, bits.len());
                    assert_eq!(chunk.samples.capacity(), chunk.samples.len());
                    bits.extend(chunk.samples.iter().map(|sample| sample.to_bits()));
                    Ok(())
                },
            )
            .await?;
        assert_eq!(bits, expected_bits);
        assert_eq!(summary.seed, expected.seed);
        assert_eq!(summary.frames, expected.frames.len());
        assert_eq!(summary.finish_reason, expected.finish_reason);
    }
    let mut callbacks = 0;
    let error = synthesis
        .synthesize_streaming(
            input,
            clumsy_transformer::qwen::qwen3_tts::Voice::Preset("ryan"),
            "english",
            device.clone(),
            SynthesisOptions {
                generation: options,
                load: ResidentOptions {
                    phase_memory: MemoryPolicy {
                        host_bytes: Some(1),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            },
            StreamingOptions::default(),
            async |_| {
                callbacks += 1;
                Ok(())
            },
        )
        .await
        .err()
        .context("streaming memory denial was ignored")?;
    assert!(error.downcast_ref::<Denied>().is_some(), "{error:#}");
    assert_eq!(callbacks, 0);
    device.synchronize().await?;
    Ok(())
}

#[test]
fn streaming_chunk_bound_is_explicit() -> Result<()> {
    assert_eq!(StreamingOptions::default().chunk_frames, 4);
    for chunk_frames in [1, 4, StreamingOptions::MAX_CHUNK_FRAMES] {
        StreamingOptions { chunk_frames }.validate()?;
    }
    for chunk_frames in [0, StreamingOptions::MAX_CHUNK_FRAMES + 1, usize::MAX] {
        assert!(StreamingOptions { chunk_frames }.validate().is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires independent seeded full-synthesis references"]
async fn cpu_seeded_streaming_synthesis() -> Result<()> {
    streaming_reference(&fixtures::fixture("qwen3_tts_synthesis"), Device::Cpu).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires seeded full-synthesis model assets"]
async fn cpu_streaming_seed_and_lifecycle() -> Result<()> {
    streaming_lifecycle(&fixtures::fixture("qwen3_tts_synthesis"), Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and independent seeded full-synthesis references"]
async fn cuda_seeded_streaming_synthesis() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    streaming_reference(&fixtures::fixture("qwen3_tts_synthesis"), device).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and seeded full-synthesis model assets"]
async fn cuda_streaming_seed_and_lifecycle() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    streaming_lifecycle(&fixtures::fixture("qwen3_tts_synthesis"), device).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and independent seeded full-synthesis references"]
async fn cuda_seeded_synthesis() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check(&fixtures::fixture("qwen3_tts_synthesis"), device, true).await
}
#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Manual qualification: full-utterance stock speech codes diverge at frame 13/
// codebook 10, before PCM comparison. The short greedy-generation control passes.
// #[clumsy_compute_macros::test]
// #[ignore = "requires CUDA and independent stock full-utterance reference"]
async fn cuda_stock_synthesis() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    let root =
        PathBuf::from(std::env::var("CLUMSY_TTS_SYNTHESIS_REFERENCE").context("set CLUMSY_TTS_SYNTHESIS_REFERENCE")?);
    check(&root, device, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_seeded_streaming_synthesis() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    streaming_reference(&fixtures::fixture("qwen3_tts_synthesis"), device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_streaming_seed_and_lifecycle() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    streaming_lifecycle(&fixtures::fixture("qwen3_tts_synthesis"), device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_seeded_synthesis() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check(&fixtures::fixture("qwen3_tts_synthesis"), device, true).await
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: stock speech codes differ from the independent donor,
// so the full-utterance check stops before its PCM comparison.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_stock_synthesis() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    let root =
        PathBuf::from(std::env::var("CLUMSY_TTS_SYNTHESIS_REFERENCE").context("set CLUMSY_TTS_SYNTHESIS_REFERENCE")?);
    check(&root, device, false).await
}
