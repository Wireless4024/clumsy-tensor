//! Native-rate speech output shared by the CLI and HTTP adapter.
use clap::Args;
use clumsy_tensor::DeviceSelector;
use std::path::PathBuf;

pub(crate) const MAX_WAV_BYTES: usize = 56 + clumsy_transformer::qwen::qwen3_tts::Synthesizer::MAX_FRAMES * 1920 * 4;

#[derive(Args)]
pub(crate) struct Options {
    /// Local 0.6B CustomVoice bundle or Hugging Face repository ID.
    #[arg(long)]
    model: String,
    #[arg(long)]
    text: String,
    /// A stock speaker name from the checkpoint configuration.
    #[arg(long, default_value = "ryan")]
    voice: String,
    #[arg(long, default_value = "english")]
    language: String,
    #[arg(long, default_value = "cpu")]
    device: DeviceSelector,
    /// Hub revision (default: main).
    #[arg(long)]
    revision: Option<Box<str>>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    offline: bool,
    /// Complete audio frames; each frame is 0.08 seconds. Maximum 300.
    #[arg(long, default_value_t = 125)]
    max_frames: usize,
    #[arg(long, default_value_t = 1.05)]
    repetition_penalty: f32,
    /// Use greedy selection for both semantic and residual codes.
    #[arg(long)]
    greedy: bool,
    #[arg(long)]
    talker_greedy: bool,
    #[arg(long)]
    predictor_greedy: bool,
    #[arg(long, default_value_t = 0.9)]
    temperature: f64,
    #[arg(long, default_value_t = 50)]
    top_k: usize,
    #[arg(long, default_value_t = 1.0)]
    top_p: f64,
    #[arg(long, default_value_t = 0.9)]
    predictor_temperature: f64,
    #[arg(long, default_value_t = 50)]
    predictor_top_k: usize,
    #[arg(long, default_value_t = 1.0)]
    predictor_top_p: f64,
    /// Replays native sampling with the same logits/options; not PyTorch RNG.
    #[arg(long)]
    seed: Option<u64>,
    /// New WAV file. Existing files are never overwritten.
    #[arg(long)]
    output: PathBuf,
}

#[cfg(feature = "audio-io")]
pub(crate) async fn run(options: Options) -> anyhow::Result<()> {
    use anyhow::{
        Context,
        ensure,
    };
    use clumsy_transformer::{
        HubRuntime,
        PretrainedOptions,
        qwen::qwen3_tts::{
            SynthesisOptions,
            Synthesizer,
            generator::{
                CodeSelection,
                GenerationOptions,
            },
        },
    };
    use std::io::Write;
    use std::num::NonZeroUsize;
    ensure!(
        !options.output.exists(),
        "output file already exists: {}",
        options.output.display()
    );
    let synthesizer = Synthesizer::resolve(
        &options.model,
        PretrainedOptions {
            revision: options.revision,
            cache_dir: options.cache_dir,
            local_files_only: options.offline,
            hub_runtime: HubRuntime::CurrentTokio,
            ..Default::default()
        },
    )
    .await?;
    let generation = GenerationOptions {
        max_frames: options.max_frames,
        repetition_penalty: options.repetition_penalty,
        talker: if options.greedy || options.talker_greedy {
            CodeSelection::Greedy
        } else {
            CodeSelection::Sample {
                temperature: options.temperature,
                top_k: NonZeroUsize::new(options.top_k),
                top_p: options.top_p,
            }
        },
        predictor: if options.greedy || options.predictor_greedy {
            CodeSelection::Greedy
        } else {
            CodeSelection::Sample {
                temperature: options.predictor_temperature,
                top_k: NonZeroUsize::new(options.predictor_top_k),
                top_p: options.predictor_top_p,
            }
        },
        seed: options.seed,
    };
    synthesizer.validate_request(
        &options.text,
        clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&options.voice),
        &options.language,
        &generation,
    )?;
    let device = options.device.open().context("open speech device")?;
    let started = std::time::Instant::now();
    let result = synthesizer
        .synthesize(
            &options.text,
            clumsy_transformer::qwen::qwen3_tts::Voice::Preset(&options.voice),
            &options.language,
            device.clone(),
            SynthesisOptions {
                generation,
                ..Default::default()
            },
        )
        .await;
    crate::drain(device).await?;
    let speech = result?;
    let wav = encode_wav(&speech.samples, speech.sample_rate)?;
    let mut file =
        std::fs::File::create_new(&options.output).with_context(|| format!("create {}", options.output.display()))?;
    file.write_all(&wav).context("write speech WAV")?;
    println!(
        "{}",
        serde_json::json!({"output":options.output,"sample_rate":speech.sample_rate,
        "channels":1,"frames":speech.frames,"samples":speech.samples.len(),"seed":speech.seed,
        "duration_seconds":speech.samples.len() as f64 / f64::from(speech.sample_rate),
        "finish_reason":finish_reason(speech.finish_reason),"elapsed_seconds":started.elapsed().as_secs_f64()})
    );
    Ok(())
}
#[cfg(not(feature = "audio-io"))]
pub(crate) async fn run(_: Options) -> anyhow::Result<()> {
    anyhow::bail!("this executable requires audio-io for speech synthesis")
}

#[cfg(feature = "audio-io")]
pub(crate) fn finish_reason(reason: clumsy_transformer::qwen::qwen3_tts::generator::FinishReason) -> &'static str {
    use clumsy_transformer::qwen::qwen3_tts::generator::FinishReason;
    match reason {
        FinishReason::Eos => "stop",
        FinishReason::Length => "length",
    }
}

/// IEEE F32 mono WAV preserves every native sample and its 24-kHz clock. The
/// fact chunk records frame count for the non-integer PCM format. No resampling,
/// amplitude normalization or lossy sample-format conversion occurs here.
#[cfg(any(feature = "audio-io", test))]
pub(crate) fn encode_wav(samples: &[f32], sample_rate: u32) -> anyhow::Result<Vec<u8>> {
    use anyhow::{
        Context,
        ensure,
    };
    ensure!(
        sample_rate == 24_000 && !samples.is_empty() && samples.len() <= 300 * 1920,
        "speech WAV requires 1..=576000 native 24000-Hz samples"
    );
    ensure!(
        samples.iter().all(|sample| sample.is_finite() && sample.abs() <= 1.),
        "speech WAV samples must be finite normalized F32"
    );
    let data = u32::try_from(samples.len().checked_mul(4).context("speech WAV extent overflow")?)?;
    let mut bytes = Vec::with_capacity(data as usize + 56);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(data + 48).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&3u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&32u16.to_le_bytes());
    bytes.extend_from_slice(b"fact");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn waveform_keeps_native_bits_and_whisper_owns_resampling() -> anyhow::Result<()> {
        let samples: Vec<_> = (0..1920).map(|i| ((i as f32) * 0.073).sin() * 0.5).collect();
        let wav = encode_wav(&samples, 24_000)?;
        assert_eq!(wav.len(), 56 + samples.len() * 4);
        for (actual, expected) in wav[56..].as_chunks::<4>().0.iter().zip(&samples) {
            assert_eq!(u32::from_le_bytes(*actual), expected.to_bits());
        }
        let whisper = crate::audio_input::decode_wav(&wav)?;
        assert_eq!(whisper.samples.len(), 1280);
        assert_eq!(whisper.duration_seconds, 0.08);
        assert!(encode_wav(&[f32::NAN], 24_000).is_err());
        assert!(encode_wav(&samples, 16_000).is_err());
        Ok(())
    }
}
