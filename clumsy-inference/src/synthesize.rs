//! Native-rate speech output shared by the CLI and HTTP adapter.
use clap::Args;
use clumsy_tensor::DeviceSelector;
#[cfg(any(feature = "audio-io", test))]
use clumsy_transformer::qwen::qwen3_tts::SAMPLE_RATE;
use clumsy_transformer::qwen::qwen3_tts::{
    SAMPLES_PER_FRAME,
    Synthesizer,
    generator::{
        CodeSelection,
        GenerationOptions,
    },
};
use std::path::PathBuf;

const WAV_HEADER_BYTES: usize = 56;
pub(crate) const MAX_WAV_BYTES: usize = wav_bytes(Synthesizer::MAX_FRAMES);

/// Reserve a mono F32 WAV for an admitted frame limit, including the fact chunk.
pub(crate) const fn wav_bytes(frames: usize) -> usize {
    WAV_HEADER_BYTES + frames * SAMPLES_PER_FRAME * size_of::<f32>()
}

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
    #[arg(long, default_value_t = GenerationOptions::default().max_frames)]
    max_frames: usize,
    #[arg(long, default_value_t = GenerationOptions::default().repetition_penalty)]
    repetition_penalty: f32,
    /// Use greedy selection for both semantic and residual codes.
    #[arg(long)]
    greedy: bool,
    #[arg(long)]
    talker_greedy: bool,
    #[arg(long)]
    predictor_greedy: bool,
    #[arg(long, default_value_t = CodeSelection::DEFAULT_TEMPERATURE)]
    temperature: f64,
    #[arg(long, default_value_t = CodeSelection::DEFAULT_TOP_K)]
    top_k: usize,
    #[arg(long, default_value_t = CodeSelection::DEFAULT_TOP_P)]
    top_p: f64,
    #[arg(long, default_value_t = CodeSelection::DEFAULT_TEMPERATURE)]
    predictor_temperature: f64,
    #[arg(long, default_value_t = CodeSelection::DEFAULT_TOP_K)]
    predictor_top_k: usize,
    #[arg(long, default_value_t = CodeSelection::DEFAULT_TOP_P)]
    predictor_top_p: f64,
    /// Replays native sampling with the same logits/options; not PyTorch RNG.
    #[arg(long)]
    seed: Option<u64>,
    /// New WAV file. Existing files are never overwritten.
    #[arg(long)]
    output: PathBuf,
}

#[cfg(feature = "audio-io")]
impl Options {
    fn generation(&self) -> GenerationOptions {
        GenerationOptions {
            max_frames: self.max_frames,
            repetition_penalty: self.repetition_penalty,
            talker: CodeSelection::from_controls(
                !(self.greedy || self.talker_greedy),
                self.temperature,
                self.top_k,
                self.top_p,
            ),
            predictor: CodeSelection::from_controls(
                !(self.greedy || self.predictor_greedy),
                self.predictor_temperature,
                self.predictor_top_k,
                self.predictor_top_p,
            ),
            seed: self.seed,
        }
    }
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
            Voice,
        },
    };
    use std::io::Write;
    ensure!(
        !options.output.exists(),
        "output file already exists: {}",
        options.output.display()
    );
    let generation = options.generation();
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
    synthesizer.validate_request(
        &options.text,
        Voice::Preset(&options.voice),
        &options.language,
        &generation,
    )?;
    let device = options.device.open().context("open speech device")?;
    let started = std::time::Instant::now();
    let result = synthesizer
        .synthesize(
            &options.text,
            Voice::Preset(&options.voice),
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

/// The exact native format doubles as the signature for retained voice previews.
/// Both callers bound the sample count by the synthesis limit first.
#[cfg(any(feature = "audio-io", test))]
pub(crate) fn wav_header(samples: usize) -> [u8; WAV_HEADER_BYTES] {
    let data = (samples * size_of::<f32>()) as u32;
    let mut header = [0; WAV_HEADER_BYTES];
    header[..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&(data + WAV_HEADER_BYTES as u32 - 8).to_le_bytes());
    header[8..16].copy_from_slice(b"WAVEfmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&3u16.to_le_bytes());
    header[22..24].copy_from_slice(&1u16.to_le_bytes());
    header[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    header[28..32].copy_from_slice(&(SAMPLE_RATE * 4).to_le_bytes());
    header[32..34].copy_from_slice(&4u16.to_le_bytes());
    header[34..36].copy_from_slice(&32u16.to_le_bytes());
    header[36..40].copy_from_slice(b"fact");
    header[40..44].copy_from_slice(&4u32.to_le_bytes());
    header[44..48].copy_from_slice(&(samples as u32).to_le_bytes());
    header[48..52].copy_from_slice(b"data");
    header[52..56].copy_from_slice(&data.to_le_bytes());
    header
}

/// IEEE F32 mono WAV preserves every native sample and its 24-kHz clock. The
/// fact chunk records frame count for the non-integer PCM format. No resampling,
/// amplitude normalization or lossy sample-format conversion occurs here.
#[cfg(any(feature = "audio-io", test))]
pub(crate) fn encode_wav(samples: &[f32], sample_rate: u32) -> anyhow::Result<Vec<u8>> {
    use anyhow::ensure;
    ensure!(
        sample_rate == SAMPLE_RATE && (1..=Synthesizer::MAX_SAMPLES).contains(&samples.len()),
        "speech WAV requires 1..={} native {SAMPLE_RATE}-Hz samples",
        Synthesizer::MAX_SAMPLES
    );
    ensure!(
        samples.iter().all(|sample| sample.is_finite() && sample.abs() <= 1.),
        "speech WAV samples must be finite normalized F32"
    );
    let mut bytes = Vec::with_capacity(WAV_HEADER_BYTES + size_of_val(samples));
    bytes.extend_from_slice(&wav_header(samples.len()));
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "audio-io")]
    #[test]
    fn cli_keeps_stage_defaults_and_greedy_overrides() -> anyhow::Result<()> {
        use clap::Parser;
        let parse = |extra: &[&str]| -> anyhow::Result<GenerationOptions> {
            let args = [
                "clumsy-inference",
                "synthesize",
                "--model",
                "voice",
                "--text",
                "Hi",
                "--output",
                "sample.wav",
            ];
            let cli = crate::Cli::try_parse_from(args.into_iter().chain(extra.iter().copied()))?;
            let crate::Command::Synthesize(options) = cli.command else {
                unreachable!()
            };
            Ok(options.generation())
        };
        let defaults = parse(&[])?;
        assert_eq!((defaults.max_frames, defaults.repetition_penalty), (125, 1.05));
        assert_eq!(defaults.talker, CodeSelection::default());
        assert_eq!(defaults.predictor, defaults.talker);
        let split = parse(&["--predictor-greedy", "--top-k", "0"])?;
        assert!(matches!(split.talker, CodeSelection::Sample { top_k: None, .. }));
        assert_eq!(split.predictor, CodeSelection::Greedy);
        let greedy = parse(&["--greedy"])?;
        assert_eq!(
            (greedy.talker, greedy.predictor),
            (CodeSelection::Greedy, CodeSelection::Greedy)
        );
        Ok(())
    }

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
