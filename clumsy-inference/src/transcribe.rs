//! CLI for the bounded native recognition backends.
use clap::{
    Args,
    ValueEnum,
};
use clumsy_tensor::DeviceSelector;
use std::path::PathBuf;

#[cfg(feature = "audio-io")]
pub(crate) mod backend;

#[derive(Clone, Copy, ValueEnum)]
enum Output {
    Text,
    Json,
}

#[derive(Args)]
pub(crate) struct Options {
    /// Local native HF Whisper/Qwen3-ASR directory or Hugging Face repository ID.
    #[arg(long)]
    model: String,
    /// Mono PCM16/F32 WAV (8–48 kHz) or mono/stereo WebM/Opus, at most 30 seconds.
    #[arg(long)]
    audio: PathBuf,
    #[arg(long, default_value = "cpu")]
    device: DeviceSelector,
    /// Hub revision (default: main).
    #[arg(long)]
    revision: Option<Box<str>>,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    offline: bool,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
    /// Optional ISO language code or full name; Qwen3-ASR detects it when omitted.
    #[arg(long)]
    language: Option<String>,
    /// Qwen3-ASR context/hotwords, at most 4096 UTF-8 bytes.
    #[arg(long)]
    prompt: Option<String>,
    /// Text prints a length-stop notice to stderr; JSON includes finish_reason.
    #[arg(long, value_enum, default_value = "text")]
    output: Output,
}

#[cfg(feature = "audio-io")]
pub(crate) async fn run(options: Options) -> anyhow::Result<()> {
    use crate::audio_input::{
        MAX_AUDIO_BYTES,
        decode_audio,
    };
    use anyhow::{
        Context,
        ensure,
    };
    use backend::{
        Recognizer,
        Request,
    };
    use clumsy_transformer::{
        HubRuntime,
        PretrainedOptions,
    };
    use std::{
        fs::File,
        io::Read,
    };

    ensure!(
        (1..=Recognizer::MAX_NEW_TOKENS).contains(&options.max_new_tokens),
        "max-new-tokens must be in 1..={} and fit the selected backend",
        Recognizer::MAX_NEW_TOKENS
    );
    let file = File::open(&options.audio).with_context(|| format!("open {}", options.audio.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_AUDIO_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .context("read bounded audio")?;
    let audio = decode_audio(&bytes)?;
    drop(bytes);
    let transcriber = Recognizer::resolve(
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
    transcriber.validate_request(
        audio.samples.len(),
        options.max_new_tokens,
        options.language.as_deref(),
        options.prompt.as_deref(),
    )?;
    let device = options.device.open().context("open transcription device")?;
    let result = transcriber
        .transcribe(
            &audio.samples,
            device.clone(),
            Request {
                max_new_tokens: options.max_new_tokens,
                language: options.language,
                prompt: options.prompt,
                ..Default::default()
            },
        )
        .await;
    // Drain accepted native work even when loading or transcription failed.
    crate::drain(device).await?;
    let mut result = result?;
    result.duration_seconds = audio.duration_seconds;
    match options.output {
        Output::Json => println!("{}", serde_json::to_string(&result)?),
        Output::Text => {
            println!("{}", result.text);
            if result.finish_reason == "length" {
                eprintln!("Transcription stopped at the configured token limit (finish_reason=length).");
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "audio-io"))]
pub(crate) async fn run(_: Options) -> anyhow::Result<()> {
    anyhow::bail!("this executable requires the audio-io feature for transcription")
}
