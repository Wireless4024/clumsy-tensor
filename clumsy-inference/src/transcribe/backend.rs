//! Concrete recognition backends selected from checkpoint metadata.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::resource::MemoryPolicy;
use clumsy_tensor::Device;
use clumsy_transformer::{
    PretrainedOptions,
    progress::LoadProgress,
    qwen::qwen3_asr,
    whisper,
};
use serde::Serialize;
use serde_json::{
    Value,
    json,
};
use std::{
    io::Read,
    path::Path,
};

pub(crate) enum Recognizer {
    Whisper(Box<whisper::Transcriber>, Option<clumsy_nn::peft::AdapterFile>),
    Qwen3Asr(Box<qwen3_asr::Transcriber>, Option<clumsy_nn::peft::AdapterFile>),
}

pub(crate) struct Request {
    pub max_new_tokens: usize,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub weight_budget: u64,
    pub phase_memory: MemoryPolicy,
    pub retained_host_bytes: u64,
    pub progress: Option<LoadProgress>,
    pub workspace_bytes: u64,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            language: None,
            prompt: None,
            weight_budget: u64::MAX,
            phase_memory: MemoryPolicy::default(),
            retained_host_bytes: 0,
            progress: None,
            workspace_bytes: 0,
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Transcription {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub tokens: Vec<u32>,
    pub finish_reason: String,
    pub duration_seconds: f64,
}

impl Recognizer {
    /// Reject impossible requests before resolving a model. Each loaded backend
    /// can impose a smaller limit based on its decoder context.
    pub const MAX_NEW_TOKENS: usize = qwen3_asr::Transcriber::MAX_NEW_TOKENS;
    pub async fn resolve(identifier: &str, options: PretrainedOptions) -> Result<Self> {
        let path = Path::new(identifier);
        let (config, options) = if path.exists() {
            let directory = if path.is_dir() {
                path
            } else {
                path.parent().context("recognition weights lack parent")?
            };
            (read_config(&directory.join("config.json"))?, options)
        } else {
            ensure!(
                !path.is_absolute() && !identifier.starts_with('.'),
                "local recognition source does not exist"
            );
            hub_config(identifier, options).await?
        };
        match config.get("model_type").and_then(Value::as_str) {
            Some("whisper") => Ok(Self::Whisper(
                Box::new(whisper::Transcriber::resolve(identifier, options).await?),
                None,
            )),
            Some("qwen3_asr") => Ok(Self::Qwen3Asr(
                Box::new(qwen3_asr::Transcriber::resolve(identifier, options).await?),
                None,
            )),
            _ => anyhow::bail!("recognition requires Whisper or native HF Qwen3-ASR metadata"),
        }
    }

    pub async fn set_projector_adapter(&mut self, directory: &Path) -> Result<()> {
        let Self::Qwen3Asr(model, adapter) = self else {
            anyhow::bail!("projector_adapter requires a Qwen3-ASR source");
        };
        ensure!(directory.is_dir(), "projector_adapter must be a local PEFT directory");
        let file = clumsy_nn::peft::AdapterFile::open(directory).await?;
        model.config().validate_projector_adapter(&file)?;
        *adapter = Some(file);
        Ok(())
    }

    pub async fn set_decoder_adapter(&mut self, directory: &Path) -> Result<()> {
        let Self::Whisper(model, adapter) = self else {
            anyhow::bail!("decoder_adapter requires a Whisper source");
        };
        ensure!(directory.is_dir(), "decoder_adapter must be a local PEFT directory");
        let file = clumsy_nn::peft::AdapterFile::open(directory).await?;
        model.config().validate_decoder_adapter(&file)?;
        *adapter = Some(file);
        Ok(())
    }

    pub fn max_new_tokens(&self) -> usize {
        match self {
            Self::Whisper(model, _) => model.config().max_target_positions.saturating_sub(2).min(446),
            Self::Qwen3Asr(..) => qwen3_asr::Transcriber::MAX_NEW_TOKENS,
        }
    }

    pub fn capabilities(&self) -> Value {
        let (architecture, languages, detection, prompt, dtype, cached) = match self {
            Self::Whisper(..) => ("whisper", vec!["en"], false, false, "f32", false),
            Self::Qwen3Asr(..) => (
                "qwen3_asr",
                qwen3_asr::LANGUAGES.iter().map(|(code, _)| *code).collect(),
                true,
                true,
                "bf16",
                true,
            ),
        };
        json!({"task":"audio_transcription", "architecture":architecture, "languages":languages,
            "language_detection":detection, "prompt":prompt, "timestamps":false,
            "formats":["audio/wav","audio/webm"], "sample_rate":crate::audio_input::SAMPLE_RATE,
            "input_sample_rate":{"min":8000,"max":crate::audio_input::MAX_INPUT_RATE}, "channels":1,
            "max_duration_seconds":crate::audio_input::MAX_SECONDS, "max_new_tokens":self.max_new_tokens(),
            "dtype":dtype, "cached_decoding":cached})
    }

    pub fn validate_request(
        &self,
        samples: usize,
        maximum: usize,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<()> {
        ensure!(
            (1..=crate::audio_input::MAX_SAMPLES).contains(&samples),
            "audio exceeds the short-form sample limit"
        );
        ensure!(
            (1..=self.max_new_tokens()).contains(&maximum),
            "output token limit exceeds recognition backend capacity"
        );
        match self {
            Self::Whisper(..) => validate_whisper_controls(language, prompt),
            Self::Qwen3Asr(model, _) => model.validate_request(samples, maximum, language, prompt),
        }
    }

    pub async fn transcribe(&self, samples: &[f32], device: Device, request: Request) -> Result<Transcription> {
        self.validate_request(
            samples.len(),
            request.max_new_tokens,
            request.language.as_deref(),
            request.prompt.as_deref(),
        )?;
        match self {
            Self::Whisper(model, adapter) => {
                let result = model
                    .transcribe(
                        samples,
                        device,
                        whisper::TranscribeOptions {
                            max_new_tokens: request.max_new_tokens,
                            load: whisper::LoadOptions {
                                adapter: adapter.clone(),
                                weight_budget: request.weight_budget,
                                phase_memory: request.phase_memory,
                                retained_host_bytes: request.retained_host_bytes,
                                progress: request.progress,
                                ..Default::default()
                            },
                            workspace_bytes: request.workspace_bytes,
                        },
                    )
                    .await?;
                Ok(Transcription {
                    text: result.text,
                    language: Some("English".into()),
                    tokens: result.tokens,
                    finish_reason: result.finish_reason,
                    duration_seconds: result.duration_seconds,
                })
            }
            Self::Qwen3Asr(model, adapter) => {
                let result = model
                    .transcribe(
                        samples,
                        device,
                        qwen3_asr::TranscribeOptions {
                            max_new_tokens: request.max_new_tokens,
                            language: request.language,
                            prompt: request.prompt,
                            load: qwen3_asr::LoadOptions {
                                adapter: adapter.clone(),
                                weight_budget: request.weight_budget,
                                phase_memory: request.phase_memory,
                                retained_host_bytes: request.retained_host_bytes,
                                progress: request.progress,
                                ..Default::default()
                            },
                            workspace_bytes: request.workspace_bytes,
                        },
                    )
                    .await?;
                Ok(Transcription {
                    text: result.text,
                    language: result.language,
                    tokens: result.tokens,
                    finish_reason: result.finish_reason,
                    duration_seconds: result.duration_seconds,
                })
            }
        }
    }
}

fn validate_whisper_controls(language: Option<&str>, prompt: Option<&str>) -> Result<()> {
    ensure!(
        language.is_none_or(|value| value.eq_ignore_ascii_case("en") || value.eq_ignore_ascii_case("English")),
        "the selected Whisper backend supports English only"
    );
    ensure!(
        prompt.is_none(),
        "the selected Whisper backend does not support a context prompt"
    );
    Ok(())
}

fn read_config(path: &Path) -> Result<Value> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= 1024 * 1024,
        "recognition configuration exceeds metadata limit"
    );
    Ok(serde_json::from_slice(&bytes)?)
}

#[cfg(feature = "hf-hub")]
async fn hub_config(identifier: &str, mut options: PretrainedOptions) -> Result<(Value, PretrainedOptions)> {
    let (hub, path) =
        clumsy_transformer::pretrained::HubFiles::resolve(identifier, options.clone(), "config.json").await?;
    options.revision = Some(hub.revision().into());
    Ok((read_config(&path)?, options))
}
#[cfg(not(feature = "hf-hub"))]
async fn hub_config(_: &str, _: PretrainedOptions) -> Result<(Value, PretrainedOptions)> {
    anyhow::bail!("Hub recognition IDs require hf-hub; supply a local checkpoint")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whisper_controls_remain_explicit() -> Result<()> {
        validate_whisper_controls(None, None)?;
        validate_whisper_controls(Some("en"), None)?;
        assert!(validate_whisper_controls(Some("fr"), None).is_err());
        assert!(validate_whisper_controls(None, Some("hotwords")).is_err());
        Ok(())
    }
}
