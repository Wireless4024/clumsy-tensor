//! Bounded greedy recognition. Resolution captures a checkpoint, not a device;
//! a prepared request owns just its controls, prefix and shared source handles.
use crate::{
    AUDIO_SAMPLE_RATE,
    MAX_AUDIO_SAMPLES,
    PretrainedOptions,
    ResidentOptions,
    pretrained::RootCheckpoint,
    progress::LoadStage,
    qwen::qwen3_asr,
    whisper,
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    Placement,
    U24,
    peft::AdapterFile,
    resource::{
        Arena,
        Phase,
        add,
        bytes,
    },
};
use serde::Serialize;
use std::rc::Rc;

/// Immutable metadata, tokenizer and file-backed weights. Each request loads
/// its own model. Keep the captured checkpoint files immutable while in use.
#[derive(Clone)]
pub enum Recognizer {
    Whisper(Rc<whisper::Transcriber>),
    Qwen3Asr(Rc<qwen3_asr::Transcriber>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterKind {
    Decoder,
    Projector,
}

/// Facts about a resolved model, independent of transport and input codecs.
#[derive(Clone, Copy, Debug)]
pub struct Capabilities {
    pub architecture: &'static str,
    /// ISO codes paired with their canonical language names.
    pub languages: &'static [(&'static str, &'static str)],
    pub language_detection: bool,
    pub prompt: bool,
    pub max_new_tokens: usize,
    pub dtype: &'static str,
    pub cached_decoding: bool,
    pub adapter: AdapterKind,
}

#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    pub max_new_tokens: usize,
    /// ISO code or canonical name. Omit for the backend's default or detection.
    pub language: Option<Box<str>>,
    /// Qwen3-ASR context/hotwords (up to 4096 UTF-8 bytes).
    pub prompt: Option<Box<str>>,
    pub load: ResidentOptions,
    /// Frozen PEFT factors for the selected backend's supported projections.
    pub adapter: Option<AdapterFile>,
    /// Extra simultaneous device scratch, beyond the explicit working tensors.
    pub workspace_bytes: u64,
}
impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: Self::DEFAULT_MAX_NEW_TOKENS,
            language: None,
            prompt: None,
            load: ResidentOptions::default(),
            adapter: None,
            workspace_bytes: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted EOS.
    Stop,
    /// Partial output at the requested token limit.
    Length,
}
impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}
impl Serialize for FinishReason {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

#[derive(Debug, Serialize)]
pub struct Transcription {
    pub text: Box<str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<Box<str>>,
    /// Generated IDs including EOS when reached, excluding the input prefix.
    pub tokens: Box<[u32]>,
    pub finish_reason: FinishReason,
    pub duration_seconds: f64,
}

/// Device-independent preflight. The prefix cannot be used with a different
/// tokenizer, audio extent or token limit, even if queued for later execution.
pub struct PreparedTranscription {
    recognizer: Recognizer,
    samples: usize,
    prefix: Vec<U24>,
    options: TranscribeOptions,
}

impl Recognizer {
    /// Upper bound before source resolution. The selected model can allow less.
    pub const MAX_NEW_TOKENS: usize = qwen3_asr::Transcriber::MAX_NEW_TOKENS;

    /// Resolve a local directory, weight file/index, or Hub repository root.
    /// Hub sidecars and weights use the snapshot selected by `config.json`.
    pub async fn resolve(identifier: &str, options: PretrainedOptions) -> Result<Self> {
        Self::from_checkpoint(RootCheckpoint::resolve(identifier, options).await?).await
    }

    pub async fn from_checkpoint(checkpoint: RootCheckpoint) -> Result<Self> {
        match checkpoint.model_type() {
            Some(whisper::MODEL_TYPE) => Ok(Self::Whisper(Rc::new(
                whisper::Transcriber::from_checkpoint(checkpoint).await?,
            ))),
            Some(qwen3_asr::MODEL_TYPE) => Ok(Self::Qwen3Asr(Rc::new(
                qwen3_asr::Transcriber::from_checkpoint(checkpoint).await?,
            ))),
            _ => anyhow::bail!("recognition requires Whisper or native HF Qwen3-ASR metadata"),
        }
    }

    pub fn capabilities(&self) -> Capabilities {
        match self {
            Self::Whisper(model) => model.capabilities(),
            Self::Qwen3Asr(model) => model.capabilities(),
        }
    }

    /// Check a captured adapter before publishing a configuration. Model loading
    /// also enforces this for callers supplying factors directly with a request.
    pub fn validate_adapter(&self, adapter: &AdapterFile) -> Result<()> {
        match self {
            Self::Whisper(model) => model.config().validate_decoder_adapter(adapter),
            Self::Qwen3Asr(model) => model.config().validate_projector_adapter(adapter),
        }
    }

    /// Validate controls and prepare the decoder prefix before opening a device.
    pub fn validate_request(&self, samples: usize, options: TranscribeOptions) -> Result<PreparedTranscription> {
        ensure!(
            (1..=MAX_AUDIO_SAMPLES).contains(&samples),
            "audio exceeds the short-form sample limit"
        );
        ensure!(
            (1..=self.capabilities().max_new_tokens).contains(&options.max_new_tokens),
            "output token limit exceeds recognition backend capacity"
        );
        ensure!(
            options.workspace_bytes <= isize::MAX as u64,
            "transcription workspace extent overflow"
        );
        let prefix = match self {
            Self::Whisper(model) => model.request_prefix(&options)?,
            Self::Qwen3Asr(model) => model.request_prefix(samples, &options)?,
        };
        Ok(PreparedTranscription {
            recognizer: self.clone(),
            samples,
            prefix,
            options,
        })
    }

    /// Validate and transcribe normalized mono 16-kHz PCM on an already open
    /// device. See [`PreparedTranscription::transcribe`] for cleanup obligations.
    pub async fn transcribe(
        &self,
        samples: &[f32],
        device: Device,
        options: TranscribeOptions,
    ) -> Result<Transcription> {
        self.validate_request(samples.len(), options)?
            .transcribe(samples, device)
            .await
    }
}

impl PreparedTranscription {
    /// The actual decoder input, including audio placeholders for Qwen3-ASR.
    pub fn prefix(&self) -> &[U24] {
        &self.prefix
    }

    /// A scheduler may only know its retained bytes and progress sink when the
    /// device becomes available. Neither affects the prepared prefix.
    pub fn load_mut(&mut self) -> &mut ResidentOptions {
        &mut self.options.load
    }

    /// Consume the prepared prefix with normalized mono 16-kHz PCM. On success,
    /// failure or cancellation, drain accepted file reads (e.g. in a nested
    /// runtime scope), then synchronize the device before releasing admission.
    /// Dropping the future alone can leave staging buffers in use.
    pub async fn transcribe(self, samples: &[f32], device: Device) -> Result<Transcription> {
        ensure!(
            samples.len() == self.samples,
            "audio length differs from transcription preflight"
        );
        ensure!(
            samples.iter().all(|v| v.is_finite() && v.abs() <= 1.),
            "transcription samples must be finite normalized F32 in [-1,1]"
        );
        match self.recognizer {
            Recognizer::Whisper(model) => model.transcribe(samples, device, self.prefix, self.options).await,
            Recognizer::Qwen3Asr(model) => model.transcribe(samples, device, self.prefix, self.options).await,
        }
    }
}

impl TranscribeOptions {
    pub const DEFAULT_MAX_NEW_TOKENS: usize = 128;

    pub(crate) fn finish(
        &self,
        samples: usize,
        text: String,
        language: Option<Box<str>>,
        tokens: Vec<u32>,
        finish_reason: FinishReason,
    ) -> Transcription {
        self.stage(LoadStage::Completed);
        Transcription {
            text: text.into(),
            language,
            tokens: tokens.into(),
            finish_reason,
            duration_seconds: samples as f64 / AUDIO_SAMPLE_RATE as f64,
        }
    }

    pub(crate) fn stage(&self, stage: LoadStage) {
        if let Some(progress) = &self.load.progress {
            progress.stage(stage);
        }
    }

    /// PCM, immutable mel bank, host logits, prefix storage, generated IDs and
    /// rendering temporaries coexist with the caller's declared backing.
    pub(crate) fn retain_host(
        &mut self,
        samples: usize,
        filters: usize,
        vocabulary: usize,
        prefix_storage: usize,
        rendering_bytes: u64,
    ) -> Result<()> {
        self.load.retained_host_bytes = add(&[
            self.load.retained_host_bytes,
            bytes(4, &[samples])?,
            bytes(4, &[filters])?,
            bytes(4, &[vocabulary])?,
            bytes(std::mem::size_of::<U24>() as u64, &[prefix_storage])?,
            bytes(4, &[self.max_new_tokens])?,
            rendering_bytes,
            bytes(1, &[self.prompt.as_deref().map_or(0, str::len)])?,
        ])?;
        Ok(())
    }

    pub(crate) fn admit(
        &self,
        placement: &Placement,
        device: &Device,
        architecture: &str,
        [frontend, encoder, decoder]: [u64; 3],
    ) -> Result<()> {
        let mut bundle = placement.resource_bundle()?;
        let base: Vec<_> = bundle.all_components().collect();
        let host = bundle.backing(
            "request/retained_host",
            Arena::Host { pinned: false },
            self.load.retained_host_bytes,
        );
        let staging = bundle.backing(
            "request/weight_staging",
            Arena::Host { pinned: true },
            placement.transfer_staging_bytes(device)?,
        );
        let extra = bundle.backing("request/extra_workspace", Arena::on(device)?, self.workspace_bytes);
        let common = bundle.component("request/common", [host, staging, extra])?;
        let mut phases = Vec::new();
        for (name, size) in [("frontend", frontend), ("encoder", encoder), ("decoder", decoder)] {
            let backing = bundle.backing(format!("request/{name}"), Arena::on(device)?, size);
            let component = bundle.component(format!("request/{name}"), [backing])?;
            let mut components = base.clone();
            components.extend([common, component]);
            phases.push(Phase::new(format!("{architecture}_{name}"), components));
        }
        let report = bundle.evaluate(&phases, &[host], self.load.phase_memory, |selector| {
            placement.resource_capacity(selector)
        })?;
        if let Some(progress) = &self.load.progress {
            progress.memory(bundle, report.clone());
        }
        report.require()
    }
}
