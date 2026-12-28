//! Metadata-only resolution and request-owned short-form greedy ASR.
use super::config::{
    add,
    bytes,
};
use super::{
    Config,
    Frontend,
    LoadOptions,
    Model,
    ProcessorConfig,
    TextProcessor,
    audio_rows,
};
use crate::{
    Logits,
    PretrainedOptions,
    audio,
    pretrained::{
        EosTokens,
        GreedyControls,
        read_bounded_json,
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Placement,
    Result,
    SourceArchive,
    Tensor,
    U24,
    resource::{
        Arena,
        Phase,
    },
};
use serde::{
    Deserialize,
    Serialize,
    de::IgnoredAny,
};
use std::path::{
    Path,
    PathBuf,
};

#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    pub max_new_tokens: usize,
    /// ISO code or canonical name. None asks the model to detect the language.
    pub language: Option<String>,
    /// Up to 4096 UTF-8 bytes of context/hotwords, rendered as system content.
    pub prompt: Option<String>,
    pub load: LoadOptions,
    pub workspace_bytes: u64,
}
impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            language: None,
            prompt: None,
            load: LoadOptions::default(),
            workspace_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Transcription {
    pub text: String,
    pub language: Option<String>,
    /// Generated IDs including EOS, when reached; excludes the input prompt.
    pub tokens: Vec<u32>,
    pub finish_reason: String,
    pub duration_seconds: f64,
}

/// Resolves processor metadata and captures file-backed weight handles without
/// opening a numerical device or reading weight payloads. Each call owns its
/// model, encoded audio, embeddings and exactly sized paged history.
pub struct Transcriber {
    config: Config,
    source: SourceArchive<'static>,
    text: TextProcessor,
    filters: Vec<f32>,
}
impl Transcriber {
    pub async fn resolve(identifier: impl AsRef<str>, options: PretrainedOptions) -> Result<Self> {
        let identifier = identifier.as_ref();
        ensure!(
            !identifier.is_empty() && options.subfolder().is_empty(),
            "ASR needs a nonempty source at the checkpoint root"
        );
        let path = Path::new(identifier);
        let (directory, weights) = if path.exists() {
            ensure!(
                path.is_dir() || path.is_file(),
                "ASR source must be a directory or regular file"
            );
            (
                if path.is_dir() {
                    path.to_owned()
                } else {
                    path.parent().context("ASR weight path has no parent")?.to_owned()
                },
                path.to_owned(),
            )
        } else {
            ensure!(
                !path.is_absolute() && !identifier.starts_with('.'),
                "local ASR source does not exist"
            );
            Self::hub(identifier, options).await?
        };
        let config = Config::from_json(read_bounded_json(&directory.join("config.json"), 1024 * 1024)?)?;
        config.supports()?;
        ProcessorConfig::from_json(read_bounded_json(
            &directory.join("processor_config.json"),
            1024 * 1024,
        )?)?;
        let generation = read_bounded_json(&directory.join("generation_config.json"), 1024 * 1024)?;
        validate_generation(&generation, &config.eos_token_id, config.pad_token_id)?;
        let text = TextProcessor::load(&directory, &config)?;
        let source = SourceArchive::open(weights).await?;
        ensure!(
            source.is_file_backed() && !source.is_gguf() && !source.tensors().is_empty(),
            "ASR requires nonempty file-backed BF16 safetensors"
        );
        for (name, tensor) in source.tensors() {
            ensure!(
                tensor.tensor_dtype()? == DType::BF16,
                "ASR tensor {name} must retain BF16 storage"
            );
        }
        Ok(Self {
            config,
            source,
            text,
            filters: audio::mel_filters(128)?,
        })
    }

    #[cfg(feature = "hf-hub")]
    async fn hub(identifier: &str, options: PretrainedOptions) -> Result<(PathBuf, PathBuf)> {
        let (hub, config) = crate::pretrained::HubFiles::resolve(identifier, options, "config.json").await?;
        // Validate the model contract before acquiring its weight payload.
        Config::from_json(read_bounded_json(&config, 1024 * 1024)?)?.supports()?;
        for name in [
            "processor_config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ] {
            hub.file(name).await?;
        }
        let weights = hub.file("model.safetensors").await?;
        Ok((
            config.parent().context("ASR Hub config lacks directory")?.to_owned(),
            weights,
        ))
    }
    #[cfg(not(feature = "hf-hub"))]
    async fn hub(_: &str, _: PretrainedOptions) -> Result<(PathBuf, PathBuf)> {
        anyhow::bail!("Hub ASR IDs require hf-hub; a local checkpoint also works")
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn text_processor(&self) -> &TextProcessor {
        &self.text
    }

    /// The short-form adapter bounds output independently of the model context.
    pub const MAX_NEW_TOKENS: usize = 512;

    pub fn validate_request(
        &self,
        samples: usize,
        max_new_tokens: usize,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<()> {
        self.request_prefix(samples, max_new_tokens, language, prompt)
            .map(|_| ())
    }

    fn request_prefix(
        &self,
        samples: usize,
        max_new_tokens: usize,
        language: Option<&str>,
        prompt: Option<&str>,
    ) -> Result<(Vec<U24>, usize)> {
        ensure!(
            (1..=audio::MAX_SAMPLES).contains(&samples),
            "ASR requires 1..=480000 mono 16-kHz samples"
        );
        ensure!(
            (1..=Self::MAX_NEW_TOKENS).contains(&max_new_tokens),
            "ASR max_new_tokens must be in 1..={}",
            Self::MAX_NEW_TOKENS
        );
        let prefix = self
            .text
            .prompt(audio_rows(samples.max(8000) / 160)?, language, prompt)?;
        let capacity = prefix
            .len()
            .checked_add(max_new_tokens - 1)
            .context("ASR context extent overflow")?;
        ensure!(
            capacity <= self.config.text_config.backbone.max_position_embeddings,
            "ASR audio, prompt and output exceed the decoder context"
        );
        Ok((prefix, capacity))
    }

    /// Caller cancellation must drain accepted file I/O and device work before
    /// releasing admission. A nested runtime scope can own the I/O cleanup;
    /// dropping this future alone is insufficient. No request state is retained.
    pub async fn transcribe(
        &self,
        samples: &[f32],
        device: Device,
        mut options: TranscribeOptions,
    ) -> Result<Transcription> {
        let (prefix, capacity) = self.request_prefix(
            samples.len(),
            options.max_new_tokens,
            options.language.as_deref(),
            options.prompt.as_deref(),
        )?;
        ensure!(
            samples.iter().all(|v| v.is_finite() && v.abs() <= 1.),
            "ASR samples must be finite normalized F32 in [-1,1]"
        );
        ensure!(
            options.workspace_bytes <= isize::MAX as u64,
            "ASR workspace extent overflow"
        );
        options.load.phase_memory.validate()?;
        let host = add(&[
            bytes(&[samples.len()], 4)?,
            bytes(&[self.filters.len()], 4)?,
            bytes(&[self.config.text_config.vocab_size], 4)?,
            bytes(&[prefix.len()], std::mem::size_of::<U24>() as u64)?,
            bytes(&[options.max_new_tokens], 4)?,
            bytes(&[options.max_new_tokens, self.text.decoded_token_bytes(), 3], 1)?,
            bytes(&[options.prompt.as_ref().map_or(0, String::len)], 1)?,
        ])?;
        options.load.retained_host_bytes = add(&[options.load.retained_host_bytes, host])?;
        let model = Model::from_archive_admitted(
            self.config.clone(),
            self.source.fork(),
            device.clone(),
            options.load.clone(),
            crate::ModelLoadOptions::default(),
            |placement| self.admit(placement, &device, samples.len(), prefix.len(), capacity, &options),
        )
        .await?;
        stage(&options, "audio_frontend");
        let (features, valid) = {
            let filters = Tensor::from_slice_on(&self.filters, &[128, 201], &device).await?;
            let frontend = Frontend::new(filters).await?;
            let waveform = Tensor::from_slice_on(samples, &[samples.len()], &device).await?;
            let (features, valid) = frontend.log_mel(&waveform).await?;
            (features.to_dtype(DType::BF16).await?, valid)
        };
        stage(&options, "audio_encoder");
        let encoded = model.encode(&features, valid).await?;
        drop(features);
        let embeddings = model.prepare_embeddings(&prefix, &encoded).await?;
        drop(encoded);
        let mut session = model.session(capacity).await?;
        stage(&options, "audio_prefill");
        let mut logits = session.forward_embeddings(&embeddings, Logits::Last).await?;
        drop(embeddings);
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        let mut finish_reason = "length";
        stage(&options, "audio_decoder");
        for index in 0..options.max_new_tokens {
            let scores = logits
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .contiguous()
                .await?;
            let token = next_token(&scores.as_slice::<f32>()?)?;
            generated.push(token);
            if self.config.eos_token_id.contains(&token) {
                finish_reason = "stop";
                break;
            }
            if index + 1 < options.max_new_tokens {
                logits = session
                    .append(&[U24::checked(token).context("ASR token exceeds U24")?], Logits::Last)
                    .await?;
            }
        }
        let parsed = self.text.decode(&generated, options.language.as_deref())?;
        stage(&options, "completed");
        Ok(Transcription {
            text: parsed.text,
            language: parsed.language,
            tokens: generated,
            finish_reason: finish_reason.into(),
            duration_seconds: samples.len() as f64 / 16000.,
        })
    }

    fn admit(
        &self,
        placement: &Placement,
        device: &Device,
        samples: usize,
        prefix: usize,
        capacity: usize,
        options: &TranscribeOptions,
    ) -> Result<()> {
        let a = &self.config.audio_config;
        let t = &self.config.text_config;
        let valid = samples.max(8000) / 160;
        let frames = valid.div_ceil(100) * 100;
        let rows = audio_rows(valid)?;
        let block = a.block();
        let window = rows.min(block.window_rows);
        let mut bundle = placement.resource_bundle()?;
        let base = bundle.all_components().collect::<Vec<_>>();
        let host = bundle.backing(
            "request/retained_host",
            Arena::Host { pinned: false },
            options.load.retained_host_bytes,
        );
        let staging = bundle.backing(
            "request/weight_staging",
            Arena::Host { pinned: true },
            placement.transfer_staging_bytes(device)?,
        );
        let extra = bundle.backing("request/extra_workspace", Arena::on(device)?, options.workspace_bytes);
        let common = bundle.component("request/common", [host, staging, extra])?;
        let frontend = add(&[
            bytes(&[samples], 4)?,
            bytes(&[samples.max(8000)], 4)?,
            bytes(&[400, 5], 4)?,
            bytes(&[201, valid + 1, 2], 4)?,
            bytes(&[201, valid, 3], 4)?,
            bytes(&[128, 201], 4)?,
            bytes(&[128, frames, 5], 4)?,
            bytes(&[128, frames], 2)?,
        ])?;
        // Chunks execute serially; account overlapping conv/bias/activation
        // outputs at the largest stage and all retained projected chunk rows.
        let encoder = add(&[
            bytes(&[128, frames], 2)?,
            bytes(&[a.downsample_hidden_size, 64, 50, 3], 2)?,
            bytes(&[13, a.downsample_hidden_size, 16], 2)?,
            bytes(&[rows, block.width, 12], 4)?,
            bytes(&[rows, block.intermediate, 3], 4)?,
            bytes(&[block.heads, rows, window, 3], 4)?,
            bytes(&[rows, t.backbone.hidden_size, 3], 2)?,
        ])?;
        let decoder = add(&[
            crate::qwen::dense::Cache::bytes(&t.backbone, capacity)?,
            bytes(&[rows, t.backbone.hidden_size], 2)?,
            bytes(&[prefix, t.backbone.hidden_size, 12], 4)?,
            bytes(&[prefix, t.backbone.intermediate_size, 3], 4)?,
            bytes(&[prefix, t.backbone.num_attention_heads, t.backbone.head_dim, 6], 4)?,
            bytes(&[t.backbone.num_attention_heads, prefix, capacity, 3], 4)?,
            bytes(&[t.vocab_size, 3], 4)?,
        ])?;
        let mut phases = Vec::new();
        for (name, size) in [("frontend", frontend), ("encoder", encoder), ("decoder", decoder)] {
            let backing = bundle.backing(format!("request/{name}"), Arena::on(device)?, size);
            let component = bundle.component(format!("request/{name}"), [backing])?;
            let mut components = base.clone();
            components.extend([common, component]);
            phases.push(Phase::new(format!("qwen3_asr_{name}"), components));
        }
        let report = bundle.evaluate(&phases, &[host], options.load.phase_memory, |selector| {
            placement.resource_capacity(selector)
        })?;
        if let Some(progress) = &options.load.progress {
            progress.memory(bundle, report.clone());
        }
        report.require()
    }
}

fn next_token(scores: &[f32]) -> Result<u32> {
    ensure!(
        !scores.is_empty() && scores.iter().all(|v| v.is_finite()),
        "ASR logits must be finite and nonempty"
    );
    let mut best = 0;
    for index in 1..scores.len() {
        if scores[index] > scores[best] {
            best = index;
        }
    }
    Ok(u32::try_from(best)?)
}

/// Qwen3-ASR keys outside the shared greedy controls. HF runs this model through the standard
/// `GenerationMixin`, with the prompt token IDs as the generation input. A saved `do_sample: true`
/// therefore samples, saved suppression lists apply, and the encoder-input penalties rescale or
/// ban prompt tokens. This transcriber implements none of them.
#[derive(Deserialize)]
struct Generation {
    do_sample: Option<bool>,
    encoder_repetition_penalty: Option<f64>,
    encoder_no_repeat_ngram_size: Option<u32>,
    suppress_tokens: Option<Box<[u32]>>,
    begin_suppress_tokens: Option<Box<[u32]>>,
    forced_decoder_ids: Option<Box<[IgnoredAny]>>,
    eos_token_id: Option<EosTokens>,
    pad_token_id: Option<u32>,
}

/// Refuses saved settings under which HF output would differ from this greedy loop.
/// A saved EOS must name `config.json`'s stop set. When it is absent or `null`, the
/// configured set still applies, whereas Transformers would stop only at the length limit.
fn validate_generation(value: &serde_json::Value, eos: &[u32], pad: u32) -> Result<()> {
    GreedyControls::require(value, "ASR")?;
    let generation = Generation::deserialize(value).context("parsing ASR generation configuration")?;
    for (field, neutral) in [
        ("do_sample", generation.do_sample != Some(true)),
        (
            "encoder_repetition_penalty",
            generation
                .encoder_repetition_penalty
                .is_none_or(|penalty| penalty == 1.),
        ),
        (
            "encoder_no_repeat_ngram_size",
            generation.encoder_no_repeat_ngram_size.is_none_or(|size| size == 0),
        ),
        (
            "suppress_tokens",
            generation.suppress_tokens.as_deref().is_none_or(<[u32]>::is_empty),
        ),
        (
            "begin_suppress_tokens",
            generation
                .begin_suppress_tokens
                .as_deref()
                .is_none_or(<[u32]>::is_empty),
        ),
        (
            "forced_decoder_ids",
            generation
                .forced_decoder_ids
                .as_deref()
                .is_none_or(<[IgnoredAny]>::is_empty),
        ),
    ] {
        ensure!(neutral, "unsupported ASR generation field {field}");
    }
    ensure!(
        generation.eos_token_id.as_ref().is_none_or(|ids| ids.same_set(eos)),
        "ASR generation EOS set disagrees with config"
    );
    ensure!(
        generation.pad_token_id.is_none_or(|id| id == pad),
        "ASR generation padding disagrees with config"
    );
    Ok(())
}

fn stage(options: &TranscribeOptions, name: &str) {
    if let Some(progress) = &options.load.progress {
        progress.stage(name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_config_compares_values_and_stop_sets() -> Result<()> {
        let (eos, pad) = ([151643, 151645], 151645);
        for neutral in [
            serde_json::json!({"do_sample":false,"eos_token_id":[151643,151645],"pad_token_id":151645,"max_new_tokens":512}),
            serde_json::json!({"repetition_penalty":1,"num_beams":null,"do_sample":null}),
            serde_json::json!({"eos_token_id":[151645,151643,151645]}),
            // A deliberate divergence: Transformers would stop only at the length limit, and this
            // transcriber keeps `config.json`'s set.
            serde_json::json!({"eos_token_id":null,"pad_token_id":null}),
            serde_json::json!({"suppress_tokens":[],"begin_suppress_tokens":null,"forced_decoder_ids":[],"bad_words_ids":null}),
            serde_json::json!({"encoder_repetition_penalty":1,"encoder_no_repeat_ngram_size":0}),
            serde_json::json!({"encoder_repetition_penalty":null,"encoder_no_repeat_ngram_size":null}),
            serde_json::json!({"stop_strings":[],"token_healing":false,"penalty_alpha":0,"max_time":null,
                "dola_layers":null}),
            // Whisper's segment thresholds; the standard generator never reads them.
            serde_json::json!({"no_speech_threshold":0.6,"logprob_threshold":-1.0,"compression_ratio_threshold":2.4}),
        ] {
            validate_generation(&neutral, &eos, pad).with_context(|| neutral.to_string())?;
        }
        for (field, value) in [
            ("do_sample", serde_json::json!(true)),
            ("num_beams", serde_json::json!(2)),
            ("repetition_penalty", serde_json::json!(1.1)),
            ("encoder_repetition_penalty", serde_json::json!(1.3)),
            ("encoder_no_repeat_ngram_size", serde_json::json!(3)),
            ("suppress_tokens", serde_json::json!([1])),
            ("begin_suppress_tokens", serde_json::json!([1])),
            ("forced_decoder_ids", serde_json::json!([[1, 2]])),
            ("stop_strings", serde_json::json!(["<|im_end|>"])),
            ("max_time", serde_json::json!(30)),
            ("token_healing", serde_json::json!(true)),
            ("penalty_alpha", serde_json::json!(0.6)),
            ("constraints", serde_json::json!([])),
            ("force_words_ids", serde_json::json!([[1]])),
            ("dola_layers", serde_json::json!("high")),
        ] {
            let mut active = serde_json::json!({});
            active[field] = value;
            let error = validate_generation(&active, &eos, pad)
                .err()
                .with_context(|| format!("accepted {active}"))?;
            assert!(format!("{error:#}").contains(field), "{active}: {error:#}");
        }
        for refused in [
            serde_json::json!({"eos_token_id":151643}),
            serde_json::json!({"eos_token_id":[]}),
            serde_json::json!({"pad_token_id":0}),
            serde_json::Value::Null,
        ] {
            assert!(validate_generation(&refused, &eos, pad).is_err(), "{refused}");
        }
        Ok(())
    }
    #[test]
    fn greedy_ties_and_nonfinite_scores() -> Result<()> {
        assert_eq!(next_token(&[1., 1., 0.])?, 0);
        for invalid in [&[][..], &[f32::NAN], &[f32::INFINITY], &[f32::NEG_INFINITY]] {
            assert!(next_token(invalid).is_err());
        }
        Ok(())
    }
}
