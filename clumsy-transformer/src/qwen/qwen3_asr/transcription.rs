//! Metadata-only resolution and request-owned short-form greedy ASR.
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
    audio,
    pretrained::{
        EosTokens,
        GreedyControls,
        RootCheckpoint,
    },
    progress::LoadStage,
    speech::SpeechWork,
    transcription::{
        AdapterKind,
        Capabilities,
        FinishReason,
        TranscribeOptions,
        Transcription,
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
    Sidecar,
    SourceArchive,
    Tensor,
    U24,
    resource::{
        add,
        bytes,
    },
};
use serde::{
    Deserialize,
    de::IgnoredAny,
};

/// Resolves processor metadata and captures file-backed weight handles without
/// opening a numerical device or reading weight payloads. Each call owns its
/// model, encoded audio, embeddings and exactly sized paged history.
pub struct Transcriber {
    config: Config,
    source: crate::model::TranscriptionSource<'static>,
    text: TextProcessor,
    filters: Box<[f32]>,
}
impl Transcriber {
    pub(crate) async fn from_checkpoint(checkpoint: RootCheckpoint) -> Result<Self> {
        let RootCheckpoint {
            config,
            directory,
            files,
        } = checkpoint;
        let config = Config::from_json(config)?;
        config.supports()?;
        files
            .fetch(&[
                "processor_config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ])
            .await?;
        let mel_bins = ProcessorConfig::from_json(Sidecar::Config.json(directory.join("processor_config.json"))?)?
            .feature_extractor
            .feature_size;
        let generation = Sidecar::Config.json(directory.join("generation_config.json"))?;
        validate_generation(&generation, &config.eos_token_id, config.pad_token_id)?;
        let text = TextProcessor::load(&directory, &config)?;
        let source = SourceArchive::open(files.weights().await?).await?;
        let source = crate::model::TranscriptionSource::resolve(source, "ASR", DType::BF16)?;
        Ok(Self {
            config,
            source,
            text,
            filters: audio::mel_filters(mel_bins)?.into(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn text_processor(&self) -> &TextProcessor {
        &self.text
    }

    /// The short-form adapter bounds output independently of the model context.
    pub const MAX_NEW_TOKENS: usize = 512;

    pub(crate) fn capabilities(&self) -> Capabilities {
        Capabilities {
            architecture: super::MODEL_TYPE,
            languages: super::LANGUAGES,
            language_detection: true,
            prompt: true,
            max_new_tokens: Self::MAX_NEW_TOKENS,
            dtype: "bf16",
            cached_decoding: true,
            adapter: AdapterKind::Projector,
        }
    }

    pub(crate) fn request_prefix(&self, samples: usize, options: &TranscribeOptions) -> Result<Vec<U24>> {
        let (valid, _) = Frontend::frame_counts(samples);
        let prefix = self.text.prompt(
            audio_rows(valid)?,
            options.language.as_deref(),
            options.prompt.as_deref(),
        )?;
        ensure!(
            prefix.len()
                <= self
                    .config
                    .text_config
                    .backbone
                    .max_position_embeddings
                    .saturating_sub(options.max_new_tokens - 1),
            "ASR audio, prompt and output exceed the decoder context"
        );
        Ok(prefix)
    }

    pub(crate) async fn transcribe(
        &self,
        samples: &[f32],
        device: Device,
        prefix: Vec<U24>,
        mut options: TranscribeOptions,
    ) -> Result<Transcription> {
        let capacity = prefix.len() + (options.max_new_tokens - 1);
        options.retain_host(
            samples.len(),
            self.filters.len(),
            self.config.text_config.vocab_size,
            prefix.len(),
            bytes(1, &[options.max_new_tokens, self.text.decoded_token_bytes(), 3])?,
        )?;
        let model = Model::from_archive_admitted(
            self.config.clone(),
            self.source.fork(),
            device.clone(),
            LoadOptions {
                resident: options.load.clone(),
                adapter: options.adapter.take(),
                ..Default::default()
            },
            |placement| self.admit(placement, &device, samples.len(), prefix.len(), capacity, &options),
        )
        .await?;
        options.load.stage(LoadStage::AudioFrontend);
        let (features, valid) = {
            let filters = Tensor::from_slice_on(
                &self.filters,
                &[self.config.audio_config.num_mel_bins, audio::FFT_BINS],
                &device,
            )
            .await?;
            let frontend = Frontend::new(filters).await?;
            let waveform = Tensor::from_slice_on(samples, &[samples.len()], &device).await?;
            let (features, valid) = frontend.log_mel(&waveform).await?;
            (features.to_dtype(DType::BF16).await?, valid)
        };
        options.load.stage(LoadStage::AudioEncoder);
        let encoded = model.encode(&features, valid).await?;
        drop(features);
        let embeddings = model.prepare_embeddings(&prefix, &encoded).await?;
        drop(encoded);
        let mut session = model.session(capacity).await?;
        options.load.stage(LoadStage::AudioPrefill);
        let mut logits = session.forward_embeddings(&embeddings, Logits::Last).await?;
        drop(embeddings);
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        let mut finish_reason = FinishReason::Length;
        options.load.stage(LoadStage::AudioDecoder);
        for index in 0..options.max_new_tokens {
            let token =
                crate::selection::read_logits(&logits, DType::BF16, self.config.text_config.vocab_size, next_token)
                    .await?;
            generated.push(token);
            if self.config.eos_token_id.contains(&token) {
                finish_reason = FinishReason::Stop;
                break;
            }
            if index + 1 < options.max_new_tokens {
                logits = session
                    .append(&[U24::checked(token).context("ASR token exceeds U24")?], Logits::Last)
                    .await?;
            }
        }
        let parsed = self.text.decode(&generated, options.language.as_deref())?;
        Ok(options.finish(
            samples.len(),
            parsed.text,
            parsed.language.map(Into::into),
            generated,
            finish_reason,
        ))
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
        let (valid, frames) = Frontend::frame_counts(samples);
        let rows = audio_rows(valid)?;
        let block = a.block();
        let window = rows.min(block.window_rows);
        let frontend = add(&[
            bytes(4, &[samples])?,
            bytes(4, &[samples.max(Frontend::MIN_SAMPLES)])?,
            bytes(4, &[audio::N_FFT, 5])?,
            bytes(4, &[audio::FFT_BINS, valid + 1, 2])?,
            bytes(4, &[audio::FFT_BINS, valid, 3])?,
            bytes(4, &[a.num_mel_bins, audio::FFT_BINS])?,
            bytes(4, &[a.num_mel_bins, frames, 5])?,
            bytes(2, &[a.num_mel_bins, frames])?,
        ])?;
        // Chunks execute serially; account overlapping conv/bias/activation
        // outputs at the largest stage and all retained projected chunk rows.
        let encoder = add(&[
            bytes(2, &[a.num_mel_bins, frames])?,
            bytes(2, &[a.downsample_hidden_size, 64, 50, 3])?,
            bytes(2, &[13, a.downsample_hidden_size, 16])?,
            bytes(4, &[rows, block.width, 12])?,
            bytes(4, &[rows, block.intermediate, 3])?,
            bytes(4, &[block.heads, rows, window, 3])?,
            bytes(2, &[rows, t.backbone.hidden_size, 3])?,
        ])?;
        let decoder = add(&[
            crate::qwen::dense::Cache::bytes(&t.backbone, capacity)?,
            bytes(2, &[rows, t.backbone.hidden_size])?,
            bytes(4, &[prefix, t.backbone.hidden_size, 12])?,
            bytes(4, &[prefix, t.backbone.intermediate_size, 3])?,
            bytes(4, &[prefix, t.backbone.num_attention_heads, t.backbone.head_dim, 6])?,
            bytes(4, &[t.backbone.num_attention_heads, prefix, capacity, 3])?,
            bytes(4, &[t.vocab_size, 3])?,
        ])?;
        SpeechWork::Recognition {
            architecture: super::MODEL_TYPE,
            frontend,
            encoder,
            decoder,
        }
        .admit(placement, device, &options.load, options.workspace_bytes)
    }
}

fn next_token(scores: &[f32]) -> Result<u32> {
    crate::selection::greedy(scores, |_, score| {
        ensure!(score.is_finite(), "ASR logits must be finite");
        Ok(false)
    })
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
        for invalid in [&[][..], &[0., f32::NAN], &[0., f32::INFINITY], &[0., f32::NEG_INFINITY]] {
            assert!(next_token(invalid).is_err());
        }
        Ok(())
    }
}
