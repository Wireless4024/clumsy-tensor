//! Captured assets and request-owned, bounded greedy speech transcription.
use super::{
    Config,
    LoadOptions,
    Model,
    ProcessorConfig,
    WhisperFrontend,
    assets,
};
use crate::{
    Logits,
    audio,
    pretrained::RootCheckpoint,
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
use tokenizers::Tokenizer;

const ENGLISH: (&str, &str) = ("en", "English");

/// Immutable processor/tokenizer metadata and captured file-backed weights.
/// Resolution uses no execution device and loads no weight payload. Requests
/// fork the same captured file generation and own all models and audio state.
/// Checkpoint files must remain immutable while this object is retained.
pub struct Transcriber {
    config: Config,
    source: crate::model::TranscriptionSource<'static>,
    tokenizer: Tokenizer,
    generation: assets::Generation,
    filters: Box<[f32]>,
    cleanup: bool,
    decoded_token_bytes: usize,
}
impl Transcriber {
    pub(crate) async fn from_checkpoint(checkpoint: RootCheckpoint) -> Result<Self> {
        let RootCheckpoint {
            config: config_json,
            directory,
            files,
        } = checkpoint;
        let config = Config::from_json(config_json.clone())?;
        files
            .fetch(&[
                "preprocessor_config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ])
            .await?;
        let processor = ProcessorConfig::from_json(Sidecar::Config.json(directory.join("preprocessor_config.json"))?)?;
        ensure!(
            processor.feature_size == config.num_mel_bins
                && config.num_mel_bins == 80
                && config.input_frames()? == audio::FEATURE_FRAMES
                && config.max_target_positions > 2,
            "Whisper transcription requires an English 80-mel, 3000-frame checkpoint with decoder room for output"
        );
        let generation = assets::Generation::from_json(
            &config_json,
            Sidecar::Config.json(directory.join("generation_config.json"))?,
        )?;
        let tokenizer_json: serde_json::Value = Sidecar::WhisperTokenizer.json(directory.join("tokenizer.json"))?;
        ensure!(
            tokenizer_json
                .pointer("/model/type")
                .and_then(serde_json::Value::as_str)
                == Some("BPE"),
            "Whisper transcription requires its BPE tokenizer"
        );
        ensure!(
            tokenizer_json
                .pointer("/decoder/type")
                .and_then(serde_json::Value::as_str)
                == Some("ByteLevel"),
            "Whisper transcription requires its ByteLevel decoder; custom decoder pipelines are unsupported"
        );
        let tokenizer = Tokenizer::from_bytes(serde_json::to_vec(&tokenizer_json)?).map_err(|e| anyhow::anyhow!(e))?;
        generation.validate(&config, &tokenizer)?;
        // A byte-level token can expand to at most one three-byte replacement
        // character per stored byte when decoded as invalid UTF-8.
        let decoded_token_bytes = tokenizer
            .get_vocab(true)
            .keys()
            .map(String::len)
            .max()
            .context("Whisper tokenizer has no vocabulary")?
            .checked_mul(3)
            .context("Whisper token rendering extent overflow")?;
        let tokenizer_config: serde_json::Value =
            Sidecar::TokenizerConfig.json(directory.join("tokenizer_config.json"))?;
        let cleanup_requested = match tokenizer_config.get("clean_up_tokenization_spaces") {
            None => false,
            Some(value) => value
                .as_bool()
                .context("Whisper clean_up_tokenization_spaces must be a boolean")?,
        };
        // Transformers 5.20.1 ignores historical WordPiece cleanup for BPE
        // unless this explicit compatibility override is present. The selected
        // tiny.en tokenizer carries the old flag but no override.
        let cleanup_override =
            match tokenizer_config.get("clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output") {
                None => false,
                Some(value) => value
                    .as_bool()
                    .context("Whisper BPE cleanup override must be a boolean")?,
            };
        let cleanup = cleanup_requested && cleanup_override;
        let source = SourceArchive::open(files.weights().await?).await?;
        let source = crate::model::TranscriptionSource::resolve(source, "Whisper", DType::F32)?;
        let filters = audio::mel_filters(processor.feature_size)?;
        Ok(Self {
            config,
            source,
            tokenizer,
            generation,
            filters: filters.into(),
            cleanup,
            decoded_token_bytes,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub(crate) fn capabilities(&self) -> Capabilities {
        Capabilities {
            architecture: super::MODEL_TYPE,
            languages: &[ENGLISH],
            language_detection: false,
            prompt: false,
            // The model admits at most 448 positions, including both controls.
            max_new_tokens: self.config.max_target_positions - self.generation.prefix().len(),
            dtype: "f32",
            cached_decoding: false,
            adapter: AdapterKind::Decoder,
        }
    }

    pub(crate) fn request_prefix(&self, options: &TranscribeOptions) -> Result<Vec<U24>> {
        ensure!(
            options
                .language
                .as_deref()
                .is_none_or(|value| value.eq_ignore_ascii_case(ENGLISH.0) || value.eq_ignore_ascii_case(ENGLISH.1)),
            "the selected Whisper backend supports English only"
        );
        ensure!(
            options.prompt.is_none(),
            "the selected Whisper backend does not support a context prompt"
        );
        let mut prefix = Vec::with_capacity(self.generation.prefix().len() + options.max_new_tokens);
        for id in self.generation.prefix() {
            prefix.push(U24::checked(id).context("Whisper control token exceeds U24")?);
        }
        Ok(prefix)
    }

    pub(crate) async fn transcribe(
        &self,
        samples: &[f32],
        device: Device,
        mut prefix: Vec<U24>,
        mut options: TranscribeOptions,
    ) -> Result<Transcription> {
        options.retain_host(
            samples.len(),
            self.filters.len(),
            self.config.vocab_size,
            options.max_new_tokens + prefix.len(),
            // Decoder pieces, UTF-8 output and postprocessing temporaries.
            bytes(4, &[options.max_new_tokens, self.decoded_token_bytes])?,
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
            |placement| self.admit(placement, &device, samples.len(), &options),
        )
        .await?;
        options.load.stage(LoadStage::AudioFrontend);
        let features = {
            let bank =
                Tensor::from_slice_on(&self.filters, &[self.config.num_mel_bins, audio::FFT_BINS], &device).await?;
            let frontend = WhisperFrontend::new(bank).await?;
            let audio = Tensor::from_slice_on(samples, &[samples.len()], &device).await?;
            frontend.log_mel(&audio).await?
        };
        options.load.stage(LoadStage::AudioEncoder);
        let encoder = model.encode(&features).await?;
        drop(features);
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        let mut finish_reason = FinishReason::Length;
        options.load.stage(LoadStage::AudioDecoder);
        let decoder = model.prepare_decoder(&encoder).await?;
        drop(encoder);
        for index in 0..options.max_new_tokens {
            let logits = decoder.decode(&prefix, Logits::Last).await?;
            let token = crate::selection::read_logits(&logits, DType::F32, self.config.vocab_size, |scores| {
                self.generation.next(scores, index == 0)
            })
            .await?;
            generated.push(token);
            if token == self.generation.eos_token_id {
                finish_reason = FinishReason::Stop;
                break;
            }
            prefix.push(U24::checked(token).context("Whisper generated token exceeds U24")?);
        }
        let text = assets::decode(&self.tokenizer, &generated, self.cleanup)?;
        Ok(options.finish(samples.len(), text, Some(ENGLISH.1.into()), generated, finish_reason))
    }

    fn admit(&self, placement: &Placement, device: &Device, samples: usize, options: &TranscribeOptions) -> Result<()> {
        let c = &self.config;
        let length = options.max_new_tokens + 1; // longest prefix actually evaluated
        let source = c.max_source_positions;
        // Explicit conservative working backing per serial phase. Additional
        // backend scratch is covered only by caller workspace/headroom.
        let frontend = add(&[
            bytes(4, &[samples])?,
            bytes(4, &[crate::MAX_AUDIO_SAMPLES])?,
            bytes(4, &[audio::N_FFT, 5])?,
            bytes(4, &[audio::FFT_BINS, audio::FEATURE_FRAMES + 1, 2])?,
            bytes(4, &[audio::FFT_BINS, audio::FEATURE_FRAMES, 3])?,
            bytes(4, &[c.num_mel_bins, audio::FFT_BINS])?,
            bytes(4, &[c.num_mel_bins, audio::FEATURE_FRAMES, 4])?,
        ])?;
        let enc = c.encoder_block();
        let encoder = add(&[
            bytes(4, &[c.num_mel_bins, audio::FEATURE_FRAMES])?,
            bytes(4, &[enc.width, audio::FEATURE_FRAMES, 2])?,
            bytes(4, &[source, enc.width, 8])?,
            bytes(4, &[source, enc.ffn_dim, 2])?,
            bytes(4, &[enc.heads, source, source, 2])?,
        ])?;
        let dec = c.decoder_block();
        let decoder = add(&[
            bytes(4, &[c.decoder_layers, 2, source, dec.width])?, // retained cross-attention K/V
            bytes(4, &[source, dec.width, 3])?,
            bytes(4, &[length, dec.width, 10])?,
            bytes(4, &[length, dec.ffn_dim, 2])?,
            bytes(4, &[length, length])?,
            bytes(4, &[dec.heads, length, source.max(length), 3])?,
            bytes(4, &[c.vocab_size])?,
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
