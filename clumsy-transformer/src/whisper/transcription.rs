//! Captured assets and request-owned, bounded greedy speech transcription.
use super::{
    Config,
    LoadOptions,
    Model,
    ProcessorConfig,
    WhisperFrontend,
    assets,
    mel_filters,
};
use crate::{
    Logits,
    PretrainedOptions,
    pretrained::read_bounded_json,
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
use serde::Serialize;
use std::path::{
    Path,
    PathBuf,
};
use tokenizers::Tokenizer;

/// One request's token and declared memory limits. Known frontend, attention,
/// hidden-state and output backing is charged separately from extra workspace.
#[derive(Clone, Debug)]
pub struct TranscribeOptions {
    pub max_new_tokens: usize,
    pub load: LoadOptions,
    /// Extra simultaneous device scratch, beyond the explicit working tensors.
    /// This is not a bound on driver allocations or total process RSS.
    pub workspace_bytes: u64,
}
impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            load: LoadOptions::default(),
            workspace_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Transcription {
    pub text: String,
    /// Generated IDs, excluding the two control tokens and including EOS if reached.
    pub tokens: Vec<u32>,
    /// `stop` means EOS was emitted; `length` explicitly identifies a partial result.
    pub finish_reason: String,
    pub duration_seconds: f64,
}

/// Immutable processor/tokenizer metadata and captured file-backed weights.
/// Resolution uses no execution device and loads no weight payload. Requests
/// fork the same captured file generation and own all models and audio state.
/// Checkpoint files must remain immutable while this object is retained.
pub struct Transcriber {
    config: Config,
    source: SourceArchive<'static>,
    tokenizer: Tokenizer,
    generation: assets::Generation,
    filters: Vec<f32>,
    cleanup: bool,
    decoded_token_bytes: usize,
}
impl Transcriber {
    /// Resolve a local HF directory/weight file or an HF repository. Hub assets
    /// are pinned to the config's resolved commit and use the normal shared
    /// cache. A Hub source requires `model.safetensors`; local sources also
    /// support the normal safetensors index. No GGUF/quantized route is implied.
    pub async fn resolve(identifier: impl AsRef<str>, options: PretrainedOptions) -> Result<Self> {
        let identifier = identifier.as_ref();
        ensure!(!identifier.is_empty(), "Whisper source must not be empty");
        ensure!(
            options.subfolder().is_empty(),
            "Whisper currently resolves a checkpoint at the repository root"
        );
        let path = Path::new(identifier);
        let (directory, weights) = if path.exists() {
            ensure!(
                path.is_dir() || path.is_file(),
                "Whisper source must be a directory or a regular file"
            );
            let directory = if path.is_dir() {
                path.to_owned()
            } else {
                path.parent()
                    .context("Whisper weight source has no parent directory")?
                    .to_owned()
            };
            (directory, path.to_owned())
        } else {
            ensure!(
                !path.is_absolute() && !identifier.starts_with('.'),
                "local Whisper path does not exist: {identifier}"
            );
            Self::hub(identifier, options).await?
        };
        let config_json = read_bounded_json(&directory.join("config.json"), 1024 * 1024)?;
        let config = Config::from_json(config_json.clone())?;
        let processor = ProcessorConfig::from_json(read_bounded_json(
            &directory.join("preprocessor_config.json"),
            1024 * 1024,
        )?)?;
        ensure!(
            processor.feature_size == config.num_mel_bins
                && config.num_mel_bins == 80
                && config.input_frames()? == 3000
                && config.max_target_positions > 2,
            "Whisper transcription requires an English 80-mel, 3000-frame checkpoint with decoder room for output"
        );
        let generation = assets::Generation::from_json(
            &config_json,
            read_bounded_json(&directory.join("generation_config.json"), 1024 * 1024)?,
        )?;
        let tokenizer_json = read_bounded_json(&directory.join("tokenizer.json"), 16 * 1024 * 1024)?;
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
        let tokenizer_config = read_bounded_json(&directory.join("tokenizer_config.json"), 4 * 1024 * 1024)?;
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
        let source = SourceArchive::open(weights).await?;
        ensure!(
            source.is_file_backed() && !source.is_gguf() && !source.tensors().is_empty(),
            "Whisper transcription requires nonempty file-backed safetensors weights"
        );
        for (name, tensor) in source.tensors() {
            ensure!(
                tensor.tensor_dtype()? == DType::F32,
                "Whisper tensor {name} must have dense F32 storage"
            );
        }
        let filters = mel_filters(processor.feature_size)?;
        Ok(Self {
            config,
            source,
            tokenizer,
            generation,
            filters,
            cleanup,
            decoded_token_bytes,
        })
    }

    #[cfg(feature = "hf-hub")]
    async fn hub(identifier: &str, options: PretrainedOptions) -> Result<(PathBuf, PathBuf)> {
        let (hub, config) = crate::pretrained::HubFiles::resolve(identifier, options, "config.json").await?;
        // Resolve required processor/tokenizer assets in the same immutable
        // snapshot. Never fetch unused PyTorch/TF/Flax duplicate weights.
        for name in [
            "preprocessor_config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ] {
            hub.file(name).await?;
        }
        let weights = hub.file("model.safetensors").await?;
        Ok((
            config
                .parent()
                .context("Whisper Hub config has no directory")?
                .to_owned(),
            weights,
        ))
    }
    #[cfg(not(feature = "hf-hub"))]
    async fn hub(_: &str, _: PretrainedOptions) -> Result<(PathBuf, PathBuf)> {
        anyhow::bail!("Hub Whisper IDs require the hf-hub feature; a local checkpoint also works")
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Transcribe finite normalized mono 16-kHz samples, with no resampling,
    /// timestamps, language detection, prompt injection or token-history cache.
    ///
    /// The caller owns cancellation and must drain accepted file I/O as well
    /// as synchronize the device before releasing its admission permit. A
    /// request-owned `clumsy_runtime::Runtime::nested` scope can run the
    /// cancellation selection internally; await that scope's cleanup, then
    /// synchronize the device. Dropping this future alone can leave accepted
    /// file reads retaining their staging buffers. This method retains no
    /// model or request state between calls.
    pub async fn transcribe(
        &self,
        samples: &[f32],
        device: Device,
        mut options: TranscribeOptions,
    ) -> Result<Transcription> {
        ensure!(
            !samples.is_empty() && samples.len() <= assets::MAX_SAMPLES,
            "Whisper audio must contain 1..=480000 mono samples (at most 30 seconds at 16 kHz)"
        );
        ensure!(
            samples.iter().all(|sample| sample.is_finite() && sample.abs() <= 1.0),
            "Whisper samples must be finite normalized F32 in [-1,1]"
        );
        ensure!(
            options.max_new_tokens > 0 && options.max_new_tokens <= self.config.max_target_positions - 2,
            "Whisper max_new_tokens must fit the decoder context after its two control tokens"
        );
        ensure!(
            options.workspace_bytes <= isize::MAX as u64,
            "Whisper workspace exceeds addressable extent"
        );
        ensure!(
            options.load.mode == clumsy_nn::LoadMode::Inference,
            "transcription requires inference weights"
        );
        options.load.phase_memory.validate()?;
        // Supplied PCM, immutable coefficient backing, token IDs and the host
        // output row are retained in addition to caller-declared host owners.
        let host = add(&[
            bytes(&[samples.len()])?,
            bytes(&[self.filters.len()])?,
            bytes(&[self.config.vocab_size])?,
            (options.max_new_tokens as u64 + 2) * std::mem::size_of::<U24>() as u64,
            bytes(&[options.max_new_tokens])?,
            // Decoder pieces, UTF-8 output and postprocessing temporaries.
            bytes(&[options.max_new_tokens, self.decoded_token_bytes])?,
        ])?;
        options.load.retained_host_bytes = options
            .load
            .retained_host_bytes
            .checked_add(host)
            .context("Whisper retained host extent overflow")?;
        let model = Model::from_archive_admitted(
            self.config.clone(),
            self.source.fork(),
            device.clone(),
            options.load.clone(),
            |placement| self.admit(placement, &device, samples.len(), &options),
        )
        .await?;
        stage(&options, "audio_frontend");
        let features = {
            let bank = Tensor::from_slice_on(&self.filters, &[self.config.num_mel_bins, 201], &device).await?;
            let frontend = WhisperFrontend::new(bank).await?;
            let audio = Tensor::from_slice_on(samples, &[samples.len()], &device).await?;
            frontend.log_mel(&audio).await?
        };
        stage(&options, "audio_encoder");
        let encoder = model.encode(&features).await?;
        drop(features);
        let mut prefix: Vec<_> = self
            .generation
            .prefix()
            .iter()
            .map(|&id| U24::checked(id).context("Whisper control token exceeds U24"))
            .collect::<Result<_>>()?;
        prefix.try_reserve_exact(options.max_new_tokens)?;
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        let mut finish_reason = "length";
        stage(&options, "audio_decoder");
        let decoder = model.prepare_decoder(&encoder).await?;
        drop(encoder);
        for index in 0..options.max_new_tokens {
            let logits = decoder.decode(&prefix, Logits::Last).await?;
            let logits = logits.to_device(&Device::Cpu).await?.contiguous().await?;
            let token = self.generation.next(&logits.as_slice::<f32>()?, index == 0)?;
            generated.push(token);
            if token == self.generation.eos_token_id {
                finish_reason = "stop";
                break;
            }
            prefix.push(U24::checked(token).context("Whisper generated token exceeds U24")?);
        }
        let text = assets::decode(&self.tokenizer, &generated, self.cleanup)?;
        stage(&options, "completed");
        Ok(Transcription {
            text,
            tokens: generated,
            finish_reason: finish_reason.into(),
            duration_seconds: samples.len() as f64 / assets::SAMPLE_RATE as f64,
        })
    }

    fn admit(&self, placement: &Placement, device: &Device, samples: usize, options: &TranscribeOptions) -> Result<()> {
        let c = &self.config;
        let length = options.max_new_tokens + 1; // longest prefix actually evaluated
        let source = c.max_source_positions;
        let mut bundle = placement.resource_bundle()?;
        let base: Vec<_> = bundle.all_components().collect();
        let mut common = Vec::new();
        let host = bundle.backing(
            "request/retained_host",
            Arena::Host { pinned: false },
            options.load.retained_host_bytes,
        );
        common.push(host);
        let staging = placement.transfer_staging_bytes(device)?;
        common.push(bundle.backing("request/weight_staging", Arena::Host { pinned: true }, staging));
        common.push(bundle.backing("request/extra_workspace", Arena::on(device)?, options.workspace_bytes));
        let common = bundle.component("request/common", common)?;
        // Explicit conservative working backing per serial phase. Additional
        // backend scratch is covered only by caller workspace/headroom.
        let frontend = add(&[
            bytes(&[samples])?,
            bytes(&[assets::MAX_SAMPLES])?,
            bytes(&[400, 5])?,
            bytes(&[201, 3001, 2])?,
            bytes(&[201, 3000, 3])?,
            bytes(&[c.num_mel_bins, 201])?,
            bytes(&[c.num_mel_bins, 3000, 4])?,
        ])?;
        let enc = c.encoder_block();
        let encoder = add(&[
            bytes(&[c.num_mel_bins, 3000])?,
            bytes(&[enc.width, 3000, 2])?,
            bytes(&[source, enc.width, 8])?,
            bytes(&[source, enc.ffn_dim, 2])?,
            bytes(&[enc.heads, source, source, 2])?,
        ])?;
        let dec = c.decoder_block();
        let decoder = add(&[
            bytes(&[c.decoder_layers, 2, source, dec.width])?, // retained cross-attention K/V
            bytes(&[source, dec.width, 3])?,
            bytes(&[length, dec.width, 10])?,
            bytes(&[length, dec.ffn_dim, 2])?,
            bytes(&[length, length])?,
            bytes(&[dec.heads, length, source.max(length), 3])?,
            bytes(&[c.vocab_size])?,
        ])?;
        let mut phases = Vec::new();
        for (name, bytes) in [("frontend", frontend), ("encoder", encoder), ("decoder", decoder)] {
            let backing = bundle.backing(format!("request/{name}"), Arena::on(device)?, bytes);
            let component = bundle.component(format!("request/{name}"), [backing])?;
            let mut components = base.clone();
            components.extend([common, component]);
            phases.push(Phase::new(format!("whisper_{name}"), components));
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

fn stage(options: &TranscribeOptions, stage: &str) {
    if let Some(progress) = &options.load.progress {
        progress.stage(stage);
    }
}
fn bytes(shape: &[usize]) -> Result<u64> {
    shape
        .iter()
        .try_fold(4u64, |bytes, &n| bytes.checked_mul(n as u64))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("Whisper working tensor extent overflow")
}
fn add(sizes: &[u64]) -> Result<u64> {
    sizes
        .iter()
        .try_fold(0u64, |total, &size| total.checked_add(size))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("Whisper working storage extent overflow")
}
