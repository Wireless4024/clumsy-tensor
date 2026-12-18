//! Native BF16 Qwen3-ASR, with a chunked audio encoder and request-owned Qwen KV.
// Adapted from Transformers 5.20.1 models/qwen3_asr/modeling_qwen3_asr.py.
// Copyright 2026 The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: checked audio replacement, tied weight ownership, shared dense
// decoder, resident placement and request-owned paged sessions.
use crate::{
    Logits,
    qwen::dense::{
        Cache,
        Transformer,
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Embedding,
    Linear,
    Module,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    U24,
    embedding,
    linear_b,
};
use clumsy_tensor::operation::shape;
use std::path::Path;
mod config;
mod encoder;
mod frontend;
mod text;
mod transcription;
pub use config::{
    AudioConfig,
    Config,
    TextConfig,
    audio_rows,
};
pub use frontend::{
    Frontend,
    ProcessorConfig,
};
pub use text::{
    LANGUAGES,
    ParsedOutput,
    TextProcessor,
    language,
    parse_output,
};
pub use transcription::{
    TranscribeOptions,
    Transcriber,
    Transcription,
};

const PROJECTOR: &str = "model.multi_modal_projector.linear_2";

pub(crate) const DISCOVERY: crate::catalog::TaskFamily = crate::catalog::TaskFamily {
    description: crate::catalog::Description {
        id: "qwen3-asr",
        label: "Qwen3-ASR",
        tasks: &["transcription"],
        roles: &[],
        requirements: &[
            "Speech recognition uses its audio processor and native HF checkpoint metadata.",
            "This source belongs in transcription configuration, not the speech synthesis source field.",
        ],
        examples: &["Qwen/Qwen3-ASR-0.6B-hf"],
    },
    architectures: &[],
    model_type: Some("qwen3_asr"),
};

impl Config {
    /// Check the projector name and both widths against this checkpoint without reading factor payloads.
    pub fn validate_projector_adapter(&self, adapter: &clumsy_nn::peft::AdapterFile) -> Result<()> {
        adapter.validate_linear_shapes(|target| {
            ensure!(
                target == PROJECTOR,
                "unsupported Qwen3-ASR inference adapter target: {target}; expected model.multi_modal_projector.linear_2"
            );
            Ok((self.audio_config.d_model, self.audio_config.output_dim))
        })
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Captured PEFT adapter for frozen inference on `model.multi_modal_projector.linear_2`.
    pub adapter: Option<clumsy_nn::peft::AdapterFile>,
    pub weight_budget: u64,
    pub weight_block_bytes: Option<u64>,
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    pub retained_host_bytes: u64,
    pub progress: Option<crate::progress::LoadProgress>,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            adapter: None,
            weight_budget: u64::MAX,
            weight_block_bytes: crate::ModelLoadOptions::default().weight_block_bytes,
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            progress: None,
        }
    }
}

/// BF16 audio and text model with an optionally encoded output projector.
/// No audio, prompt or cache survives a request.
pub struct Model {
    config: Config,
    device: Device,
    placement: Placement,
    encoder: encoder::Encoder,
    decoder: Transformer,
    embedding: Embedding,
    head: Linear,
    training: Option<clumsy_nn::VarStore>,
}
impl Model {
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(path, device, LoadOptions::default()).await
    }
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        Self::load_mode(path.as_ref(), device, options, crate::ModelLoadOptions::default()).await
    }
    /// Load for uncached transcript loss. `None` trains the dense BF16 base;
    /// `Some` freezes it and trains only the selected resident Linear adapters.
    pub async fn load_for_training(
        path: impl AsRef<Path>,
        device: Device,
        lora: Option<clumsy_nn::LoraConfig>,
    ) -> Result<Self> {
        Self::load_mode(
            path.as_ref(),
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                mode: clumsy_nn::LoadMode::Training,
                lora,
                ..Default::default()
            },
        )
        .await
    }
    /// Train only the audio-to-text output projection with an explicit deployment
    /// encoding. The transcript forward uses the encoded weight; `parameters()`
    /// exposes its BF16 master. Save via `placement().export_weight_qat` in full mode.
    #[cfg(feature = "ggml")]
    pub async fn load_for_projector_qat(
        path: impl AsRef<Path>,
        device: Device,
        format: clumsy_compute::encoding::QuantizedFormat,
    ) -> Result<Self> {
        Self::load_mode(
            path.as_ref(),
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                mode: clumsy_nn::LoadMode::Training,
                weight_qat: [PROJECTOR.into()].into(),
                weight_qat_format: Some(format),
                ..Default::default()
            },
        )
        .await
    }
    async fn load_mode(
        path: &Path,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
    ) -> Result<Self> {
        let config = Config::from_json(crate::pretrained::checkpoint_sidecar(path)?)?;
        Self::from_archive_admitted(
            config,
            SourceArchive::open(path).await?,
            device,
            options,
            policy,
            |_| Ok(()),
        )
        .await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(
            config,
            source,
            device,
            options,
            crate::ModelLoadOptions::default(),
            |_| Ok(()),
        )
        .await
    }
    async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        config.supports()?;
        options.phase_memory.validate()?;
        ensure!(
            options.retained_host_bytes <= isize::MAX as u64,
            "ASR retained host extent overflow"
        );
        ensure!(
            !source.is_gguf() && !source.tensors().is_empty(),
            "ASR requires native safetensors"
        );
        for (name, tensor) in source.tensors() {
            if tensor.tensor_dtype()? == DType::BF16 {
                continue;
            }
            if name.strip_suffix(".weight") == Some(PROJECTOR)
                && policy.mode == clumsy_nn::LoadMode::Inference
                && options.adapter.is_none()
            {
                // Packed bytes acquire a dtype and geometry only from a validated native manifest.
                let inventory = source.inspect_state()?;
                let info = inventory.state_info(name)?;
                ensure!(
                    info.dtype == DType::BF16
                        && info
                            .encoding
                            .is_some_and(|f| clumsy_nn::QuantizedType::has_decoder(f, info.dtype)),
                    "ASR projector requires a decodable BF16 deployment weight"
                );
                ensure!(
                    !inventory.aliases.values().any(|target| target == name),
                    "packed ASR projector must not be shared with another weight"
                );
                continue;
            }
            anyhow::bail!("ASR tensor {name} must retain BF16 storage");
        }
        let mut policy = crate::ModelLoadOptions {
            weight_block_bytes: options.weight_block_bytes,
            phase_memory: options.phase_memory,
            retained_host_bytes: options.retained_host_bytes,
            progress: options.progress,
            ..policy
        };
        if let Some(adapter) = options.adapter {
            config.validate_projector_adapter(&adapter)?;
            let (config, factors) = adapter.read().await?;
            policy.lora = Some(config);
            policy.lora_factors = Some(factors);
        }
        if let Some(progress) = &policy.progress {
            progress.clear_memory();
        }
        let loading = crate::model::ResidentLoading::new(&source, &device, &policy);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("qwen3_asr", device.clone(), options.weight_budget)],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        if !policy.weight_qat.is_empty() {
            placement.configure_qat_projections(&policy.weight_qat, policy.weight_qat_format)?;
        }
        let v = placement.builder(DType::BF16)?;
        let encoder = encoder::Encoder::load(v.pp("model"), &config.audio_config).await?;
        let decoder = Transformer::load(
            v.pp("model.language_model"),
            &config.text_config.backbone,
            &config.text_config.rope,
        )
        .await?;
        let (embedding, head) = v
            .pp("model.language_model.embed_tokens")
            .with_group("tied_embedding", async |v| {
                let vocab = crate::text_config::checked_vocab_size(config.text_config.vocab_size)?;
                Ok((
                    embedding(vocab, config.text_config.backbone.hidden_size, v.clone()).await?,
                    linear_b(config.text_config.backbone.hidden_size, vocab, false, v).await?,
                ))
            })
            .await?;
        ensure!(
            config.audio_config.output_dim == config.text_config.backbone.hidden_size,
            "ASR audio projection width must match the text embedding"
        );
        ensure!(
            (config.audio_token_id as usize) < config.text_config.vocab_size,
            "ASR audio placeholder outside text vocabulary"
        );
        let training = loading
            .materialize_admitted(&placement, None, || Ok(crate::decoder::StateSpec::default()), admit)
            .await?;
        if let Some(progress) = &policy.progress {
            progress.stage("ready");
        }
        Ok(Self {
            config,
            device,
            placement,
            encoder,
            decoder,
            embedding,
            head,
            training,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    /// Recompute each text decoder layer during backward instead of retaining its
    /// activations. Applies to the uncached forward of a LoRA training load and
    /// changes no value; the audio encoder stays eager. Layer boundaries and rotary
    /// tables are still retained, and an observer receives each replayed layer's
    /// output but not its interior values.
    pub fn set_activation_checkpointing(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.placement.lora_config().is_some(),
            "activation checkpointing requires a LoRA training load"
        );
        self.decoder.set_activation_checkpointing(enabled);
        Ok(())
    }
    /// The projector QAT master, trainable adapter factors, or dense parameters (including the tied weight once).
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("ASR model was not loaded for training")?
            .parameters())
    }
    fn validate_tensor(&self, tensor: &Tensor) -> Result<()> {
        ensure!(
            tensor.quantization().is_none() && tensor.dtype() == DType::BF16,
            "ASR model inputs must be dense BF16"
        );
        ensure!(
            tensor.device().same_device(&self.device.as_ref()),
            "ASR input belongs to another device owner"
        );
        Ok(())
    }
    fn validate_embeddings(&self, input: &Tensor) -> Result<()> {
        self.validate_tensor(input)?;
        ensure!(
            self.training.is_some() || !input.requires_grad(),
            "ASR inference requires untracked embeddings"
        );
        ensure!(
            input.shape().len() == 2
                && input.shape()[1] == self.config.text_config.backbone.hidden_size
                && input.shape()[0] > 0
                && input.shape()[0] <= self.config.text_config.backbone.max_position_embeddings,
            "ASR embeddings require [1..context,hidden_size]"
        );
        Ok(())
    }
    fn validate_tokens(&self, tokens: &[U24]) -> Result<()> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.config.text_config.backbone.max_position_embeddings,
            "ASR token count exceeds decoder context"
        );
        ensure!(
            tokens
                .iter()
                .all(|id| (id.get() as usize) < self.config.text_config.vocab_size),
            "ASR token outside vocabulary"
        );
        Ok(())
    }
    pub async fn encode(&self, features: &Tensor, valid_frames: usize) -> Result<Tensor> {
        self.encode_observed(features, valid_frames, |_, _| {}).await
    }
    /// Features are BF16 [128,ceil(valid_frames/100)*100], with literal-zero
    /// right mel padding. Valid frames are contiguous and limited to 30 seconds.
    pub async fn encode_observed(
        &self,
        features: &Tensor,
        valid_frames: usize,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_tensor(features)?;
        ensure!(!features.requires_grad(), "ASR mel features must be untracked");
        ensure!(
            (1..=3000).contains(&valid_frames) && features.shape() == [128, valid_frames.div_ceil(100) * 100],
            "ASR requires 1..=3000 valid frames and complete 100-frame padding"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self
            .encoder
            .forward(features, valid_frames, &self.config.audio_config, &mut observe)
            .await;
        execution.finish().await?;
        result
    }
    /// Replace exactly one contiguous audio-placeholder run with encoded audio.
    pub async fn prepare_embeddings(&self, tokens: &[U24], audio: &Tensor) -> Result<Tensor> {
        self.validate_tokens(tokens)?;
        self.validate_embeddings(audio)?;
        let token = self.config.audio_token_id;
        let start = tokens
            .iter()
            .position(|id| id.get() == token)
            .context("ASR prompt has no audio placeholders")?;
        let end = start + audio.shape()[0];
        ensure!(
            end <= tokens.len()
                && tokens[start..end].iter().all(|id| id.get() == token)
                && tokens[end..].iter().all(|id| id.get() != token),
            "ASR audio placeholder count/run disagrees with encoded audio"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let embeddings = self.lookup(tokens).await?;
            let mut pieces = Vec::with_capacity(3);
            if start > 0 {
                pieces.push(embeddings.narrow(0, 0, start)?);
            }
            pieces.push(audio.clone());
            if end < tokens.len() {
                pieces.push(embeddings.narrow(0, end, tokens.len() - end)?);
            }
            shape::cat(&pieces.iter().collect::<Vec<_>>(), 0).await
        }
        .await;
        execution.finish().await?;
        result
    }
    async fn lookup(&self, tokens: &[U24]) -> Result<Tensor> {
        self.embedding
            .forward_single(&Tensor::from_slice_on(tokens, &[tokens.len()], &self.device).await?)
            .await
    }
    pub async fn forward_embeddings(&self, input: &Tensor, logits: Logits) -> Result<Tensor> {
        self.forward_embeddings_observed(input, logits, |_, _| {}).await
    }
    pub async fn forward_embeddings_observed(
        &self,
        input: &Tensor,
        logits: Logits,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_embeddings(input)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.decode(input, logits, None, &mut observe).await;
        execution.finish().await?;
        result
    }
    async fn decode(
        &self,
        input: &Tensor,
        logits: Logits,
        cache: Option<&mut Cache>,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let hidden = self
            .decoder
            .forward(input, &self.config.text_config.backbone, cache, observe)
            .await?;
        let hidden = match logits {
            Logits::All => hidden,
            Logits::Last => hidden.narrow(0, hidden.shape()[0] - 1, 1)?,
        };
        let result = self.head.forward_single(&hidden).await?;
        observe("logits", &result);
        Ok(result)
    }
    pub async fn session(&self, capacity: usize) -> Result<Session<'_>> {
        ensure!(self.training.is_none(), "ASR cached decoding is inference-only");
        Ok(Session {
            model: self,
            cache: Cache::new(&self.config.text_config.backbone, capacity, &self.device).await?,
        })
    }
}

/// A request owns both its physical KV pages and exact logical token capacity.
/// Length publishes only after decoding, output projection and completion succeed.
pub struct Session<'a> {
    model: &'a Model,
    cache: Cache,
}
impl Session<'_> {
    pub fn position(&self) -> usize {
        self.cache.position
    }
    pub fn reset(&mut self) {
        self.cache.reset();
    }
    pub async fn forward_embeddings(&mut self, input: &Tensor, logits: Logits) -> Result<Tensor> {
        self.forward_embeddings_observed(input, logits, |_, _| {}).await
    }
    pub async fn forward_embeddings_observed(
        &mut self,
        input: &Tensor,
        logits: Logits,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.model.validate_embeddings(input)?;
        let count = input.shape()[0];
        self.cache.validate_append(count)?;
        let execution = self.model.placement.prepare_execution(&self.model.device).await?;
        let result = self
            .model
            .decode(input, logits, Some(&mut self.cache), &mut observe)
            .await;
        execution.finish().await?;
        let result = result?;
        self.cache.publish(count)?;
        Ok(result)
    }
    pub async fn append(&mut self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        self.model.validate_tokens(tokens)?;
        self.cache.validate_append(tokens.len())?;
        let execution = self.model.placement.prepare_execution(&self.model.device).await?;
        let result = async {
            let input = self.model.lookup(tokens).await?;
            self.model
                .decode(&input, logits, Some(&mut self.cache), &mut |_, _| {})
                .await
        }
        .await;
        execution.finish().await?;
        let result = result?;
        self.cache.publish(tokens.len())?;
        Ok(result)
    }
}
