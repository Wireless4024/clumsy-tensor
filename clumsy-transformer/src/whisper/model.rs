//! F32 Whisper encoder and full-prefix decoder over ordinary tensor operations.
// Adapted from Hugging Face Transformers 5.20.1,
// models/whisper/modeling_whisper.py and configuration_whisper.py.
// Copyright 2022 The OpenAI Authors and The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: batch-one inference, checked F32 inputs and checkpoint declarations,
// existing resident loading, eager attention and explicit encoder conditioning.
use crate::Logits;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Conv,
    Conv1dConfig,
    Conv1dPadding,
    ConvKernel,
    DType,
    Device,
    Embedding,
    LayerNorm,
    Linear,
    LoadMode,
    Module,
    Parameters,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    VarStore,
    Weight,
    embedding,
    layer_norm,
    linear_b,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

mod layers;
use layers::{
    AttentionInput,
    DecoderLayer,
    EncoderLayer,
    ProjectedKv,
};

const LAYER_NORM_EPSILON: f64 = 1e-5;

fn yes() -> bool {
    true
}

/// HF Whisper geometry and token identities. Unrelated training metadata is
/// ignored. The model uses F32, tied output weights and checkpoint position
/// tables. The convolutions use exact GELU; feed-forward layers use `activation_function`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Config {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub activation_function: clumsy_nn::Activation,
    #[serde(default)]
    pub scale_embedding: bool,
    #[serde(default = "yes")]
    pub tie_word_embeddings: bool,
    #[serde(default = "yes")]
    pub is_encoder_decoder: bool,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
}

/// Both stacks share a model width and activation, not necessarily head counts
/// or feed-forward widths. Decoder cross-attention uses the decoder block.
#[derive(Clone, Copy)]
pub(super) struct BlockConfig {
    pub(super) width: usize,
    pub(super) heads: usize,
    pub(super) ffn_dim: usize,
    pub(super) activation: clumsy_nn::Activation,
}

impl Config {
    pub(super) fn encoder_block(&self) -> BlockConfig {
        BlockConfig {
            width: self.d_model,
            heads: self.encoder_attention_heads,
            ffn_dim: self.encoder_ffn_dim,
            activation: self.activation_function,
        }
    }
    pub(super) fn decoder_block(&self) -> BlockConfig {
        BlockConfig {
            width: self.d_model,
            heads: self.decoder_attention_heads,
            ffn_dim: self.decoder_ffn_dim,
            activation: self.activation_function,
        }
    }
    fn is_decoder_cross_value(&self, scope: &str) -> bool {
        scope
            .strip_prefix("model.decoder.layers.")
            .and_then(|rest| rest.strip_suffix(".encoder_attn.v_proj"))
            .is_some_and(|index| {
                index
                    .parse::<usize>()
                    .is_ok_and(|n| n < self.decoder_layers && n.to_string() == index)
            })
    }
    /// Check that a frozen adapter fits this decoder before installing it.
    pub fn validate_decoder_adapter(&self, adapter: &clumsy_nn::peft::AdapterFile) -> Result<()> {
        adapter.validate_linear_shapes(|target| {
            ensure!(
                self.is_decoder_cross_value(target),
                "Whisper inference adapters support decoder cross-attention value projections, not {target}"
            );
            Ok((self.d_model, self.d_model))
        })
    }
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        ensure!(json.is_object(), "Whisper configuration must be an object");
        let config: Self = serde_json::from_value(json).context("parsing Whisper configuration")?;
        config.validate()?;
        Ok(config)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(self.model_type == "whisper", "expected model_type=whisper");
        ensure!(
            self.architectures.is_empty()
                || self
                    .architectures
                    .iter()
                    .any(|name| name == "WhisperForConditionalGeneration"),
            "Whisper requires the WhisperForConditionalGeneration architecture"
        );
        ensure!(
            [
                self.num_mel_bins,
                self.d_model,
                self.encoder_layers,
                self.decoder_layers,
                self.encoder_attention_heads,
                self.decoder_attention_heads,
                self.encoder_ffn_dim,
                self.decoder_ffn_dim,
                self.max_source_positions,
                self.max_target_positions
            ]
            .iter()
            .all(|&n| n > 0 && u32::try_from(n).is_ok()),
            "Whisper dimensions must be positive and fit u32"
        );
        crate::text_config::checked_vocab_size(self.vocab_size)?;
        ensure!(
            self.d_model >= 4
                && self.d_model.is_multiple_of(2)
                && self.d_model.is_multiple_of(self.encoder_attention_heads)
                && self.d_model.is_multiple_of(self.decoder_attention_heads),
            "invalid Whisper hidden width or attention head geometry"
        );
        ensure!(
            self.max_source_positions <= 1500 && self.max_target_positions <= 448,
            "Whisper supports at most 1500 audio positions and 448 decoder positions"
        );
        ensure!(
            !self.scale_embedding && self.tie_word_embeddings && self.is_encoder_decoder,
            "Whisper requires unscaled embeddings, tied output weights and encoder-decoder conditioning"
        );
        ensure!(
            self.dtype
                .iter()
                .chain(self.torch_dtype.iter())
                .all(|dtype| dtype == "float32"),
            "Whisper supports F32 checkpoint configuration only"
        );
        ensure!(
            [
                self.decoder_start_token_id,
                self.eos_token_id,
                self.pad_token_id,
                self.bos_token_id
            ]
            .iter()
            .all(|&token| (token as usize) < self.vocab_size),
            "Whisper control token is outside the vocabulary"
        );
        self.input_frames()?;
        for shape in [
            vec![self.d_model, self.num_mel_bins, 3],
            vec![self.d_model, self.d_model, 3],
            vec![self.max_source_positions, self.d_model],
            vec![self.max_target_positions, self.d_model],
            vec![self.vocab_size, self.d_model],
            vec![self.encoder_ffn_dim, self.d_model],
            vec![self.decoder_ffn_dim, self.d_model],
            vec![
                self.encoder_attention_heads,
                self.max_source_positions,
                self.max_source_positions,
            ],
            vec![
                self.decoder_attention_heads,
                self.max_target_positions,
                self.max_source_positions,
            ],
        ] {
            extent(&shape)?
                .checked_mul(size_of::<f32>())
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .context("Whisper byte extent overflow")?;
        }
        Ok(())
    }
    /// Both convolutions require exactly twice the encoder position count.
    pub fn input_frames(&self) -> Result<usize> {
        self.max_source_positions
            .checked_mul(2)
            .context("Whisper input frame count overflow")
    }
}

/// Resident file-backed loading with F32 computation. The phase
/// policy is supported only for inference and covers declared model/loading
/// backing, not all execution workspace.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Inference loads immutable weights; training exposes optimizer parameters.
    pub mode: LoadMode,
    /// Train only factors of the selected Linear projections. Requires training mode.
    pub lora: Option<clumsy_nn::LoraConfig>,
    /// In training mode, optimize only this decoder layer's cross-attention value weight.
    /// Its F32 master is encoded in the selected format for every forward and full deployment export.
    #[cfg(feature = "ggml")]
    pub cross_attention_value_qat: Option<(usize, clumsy_compute::encoding::QuantizedFormat)>,
    /// Captured PEFT adapter for frozen inference. Every target must be a decoder
    /// cross-attention value projection (`model.decoder.layers.N.encoder_attn.v_proj`).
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
            mode: LoadMode::Inference,
            lora: None,
            #[cfg(feature = "ggml")]
            cross_attention_value_qat: None,
            adapter: None,
            weight_budget: u64::MAX,
            weight_block_bytes: crate::ModelLoadOptions::default().weight_block_bytes,
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            progress: None,
        }
    }
}

/// A batch-one encoder-decoder. The returned encoder tensor
/// belongs to the caller's request; this model retains no audio, token history
/// or KV cache between calls. Each decoder call evaluates its complete prefix.
#[derive(Debug)]
pub struct Model {
    config: Config,
    device: Device,
    placement: Placement,
    training: Option<VarStore>,
    conv1: Conv,
    conv2: Conv,
    audio_positions: Weight,
    encoder_layers: Vec<EncoderLayer>,
    encoder_norm: LayerNorm,
    token_embedding: Embedding,
    text_positions: Weight,
    decoder_layers: Vec<DecoderLayer>,
    decoder_norm: LayerNorm,
    projection: Linear,
}
/// Inference decoder conditioned on one audio input. It borrows its model and
/// owns the F32 encoder keys and values for each decoder layer, not token history.
pub struct PreparedDecoder<'a> {
    model: &'a Model,
    cross: Vec<ProjectedKv>,
}

impl PreparedDecoder<'_> {
    /// Evaluate a complete prefix using the prepared cross-attention projections.
    pub async fn decode(&self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        self.model
            .decode_with(
                |i| AttentionInput::Projected(&self.cross[i]),
                tokens,
                logits,
                &mut |_, _| {},
            )
            .await
    }
}

impl Model {
    /// Load an HF directory, or a safetensors file/index with adjacent config.json.
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(path, device, LoadOptions::default()).await
    }
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        let path = path.as_ref();
        let config = Config::from_json(crate::pretrained::checkpoint_sidecar(path)?)?;
        let source = SourceArchive::open(path).await?;
        Self::from_archive(config, source, device, options).await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(config, source, device, options, |_| Ok(())).await
    }
    pub(crate) async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        config.validate()?;
        options.phase_memory.validate()?;
        ensure!(
            options.lora.is_none() || options.mode == LoadMode::Training,
            "Whisper LoRA requires training mode"
        );
        ensure!(
            options.adapter.is_none() || options.mode == LoadMode::Inference,
            "a saved Whisper adapter requires inference mode"
        );
        ensure!(
            options.mode == LoadMode::Inference || options.phase_memory == Default::default(),
            "phase memory policy requires resident inference loading"
        );
        ensure!(
            options.retained_host_bytes <= isize::MAX as u64,
            "retained host usage exceeds addressable byte extent"
        );
        ensure!(!source.is_gguf(), "Whisper requires HF/native safetensors names");
        ensure!(!source.tensors().is_empty(), "Whisper checkpoint has no tensors");
        let mut packed_value = false;
        for (name, tensor) in source.tensors() {
            if tensor.tensor_dtype()? == DType::F32 {
                continue;
            }
            if !packed_value
                && options.mode == LoadMode::Inference
                && options.adapter.is_none()
                && name
                    .strip_suffix(".weight")
                    .is_some_and(|scope| config.is_decoder_cross_value(scope))
            {
                let inventory = source.saved_state()?;
                let info = inventory.state_info(name)?;
                ensure!(
                    info.dtype == DType::F32
                        && info
                            .encoding
                            .is_some_and(|format| clumsy_nn::QuantizedType::has_decoder(format, info.dtype))
                        && !inventory.aliases.values().any(|target| target == name),
                    "Whisper deployment requires an unshared decodable F32 cross-attention value weight"
                );
                packed_value = true;
                continue;
            }
            anyhow::bail!("Whisper tensor {name} must have dense F32 storage");
        }
        #[cfg(feature = "ggml")]
        if let Some((layer, _)) = options.cross_attention_value_qat {
            ensure!(
                options.mode == LoadMode::Training && options.lora.is_none() && layer < config.decoder_layers,
                "Whisper QAT requires training without LoRA and an existing decoder layer"
            );
        }
        let (lora, lora_factors) = if let Some(adapter) = &options.adapter {
            config.validate_decoder_adapter(adapter)?;
            // HF Whisper projection names already match the placement's exact scopes.
            let (config, factors) = adapter.read().await?;
            (Some(config), Some(factors))
        } else {
            (options.lora, None)
        };
        let policy = crate::ModelLoadOptions {
            mode: options.mode,
            lora,
            lora_factors,
            weight_block_bytes: options.weight_block_bytes,
            phase_memory: options.phase_memory,
            retained_host_bytes: options.retained_host_bytes,
            progress: options.progress,
            ..Default::default()
        };
        if let Some(progress) = &policy.progress {
            progress.clear_memory();
        }
        let loading = crate::model::ResidentLoading::new(&source, &device, &policy);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("whisper", device.clone(), options.weight_budget)],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        #[cfg(feature = "ggml")]
        if let Some((layer, format)) = options.cross_attention_value_qat {
            let scope = format!("model.decoder.layers.{layer}.encoder_attn.v_proj");
            placement.configure_qat_projections(&[scope.into()], Some(format))?;
        }
        let mut model = Self::declare(config, placement, device).await?;
        model.training = loading
            .materialize_admitted(
                &model.placement,
                None,
                || Ok(crate::decoder::StateSpec::default()),
                admit,
            )
            .await?;
        if let Some(progress) = &policy.progress {
            progress.stage(crate::progress::LoadStage::Ready);
        }
        Ok(model)
    }
    async fn declare(config: Config, placement: Placement, device: Device) -> Result<Self> {
        let v = placement.builder(DType::F32)?;
        let c = &config;
        let (conv1, conv2, audio_positions) = v
            .pp("model.encoder")
            .with_group("audio_input", async |v| {
                let conv = |name, input, stride| {
                    Conv::load(
                        input,
                        c.d_model,
                        ConvKernel::D1(
                            3,
                            Conv1dConfig {
                                stride,
                                padding: Conv1dPadding::Explicit([1, 1]),
                                ..Default::default()
                            },
                        ),
                        Default::default(),
                        v.pp(name),
                    )
                };
                Ok((
                    conv("conv1", c.num_mel_bins, 1).await?,
                    conv("conv2", c.d_model, 2).await?,
                    dense_weight(&v, &[c.max_source_positions, c.d_model], "embed_positions.weight").await?,
                ))
            })
            .await?;
        let mut encoder_layers = Vec::new();
        encoder_layers.try_reserve_exact(c.encoder_layers)?;
        let encoder_block = c.encoder_block();
        for index in 0..c.encoder_layers {
            encoder_layers
                .push(EncoderLayer::load(v.pp(format!("model.encoder.layers.{index}")), encoder_block).await?);
        }
        let encoder_norm = layer_norm(c.d_model, LAYER_NORM_EPSILON, v.pp("model.encoder.layer_norm")).await?;
        let (token_embedding, projection) = v
            .pp("model.decoder.embed_tokens")
            .with_group("tied_embedding", async |v| {
                Ok((
                    embedding(c.vocab_size, c.d_model, v.clone()).await?,
                    f32_linear(c.d_model, c.vocab_size, false, v).await?,
                ))
            })
            .await?;
        let text_positions = v
            .pp("model.decoder.embed_positions")
            .with_group("text_positions", async |v| {
                dense_weight(&v, &[c.max_target_positions, c.d_model], "weight").await
            })
            .await?;
        let mut decoder_layers = Vec::new();
        decoder_layers.try_reserve_exact(c.decoder_layers)?;
        let decoder_block = c.decoder_block();
        for index in 0..c.decoder_layers {
            decoder_layers
                .push(DecoderLayer::load(v.pp(format!("model.decoder.layers.{index}")), decoder_block).await?);
        }
        let decoder_norm = layer_norm(c.d_model, LAYER_NORM_EPSILON, v.pp("model.decoder.layer_norm")).await?;
        Ok(Self {
            config,
            device,
            placement,
            training: None,
            conv1,
            conv2,
            audio_positions,
            encoder_layers,
            encoder_norm,
            token_embedding,
            text_positions,
            decoder_layers,
            decoder_norm,
            projection,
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
    /// Selected A/B factors in adapter mode, or the one F32 master for weight QAT.
    /// Full-weight training lists the shared decoder embedding/head once.
    pub fn parameters(&self) -> Result<Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("Whisper was not loaded for training")?
            .parameters())
    }

    /// Encode one F32 `[num_mel_bins, input_frames]` mel tensor. Silence padding
    /// belongs to the feature processor; every audio position is attended.
    /// Returns F32 `[max_source_positions, d_model]` on the model's owner.
    pub async fn encode(&self, features: &Tensor) -> Result<Tensor> {
        self.encode_observed(features, |_, _| {}).await
    }
    /// Observe batch-squeezed intermediates. Retaining observations extends
    /// allocation lifetimes and is additional to ordinary execution memory.
    pub async fn encode_observed(&self, features: &Tensor, mut observe: impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        self.validate_features(features)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.encode_inner(features, &mut observe).await;
        execution.finish().await?;
        result
    }
    /// Teacher-forced F32 decoding with explicit encoder conditioning. Input
    /// tokens are the decoder prefix itself; this does not shift labels or add
    /// control tokens. All returns `[tokens.len(), vocab_size]`, Last `[1,V]`.
    pub async fn decode(&self, encoder: &Tensor, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        self.decode_observed(encoder, tokens, logits, |_, _| {}).await
    }
    pub async fn decode_observed(
        &self,
        encoder: &Tensor,
        tokens: &[U24],
        logits: Logits,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_encoder(encoder)?;
        self.decode_with(|_| AttentionInput::Hidden(encoder), tokens, logits, &mut observe)
            .await
    }
    /// Project one encoder output for repeated full-prefix inference. The
    /// returned decoder can be used after dropping the encoder tensor.
    pub async fn prepare_decoder(&self, encoder: &Tensor) -> Result<PreparedDecoder<'_>> {
        ensure!(
            self.training.is_none(),
            "Whisper prepared decoding requires inference weights"
        );
        self.validate_encoder(encoder)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let mut cross = Vec::with_capacity(self.decoder_layers.len());
            for layer in &self.decoder_layers {
                cross.push(layer.project_encoder(encoder).await?);
            }
            Ok(PreparedDecoder { model: self, cross })
        }
        .await;
        execution.finish().await?;
        result
    }
    async fn decode_with<'a>(
        &self,
        encoder: impl Fn(usize) -> AttentionInput<'a>,
        tokens: &[U24],
        logits: Logits,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_tokens(tokens)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.decode_inner(encoder, tokens, logits, observe).await;
        execution.finish().await?;
        result
    }
    pub async fn forward(&self, features: &Tensor, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        self.forward_observed(features, tokens, logits, |_, _| {}).await
    }
    pub async fn forward_observed(
        &self,
        features: &Tensor,
        tokens: &[U24],
        logits: Logits,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_features(features)?;
        self.validate_tokens(tokens)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let encoder = self.encode_inner(features, &mut observe).await?;
            self.decode_inner(|_| AttentionInput::Hidden(&encoder), tokens, logits, &mut observe)
                .await
        }
        .await;
        execution.finish().await?;
        result
    }
    fn validate_tensor(&self, tensor: &Tensor) -> Result<()> {
        ensure!(
            tensor.quantization().is_none() && tensor.dtype() == DType::F32,
            "Whisper inputs must be dense F32"
        );
        ensure!(
            tensor.device().same_device(&self.device.as_ref()),
            "Whisper input belongs to another device owner"
        );
        ensure!(
            self.training.is_some() || !tensor.requires_grad(),
            "Whisper inference inputs must be untracked"
        );
        Ok(())
    }
    fn validate_features(&self, features: &Tensor) -> Result<()> {
        self.validate_tensor(features)?;
        ensure!(
            features.shape() == [self.config.num_mel_bins, self.config.input_frames()?],
            "Whisper requires one [num_mel_bins, input_frames] feature tensor"
        );
        Ok(())
    }
    fn validate_encoder(&self, encoder: &Tensor) -> Result<()> {
        self.validate_tensor(encoder)?;
        ensure!(
            encoder.shape() == [self.config.max_source_positions, self.config.d_model],
            "Whisper encoder states must have shape [max_source_positions, d_model]"
        );
        Ok(())
    }
    fn validate_tokens(&self, tokens: &[U24]) -> Result<()> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.config.max_target_positions,
            "Whisper decoder prefix must contain 1..=max_target_positions tokens"
        );
        ensure!(
            tokens
                .iter()
                .all(|token| (token.get() as usize) < self.config.vocab_size),
            "Whisper decoder token is outside the vocabulary"
        );
        Ok(())
    }
    async fn encode_inner(&self, features: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let c = &self.config;
        let x = features
            .contiguous()
            .await?
            .reshape(&[1, c.num_mel_bins, c.input_frames()?])?;
        let x = self.conv1.forward_single(&x).await?;
        observe("encoder.conv1", &x.reshape(&[c.d_model, c.input_frames()?])?);
        let x = x.gelu_erf().await?;
        observe("encoder.conv1_gelu", &x.reshape(&[c.d_model, c.input_frames()?])?);
        let x = self.conv2.forward_single(&x).await?;
        observe("encoder.conv2", &x.reshape(&[c.d_model, c.max_source_positions])?);
        let x = x.gelu_erf().await?;
        observe("encoder.conv2_gelu", &x.reshape(&[c.d_model, c.max_source_positions])?);
        let x = x.reshape(&[c.d_model, c.max_source_positions])?.transpose(0, 1)?;
        let positions = self.audio_positions.acquire().await?;
        let mut x = x.add(&positions).await?;
        positions.finish().await?;
        observe("encoder.embedding", &x);
        for (index, layer) in self.encoder_layers.iter().enumerate() {
            x = layer.forward(&x, &format!("encoder.layers.{index}"), observe).await?;
        }
        let x = self.encoder_norm.forward_single(&x).await?;
        observe("encoder.layer_norm", &x);
        Ok(x)
    }
    async fn decode_inner<'a>(
        &self,
        encoder: impl Fn(usize) -> AttentionInput<'a>,
        tokens: &[U24],
        logits: Logits,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let ids = Tensor::from_slice_on(tokens, &[tokens.len()], &self.device).await?;
        let embedded = self.token_embedding.forward_single(&ids).await?;
        observe("decoder.embed_tokens", &embedded);
        let positions = self.text_positions.acquire().await?;
        let positions_view = positions.narrow(0, 0, tokens.len())?;
        observe("decoder.embed_positions", &positions_view);
        let mut x = embedded.add(&positions_view).await?;
        positions.finish().await?;
        observe("decoder.embedding", &x);
        let length = tokens.len();
        let mut mask = vec![0f32; extent(&[length, length])?];
        for row in 0..length {
            mask[row * length + row + 1..(row + 1) * length].fill(f32::MIN);
        }
        let mask = Tensor::from_slice_on(&mask, &[length, length], &self.device).await?;
        for (index, layer) in self.decoder_layers.iter().enumerate() {
            x = layer
                .forward(&x, encoder(index), &mask, &format!("decoder.layers.{index}"), observe)
                .await?;
        }
        let x = self.decoder_norm.forward_single(&x).await?;
        observe("decoder.layer_norm", &x);
        let x = match logits {
            Logits::All => x,
            Logits::Last => x.narrow(0, length - 1, 1)?,
        };
        let logits = self.projection.forward_single(&x).await?;
        observe("logits", &logits);
        Ok(logits)
    }
}

fn extent(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .filter(|&size| size <= isize::MAX as usize)
        .context("Whisper tensor extent overflow")
}
async fn dense_weight(v: &VarBuilder, shape: &[usize], name: &str) -> Result<Weight> {
    let weight = v.get_weight(shape, name, Default::default()).await?;
    ensure!(
        weight.quantization().is_none() && weight.dtype() == DType::F32,
        "Whisper weights must be dense F32"
    );
    Ok(weight)
}
async fn f32_linear(input: usize, output: usize, bias: bool, v: VarBuilder) -> Result<Linear> {
    let linear = linear_b(input, output, bias, v).await?;
    ensure!(
        linear.weight().dtype() == DType::F32,
        "Whisper affine weights must have logical dtype F32"
    );
    Ok(linear)
}
