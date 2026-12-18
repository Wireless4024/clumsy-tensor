//! Qwen3-VL text conditioning before the final model RMSNorm.
//!
//! Each call encodes one independent, unpadded causal sequence. The component
//! owns the token embedding and decoder layers, without the final norm or
//! vocabulary projection. [`vision`] supplies independently resident image and
//! DeepStack features. The text encoder has no persistent decoder cache.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust NN composition, resident component loading and explicit pre-norm
// output; fresh text/image sequences with explicit DeepStack feature handoffs,
// without generation or persistent decoder state.
use clumsy_tensor::operation::shape;
pub mod vision;

pub(crate) const DISCOVERY: crate::catalog::TaskFamily = crate::catalog::TaskFamily {
    description: crate::catalog::Description {
        id: "qwen3-vl-conditioner",
        label: "Qwen3-VL image conditioner",
        tasks: &["image", "component"],
        roles: &[],
        requirements: &[
            "A conditioning component for the image pipeline, not a standalone Auto chat model.",
            "Use its paired processor and optional vision encoder for image edits.",
        ],
        examples: &[],
    },
    architectures: &[],
    model_type: Some("qwen3_vl_text"),
};

use crate::rotary::{
    self,
    Frequencies,
    Rope,
    RopeClass,
};
use crate::weights::Bf16RmsNorm;
use crate::weights::TokenTable;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Linear,
    Module,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    linear_b,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::ops::Range;
use std::path::Path;
use vision::VisualFeatures;

const TEXT_SCOPE: &str = "model.language_model";

const ROPE: RopeClass = RopeClass {
    theta: Some(500_000.),
    ..RopeClass::TEXT
};
const DEFAULT_SECTIONS: [usize; 3] = [24, 20, 20];

/// The text conditioner loads no final norm, vocabulary head or visual tower.
#[derive(Clone, Debug, PartialEq, clumsy_nn::ModelConfiguration)]
pub struct Config {
    pub decoder: DecoderConfig,
    pub embedding: crate::text_config::TokenConfig,
    pub layer: LayerConfig,
    #[config(at("rope_parameters"))]
    pub rope: Rope,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct DecoderConfig {
    pub model_type: Box<str>,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
}

/// Projection, activation and normalization settings for one Qwen3-VL text layer.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct LayerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub hidden_act: clumsy_nn::Activation,
    #[serde(default)]
    pub attention_bias: bool,
}
impl LayerConfig {
    fn projection_widths(&self) -> Result<(usize, usize)> {
        let width = |heads: usize| {
            heads
                .checked_mul(self.head_dim)
                .context("Qwen3-VL attention projection width overflow")
        };
        Ok((width(self.num_attention_heads)?, width(self.num_key_value_heads)?))
    }
}
impl Config {
    /// Validate a Hugging Face language-backbone adapter against this conditioner
    /// before replacing an image profile. Visual and output-head factors do not fit.
    pub fn validate_text_adapter(&self, file: &clumsy_nn::peft::AdapterFile) -> Result<()> {
        file.validate_linear_shapes(|target| self.text_projection_shape(target))
    }

    fn text_projection_shape(&self, target: &str) -> Result<(usize, usize)> {
        let invalid = || anyhow::anyhow!("unsupported Qwen3-VL text projection: {target}");
        let (layer, projection) = text_relative_scope(target)
            .strip_prefix("layers.")
            .and_then(|name| name.split_once('.'))
            .ok_or_else(invalid)?;
        let i: usize = layer.parse().map_err(|_| invalid())?;
        ensure!(
            i < self.decoder.num_hidden_layers && layer == i.to_string(),
            "invalid layer in {target}"
        );
        let h = self.embedding.hidden_size;
        let (q, kv) = self.layer.projection_widths()?;
        match projection {
            "self_attn.q_proj" => Ok((h, q)),
            "self_attn.k_proj" | "self_attn.v_proj" => Ok((h, kv)),
            "self_attn.o_proj" => Ok((q, h)),
            "mlp.gate_proj" | "mlp.up_proj" => Ok((h, self.layer.intermediate_size)),
            "mlp.down_proj" => Ok((self.layer.intermediate_size, h)),
            _ => Err(invalid()),
        }
    }
    /// Check a separately supplied HF configuration against a Qwen3-VL GGUF
    /// header before opening its packed payloads. The unused visual tower and
    /// vocabulary projection are not part of text conditioning.
    #[cfg(feature = "ggml")]
    pub fn validate_gguf(&self, archive: &clumsy_nn::GgufArchive<'_>) -> Result<()> {
        use clumsy_nn::{
            MetadataArray,
            MetadataValue,
        };
        super::gguf::TextHeader {
            block_count: self.decoder.num_hidden_layers.try_into()?,
            context_length: self.decoder.max_position_embeddings.try_into()?,
            embedding_length: self.embedding.hidden_size.try_into()?,
            feed_forward_length: self.layer.intermediate_size.try_into()?,
            heads: self.layer.num_attention_heads.try_into()?,
            kv_heads: self.layer.num_key_value_heads.try_into()?,
            rms_epsilon: self.layer.rms_norm_eps,
            rope_base: self.rope.rope_theta,
        }
        .check(
            archive,
            "qwen3vl",
            &format!("{TEXT_SCOPE}.embed_tokens.weight"),
            self.embedding.vocab_size,
        )?;
        let metadata = archive.metadata();
        for key in ["qwen3vl.attention.key_length", "qwen3vl.attention.value_length"] {
            ensure!(
                matches!(metadata.get(key), Some(MetadataValue::U32(value)) if *value as usize == self.layer.head_dim),
                "GGUF {key} disagrees with conditioning head width"
            );
        }
        if let Some(sections) = self.rope.mrope_section {
            let [t, h, w] = sections.map(i32::try_from);
            let expected = [t?, h?, w?, 0];
            ensure!(
                matches!(metadata.get("qwen3vl.rope.dimension_sections"), Some(MetadataValue::Array(MetadataArray::I32(values)))
                if values.as_ref() == expected),
                "Qwen3-VL GGUF rotary sections disagree with configuration"
            );
        }
        Ok(())
    }
    /// Read an HF text config or complete Qwen3-VL wrapper, normalizing legacy
    /// rotary keys to `rope_parameters`. The config can carry other known
    /// rotary kinds, but the text encoder runs only `default`.
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        if json.get("text_config").is_some() {
            ensure!(json["model_type"] == "qwen3_vl", "expected a dense Qwen3-VL wrapper");
            json = json["text_config"].take();
        }
        rotary::standardize(
            json.as_object_mut().context("Qwen3-VL text_config must be an object")?,
            &ROPE,
        )?;
        if json.get("num_key_value_heads").is_none_or(serde_json::Value::is_null) {
            json["num_key_value_heads"] = json["num_attention_heads"].clone();
        }
        Ok(serde_json::from_value(json)?)
    }
    /// Edit the normalized HF text document without publishing a partial change.
    pub fn edit_hf(&mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
        crate::text_config::edit_hf(self, edit, Self::from_json)
    }
}

pub(super) fn supports(config: &Config) -> Result<()> {
    ensure!(
        config.decoder.model_type.as_ref() == "qwen3_vl_text",
        "expected model_type=qwen3_vl_text"
    );
    ROPE.runs(config.rope.rope_type)
}

pub(super) async fn weight_source(config: &Config, path: &Path) -> Result<SourceArchive<'static>> {
    supports(config)?;
    if path.extension().is_some_and(|extension| extension == "gguf") {
        #[cfg(feature = "ggml")]
        {
            let archive = clumsy_nn::GgufArchive::open(path).await?;
            config.validate_gguf(&archive)?;
            return archive.into_inference_weight_source();
        }
        #[cfg(not(feature = "ggml"))]
        anyhow::bail!("Qwen3-VL GGUF loading requires the ggml feature");
    }
    SourceArchive::open(path).await
}

/// Single-owner resident loading. Limits cover declared weight/loading backing;
/// temporary execution activations and returned conditioning are caller-owned.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub weight_budget: u64,
    pub weight_block_bytes: Option<u64>,
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    pub retained_host_bytes: u64,
    pub progress: Option<crate::progress::LoadProgress>,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            weight_budget: u64::MAX,
            weight_block_bytes: crate::ModelLoadOptions::default().weight_block_bytes,
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            progress: None,
        }
    }
}

impl LoadOptions {
    fn resident_policy(self, policy: crate::ModelLoadOptions) -> crate::ModelLoadOptions {
        crate::ModelLoadOptions {
            weight_block_bytes: self.weight_block_bytes,
            phase_memory: self.phase_memory,
            retained_host_bytes: self.retained_host_bytes,
            progress: self.progress,
            ..policy
        }
    }
}

fn training_policy(lora: Option<clumsy_nn::LoraConfig>) -> crate::ModelLoadOptions {
    crate::ModelLoadOptions {
        mode: clumsy_nn::LoadMode::Training,
        lora,
        ..Default::default()
    }
}

fn text_relative_scope(name: &str) -> &str {
    name.strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("language_model."))
        .unwrap_or(name)
}

pub(super) enum TextLoad<'a> {
    Inference(Option<&'a clumsy_nn::peft::AdapterFile>),
    Training(Option<clumsy_nn::LoraConfig>),
    #[cfg(feature = "ggml")]
    Qat(&'a str, clumsy_compute::encoding::QuantizedFormat),
}

/// BF16 text backbone returning every input row before the final model RMSNorm.
/// Dense or packed embeddings and projections use the shared NN loader. GGUF
/// Qwen3-VL names retain their physical storage, including F32 norm scales that
/// are rounded to BF16 at execution. Projected still-image inputs use
/// [`Self::encode_visual`]. [`Self::load_for_training`] supports full dense BF16
/// training or adapters on a frozen base. Streaming and video are unsupported.
pub struct TextEncoder {
    config: Config,
    frequencies: Frequencies,
    device: Device,
    placement: Placement,
    embedding: TokenTable,
    layers: Vec<PlacedLayer>,
    training: Option<clumsy_nn::VarStore>,
    activation_checkpointing: bool,
}
impl TextEncoder {
    pub async fn load(directory: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(directory, device, LoadOptions::default()).await
    }
    pub async fn load_with_options(directory: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        Self::load_mode(directory.as_ref(), None, device, options, TextLoad::Inference(None)).await
    }
    /// Train the dense BF16 backbone or, with `lora`, only the selected text Linear
    /// adapters. `weights` can select a separate checkpoint (including a frozen
    /// GGUF); the configuration always comes from `directory`.
    pub async fn load_for_training(
        directory: impl AsRef<Path>,
        weights: Option<&Path>,
        device: Device,
        lora: Option<clumsy_nn::LoraConfig>,
    ) -> Result<Self> {
        Self::load_mode(
            directory.as_ref(),
            weights,
            device,
            LoadOptions::default(),
            TextLoad::Training(lora),
        )
        .await
    }
    /// Train one dense BF16 text projection in the specified GGML deployment format.
    /// Use its full HF language scope, e.g. `model.language_model.layers.1.self_attn.q_proj`,
    /// independent of how the checkpoint prefixes language weights. Visual weights are not loaded.
    #[cfg(feature = "ggml")]
    pub async fn load_for_qat(
        directory: impl AsRef<Path>,
        device: Device,
        target: &str,
        format: clumsy_compute::encoding::QuantizedFormat,
    ) -> Result<Self> {
        Self::load_mode(
            directory.as_ref(),
            None,
            device,
            LoadOptions::default(),
            TextLoad::Qat(target, format),
        )
        .await
    }
    async fn load_mode(
        directory: &Path,
        weights: Option<&Path>,
        device: Device,
        options: LoadOptions,
        mode: TextLoad<'_>,
    ) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        let config = Config::from_json(serde_json::from_slice(
            &std::fs::read(directory.join("config.json")).context("reading Qwen3-VL config")?,
        )?)?;
        let source = weight_source(&config, weights.unwrap_or(directory)).await?;
        Self::from_archive_admitted(config, source, device, options, mode, |_| Ok(())).await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(config, source, device, options, TextLoad::Inference(None), |_| Ok(())).await
    }
    /// Reattach frozen PEFT language-backbone factors to a standalone conditioner.
    pub async fn from_archive_with_adapter(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        adapter: &clumsy_nn::peft::AdapterFile,
    ) -> Result<Self> {
        Self::from_archive_admitted(
            config,
            source,
            device,
            options,
            TextLoad::Inference(Some(adapter)),
            |_| Ok(()),
        )
        .await
    }
    pub(super) async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        mode: TextLoad<'_>,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        supports(&config)?;
        options.phase_memory.validate()?;
        let gguf = source.is_gguf();
        let dense_training = !matches!(mode, TextLoad::Inference(_) | TextLoad::Training(Some(_)));
        ensure!(
            !(gguf && dense_training),
            "Qwen3-VL full-weight training requires dense BF16 weights, not GGUF"
        );
        let training_inventory = dense_training.then(|| dense_inventory(&source)).transpose()?;
        let state = gguf.then(|| source.inspect_state()).transpose()?;
        let packed_table = if let Some(state) = &state {
            state
                .state_info(source.weight_name(&format!("{TEXT_SCOPE}.embed_tokens.weight"))?)?
                .encoding
                .is_some()
        } else {
            false
        };
        let mut norm_dtypes = Vec::new();
        if let Some(state) = &state {
            for i in 0..config.decoder.num_hidden_layers {
                let mut dtypes = [DType::BF16; 4];
                for (slot, name) in [
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn.q_norm",
                    "self_attn.k_norm",
                ]
                .into_iter()
                .enumerate()
                {
                    let name = format!("{TEXT_SCOPE}.layers.{i}.{name}.weight");
                    let info = state.state_info(source.weight_name(&name)?)?;
                    ensure!(info.encoding.is_none(), "Qwen3-VL norms must remain dense");
                    dtypes[slot] = info.dtype;
                }
                norm_dtypes.push(dtypes);
            }
        }
        let weight_budget = options.weight_budget;
        let supports_async = source.supports_async_loading();
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("text_encoder", device.clone(), weight_budget)],
        )?;
        let root = placement.builder(DType::BF16)?;
        let variables = if gguf {
            root.pp(TEXT_SCOPE)
        } else {
            let mut prefixes = Vec::new();
            for prefix in [TEXT_SCOPE, "language_model", ""] {
                let variables = root.pp(prefix);
                if variables.contains("embed_tokens.weight")? {
                    prefixes.push(variables);
                }
            }
            ensure!(
                prefixes.len() == 1,
                "expected exactly one Qwen3-VL text embedding prefix"
            );
            prefixes.pop().unwrap()
        };
        // Resolve adapter and QAT names relative to the same alias-aware root as the layers.
        let scope = |target: &str| -> Result<String> {
            config.text_projection_shape(target)?;
            Ok(variables.pp(text_relative_scope(target)).prefix().to_owned())
        };
        let policy = match mode {
            TextLoad::Inference(None) => Default::default(),
            TextLoad::Inference(Some(file)) => {
                config.validate_text_adapter(file)?;
                let (lora, factors) = file.read_mapped(scope).await?;
                crate::ModelLoadOptions {
                    lora: Some(lora),
                    lora_factors: Some(factors),
                    ..Default::default()
                }
            }
            TextLoad::Training(lora) => training_policy(lora),
            #[cfg(feature = "ggml")]
            TextLoad::Qat(target, format) => {
                placement.configure_qat_projections(&[scope(target)?.into()], Some(format))?;
                training_policy(None)
            }
        };
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        let policy = options.resident_policy(policy);
        let loading = crate::model::ResidentLoading::for_source(supports_async, &device, &policy);
        let embedding = variables
            .pp("embed_tokens")
            .with_group("embedding", async |v| config.embedding.table(packed_table, v).await)
            .await?;
        ensure!(
            config.layer.hidden_size == config.embedding.hidden_size,
            "inconsistent Qwen3-VL text width"
        );
        let mut layers = Vec::new();
        for index in 0..config.decoder.num_hidden_layers {
            let dtypes = norm_dtypes.get(index).copied().unwrap_or([DType::BF16; 4]);
            layers.push(PlacedLayer::load(variables.pp(format!("layers.{index}")), &config.layer, dtypes).await?);
        }
        let frequencies = Frequencies::from_config(&ROPE, &config.rope, config.layer.head_dim)?;
        if let Some(inventory) = training_inventory {
            require_dense_weights(&placement, &inventory)?;
        }
        let training = loading
            .materialize_admitted(&placement, None, || Ok(crate::decoder::StateSpec::default()), admit)
            .await?;
        if let Some(progress) = &policy.progress {
            progress.stage("ready");
        }
        Ok(Self {
            config,
            frequencies,
            device,
            placement,
            embedding,
            layers,
            training,
            activation_checkpointing: false,
        })
    }
    /// Recompute each text layer during backward instead of retaining its
    /// activations. Applies to a LoRA training load and changes no value. Image
    /// rows are replayed like text rows; DeepStack additions happen between
    /// layers and stay outside the replayed regions. Layer boundaries and rotary
    /// tables are still retained, and an observer receives each replayed layer's
    /// output but not its interior values.
    pub fn set_activation_checkpointing(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || (self.training.is_some() && self.placement.lora_config().is_some()),
            "activation checkpointing requires a LoRA training load"
        );
        self.activation_checkpointing = enabled;
        Ok(())
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("Qwen3-VL text encoder was not loaded for training")?
            .parameters())
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// Encode one fresh sequence at positions 0..tokens.len().
    /// Returns dense BF16 [tokens.len(), hidden_size] after the final layer's
    /// residual addition. No normalization, vocabulary projection, pooling,
    /// prefix removal or padding is applied to this output.
    pub async fn encode(&self, tokens: &[U24]) -> Result<Tensor> {
        self.encode_observed(tokens, |_, _| {}).await
    }
    /// Observe ordinary intermediate tensors without changing execution.
    /// Retaining a tensor in the observer retains its backing allocation.
    /// With activation checkpointing on, a replayed layer reports its output but not its interior values.
    pub async fn encode_observed(&self, tokens: &[U24], mut observe: impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        self.validate_tokens(tokens)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.encode_inner(tokens, &[], &[], &mut observe).await;
        execution.finish().await?;
        result
    }
    /// Encode one contiguous still-image span. Its placeholders are replaced
    /// with the main visual projection, and DeepStack outputs are added after
    /// the first decoder layers. Rotary positions use the merged image grid;
    /// causal attention continues to follow physical sequence order.
    pub async fn encode_visual(
        &self,
        tokens: &[U24],
        image_range: Range<usize>,
        features: &VisualFeatures,
    ) -> Result<Tensor> {
        self.encode_visual_observed(tokens, image_range, features, |_, _| {})
            .await
    }
    pub async fn encode_visual_observed(
        &self,
        tokens: &[U24],
        image_range: Range<usize>,
        features: &VisualFeatures,
        observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.encode_visuals_observed(
            tokens,
            std::slice::from_ref(&image_range),
            std::slice::from_ref(features),
            observe,
        )
        .await
    }
    /// Fuse a nonempty ordered collection of still-image spans. Image ranges
    /// are sorted, disjoint and cover exactly the checkpoint's image-pad IDs.
    /// Each image retains its own grid and DeepStack features. Tracked visual
    /// projections require a text encoder loaded for training.
    pub async fn encode_visuals(
        &self,
        tokens: &[U24],
        image_ranges: &[Range<usize>],
        features: &[VisualFeatures],
    ) -> Result<Tensor> {
        self.encode_visuals_observed(tokens, image_ranges, features, |_, _| {})
            .await
    }
    /// Existing text observer names describe the full sequence after all
    /// images have been fused at that boundary.
    pub async fn encode_visuals_observed(
        &self,
        tokens: &[U24],
        image_ranges: &[Range<usize>],
        features: &[VisualFeatures],
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_tokens(tokens)?;
        ensure!(
            !features.is_empty() && image_ranges.len() == features.len(),
            "Qwen3-VL visual conditioning needs one nonempty range per image"
        );
        let first = &features[0];
        ensure!(
            first.deepstack().len() <= self.layers.len(),
            "Qwen3-VL DeepStack outputs exceed text layer count"
        );
        let mut previous_end = 0;
        for (range, image) in image_ranges.iter().zip(features) {
            ensure!(
                range.start >= previous_end && range.start < range.end && range.end <= tokens.len(),
                "Qwen3-VL image ranges must be sorted, disjoint, nonempty and within the sequence"
            );
            ensure!(
                image.image_token_id() == first.image_token_id()
                    && image.spatial_merge_size() == first.spatial_merge_size()
                    && image.deepstack().len() == first.deepstack().len(),
                "Qwen3-VL visual features disagree on image token, merge geometry or DeepStack count"
            );
            ensure!(
                tokens[previous_end..range.start]
                    .iter()
                    .all(|token| token.get() != first.image_token_id())
                    && tokens[range.clone()]
                        .iter()
                        .all(|token| token.get() == first.image_token_id()),
                "Qwen3-VL image ranges must cover exactly the image placeholders"
            );
            for value in std::iter::once(image.hidden_states()).chain(image.deepstack()) {
                ensure!(
                    self.training.is_some() || !value.requires_grad(),
                    "tracked visual projections require a training text encoder"
                );
                crate::vision::dense_tensor(
                    value,
                    DType::BF16,
                    &[range.len(), self.config.embedding.hidden_size],
                    &self.device,
                )?;
            }
            previous_end = range.end;
        }
        ensure!(
            tokens[previous_end..]
                .iter()
                .all(|token| token.get() != first.image_token_id()),
            "Qwen3-VL image ranges must cover exactly the image placeholders"
        );
        visual_positions(tokens.len(), image_ranges, features)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.encode_inner(tokens, image_ranges, features, &mut observe).await;
        execution.finish().await?;
        result
    }
    fn validate_tokens(&self, tokens: &[U24]) -> Result<()> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.config.decoder.max_position_embeddings,
            "Qwen3-VL text sequence must fit the nonempty model context"
        );
        ensure!(
            tokens
                .iter()
                .all(|id| (id.get() as usize) < self.config.embedding.vocab_size),
            "Qwen3-VL input token is outside the vocabulary"
        );
        Ok(())
    }
    async fn encode_inner(
        &self,
        tokens: &[U24],
        image_ranges: &[Range<usize>],
        features: &[VisualFeatures],
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let mut hidden = self.embedding.lookup(tokens, &self.device).await?;
        observe("embed_tokens", &hidden);
        let sections = self.config.rope.mrope_section.unwrap_or(DEFAULT_SECTIONS);
        let rotary = if !features.is_empty() {
            for (range, image) in image_ranges.iter().zip(features) {
                hidden = replace_rows(&hidden, range, image.hidden_states()).await?;
            }
            observe("visual_embeddings", &hidden);
            Rotary::from_positions(
                &self.frequencies,
                sections,
                visual_positions(tokens.len(), image_ranges, features)?.into_iter(),
                &self.device,
            )
            .await?
        } else {
            Rotary::from_positions(
                &self.frequencies,
                sections,
                (0..u32::try_from(tokens.len()).context("Qwen3-VL text position exceeds u32")?).map(|p| [p; 3]),
                &self.device,
            )
            .await?
        };
        observe("rotary.cos", &rotary.cos);
        observe("rotary.sin", &rotary.sin);
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = if self.activation_checkpointing {
                layer
                    .group
                    .execute(std::slice::from_ref(&hidden), false, async |inputs| {
                        layer.checkpoint(&inputs[0], &rotary, &self.config.layer).await
                    })
                    .await?
            } else {
                layer
                    .body
                    .forward(&hidden, &rotary, &self.config.layer, &mut |name, value| {
                        observe(&format!("layers.{index}.{name}"), value)
                    })
                    .await?
            };
            observe(&format!("layers.{index}"), &hidden);
            let mut injected = false;
            for (range, image) in image_ranges.iter().zip(features) {
                if let Some(addition) = image.deepstack().get(index) {
                    let rows = hidden.narrow(0, range.start, range.len())?.add(addition).await?;
                    hidden = replace_rows(&hidden, range, &rows).await?;
                    injected = true;
                }
            }
            if injected {
                observe(&format!("layers.{index}.deepstack"), &hidden);
            }
        }
        Ok(hidden)
    }
}

fn dense_inventory(source: &SourceArchive<'_>) -> Result<clumsy_nn::PlacementInventory> {
    if source.index_metadata().contains_key(clumsy_nn::STATE_METADATA_KEY)
        || source
            .shards()
            .iter()
            .any(|s| s.metadata.contains_key(clumsy_nn::STATE_METADATA_KEY))
    {
        source.inspect_state()
    } else {
        source.inspect()
    }
}

/// Only enforce the dense BF16 contract on the component's declared weights.
fn require_dense_weights(placement: &Placement, inventory: &clumsy_nn::PlacementInventory) -> Result<()> {
    for name in placement.groups()?.into_iter().flat_map(|group| group.members) {
        let dense = if inventory.state.is_empty() {
            inventory
                .tensors
                .get(&name)
                .with_context(|| format!("missing weight {name}"))?
                .tensor_dtype()?
                == DType::BF16
        } else {
            let info = inventory.state_info(&name)?;
            info.dtype == DType::BF16 && info.encoding.is_none()
        };
        ensure!(dense, "Qwen3-VL weight {name} must have dense BF16 storage");
    }
    Ok(())
}

async fn replace_rows(input: &Tensor, range: &Range<usize>, rows: &Tensor) -> Result<Tensor> {
    let mut parts = Vec::with_capacity(3);
    if range.start > 0 {
        parts.push(input.narrow(0, 0, range.start)?);
    }
    parts.push(rows.clone());
    let count = input.layout().dim(0);
    if range.end < count {
        parts.push(input.narrow(0, range.end, count - range.end)?);
    }
    shape::cat(&parts.iter().collect::<Vec<_>>(), 0).await
}

fn visual_positions(count: usize, image_ranges: &[Range<usize>], features: &[VisualFeatures]) -> Result<Vec<[u32; 3]>> {
    let mut positions = Vec::with_capacity(count);
    let mut cursor = 0;
    let mut next = 0usize;
    for (range, image) in image_ranges.iter().zip(features) {
        let [time, height, width] = image.grid_thw();
        let merge = image.spatial_merge_size();
        ensure!(
            time == 1
                && merge > 0
                && height > 0
                && width > 0
                && height.is_multiple_of(merge)
                && width.is_multiple_of(merge),
            "invalid Qwen3-VL still-image grid"
        );
        let (height, width) = (height / merge, width / merge);
        ensure!(
            height.checked_mul(width) == Some(range.len()),
            "Qwen3-VL grid/image range mismatch"
        );
        for _ in cursor..range.start {
            positions.push([u32::try_from(next)?; 3]);
            next = next.checked_add(1).context("Qwen3-VL rotary position overflow")?;
        }
        let start = u32::try_from(next)?;
        for y in 0..height {
            for x in 0..width {
                positions.push([
                    start,
                    start
                        .checked_add(u32::try_from(y)?)
                        .context("Qwen3-VL rotary position overflow")?,
                    start
                        .checked_add(u32::try_from(x)?)
                        .context("Qwen3-VL rotary position overflow")?,
                ]);
            }
        }
        next = next
            .checked_add(height.max(width))
            .context("Qwen3-VL rotary position overflow")?;
        cursor = range.end;
    }
    for _ in cursor..count {
        positions.push([u32::try_from(next)?; 3]);
        next = next.checked_add(1).context("Qwen3-VL rotary position overflow")?;
    }
    Ok(positions)
}

struct Layer {
    input_norm: Bf16RmsNorm,
    post_norm: Bf16RmsNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: Bf16RmsNorm,
    key_norm: Bf16RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}
/// A layer with the residency group and builder that block replay rebuilds it from.
struct PlacedLayer {
    group: clumsy_nn::ExecutionGroup,
    variables: VarBuilder,
    norms: [DType; 4],
    body: Layer,
}
impl PlacedLayer {
    async fn load(variables: VarBuilder, c: &LayerConfig, norms: [DType; 4]) -> Result<Self> {
        variables
            .with_group("decoder_layer", async |v| {
                Ok(Self {
                    group: v.execution_group()?.context("missing layer group")?,
                    variables: variables.clone(),
                    norms,
                    body: Layer::build(&v, c, norms).await?,
                })
            })
            .await
    }
    /// Run the layer as an activation-checkpoint region whose ports are the hidden
    /// rows, the rotary tables, and the group's weights and adapter factors.
    async fn checkpoint(&self, input: &Tensor, rotary: &Rotary, c: &LayerConfig) -> Result<Tensor> {
        const WEIGHTS: usize = 3;
        let (weights, bind) = self.group.lora_replay_inputs(&self.variables)?;
        let mut ports = vec![input.clone(), rotary.cos.clone(), rotary.sin.clone()];
        ports.extend(weights);
        let (config, norms) = (*c, self.norms);
        let [output] = clumsy_nn::activation_checkpoint::inferred_region(&ports, async move |ports| {
            let body = Layer::build(&bind(&ports[WEIGHTS..])?, &config, norms).await?;
            let rotary = Rotary {
                cos: ports[1].clone(),
                sin: ports[2].clone(),
            };
            Ok([body.forward(&ports[0], &rotary, &config, &mut |_, _| {}).await?])
        })
        .await?;
        Ok(output)
    }
}
impl Layer {
    async fn build(v: &VarBuilder, c: &LayerConfig, norms: [DType; 4]) -> Result<Self> {
        let h = c.hidden_size;
        let (q, kv) = c.projection_widths()?;
        let eps = f64::from(c.rms_norm_eps);
        Ok(Self {
            input_norm: Bf16RmsNorm::load(h, eps, v.pp("input_layernorm").with_dtype(norms[0])).await?,
            post_norm: Bf16RmsNorm::load(h, eps, v.pp("post_attention_layernorm").with_dtype(norms[1])).await?,
            query: linear_b(h, q, c.attention_bias, v.pp("self_attn.q_proj")).await?,
            key: linear_b(h, kv, c.attention_bias, v.pp("self_attn.k_proj")).await?,
            value: linear_b(h, kv, c.attention_bias, v.pp("self_attn.v_proj")).await?,
            output: linear_b(q, h, c.attention_bias, v.pp("self_attn.o_proj")).await?,
            query_norm: Bf16RmsNorm::load(c.head_dim, eps, v.pp("self_attn.q_norm").with_dtype(norms[2])).await?,
            key_norm: Bf16RmsNorm::load(c.head_dim, eps, v.pp("self_attn.k_norm").with_dtype(norms[3])).await?,
            gate: linear_b(h, c.intermediate_size, false, v.pp("mlp.gate_proj")).await?,
            up: linear_b(h, c.intermediate_size, false, v.pp("mlp.up_proj")).await?,
            down: linear_b(c.intermediate_size, h, false, v.pp("mlp.down_proj")).await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        rotary: &Rotary,
        c: &LayerConfig,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let norm = self.input_norm.forward_single(input).await?;
        observe("input_layernorm", &norm);
        let n = input.layout().dim(0);
        let q = self.query.forward_single(&norm).await?;
        let k = self.key.forward_single(&norm).await?;
        let v = self.value.forward_single(&norm).await?;
        observe("self_attn.q_proj", &q);
        observe("self_attn.k_proj", &k);
        observe("self_attn.v_proj", &v);
        let q = self
            .query_norm
            .forward_single(&q.reshape(&[n, c.num_attention_heads, c.head_dim])?)
            .await?;
        let k = self
            .key_norm
            .forward_single(&k.reshape(&[n, c.num_key_value_heads, c.head_dim])?)
            .await?;
        observe("self_attn.q_norm", &q);
        observe("self_attn.k_norm", &k);
        let q = rotary.apply(&q).await?;
        let k = rotary.apply(&k).await?;
        observe("self_attn.rotary_q", &q);
        observe("self_attn.rotary_k", &k);
        let v = v.reshape(&[n, c.num_key_value_heads, c.head_dim])?;
        let attention = clumsy_nn::sdpa(&q, &k, &v, 0, (c.head_dim as f64).powf(-0.5) as f32, None).await?;
        observe("self_attn.attention", &attention);
        let attention = self
            .output
            .forward_single(&attention.reshape(&[n, c.num_attention_heads * c.head_dim])?)
            .await?;
        observe("self_attn.o_proj", &attention);
        let residual = input.add(&attention).await?;
        let norm = self.post_norm.forward_single(&residual).await?;
        observe("post_attention_layernorm", &norm);
        let gate = self.gate.forward_single(&norm).await?;
        let up = self.up.forward_single(&norm).await?;
        observe("mlp.gate_proj", &gate);
        observe("mlp.up_proj", &up);
        let mlp = self
            .down
            .forward_single(&c.hidden_act.forward_single(&gate).await?.mul(&up).await?)
            .await?;
        observe("mlp.down_proj", &mlp);
        residual.add(&mlp).await
    }
}
struct Rotary {
    cos: Tensor,
    sin: Tensor,
}
impl Rotary {
    async fn from_positions(
        frequencies: &Frequencies,
        sections: [usize; 3],
        positions: impl ExactSizeIterator<Item = [u32; 3]>,
        device: &Device,
    ) -> Result<Self> {
        let shape = [positions.len(), 1, frequencies.inverse.len()];
        let angles = positions
            .flat_map(|position| {
                frequencies
                    .inverse
                    .iter()
                    .enumerate()
                    .map(move |(i, &frequency)| position[rotary::mrope_axis(sections, i)] as f32 * frequency)
            })
            .collect::<Vec<_>>();
        let angles = Tensor::from_slice_on(&angles, &shape, device).await?;
        Ok(Self {
            cos: angles.cos().await?.to_dtype(DType::BF16).await?,
            sin: angles.sin().await?.to_dtype(DType::BF16).await?,
        })
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        let half = self.cos.layout().dim(2);
        let left = input.narrow(2, 0, half)?;
        let right = input.narrow(2, half, half)?;
        let first = left
            .mul(&self.cos)
            .await?
            .add(&right.neg().await?.mul(&self.sin).await?)
            .await?;
        let second = right.mul(&self.cos).await?.add(&left.mul(&self.sin).await?).await?;
        shape::cat(&[&first, &second], 2).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{
        Value,
        json,
    };

    #[clumsy_compute_macros::test]
    async fn rotary_matches_qwen3_vl_text_oracle() -> Result<()> {
        let reference: Value = serde_json::from_str(include_str!("../../tests/fixtures/rope_oracle.json"))?;
        for (name, probe) in reference["probes"]["qwen3_vl_text"].as_object().context("probes")? {
            let mut json = reference["geometry"]["qwen3_vl_text"].clone();
            let object = json.as_object_mut().context("geometry")?;
            object.extend(
                json!({"model_type":"qwen3_vl_text","hidden_act":"silu","rms_norm_eps":1e-6})
                    .as_object()
                    .unwrap()
                    .clone(),
            );
            object.extend(probe["members"].as_object().context("members")?.clone());
            let config = Config::from_json(json)?;
            let frequencies = Frequencies::from_config(&ROPE, &config.rope, config.layer.head_dim);
            if name == "scaling_replaces_with_yarn" {
                assert!(frequencies.is_err(), "the text encoder does not run YaRN");
                continue;
            }
            let frequencies = frequencies?;
            let expected: Vec<u32> = serde_json::from_value(probe["inv_freq"].clone())?;
            let axes: Vec<usize> = serde_json::from_value(probe["axes"].clone())?;
            let position = [1, 3, 5];
            let table = Rotary::from_positions(
                &frequencies,
                config.rope.mrope_section.unwrap_or(DEFAULT_SECTIONS),
                [position].into_iter(),
                &Device::Cpu,
            )
            .await?;
            assert_eq!(frequencies.inverse.len(), expected.len(), "{name}");
            let sin = table.sin.as_slice::<clumsy_nn::BF16>()?;
            for (i, bits) in expected.into_iter().enumerate() {
                let f = f32::from_bits(bits);
                assert!((frequencies.inverse[i] - f).abs() <= f * 1e-5, "{name}: pair {i}");
                let angle = position[axes[i]] as f32 * f;
                assert_eq!(
                    sin[i],
                    clumsy_nn::BF16::from_f32(angle.sin()),
                    "{name}: axis at pair {i}"
                );
            }
            assert_eq!(Config::from_json(serde_json::to_value(&config)?)?.rope, config.rope);
        }
        Ok(())
    }
}
