//! Qwen3.5 dense decoder execution with full attention and gated DeltaNet layers.
//!
//! Sessions own KV, BF16 convolution history and F32 recurrent state. Prefill
//! uses 64-row DeltaNet chunks; shorter cached blocks use their actual length.
//! Cached single-token decode uses the recurrent formula, as does every row of a
//! speculative block, whose prefix can be kept without another forward.
//! Resident and streamed weights share this path.
//! Token rows traverse each layer together; convolution and DeltaNet recurrence
//! remain lane-local, with publication owned by the decoder.
//! Optional still-image loading combines the checkpoint processor and visual
//! tower with these same decoder weights; text-only loading omits that component.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust tensor composition, request-local state and existing placement;
// projected input and an optional resident still-image tower are included; no video.
// The MTP head in `qwen3_5/mtp.rs` has its own notice.
use crate::decoder::replay::{
    self,
    DecodeOutput,
};
use crate::decoder::{
    CacheLayout,
    CacheState,
    DecoderStep,
    DeviceProposals,
    HistoryId,
    HistoryPool,
    KvFormat,
    LaneStep,
    LaneStorage,
    ModelSession,
    Proposals,
    RecurrentId,
    StateSpec,
    StateTensor,
    TokenModel,
};
use crate::mlp::GatedMlp;
pub use crate::mlp::GatedMlpConfig;
use crate::model::{
    AdapterFuture,
    Architecture,
    LoadedModel,
    Logits,
    ModelCapabilities,
    ModelConfig,
    ModelLoadFuture,
    ModelLoadOptions,
    ResidentLoading,
    TransformerConfig,
    TransformerModel,
};
use crate::rotary::{
    self,
    Frequencies,
    Rope,
    RopeClass,
    RopeType,
};
use crate::text_config::{
    RmsConfig,
    TokenConfig,
};
use crate::{
    ImageFeatures,
    PreparedPrompt,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    BF16,
    Conv1dConfig,
    Conv1dPadding,
    DType,
    Device,
    ExecutionGroup,
    KvSequence,
    Linear,
    LoadMode,
    Module,
    PagedBatch,
    Placement,
    PlacementOwner,
    PlacementProfile,
    ProjectionInput,
    Result,
    SourceArchive,
    Tensor,
    TensorMut,
    U24,
    VarBuilder,
    Weight,
    linear_b,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;
mod delta;
mod dspark;
pub mod image;
mod mtp;
mod speculator;
use crate::draft_layer::{
    DraftInputs,
    DraftLayer,
};
use speculator::{
    HeadMetadata,
    Speculator,
};
pub mod peft;
pub mod vision;
pub use image::ImageProcessor;
pub use vision::{
    VisionConfig,
    VisionEncoder,
};
mod weights;
use crate::weights::TokenTable;
use weights::WeightLayout;
#[cfg(feature = "ggml")]
mod gguf;
mod streaming;
pub use streaming::{
    RollingOptions,
    WeightSource,
};
const ROPE: RopeClass = RopeClass {
    partial_rotary_factor: Some(0.25),
    kinds: &[RopeType::Default, RopeType::Yarn],
    ..RopeClass::TEXT
};
const DEFAULT_SECTIONS: [usize; 3] = [11, 11, 10];

/// Metadata needed to consume projected still-image rows. This does not imply
/// that a decoder checkpoint contains a vision encoder or processor.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ImageInputConfig {
    pub image_token_id: u32,
    pub spatial_merge_size: usize,
}
/// Optional visual construction metadata. Retaining this configuration does not
/// allocate visual weights or qualify an unsupported tower for image loading.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ImageModelConfig {
    pub vision: VisionConfig,
    pub start_token_id: Option<u32>,
    pub end_token_id: Option<u32>,
}
/// One projected image and its original patch grid `[1, height, width]`.
pub struct Image {
    pub features: ImageFeatures,
    pub grid_thw: [usize; 3],
}
struct ImageContext {
    config: Config,
    positions: Vec<[u32; 3]>,
    next_position: u32,
}
/// Dense text geometry with optional visual construction metadata. Ordinary
/// text loading ignores visual tensors; image loading declares its tower
/// separately into the shared weight placement before materialization. A
/// resident inference load of dense weights also declares the MTP head the
/// checkpoint carries.
#[derive(Clone, Debug, PartialEq, clumsy_nn::ModelConfiguration)]
pub struct Config {
    pub decoder: DecoderConfig,
    pub embedding: TokenConfig,
    pub norm: RmsConfig<f32>,
    pub attention: AttentionConfig,
    pub delta: DeltaConfig,
    pub mlp: GatedMlpConfig,
    #[config(at("rope_parameters"))]
    pub rope: Rope,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct DecoderConfig {
    pub model_type: Box<str>,
    pub eos_token_id: u32,
    pub num_hidden_layers: usize,
    pub layer_types: Box<[Box<str>]>,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Decoder layers of the checkpoint's MTP head, where the configuration
    /// states them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_num_hidden_layers: Option<usize>,
    /// Whether the MTP head embeds tokens with a table of its own.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mtp_use_dedicated_embeddings: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_input: Option<ImageInputConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_model: Option<ImageModelConfig>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct AttentionConfig {
    pub hidden_size: usize,
    pub rms_norm_eps: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub attention_bias: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct DeltaConfig {
    pub hidden_size: usize,
    pub rms_norm_eps: f32,
    pub hidden_act: clumsy_nn::Activation,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
}

impl Config {
    /// Normalize a text or composite HF configuration, retaining outer tying defaults.
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        let image_model = if json.get("text_config").is_some()
            && json.get("vision_config").is_some_and(|v| !v.is_null())
        {
            Some(ImageModelConfig {
                vision: VisionConfig::metadata(&json)?,
                start_token_id: serde_json::from_value(json.get("vision_start_token_id").cloned().unwrap_or_default())?,
                end_token_id: serde_json::from_value(json.get("vision_end_token_id").cloned().unwrap_or_default())?,
            })
        } else {
            None
        };
        let tied = json.get("tie_word_embeddings").cloned();
        let image = json.get("image_token_id").and_then(serde_json::Value::as_u64).zip(
            json.pointer("/vision_config/spatial_merge_size")
                .and_then(serde_json::Value::as_u64),
        );
        if let Some(text) = json.get_mut("text_config") {
            ensure!(text.is_object(), "text_config must be an object");
            json = text.take();
            if let Some(image_model) = image_model {
                json["image_model"] = serde_json::to_value(image_model)?;
            }
            if let Some((image_token_id, spatial_merge_size)) = image {
                json["image_input"] =
                    serde_json::json!({"image_token_id": image_token_id, "spatial_merge_size": spatial_merge_size});
            }
            if json.get("tie_word_embeddings").is_none()
                && let Some(tied) = tied
            {
                json["tie_word_embeddings"] = tied;
            }
        }
        rotary::standardize(json.as_object_mut().context("Qwen3.5 config must be an object")?, &ROPE)?;
        let mut config: Self = serde_json::from_value(json)?;
        // A null fraction means whole-head, not the class's quarter-head
        // default. Save that width explicitly so the next load keeps it.
        config.rope.partial_rotary_factor.get_or_insert(1.);
        Ok(config)
    }
    /// Edit in HF coordinates so every module sees the same shared keys. A
    /// document need not describe a loadable model to be edited or exported.
    pub fn edit_hf(&mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
        crate::text_config::edit_hf(self, edit, Self::from_json)
    }
    fn projected_config(&self) -> Self {
        let mut config = self.clone();
        // Projected inputs depend on decoder geometry, not on whether visual
        // weights were loaded or included in a native decoder export.
        config.decoder.image_model = None;
        config
    }
    fn validate_image_input(&self) -> Result<&ImageInputConfig> {
        let metadata = self
            .decoder
            .image_input
            .as_ref()
            .context("Qwen image-input metadata is missing (text-only checkpoint)")?;
        ensure!(
            metadata.spatial_merge_size > 0 && (metadata.image_token_id as usize) < self.embedding.vocab_size,
            "invalid Qwen image-input metadata"
        );
        Ok(metadata)
    }
    /// Prepare already-projected image features for this decoder configuration.
    /// Supply features from the matching checkpoint on the model's device.
    pub fn prepare_prompt(&self, tokens: Vec<U24>, images: Vec<Image>) -> Result<PreparedPrompt> {
        let metadata = self.validate_image_input()?;
        ensure!(
            tokens.len() <= self.decoder.max_position_embeddings,
            "prepared prompt exceeds model context"
        );
        let mut positions = Vec::with_capacity(tokens.len());
        let mut next = 0u32;
        let mut features = Vec::with_capacity(images.len());
        for image in images {
            let range = image.features.range();
            ensure!(
                range.start >= positions.len() && range.end <= tokens.len(),
                "unordered or out-of-range image span"
            );
            for _ in positions.len()..range.start {
                positions.push([next; 3]);
                next = next.checked_add(1).context("rotary position overflow")?;
            }
            let [time, height, width] = image.grid_thw;
            let merge = metadata.spatial_merge_size;
            ensure!(
                time == 1 && height > 0 && width > 0 && height.is_multiple_of(merge) && width.is_multiple_of(merge),
                "Qwen still-image grid must be [1, H, W] with positive divisible spatial dimensions"
            );
            let (height, width) = (height / merge, width / merge);
            ensure!(
                height.checked_mul(width) == Some(range.len()),
                "Qwen grid/feature row count mismatch"
            );
            for h in 0..height {
                for w in 0..width {
                    positions.push([
                        next,
                        next.checked_add(u32::try_from(h)?)
                            .context("rotary position overflow")?,
                        next.checked_add(u32::try_from(w)?)
                            .context("rotary position overflow")?,
                    ]);
                }
            }
            next = next
                .checked_add(u32::try_from(height.max(width))?)
                .context("rotary position overflow")?;
            features.push(image.features);
        }
        for _ in positions.len()..tokens.len() {
            positions.push([next; 3]);
            next = next.checked_add(1).context("rotary position overflow")?;
        }
        PreparedPrompt::new(
            tokens,
            features,
            metadata.image_token_id,
            self.embedding.vocab_size,
            self.embedding.hidden_size,
            ImageContext {
                config: self.projected_config(),
                positions,
                next_position: next,
            },
        )
    }
}

fn supports(config: &Config) -> Result<()> {
    ensure!(
        config.decoder.model_type.as_ref() == "qwen3_5_text",
        "expected model_type=qwen3_5_text"
    );
    for kind in &config.decoder.layer_types {
        ensure!(
            matches!(kind.as_ref(), "linear_attention" | "full_attention"),
            "unsupported Qwen layer type {kind}"
        );
    }
    ROPE.runs(config.rope.rope_type)
}

pub(super) static ARCHITECTURE: Architecture = Architecture {
    discovery: crate::catalog::Description {
        id: "qwen3-5",
        label: "Qwen3.5",
        tasks: &["text"],
        roles: &[],
        requirements: &[
            "Text generation; image input additionally requires paired visual weights and processor assets.",
            "PEFT Linear LoRA is an attachment. Full-parameter training exports are selected as the model checkpoint.",
        ],
        examples: &["Qwen/Qwen3.5-0.8B"],
    },
    name: "Qwen3_5ForCausalLM",
    #[cfg(feature = "ggml")]
    gguf: Some(("qwen35", crate::model::gguf_config::<Config>)),
    aliases: &["Qwen3_5ForConditionalGeneration"],
    model_type: "qwen3_5_text",
    capabilities: ModelCapabilities {
        training: true,
        generation: true,
        default_kv_format: KvFormat::BUILD_DEFAULT,
        inference_adapters: true,
        ..ModelCapabilities::INFERENCE_ONLY
    },
    parse: |json| Ok(Config::from_json(json)?.into()),
};
impl From<Config> for TransformerConfig {
    fn from(config: Config) -> Self {
        Self::new(config, &ARCHITECTURE)
    }
}
impl crate::ArchiveConfig for Config {
    fn from_archive(source: &SourceArchive<'_>) -> Result<Self> {
        ARCHITECTURE.read_config(source, Self::from_json)
    }
    #[cfg(feature = "ggml")]
    fn from_gguf_archive(source: &clumsy_nn::GgufArchive<'_>) -> Result<Self> {
        ARCHITECTURE.check_gguf(source)?;
        Self::read_gguf_geometry(source)
    }
}
impl ModelConfig for Config {
    fn adopt_mtp(
        &self,
        target: &mut SourceArchive<'_>,
        donor: SourceArchive<'static>,
        _: Option<serde_json::Value>,
    ) -> Result<()> {
        ensure!(
            target.adopt(donor, |name| name.starts_with("mtp.").then(|| name.clone()))? != 0,
            "Qwen3.5 draft model has no mtp.* tensors"
        );
        Ok(())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn to_json(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(self)?)
    }
    fn checkpoint_json(&self, images: bool) -> Result<serde_json::Value> {
        let mut config = self.clone();
        if !images {
            config.decoder.image_model = None;
        }
        Ok(serde_json::to_value(config)?)
    }
    fn image_asset_filename(&self) -> Option<&'static str> {
        self.decoder.image_model.as_ref().map(|_| "preprocessor_config.json")
    }
    fn supports_image_training(&self) -> bool {
        self.decoder.image_model.is_some()
    }
    fn vocab_size(&self) -> usize {
        self.embedding.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.decoder.max_position_embeddings
    }
    fn supports(&self) -> Result<()> {
        supports(self)
    }
    fn read_adapter<'a>(
        &'a self,
        weights: &'a SourceArchive<'_>,
        adapter: &'a crate::AdapterSource,
    ) -> AdapterFuture<'a> {
        Box::pin(async move {
            let decoder = decoder_scope(weights, crate::vision::stored_state(weights)?.as_ref())?;
            let layout = WeightLayout::from_archive(weights)?;
            adapter
                .file()
                .read_mapped(|module| {
                    let target = peft::scope(decoder, module);
                    layout.check_peft_target(&target, &self.delta)?;
                    Ok(target)
                })
                .await
        })
    }
    fn load<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        kv_format: KvFormat,
    ) -> ModelLoadFuture<'a> {
        Box::pin(async move {
            ensure!(
                !source.uses_gguf_layout()?
                    || options.mode == LoadMode::Inference
                    || options.lora.is_some()
                    || !options.weight_qat.is_empty(),
                "GGUF base weights cannot be trained"
            );
            let image_setup = if let Some(options) = &options.images {
                ensure!(
                    !source.is_gguf(),
                    "Qwen image input requires a safetensors visual tower"
                );
                let metadata = self
                    .decoder
                    .image_model
                    .as_ref()
                    .context("Qwen visual configuration is missing")?;
                let assets = options
                    .assets
                    .as_ref()
                    .context("Qwen image processor assets are missing")?
                    .clone();
                let processor = ImageProcessor::from_json(serde_json::from_str(assets.processor_json())?)?;
                metadata.vision.validate_processor(&processor)?;
                let image = self.validate_image_input()?;
                ensure!(
                    metadata.vision.tower.merger.out_hidden_size == self.embedding.hidden_size
                        && metadata.vision.tower.merger.spatial_merge_size == image.spatial_merge_size,
                    "Qwen visual/text geometry mismatch"
                );
                let start = metadata
                    .start_token_id
                    .context("Qwen vision_start_token_id is missing")?;
                let end = metadata.end_token_id.context("Qwen vision_end_token_id is missing")?;
                ensure!(
                    [start, end, image.image_token_id]
                        .iter()
                        .all(|&id| (id as usize) < self.embedding.vocab_size),
                    "Qwen image token is outside the vocabulary"
                );
                Some((
                    metadata.vision.clone(),
                    processor,
                    assets,
                    crate::image::ImageTokens {
                        vocab_size: self.embedding.vocab_size,
                        image: image.image_token_id,
                        start,
                        end,
                        image_text: "<|image_pad|>",
                        start_text: "<|vision_start|>",
                        end_text: "<|vision_end|>",
                        template_has_wrappers: true,
                    },
                ))
            } else {
                None
            };
            let loading = ResidentLoading::new(&source, &device, &options);
            let paired_training = image_setup.is_some() && options.mode == LoadMode::Training;
            let mut model = Model::declare(
                self.clone(),
                source,
                device.clone(),
                u64::MAX,
                kv_format,
                paired_training,
                &options,
            )
            .await?;
            model.activation_checkpointing = options.activation_checkpointing;
            let placement = model.placement().clone();
            let image_input = if let Some((vision, processor, assets, tokens)) = image_setup {
                let encoder = VisionEncoder::declare(vision, placement.clone(), device).await?;
                Some(crate::image::ImageModel::bind(
                    ImageRuntime {
                        config: self.clone(),
                        processor,
                        encoder,
                    },
                    tokens,
                    assets,
                )?)
            } else {
                None
            };
            let profile = options.resolved_placement()?;
            let training = loading
                .materialize(&placement, Some(&profile), || {
                    model.state_spec(model.kv_format).map(|(spec, _, _)| spec)
                })
                .await?;
            if options.mode == LoadMode::Inference {
                model.select_decode_replay()?;
            }
            Ok(LoadedModel::new(model, placement, training, &options)
                .await?
                .with_image_input(image_input))
        })
    }
}

struct ImageRuntime {
    config: Config,
    processor: ImageProcessor,
    encoder: VisionEncoder,
}
impl crate::image::ImageBackend for ImageRuntime {
    fn max_context_tokens(&self) -> usize {
        self.config.decoder.max_position_embeddings
    }
    fn plan(&self, sizes: &[[usize; 2]]) -> Result<crate::image::ImagePlan> {
        self.processor.plan(sizes)
    }
    async fn encode(&self, images: &[crate::image::RgbImage], max_output_bytes: usize) -> Result<Vec<Tensor>> {
        self.encoder
            .encode(
                &self
                    .processor
                    .prepare(images, self.encoder.device(), max_output_bytes)
                    .await?,
            )
            .await
    }
    fn prepare(
        &self,
        tokens: Vec<U24>,
        features: Vec<ImageFeatures>,
        geometry: &[crate::image::ImageGeometry],
    ) -> Result<PreparedPrompt> {
        self.config.prepare_prompt(
            tokens,
            features
                .into_iter()
                .zip(geometry)
                .map(|(features, geometry)| Image {
                    features,
                    grid_thw: [1, geometry.patch_grid[0], geometry.patch_grid[1]],
                })
                .collect(),
        )
    }
}
impl TransformerModel for Model {
    fn vocab_size(&self) -> usize {
        self.config().embedding.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.config().decoder.max_position_embeddings
    }
    async fn forward(&self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        self.forward_sequence(tokens, logits).await
    }
    async fn forward_prepared(&self, prompt: &PreparedPrompt, logits: Logits) -> Result<Tensor> {
        self.validate_prompt(prompt)?;
        self.forward(
            &[LaneStep {
                lane: 0,
                position: 0,
                tokens: prompt.tokens(),
                blocks: &[],
                prepared: Some(prompt),
                prepared_prefix: None,
            }],
            None,
            logits,
            None,
            None,
            None,
        )
        .await
    }
}

pub struct Model {
    config: Config,
    rotary: Frequencies,
    kv_format: KvFormat,
    device: Device,
    placement: Placement,
    embedding: TokenTable,
    lm_head: Linear,
    layers: Box<[DraftLayer<PlacedLayer>]>,
    activation_checkpointing: bool,
    norm: Norm,
    speculator: Speculator,
    streaming: Option<clumsy_nn::StreamingPlan>,
    replay_weights: bool,
    native_replay: bool,
}
/// Scope of the text decoder in the selected source: `model.language_model`
/// where the weights are those of the multimodal model, `model` for a text-only
/// checkpoint or a GGUF.
fn decoder_scope(source: &SourceArchive<'_>, state: Option<&clumsy_nn::PlacementInventory>) -> Result<&'static str> {
    let embedding = "model.language_model.embed_tokens.weight";
    // GGUF exposes both decoder prefixes for the same tensor. The alias in a
    // full GGUF-layout checkpoint is not evidence of a separate text tower.
    if source.tensors().contains_key(embedding)
        || (state.is_some_and(|state| state.aliases.contains_key(embedding)) && !source.uses_gguf_layout()?)
    {
        Ok("model.language_model")
    } else {
        Ok("model")
    }
}
impl Model {
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_placement(path, device, u64::MAX, None).await
    }
    /// The existing PlacementProfile selects residency and host-byte retention.
    /// The weight budget excludes activations and request state.
    pub async fn load_with_placement(
        path: impl AsRef<Path>,
        device: Device,
        weight_budget: u64,
        profile: Option<&PlacementProfile>,
    ) -> Result<Self> {
        let (config, weights) = crate::open_archive::<Config>(path).await?;
        Self::from_archive(config, weights, device, weight_budget, profile).await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        weight_budget: u64,
        profile: Option<&PlacementProfile>,
    ) -> Result<Self> {
        let options = crate::model::ModelLoadOptions::default();
        let loading = crate::model::ResidentLoading::new(&source, &device, &options);
        let mut model = Self::declare(
            config,
            source,
            device,
            weight_budget,
            ARCHITECTURE.capabilities.default_kv_format,
            false,
            &options,
        )
        .await?;
        loading
            .materialize(&model.placement, profile, || {
                model.state_spec(model.kv_format).map(|(spec, _, _)| spec)
            })
            .await?;
        model.select_decode_replay()?;
        Ok(model)
    }
    async fn declare(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        weight_budget: u64,
        kv_format: KvFormat,
        paired_training: bool,
        options: &ModelLoadOptions,
    ) -> Result<Self> {
        supports(&config)?;
        ensure!(
            config.decoder.layer_types.len() == config.decoder.num_hidden_layers,
            "Qwen layer schedule differs from the decoder layer count"
        );
        let layout = WeightLayout::from_archive(&source)?;
        let bindings = layout.bindings(&config);
        let state = crate::vision::stored_state(&source)?;
        if paired_training {
            crate::vision::require_dense_training_source(&source, state.as_ref())?;
        }
        let prefix = decoder_scope(&source, state.as_ref())?;
        let mut delta_dtypes = Vec::new();
        for (index, kind) in config.decoder.layer_types.iter().enumerate() {
            let mut dtypes = [DType::BF16; 3];
            if kind.as_ref() == "linear_attention" {
                for (slot, name) in ["A_log", "dt_bias", "norm.weight"].into_iter().enumerate() {
                    let local = format!("{prefix}.layers.{index}.linear_attn.{name}");
                    let key = bindings.get(&local).map_or(local.as_str(), AsRef::as_ref);
                    // Native aliases and logical dtypes are header metadata, not physical payload names/types.
                    let dtype = match &state {
                        Some(state) => state.state_info(key)?.dtype,
                        None => source.tensor(key)?.tensor_dtype()?,
                    };
                    ensure!(
                        matches!(dtype, DType::BF16 | DType::F32),
                        "unsupported stored Qwen {name} dtype"
                    );
                    dtypes[slot] = dtype;
                }
            }
            delta_dtypes.push(dtypes);
        }
        let packed_table = layout == WeightLayout::Ggml
            && state
                .as_ref()
                .context("missing GGUF weight descriptors")?
                .state_info("token_embd.weight")?
                .encoding
                .is_some();
        let replay_weights = packed_table
            || replay::hf_weights(
                &source,
                |format| {
                    matches!(format, clumsy_compute::encoding::QuantizedFormat::BlockScaledF8E4M3FN(layout)
                    if layout.grid == clumsy_compute::encoding::Fp8Grid::Cell128)
                },
                // A DSpark draft model's ID offsets are decoded on the host.
                |name| name.strip_prefix(crate::dspark::SCOPE) == Some("d2t"),
            );
        let head = HeadMetadata::read(&source)?;
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("model", device.clone(), weight_budget)],
        )?;
        let root = options
            .projection_builder(&placement, prefix, paired_training.then_some("model.visual"))?
            .with_bindings(&bindings)?;
        let variables = root.pp(prefix);
        let (embedding, lm_head) = variables
            .pp("embed_tokens")
            .with_group("embedding", async |v| {
                let embedding = config.embedding.table(packed_table, v.clone()).await?;
                let head = if config.decoder.tie_word_embeddings {
                    config.embedding.head(v).await?
                } else {
                    config.embedding.head(root.pp("lm_head")).await?
                };
                Ok((embedding, head))
            })
            .await?;
        ensure!(
            (config.decoder.eos_token_id as usize) < config.embedding.vocab_size,
            "EOS token is outside the vocabulary"
        );
        let mut layers = Vec::new();
        for (index, dtypes) in delta_dtypes.into_iter().enumerate() {
            layers.push(
                PlacedLayer::load(variables.pp(format!("layers.{index}")), &config, index, dtypes, layout).await?,
            );
        }
        let norm = Norm::ordinary(config.norm, variables.pp("norm"), layout).await?;
        let speculator = head
            .attach(
                (options.mode == LoadMode::Inference).then_some(options.drafting),
                &root,
                &config,
            )
            .await?;
        let layers = layers
            .into_iter()
            .enumerate()
            .map(|(i, l)| speculator.inputs().wrap_layer(i, l))
            .collect();
        let rotary = Frequencies::from_config(&ROPE, &config.rope, config.attention.head_dim)?;
        Ok(Self {
            config,
            rotary,
            kv_format,
            device,
            placement,
            embedding,
            lm_head,
            layers,
            activation_checkpointing: false,
            norm,
            speculator,
            streaming: None,
            replay_weights,
            native_replay: false,
        })
    }
    fn select_decode_replay(&mut self) -> Result<()> {
        self.native_replay = self.replay_weights
            && !matches!(self.device, Device::Cpu)
            && !self.is_rolling()
            && crate::model::graph_capture_enabled()?
            && self.placement.is_resident_on(&self.device)?;
        Ok(())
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
    /// Select the format for new full-attention histories. Recurrent state and
    /// full-sequence forwards are independent of it. Dense observations require BF16.
    pub fn with_kv_format(mut self, format: KvFormat) -> Result<Self> {
        format.validate()?;
        self.kv_format = format;
        Ok(self)
    }
    fn is_rolling(&self) -> bool {
        self.streaming.is_some()
    }
    pub fn session(&self, context_limit: usize) -> Result<Session<'_>> {
        ModelSession::new(self, context_limit)
    }
}
#[derive(Clone)]
struct RecurrentState {
    conv: Tensor,
    recurrent: Tensor,
}
enum Past {
    Values(RecurrentState),
    Slots {
        index: Tensor,
        conv: TensorMut,
        recurrent: TensorMut,
    },
}
/// What one DeltaNet layer records while a speculative block runs.
#[derive(Default)]
struct Rows {
    /// `[1, channels, kernel + rows]`: the committed window, then every row's input.
    history: Option<Tensor>,
    /// Recurrent state after each row.
    recurrent: Vec<Tensor>,
}
struct RowStates {
    id: RecurrentId,
    history: Tensor,
    recurrent: Vec<Tensor>,
}
struct Speculation<'a> {
    layers: &'a [usize],
    proposals: Option<&'a DeviceProposals>,
    hidden: Vec<Option<Tensor>>,
    states: Vec<RowStates>,
}
/// One lane's block evaluated as consecutive decode steps. It retains every
/// row's recurrent results, so [`Cache::keep_rows`] can publish any prefix
/// without another forward. Until dropped it holds one recurrent state per
/// DeltaNet layer and row. A block evaluated through a native recording shares
/// those states with it, and the recording keeps them allocated after the block
/// is dropped, until the cache records again or discards the recording.
pub struct SpeculativeBlock {
    /// Next-token logits for every input row.
    pub logits: Tensor,
    /// Outputs of the requested layers in request order, one row per input token.
    pub hidden: Vec<Tensor>,
    lane: usize,
    rows: usize,
    states: Vec<RowStates>,
    /// The forward that produced this block; see [`Cache::keep_rows`].
    forward: u64,
    /// The storage epoch that forward staged into.
    epoch: u64,
}
pub type Session<'a> = ModelSession<'a, Model>;
enum LayerState {
    History(HistoryId),
    Recurrent(RecurrentId),
}
pub struct Cache {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    replay: replay::DecodeReplay,
    state: LaneStorage,
    layers: Vec<LayerState>,
    /// Stamp of the latest forward on this cache, unique across caches.
    forward: u64,
    draft: speculator::Drafting,
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl replay::ReplayCache for Cache {
    fn replay(&mut self) -> &mut replay::DecodeReplay {
        &mut self.replay
    }
}
impl CacheState for Cache {
    fn storage(&self) -> &LaneStorage {
        &self.state
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        &mut self.state
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn replay_stats(&self) -> crate::decoder::ReplayStats {
        self.replay.stats
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn reset_execution(&mut self) {
        self.replay.invalidate();
        self.draft.recording = None;
    }
}
impl Cache {
    fn past(&self, index: usize, step: &LaneStep<'_>) -> Result<Option<RecurrentState>> {
        match self.layers[index] {
            LayerState::History(_) => Ok(None),
            LayerState::Recurrent(id) => {
                Ok(self
                    .state
                    .recurrent(id, step.lane as usize)?
                    .map(|values| RecurrentState {
                        conv: values[0].clone(),
                        recurrent: values[1].clone(),
                    }))
            }
        }
    }
    async fn stage(&mut self, index: usize, step: &LaneStep<'_>, state: &RecurrentState) -> Result<()> {
        let LayerState::Recurrent(id) = self.layers[index] else {
            anyhow::bail!("Qwen state kind mismatch");
        };
        self.state
            .stage_recurrent(id, step.lane as usize, &[state.conv.clone(), state.recurrent.clone()])
            .await
    }
    /// Restage recurrence as it stood after the first `rows` rows of `block`,
    /// which must be the latest forward on this cache. A block from another
    /// cache or an earlier forward, or one whose staged state has since been
    /// committed, rolled back or reset, is rejected.
    /// Attention history past those rows stays provisional: the next step starts
    /// at the kept end and overwrites it. Publication remains the caller's commit.
    pub async fn keep_rows(&mut self, block: &SpeculativeBlock, rows: usize) -> Result<()> {
        ensure!(
            block.forward == self.forward && block.epoch == self.state.epoch(),
            "speculative block is not the latest uncommitted forward on this cache"
        );
        ensure!(
            (1..=block.rows).contains(&rows),
            "kept rows lie outside the speculative block"
        );
        for layer in &block.states {
            let kernel = layer.history.layout().dim(2) - block.rows;
            let conv = layer.history.narrow(2, rows, kernel)?.copy().await?;
            self.state
                .stage_recurrent(layer.id, block.lane, &[conv, layer.recurrent[rows - 1].clone()])
                .await?;
        }
        Ok(())
    }
}
impl Model {
    fn state_spec(&self, format: KvFormat) -> Result<(StateSpec, Vec<LayerState>, Option<HistoryId>)> {
        let c = &self.config;
        let mut spec = StateSpec::default();
        let mut layers = Vec::new();
        for kind in &c.decoder.layer_types {
            layers.push(if kind.as_ref() == "full_attention" {
                LayerState::History(spec.history_with_format(
                    self.device.clone(),
                    c.attention.num_key_value_heads,
                    c.attention.head_dim,
                    None,
                    format,
                ))
            } else {
                LayerState::Recurrent(spec.recurrent(vec![
                    StateTensor {
                        dims: vec![
                            1,
                            c.delta.linear_num_key_heads * c.delta.linear_key_head_dim * 2
                                + c.delta.linear_num_value_heads * c.delta.linear_value_head_dim,
                            c.delta.linear_conv_kernel_dim,
                        ],
                        dtype: DType::BF16,
                        device: self.device.clone(),
                    },
                    StateTensor {
                        dims: vec![
                            1,
                            c.delta.linear_num_value_heads,
                            c.delta.linear_key_head_dim,
                            c.delta.linear_value_head_dim,
                        ],
                        dtype: DType::F32,
                        device: self.device.clone(),
                    },
                ]))
            });
        }
        let draft = self.speculator.declare(&mut spec, c, &self.device, format);
        Ok((spec, layers, draft))
    }
}
impl TokenModel for Model {
    type Cache = Cache;
    type Observation = String;
    fn vocab_size(&self) -> usize {
        self.config.embedding.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.config.decoder.max_position_embeddings
    }
    fn eos_token(&self) -> Option<U24> {
        Some(U24::new(self.config.decoder.eos_token_id))
    }
    fn validate_prompt(&self, prompt: &PreparedPrompt) -> Result<()> {
        ensure!(
            prompt.context::<ImageContext>()?.config == self.config.projected_config(),
            "prepared Qwen configuration mismatch"
        );
        prompt.validate_device(&self.device)
    }
    fn prepared_device(&self) -> Option<&Device> {
        Some(&self.device)
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<Cache> {
        self.allocate_cache_with_format(layout, self.kv_format).await
    }
    async fn allocate_cache_with_format(&self, layout: CacheLayout, format: KvFormat) -> Result<Cache> {
        let (spec, layers, history) = self.state_spec(format)?;
        let lanes = layout.lane_count as usize;
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let paired = self.native_replay
            && !self.speculator.active()
            && self.config.delta.linear_conv_kernel_dim == 4
            && self.config.delta.linear_key_head_dim == 128
            && self.config.delta.linear_value_head_dim == 128
            && self.layers.iter().all(|layer| layer.layout == WeightLayout::Ggml)
            && self.device.has_delta_slots()?;
        Ok(Cache {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            replay: replay::DecodeReplay::new(paired),
            state: LaneStorage::new(layout, spec).await?,
            layers,
            forward: 0,
            draft: speculator::Drafting::new(lanes, history),
        })
    }
    fn enable_native_replay(&mut self, _placement: Placement) -> Result<Device> {
        self.select_decode_replay()?;
        ensure!(
            self.native_replay,
            "Qwen native replay requires resident single-device native inference with supported weights"
        );
        Ok(self.device.clone())
    }
    fn disable_native_replay(&mut self) {
        self.native_replay = false;
    }
    fn draft_capacity(&self) -> usize {
        self.speculator.limit()
    }
    async fn draft(&self, cache: &mut Cache, step: &DecoderStep<'_>, count: usize) -> Result<Option<Proposals>> {
        match self.speculator.propose(self, cache, step, count).await? {
            Some(ids) => Ok(Some(ids.for_table(&self.embedding).await?)),
            None => Ok(None),
        }
    }
    async fn forward_drafted(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        ids: Option<&DeviceProposals>,
    ) -> Result<Tensor> {
        self.forward_block(cache, step, ids).await
    }
    async fn keep_drafted(&self, cache: &mut Cache, tokens: &[U24]) -> Result<()> {
        self.keep_block(cache, tokens).await
    }
    async fn forward_batch(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        logits: crate::Logits,
        mut observe: Option<impl FnMut(String, &Tensor)>,
    ) -> Result<Tensor> {
        let observed = observe.is_some();
        let mut observer = |name: &str, tensor: &Tensor| {
            if let Some(observe) = &mut observe {
                observe(name.to_owned(), tensor);
            }
        };
        self.speculator.settle(self, cache, step).await?;
        self.forward(
            step.lanes,
            Some(cache),
            logits,
            if observed { Some(&mut observer) } else { None },
            None,
            None,
        )
        .await
    }
    async fn forward_generated_token(&self, cache: &mut Cache, step: &DecoderStep<'_>) -> Result<Tensor> {
        self.speculator.settle(self, cache, step).await?;
        self.forward(step.lanes, Some(cache), crate::Logits::Last, None, Some(step), None)
            .await
    }
}
impl Model {
    /// Evaluate the single cached text lane of `step` as consecutive decode
    /// steps: row `i` sees the committed prefix and the rows before it, and its
    /// DeltaNet recurrence is the single-token formula, not the chunked one
    /// [`TokenModel::forward_batch`] uses. The whole block is left staged; publish
    /// it with a commit, or call [`Cache::keep_rows`] first to keep a prefix.
    /// `layers` selects layer outputs by zero-based decoder layer index; the
    /// layer count selects the final normalized hidden state the head reads.
    /// Rejects caches with coupled row scales before staging any writes.
    pub async fn forward_speculative(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        layers: &[usize],
    ) -> Result<SpeculativeBlock> {
        self.verify_block(cache, step, layers, None).await
    }
    async fn verify_block(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        layers: &[usize],
        proposals: Option<&DeviceProposals>,
    ) -> Result<SpeculativeBlock> {
        ensure!(
            cache.state.supports_drafted_prefix(),
            "speculative verification requires independent row scales"
        );
        let [lane] = step.lanes else {
            anyhow::bail!("speculative evaluation takes one lane");
        };
        ensure!(
            lane.position > 0 && lane.prepared.is_none(),
            "speculative evaluation continues a committed text prefix"
        );
        ensure!(
            layers.iter().all(|&layer| layer <= self.layers.len()),
            "requested output of an unknown layer"
        );
        let mut speculation = Speculation {
            layers,
            proposals,
            hidden: vec![None; layers.len()],
            states: Vec::new(),
        };
        let logits = self
            .forward(
                step.lanes,
                Some(cache),
                crate::Logits::All,
                None,
                Some(step),
                Some(&mut speculation),
            )
            .await?;
        Ok(SpeculativeBlock {
            logits,
            hidden: speculation
                .hidden
                .into_iter()
                .collect::<Option<_>>()
                .context("requested layer output was not produced")?,
            lane: lane.lane as usize,
            rows: lane.tokens.len() + proposals.map_or(0, DeviceProposals::count),
            states: speculation.states,
            forward: cache.forward,
            epoch: cache.state.epoch(),
        })
    }
    pub(crate) async fn forward_sequence(&self, tokens: &[U24], logits: crate::Logits) -> Result<Tensor> {
        self.forward(
            &[LaneStep {
                lane: 0,
                position: 0,
                tokens,
                blocks: &[],
                prepared: None,
                prepared_prefix: None,
            }],
            None,
            logits,
            None,
            None,
            None,
        )
        .await
    }
    async fn forward(
        &self,
        lanes: &[LaneStep<'_>],
        mut cache: Option<&mut Cache>,
        logits: crate::Logits,
        mut observe: Option<&mut dyn FnMut(&str, &Tensor)>,
        feedback: Option<&DecoderStep<'_>>,
        speculation: Option<&mut Speculation<'_>>,
    ) -> Result<Tensor> {
        static FORWARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        if let Some(cache) = cache.as_deref_mut() {
            // Every forward restages recurrence and may overwrite replayed outputs.
            cache.forward = FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let model = self;
        let c = &model.config;
        ensure!(!lanes.is_empty(), "Qwen batch is empty");
        let proposals = speculation.as_ref().and_then(|s| s.proposals);
        ensure!(
            proposals.is_none() || matches!(lanes, [lane] if lane.tokens.len() == 1 && lane.prepared.is_none()),
            "device proposals need one text anchor"
        );
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut last = Vec::new();
        let mut max_len = 0;
        for lane in lanes {
            let end = lane
                .position
                .checked_add(u32::try_from(
                    lane.tokens.len() + proposals.map_or(0, DeviceProposals::count),
                )?)
                .context("context length overflow")?;
            ensure!(
                !lane.tokens.is_empty() && end as usize <= c.decoder.max_position_embeddings,
                "empty input or context limit exceeded"
            );
            if let Some(prompt) = lane.prepared {
                self.validate_prompt(prompt)?;
                lane.validate_prepared_tokens(c.embedding.vocab_size)?;
                let context = prompt.context::<ImageContext>()?;
                tokens.extend(prompt.lookup_tokens(lane.position as usize, lane.tokens, U24::new(0)));
                for position in lane.position..end {
                    positions.push(if let Some(&axes) = context.positions.get(position as usize) {
                        axes
                    } else {
                        [context
                            .next_position
                            .checked_add(position - u32::try_from(context.positions.len())?)
                            .context("rotary position overflow")?; 3]
                    });
                }
            } else {
                ensure!(
                    lane.tokens.iter().all(|t| (t.get() as usize) < c.embedding.vocab_size),
                    "token outside Qwen vocabulary"
                );
                tokens.extend_from_slice(lane.tokens);
                positions.extend((lane.position..end).map(|position| [position; 3]));
            }
            last.push(u32::try_from(positions.len() - 1)?);
            max_len = max_len.max(end);
        }
        let hidden = match proposals {
            Some(ids) => {
                let TokenTable::Dense(table) = &model.embedding else {
                    anyhow::bail!("device proposals need a dense embedding table")
                };
                ids.embed(table, tokens[0]).await?
            }
            None => model.embedding.lookup(&tokens, &model.device).await?,
        };
        let hidden = crate::input::merge_embeddings(hidden, lanes).await?;
        if let Some(observe) = &mut observe {
            observe("embedding", &hidden);
            if lanes.iter().any(|lane| lane.prepared.is_some()) {
                observe(
                    "positions",
                    &Tensor::from_slice_on(
                        &positions.iter().flatten().copied().collect::<Vec<_>>(),
                        &[positions.len(), 3],
                        &model.device,
                    )
                    .await?,
                );
            }
        }
        let trim = !model.is_rolling();
        if trim {
            model.placement.trim_evictable().await?;
        }
        // A speculative block keeps the ordinary rotary tables for all its rows.
        let cached_decode = feedback.is_some() && speculation.is_none() && matches!(lanes, [lane] if lane.position > 0);
        let rotary = Rotary::new(
            &model.rotary,
            c.rope.mrope_section,
            &positions,
            &model.device,
            cached_decode,
        )
        .await?;
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if self.native_replay
            && cached_decode
            && lanes[0].prepared.is_none()
            && lanes[0].tokens.len() == 1
            && let Some(step) = feedback
        {
            return replay::run(
                cache.context("generated decode needs a cache")?,
                step,
                &hidden,
                &[&rotary.cos, &rotary.sin],
                Some(&model.placement),
                async |cache, input| {
                    let rotary = Rotary {
                        cos: input.parameters[0].to_tensor(),
                        sin: input.parameters[1].to_tensor(),
                        cached_decode: true,
                    };
                    self.forward_layers(
                        lanes,
                        Some(cache),
                        input.hidden.to_tensor(),
                        &rotary,
                        &input.batches,
                        None,
                        None,
                        Some(&input.past),
                        None,
                    )
                    .await
                },
            )
            .await;
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        let mut speculation = speculation;
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if self.native_replay
            && let (Some(step), Some(speculation)) = (feedback, speculation.as_deref_mut())
        {
            let layers = speculation.layers;
            let replayed = replay::run_block(
                cache.context("speculative replay needs a cache")?,
                step,
                &hidden,
                &[&rotary.cos, &rotary.sin],
                Some(&model.placement),
                Some(layers),
                async |cache, input| {
                    let rotary = Rotary {
                        cos: input.parameters[0].to_tensor(),
                        sin: input.parameters[1].to_tensor(),
                        cached_decode: false,
                    };
                    let mut rows = Speculation {
                        layers,
                        proposals,
                        hidden: vec![None; layers.len()],
                        states: Vec::new(),
                    };
                    let mut output = self
                        .forward_layers(
                            lanes,
                            Some(cache),
                            input.hidden.to_tensor(),
                            &rotary,
                            &input.batches,
                            None,
                            None,
                            Some(&input.past),
                            Some(&mut rows),
                        )
                        .await?;
                    output.hidden = rows
                        .hidden
                        .into_iter()
                        .collect::<Option<_>>()
                        .context("requested layer output was not produced")?;
                    output.rows = rows
                        .states
                        .into_iter()
                        .map(|state| (state.id, state.history, state.recurrent))
                        .collect();
                    Ok(output)
                },
            )
            .await?;
            speculation.hidden = replayed.hidden.into_iter().map(Some).collect();
            speculation.states = replayed
                .rows
                .into_iter()
                .map(|(id, history, recurrent)| RowStates { id, history, recurrent })
                .collect();
            return Ok(replayed.logits);
        }
        let batches = if let Some(cache) = &cache {
            let sequences = lanes
                .iter()
                .map(|lane| KvSequence {
                    position: lane.position,
                    count: lane.tokens.len() + proposals.map_or(0, DeviceProposals::count),
                    blocks: lane.blocks,
                })
                .collect::<Vec<_>>();
            cache.state.prepare_histories(&sequences, max_len).await?
        } else {
            Vec::new()
        };
        let output = self
            .forward_layers(
                lanes,
                cache,
                hidden,
                &rotary,
                &batches,
                (logits == crate::Logits::Last).then_some(last.as_slice()),
                observe,
                None,
                speculation,
            )
            .await?;
        debug_assert!(output.next.is_empty(), "eager forward stages recurrence directly");
        Ok(output.logits)
    }
    async fn forward_layers(
        &self,
        lanes: &[LaneStep<'_>],
        mut cache: Option<&mut Cache>,
        hidden: Tensor,
        rotary: &Rotary,
        batches: &[PagedBatch],
        last: Option<&[u32]>,
        mut observe: Option<&mut dyn FnMut(&str, &Tensor)>,
        bound: Option<&replay::RecurrentInputs>,
        mut speculation: Option<&mut Speculation<'_>>,
    ) -> Result<DecodeOutput> {
        let model = self;
        let c = &self.config;
        let trim = !self.is_rolling() && bound.is_none();
        let mut next = Vec::new();
        let extra = speculation
            .as_ref()
            .and_then(|s| s.proposals)
            .map_or(0, DeviceProposals::count);
        let counts: Vec<_> = lanes.iter().map(|lane| lane.tokens.len() + extra).collect();
        let checkpoint = self.activation_checkpointing && cache.is_none() && observe.is_none() && bound.is_none();
        let drafted = model.speculator.active()
            && cache.is_some()
            && bound.is_none()
            && speculation.is_none()
            && matches!(lanes, [lane] if lane.prepared.is_none());
        let inputs = model.speculator.inputs();
        let mut tapped = drafted.then(|| inputs.capture());
        // Explicit diagnostic requests need not match the attached head's layers.
        let attached_layers =
            matches!((inputs, speculation.as_ref()), (DraftInputs::Layers(ids), Some(block)) if ids == block.layers);
        let mut run = async |range: std::ops::Range<usize>, mut hidden: Tensor| -> Result<Tensor> {
            for index in range {
                let layer = &model.layers[index];
                let past = lanes
                    .iter()
                    .map(|lane| {
                        if let Some(cache) = &cache {
                            if let (Some(bound), LayerState::Recurrent(id)) = (bound, &cache.layers[index]) {
                                if let Some(indices) = &bound.slots {
                                    let mut slabs = cache.state.recurrent_slabs(*id);
                                    return Ok(Some(Past::Slots {
                                        index: indices.narrow(0, id.0, 1)?,
                                        conv: slabs.next().context("missing convolution slab")?.clone(),
                                        recurrent: slabs.next().context("missing recurrent slab")?.clone(),
                                    }));
                                }
                                return Ok(Some(Past::Values(RecurrentState {
                                    conv: bound.copies[id.0][0].to_tensor(),
                                    recurrent: bound.copies[id.0][1].to_tensor(),
                                })));
                            }
                            Ok(cache.past(index, lane)?.map(Past::Values))
                        } else {
                            Ok(None)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let history = cache.as_mut().and_then(|cache| match cache.layers[index] {
                    LayerState::History(id) => Some((&mut cache.state.pools[id.pool], id.layer, &batches[id.pool])),
                    LayerState::Recurrent(_) => None,
                });
                let mut rows = speculation.is_some().then(Rows::default);
                let (output, state) = layer
                    .group
                    .execute(&[hidden], false, async |inputs| {
                        if checkpoint {
                            return Ok((layer.checkpoint(&inputs[0], rotary, c, index, &counts).await?, None));
                        }
                        layer
                            .body
                            .forward(
                                &inputs[0],
                                &counts,
                                &past,
                                history,
                                rotary,
                                c,
                                index,
                                &mut |name, tensor| {
                                    if let Some(observe) = &mut observe {
                                        observe(name, tensor)
                                    }
                                },
                                rows.as_mut(),
                            )
                            .await
                    })
                    .await?;
                hidden = output;
                if let Some(slots) = &mut tapped {
                    layer.capture_output(&hidden, slots);
                }
                if let Some(speculation) = &mut speculation {
                    if let (Some(cache), Some(rows)) = (&cache, rows)
                        && let (LayerState::Recurrent(id), Some(history)) = (&cache.layers[index], rows.history)
                    {
                        speculation.states.push(RowStates {
                            id: *id,
                            history,
                            recurrent: rows.recurrent,
                        });
                    }
                    if attached_layers {
                        layer.capture_output(&hidden, &mut speculation.hidden);
                    } else {
                        for (slot, &layer) in speculation.layers.iter().enumerate() {
                            if layer == index {
                                speculation.hidden[slot] = Some(hidden.clone());
                            }
                        }
                    }
                }
                if let Some(states) = state {
                    for (lane, state) in lanes.iter().zip(states) {
                        if let Some(observe) = &mut observe {
                            observe(&format!("state.{index}.conv_states.0"), &state.conv);
                            observe(&format!("state.{index}.recurrent_states.0"), &state.recurrent);
                        }
                        if let Some(cache) = &mut cache {
                            if bound.is_some() {
                                let LayerState::Recurrent(id) = cache.layers[index] else {
                                    anyhow::bail!("Qwen state kind mismatch")
                                };
                                next.push((id, vec![state.conv, state.recurrent]));
                            } else {
                                cache.stage(index, lane, &state).await?;
                            }
                        }
                    }
                } else if let (Some(observe), Some(cache)) = (&mut observe, &cache) {
                    // Full history is a diagnostic view, never an inference input.
                    let LayerState::History(id) = cache.layers[index] else {
                        unreachable!()
                    };
                    for lane in lanes {
                        let [key, value] = cache
                            .state
                            .history(id, lane.blocks, 0, lane.position as usize + lane.tokens.len() + extra)
                            .await?;
                        observe(
                            &format!("state.{index}.keys"),
                            &key.permute(&[1, 0, 2])?.contiguous().await?,
                        );
                        observe(
                            &format!("state.{index}.values"),
                            &value.permute(&[1, 0, 2])?.contiguous().await?,
                        );
                    }
                }
                if let Some(observe) = &mut observe {
                    observe(&format!("model.layers.{index}.output"), &hidden);
                }
                if trim {
                    model.placement.trim_evictable().await?;
                }
            }
            Ok(hidden)
        };
        let hidden = if let Some(plan) = &model.streaming {
            let mut start = 0;
            plan.run(hidden, true, async |index, input| {
                let end = start + plan.clusters[index].groups().len();
                let output = run(start..end, input).await;
                start = end;
                output
            })
            .await?
        } else {
            run(0..model.layers.len(), hidden).await?
        };
        // Select before norm unless the attached head needs every normalized row.
        let hidden = if let Some(slots) = &mut tapped
            && inputs.final_norm()
        {
            let rows = model.norm.forward(&hidden).await?;
            slots[0] = Some(rows.clone());
            let selected = match last {
                Some(last) => {
                    rows.index_select(&Tensor::from_slice_on(last, &[last.len()], &model.device).await?, 0)
                        .await?
                }
                None => rows,
            };
            selected.into()
        } else {
            let hidden = if let Some(last) = last {
                hidden
                    .index_select(&Tensor::from_slice_on(last, &[last.len()], &model.device).await?, 0)
                    .await?
            } else {
                hidden
            };
            model.norm.projection(&hidden, rotary.cached_decode).await?
        };
        if let (Some(slots), Some(cache), [lane]) = (tapped, cache, lanes) {
            model.speculator.record(cache, lane, slots).await?;
        }
        let logits = hidden
            .project(async |hidden| {
                if let Some(observe) = &mut observe {
                    observe("model.norm.output", hidden);
                }
                if let Some(speculation) = &mut speculation {
                    for (slot, &layer) in speculation.layers.iter().enumerate() {
                        if layer == model.layers.len() {
                            speculation.hidden[slot] = Some(hidden.clone());
                        }
                    }
                }
                if trim {
                    model.placement.trim_evictable().await?;
                }
                model.lm_head.forward_single(hidden).await
            })
            .await?;
        if let Some(observe) = &mut observe {
            observe("lm_head.output", &logits);
        }
        if trim {
            model.placement.trim_evictable().await?;
        }
        Ok(DecodeOutput::new(logits, next))
    }
}

struct Norm {
    weight: Weight,
    epsilon: f32,
    add_unit: bool,
}
impl Norm {
    async fn ordinary(config: RmsConfig<f32>, v: VarBuilder, layout: WeightLayout) -> Result<Self> {
        Self::load(
            config.hidden_size,
            config.rms_norm_eps,
            if layout == WeightLayout::Ggml {
                v.with_dtype(DType::F32)
            } else {
                v
            },
            layout == WeightLayout::Hf,
        )
        .await
    }
    async fn load(width: usize, epsilon: f32, variables: VarBuilder, add_unit: bool) -> Result<Self> {
        variables
            .with_group("rms_norm", async |v| {
                Ok(Self {
                    weight: v.get_weight(&[width], "weight").await?,
                    epsilon: crate::weights::rms_epsilon(f64::from(epsilon))? as f32,
                    add_unit,
                })
            })
            .await
    }
    /// GGML stores the final affine scale. HF adds one to the parameter,
    /// and ordinary attention Q/K norms have no packed projection consumer.
    async fn projection(&self, input: &Tensor, cached_decode: bool) -> Result<ProjectionInput> {
        #[cfg(feature = "ggml")]
        if cached_decode && !self.add_unit {
            let weight = self.weight.acquire().await?;
            let packed = input.try_rms_norm_projection(&weight, self.epsilon).await?;
            weight.finish().await?;
            if let Some(packed) = packed {
                return Ok(packed);
            }
        }
        #[cfg(not(feature = "ggml"))]
        let _ = cached_decode;
        Ok(self.forward(input).await?.into())
    }
    async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let weight = self.weight.acquire().await?;
        let affine = weight.to_dtype(DType::F32).await?;
        let affine = if self.add_unit {
            affine.add_scalar(1f32).await?
        } else {
            affine
        };
        let output =
            clumsy_nn::normalization::rms_norm(&input.to_dtype(DType::F32).await?, &affine, f64::from(self.epsilon))
                .await?
                .to_dtype(input.dtype())
                .await;
        weight.finish().await?;
        output
    }
    async fn gated(&self, input: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let weight = self.weight.acquire().await?;
        if let Some(output) = input.try_delta_gated_norm128(&weight, gate, self.epsilon).await? {
            weight.finish().await?;
            return Ok(output);
        }
        let width = input.layout().dim(input.layout().rank() - 1);
        let unit = TensorMut::full(1f32, &[width], &input.device().to_owned())
            .await?
            .into_tensor();
        let normalized =
            clumsy_nn::normalization::rms_norm(&input.to_dtype(DType::F32).await?, &unit, f64::from(self.epsilon))
                .await?
                .to_dtype(input.dtype())
                .await?;
        let scaled = weight.to_dtype(input.dtype()).await?.mul(&normalized).await?;
        weight.finish().await?;
        scaled
            .to_dtype(DType::F32)
            .await?
            .mul(&gate.to_dtype(DType::F32).await?.silu().await?)
            .await?
            .to_dtype(input.dtype())
            .await
    }
}
struct PlacedLayer {
    group: ExecutionGroup,
    variables: VarBuilder,
    delta_dtypes: [DType; 3],
    layout: WeightLayout,
    body: Layer,
}
struct Layer {
    input_norm: Norm,
    post_norm: Norm,
    mixer: Mixer,
    mlp: GatedMlp,
}
// Layer weights dominate storage; retain direct ownership of either mixer.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Attention(Attention),
    Delta(Delta),
}
impl PlacedLayer {
    async fn load(
        variables: VarBuilder,
        c: &Config,
        index: usize,
        delta_dtypes: [DType; 3],
        layout: WeightLayout,
    ) -> Result<Self> {
        variables
            .with_group("decoder_layer", async |v| {
                Ok(Self {
                    group: v.execution_group()?.context("missing layer group")?,
                    variables: variables.clone(),
                    body: Layer::build(&v, c, index, delta_dtypes, layout).await?,
                    delta_dtypes,
                    layout,
                })
            })
            .await
    }

    async fn checkpoint(
        &self,
        input: &Tensor,
        rotary: &Rotary,
        c: &Config,
        index: usize,
        counts: &[usize],
    ) -> Result<Tensor> {
        use clumsy_nn::activation_checkpoint::inferred_region;
        let (weights, bind) = self.group.lora_replay_inputs(&self.variables)?;
        let mut ports = vec![input.clone(), rotary.cos.clone(), rotary.sin.clone()];
        ports.extend(weights);
        let (dtypes, layout) = (self.delta_dtypes, self.layout);
        let (c, counts) = (c.clone(), counts.to_vec());
        let [output] = inferred_region(&ports, async move |ports| {
            let body = Layer::build(&bind(&ports[3..])?, &c, index, dtypes, layout).await?;
            let rotary = Rotary {
                cos: ports[1].clone(),
                sin: ports[2].clone(),
                cached_decode: false,
            };
            let past = (0..counts.len()).map(|_| None).collect::<Vec<_>>();
            let (output, _) = body
                .forward(
                    &ports[0],
                    &counts,
                    &past,
                    None,
                    &rotary,
                    &c,
                    index,
                    &mut |_, _| {},
                    None,
                )
                .await?;
            Ok([output])
        })
        .await?;
        Ok(output)
    }
}
impl Layer {
    async fn build(
        v: &VarBuilder,
        c: &Config,
        index: usize,
        delta_dtypes: [DType; 3],
        layout: WeightLayout,
    ) -> Result<Self> {
        Ok(Self {
            input_norm: Norm::ordinary(c.norm, v.pp("input_layernorm"), layout).await?,
            post_norm: Norm::ordinary(c.norm, v.pp("post_attention_layernorm"), layout).await?,
            mixer: if c.decoder.layer_types[index].as_ref() == "full_attention" {
                Mixer::Attention(Attention::load(v.pp("self_attn"), &c.attention, layout).await?)
            } else {
                Mixer::Delta(Delta::load(v.pp("linear_attn"), &c.delta, delta_dtypes, layout).await?)
            },
            mlp: GatedMlp::load(v.pp("mlp"), &c.mlp).await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        counts: &[usize],
        past: &[Option<Past>],
        history: Option<(&mut HistoryPool, usize, &PagedBatch)>,
        rotary: &Rotary,
        c: &Config,
        index: usize,
        observe: &mut impl FnMut(&str, &Tensor),
        rows: Option<&mut Rows>,
    ) -> Result<(Tensor, Option<Vec<RecurrentState>>)> {
        let normalized = self.input_norm.projection(input, rotary.cached_decode).await?;
        let (mixed, state) = normalized
            .project(async |normalized| {
                observe(&format!("model.layers.{index}.input_layernorm.output"), normalized);
                match &self.mixer {
                    Mixer::Attention(attention) => Ok((
                        attention.forward(normalized, history, rotary, &c.attention).await?,
                        None,
                    )),
                    Mixer::Delta(delta) => {
                        let (output, state) = delta
                            .forward(normalized, counts, past, &c.delta, index, observe, rows)
                            .await?;
                        Ok((output, Some(state)))
                    }
                }
            })
            .await?;
        let mixer = if matches!(&self.mixer, Mixer::Attention(_)) {
            "self_attn.o_proj"
        } else {
            "linear_attn.out_proj"
        };
        observe(&format!("model.layers.{index}.{mixer}.output"), &mixed);
        let hidden = input.add(&mixed).await?;
        let normalized = self.post_norm.projection(&hidden, rotary.cached_decode).await?;
        let mlp = normalized
            .project(async |normalized| {
                observe(
                    &format!("model.layers.{index}.post_attention_layernorm.output"),
                    normalized,
                );
                self.mlp.forward(normalized).await
            })
            .await?;
        observe(&format!("model.layers.{index}.mlp.down_proj.output"), &mlp);
        Ok((hidden.add(&mlp).await?, state))
    }
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: Norm,
    key_norm: Norm,
}
impl Attention {
    async fn load(v: VarBuilder, c: &AttentionConfig, layout: WeightLayout) -> Result<Self> {
        let h = c.hidden_size;
        let d = c.head_dim;
        let q = c
            .num_attention_heads
            .checked_mul(d)
            .context("attention query extent overflow")?;
        let kv = c
            .num_key_value_heads
            .checked_mul(d)
            .context("attention KV extent overflow")?;
        Ok(Self {
            query: linear_b(
                h,
                q.checked_mul(2).context("gated query extent overflow")?,
                c.attention_bias,
                v.pp("q_proj"),
            )
            .await?,
            key: linear_b(h, kv, c.attention_bias, v.pp("k_proj")).await?,
            value: linear_b(h, kv, c.attention_bias, v.pp("v_proj")).await?,
            output: linear_b(q, h, c.attention_bias, v.pp("o_proj")).await?,
            query_norm: Norm::ordinary(
                RmsConfig {
                    hidden_size: d,
                    rms_norm_eps: c.rms_norm_eps,
                },
                v.pp("q_norm"),
                layout,
            )
            .await?,
            key_norm: Norm::ordinary(
                RmsConfig {
                    hidden_size: d,
                    rms_norm_eps: c.rms_norm_eps,
                },
                v.pp("k_norm"),
                layout,
            )
            .await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        history: Option<(&mut HistoryPool, usize, &PagedBatch)>,
        rotary: &Rotary,
        c: &AttentionConfig,
    ) -> Result<Tensor> {
        let n = input.layout().dim(0);
        let h = c.num_attention_heads;
        let kv = c.num_key_value_heads;
        let d = c.head_dim;
        let projection = self.query.forward_single(input).await?.reshape(&[n, h, d * 2])?;
        let gate = projection.narrow(2, d, d)?.contiguous().await?.reshape(&[n, h * d])?;
        let query = self.query_norm.forward(&projection.narrow(2, 0, d)?).await?;
        let query = rotary.apply(&query).await?;
        let key = self.key.forward_single(input).await?.reshape(&[n, kv, d])?;
        let key = rotary.apply(&self.key_norm.forward(&key).await?).await?;
        let value = self.value.forward_single(input).await?.reshape(&[n, kv, d])?;
        let scale = (d as f64).powf(-0.5) as f32;
        let output = if let Some((cache, layer, batch)) = history {
            cache.append_kv(layer, batch, &key, &value).await?;
            cache.attention(layer, batch, &query, scale, None).await?
        } else {
            clumsy_nn::sdpa(&query, &key, &value, 0, scale, None).await?
        };
        let output = output.reshape(&[n, h * d])?;
        let output = output.mul(&gate.sigmoid().await?).await?;
        self.output.forward_single(&output).await
    }
}

struct Delta {
    qkv: Linear,
    z: Linear,
    b: Linear,
    a: Linear,
    output: Linear,
    conv: Weight,
    decay: Weight,
    heads: [usize; 2],
    expanded_heads: [usize; 2],
    log_decay: bool,
    dt_bias: Weight,
    norm: Norm,
}
impl Delta {
    async fn load(v: VarBuilder, c: &DeltaConfig, dtypes: [DType; 3], layout: WeightLayout) -> Result<Self> {
        let [a_log, dt_bias, norm] = dtypes;
        let h = c.hidden_size;
        let k = c
            .linear_num_key_heads
            .checked_mul(c.linear_key_head_dim)
            .context("delta key extent overflow")?;
        let value = c
            .linear_num_value_heads
            .checked_mul(c.linear_value_head_dim)
            .context("delta value extent overflow")?;
        let conv = k
            .checked_mul(2)
            .and_then(|n| n.checked_add(value))
            .context("convolution extent overflow")?;
        let kh = c.linear_num_key_heads;
        ensure!(
            kh > 0 && c.linear_num_value_heads.is_multiple_of(kh),
            "invalid delta head ratio"
        );
        ensure!(
            c.linear_conv_kernel_dim > 0,
            "delta convolution requires a nonempty kernel"
        );
        let copies = c.linear_num_value_heads / kh;
        // In file order, the K head is the major (HF) or minor (GGML) axis
        // of V, gates, recurrent state and the output projection's columns.
        let (heads, expanded_heads) = match layout {
            WeightLayout::Hf => ([kh, 1], [kh, copies]),
            WeightLayout::Ggml => ([1, kh], [copies, kh]),
        };
        Ok(Self {
            qkv: linear_b(h, conv, false, v.pp("in_proj_qkv")).await?,
            z: linear_b(h, value, false, v.pp("in_proj_z")).await?,
            b: linear_b(h, c.linear_num_value_heads, false, v.pp("in_proj_b")).await?,
            a: linear_b(h, c.linear_num_value_heads, false, v.pp("in_proj_a")).await?,
            output: linear_b(value, h, false, v.pp("out_proj")).await?,
            conv: match layout {
                WeightLayout::Hf => {
                    v.get_weight(&[conv, 1, c.linear_conv_kernel_dim], "conv1d.weight")
                        .await?
                }
                WeightLayout::Ggml => v
                    .with_dtype(DType::F32)
                    .get_weight(&[conv, c.linear_conv_kernel_dim], "conv1d.weight")
                    .await?
                    .reshape(&[conv, 1, c.linear_conv_kernel_dim])?,
            },
            heads,
            expanded_heads,
            log_decay: layout == WeightLayout::Hf,
            decay: v
                .with_dtype(a_log)
                .get_weight(&[c.linear_num_value_heads], "A_log")
                .await?,
            dt_bias: v
                .with_dtype(dt_bias)
                .get_weight(&[c.linear_num_value_heads], "dt_bias")
                .await?,
            norm: Norm::load(
                c.linear_value_head_dim,
                c.rms_norm_eps,
                v.pp("norm").with_dtype(norm),
                false,
            )
            .await?,
        })
    }
    async fn gates(&self, a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
        let decay = self.decay.acquire().await?;
        let rate = if self.log_decay {
            decay
                .to_dtype(DType::BF16)
                .await?
                .to_dtype(DType::F32)
                .await?
                .exp()
                .await?
                .neg()
                .await?
        } else {
            decay.to_dtype(DType::F32).await?
        };
        let dt_bias = self.dt_bias.acquire().await?;
        let gates = if let Some(gates) = a.try_delta_gates(b, &dt_bias, &rate).await? {
            gates
        } else {
            let beta = b.sigmoid().await?;
            let softplus_input = a
                .to_dtype(DType::F32)
                .await?
                .add(&dt_bias.to_dtype(DType::BF16).await?.to_dtype(DType::F32).await?)
                .await?;
            let threshold = Tensor::from_slice_on(&[20f32], &[], &a.device().to_owned()).await?;
            let softplus = softplus_input
                .gt(&threshold)
                .await?
                .where_cond(&softplus_input, &softplus_input.exp().await?.log1p().await?)
                .await?;
            (rate.mul(&softplus).await?, beta)
        };
        dt_bias.finish().await?;
        decay.finish().await?;
        Ok(gates)
    }
    async fn split_qkv(&self, mixed: &Tensor, c: &DeltaConfig) -> Result<(Tensor, Tensor, Tensor)> {
        let n = mixed.layout().dim(1);
        let kh = c.linear_num_key_heads;
        let vh = c.linear_num_value_heads;
        let kd = c.linear_key_head_dim;
        let vd = c.linear_value_head_dim;
        let [a, b] = self.heads;
        if c.hidden_act == clumsy_nn::Activation::Silu
            && let Some(qkv) = mixed.try_delta_silu_qkv([a, b, kd], [vh, vd]).await?
        {
            return Ok(qkv);
        }
        let mixed = c.hidden_act.forward_single(mixed).await?;
        let repeat = async |x: Tensor| -> Result<Tensor> {
            let [ar, br] = self.expanded_heads;
            x.reshape(&[n, a, b, kd])?
                .broadcast_as(&[n, ar, br, kd])?
                .contiguous()
                .await?
                .reshape(&[1, n, vh, kd])
        };
        let query = repeat(mixed.narrow(2, 0, kh * kd)?.contiguous().await?).await?;
        let key = repeat(mixed.narrow(2, kh * kd, kh * kd)?.contiguous().await?).await?;
        let value = mixed
            .narrow(2, kh * kd * 2, vh * vd)?
            .contiguous()
            .await?
            .reshape(&[1, n, vh, vd])?;
        Ok((query, key, value))
    }
    async fn forward(
        &self,
        input: &Tensor,
        counts: &[usize],
        past: &[Option<Past>],
        c: &DeltaConfig,
        index: usize,
        observe: &mut impl FnMut(&str, &Tensor),
        mut rows: Option<&mut Rows>,
    ) -> Result<(Tensor, Vec<RecurrentState>)> {
        let n = input.layout().dim(0);
        let kh = c.linear_num_key_heads;
        let vh = c.linear_num_value_heads;
        let kd = c.linear_key_head_dim;
        let vd = c.linear_value_head_dim;
        let conv_width = kh * kd * 2 + vh * vd;
        let project = async |layer: &Linear, name: &str| -> Result<Tensor> {
            let output = layer.forward_single(input).await?;
            observe(&format!("model.layers.{index}.linear_attn.{name}.output"), &output);
            Ok(output)
        };
        let mut project = project;
        // Pack history and lane outputs in token-major order so concatenation copies
        // whole token ranges, not a short time slice for each convolution channel.
        let mixed = project(&self.qkv, "in_proj_qkv").await?.reshape(&[1, n, conv_width])?;
        let z = project(&self.z, "in_proj_z").await?;
        let b = project(&self.b, "in_proj_b").await?;
        let a = project(&self.a, "in_proj_a").await?;
        let kernel = c.linear_conv_kernel_dim;
        let weight = self.conv.acquire().await?;
        let mut fallback_weight = None;
        let mut convolutions = Vec::new();
        let mut conv_states = Vec::new();
        let mut offset = 0;
        for (&count, past) in counts.iter().zip(past) {
            let mixed = mixed.narrow(1, offset, count)?;
            offset += count;
            let past = match past {
                Some(Past::Slots { index, conv, .. }) => {
                    convolutions.push(conv.clone().delta_conv4_slots(index, &mixed, &weight).await?);
                    conv_states.push(None);
                    continue;
                }
                Some(Past::Values(state)) => Some(state),
                None => None,
            };
            // Speculation needs the whole window for every possible accepted
            // prefix, not just the final four rows returned by the fast path.
            if rows.is_none()
                && kernel == 4
                && input.dtype() == DType::BF16
                && let Some((output, next)) = mixed.try_delta_conv4(&weight, past.map(|s| &s.conv)).await?
            {
                convolutions.push(output);
                conv_states.push(Some(next));
                continue;
            }
            let kernel_weight = match &fallback_weight {
                Some(w) => w,
                None => fallback_weight.insert(weight.to_dtype(input.dtype()).await?),
            };
            let history = if let Some(old) = past {
                Tensor::cat(&[&old.conv.transpose(1, 2)?, &mixed], 1).await?
            } else if count < kernel {
                let zero = TensorMut::full(
                    BF16::from_f32(0.),
                    &[1, kernel - count, conv_width],
                    &input.device().to_owned(),
                )
                .await?
                .into_tensor();
                Tensor::cat(&[&zero, &mixed], 1).await?
            } else {
                mixed
            }
            .transpose(1, 2)?;
            let length = history.layout().dim(2);
            conv_states.push(Some(history.narrow(2, length - kernel, kernel)?.copy().await?));
            if let Some(rows) = rows.as_deref_mut() {
                ensure!(
                    past.is_some() && counts.len() == 1,
                    "speculative rows continue one lane's committed recurrence"
                );
                rows.history = Some(history.clone());
            }
            let mixed = history
                .conv1d(
                    kernel_weight,
                    Conv1dConfig {
                        groups: conv_width,
                        padding: Conv1dPadding::Causal,
                        ..Default::default()
                    },
                )
                .await?;
            convolutions.push(mixed.narrow(2, length - count, count)?.transpose(1, 2)?);
        }
        weight.finish().await?;
        let mixed = match (convolutions.as_slice(), fallback_weight) {
            // A single direct result is already packed in token order.
            ([output], None) => output.clone(),
            _ => Tensor::cat(&convolutions.iter().collect::<Vec<_>>(), 1).await?,
        };
        let (query, key, value) = self.split_qkv(&mixed, c).await?;
        let (g, beta) = self.gates(&a, &b).await?;
        let g = g.reshape(&[1, n, vh])?;
        let beta = beta.reshape(&[1, n, vh])?;
        let mut cores = Vec::new();
        let mut states = Vec::new();
        let mut offset = 0;
        for ((&count, past), conv) in counts.iter().zip(past).zip(conv_states) {
            let query = query.narrow(1, offset, count)?;
            let key = key.narrow(1, offset, count)?;
            let value = value.narrow(1, offset, count)?;
            let g = g.narrow(1, offset, count)?;
            let beta = beta.narrow(1, offset, count)?;
            for (name, tensor) in [
                ("query", &query),
                ("key", &key),
                ("value", &value),
                ("g", &g),
                ("beta", &beta),
            ] {
                observe(&format!("delta.{index}.{name}"), tensor);
            }
            let (core, recurrent) = if let (Some(rows), Some(Past::Values(past))) = (rows.as_deref_mut(), past) {
                let (core, states) = delta::steps(&query, &key, &value, &g, &beta, &past.recurrent).await?;
                let last = states.last().cloned().context("speculative block has no rows")?;
                rows.recurrent = states;
                (core, Some(last))
            } else {
                delta::forward(&query, &key, &value, &g, &beta, past.as_ref()).await?
            };
            observe(&format!("delta.{index}.output"), &core);
            cores.push(core);
            match (conv, recurrent) {
                (Some(conv), Some(recurrent)) => states.push(RecurrentState { conv, recurrent }),
                (None, None) => {} // Both partners were written in the graph.
                _ => anyhow::bail!("incomplete recurrent state"),
            }
            offset += count;
        }
        let core = Tensor::cat(&cores.iter().collect::<Vec<_>>(), 1).await?;
        let core = core.reshape(&[n * vh, vd])?;
        let z = z.reshape(&[n * vh, vd])?;
        let output = self.norm.gated(&core, &z).await?;
        observe(&format!("model.layers.{index}.linear_attn.norm.output"), &output);
        Ok((
            self.output.forward_single(&output.reshape(&[n, vh * vd])?).await?,
            states,
        ))
    }
}

struct Rotary {
    cos: Tensor,
    sin: Tensor,
    cached_decode: bool,
}
impl Rotary {
    async fn new(
        frequencies: &Frequencies,
        sections: Option<[usize; 3]>,
        positions: &[[u32; 3]],
        device: &Device,
        cached_decode: bool,
    ) -> Result<Self> {
        let half = frequencies.inverse.len();
        let sections = sections.unwrap_or(DEFAULT_SECTIONS);
        // Transformers 5.20.1 interleaves H/W into the temporal frequency row.
        // Text-only positions coincide on all axes, including old text bundles.
        let attention = frequencies.attention;
        let angles: Vec<_> = positions
            .iter()
            .flat_map(|p| {
                frequencies
                    .inverse
                    .iter()
                    .enumerate()
                    .map(move |(i, &f)| p[rotary::mrope_axis(sections, i)] as f32 * f)
            })
            .collect();
        let angles = Tensor::from_slice_on(&angles, &[positions.len(), 1, half], device).await?;
        let (mut cos, mut sin) = (angles.cos().await?, angles.sin().await?);
        if attention != 1. {
            let factor = Tensor::from_slice_on(&[attention], &[1, 1, 1], device).await?;
            (cos, sin) = (cos.mul(&factor).await?, sin.mul(&factor).await?);
        }
        Ok(Self {
            cos: cos.to_dtype(DType::BF16).await?,
            sin: sin.to_dtype(DType::BF16).await?,
            cached_decode,
        })
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        if self.cached_decode
            && let Some(output) = input.try_cached_rotary64(&self.cos, &self.sin).await?
        {
            return Ok(output);
        }
        let half = self.cos.layout().dim(2);
        let d = input.layout().dim(2);
        let left = input.narrow(2, 0, half)?;
        let right = input.narrow(2, half, half)?;
        let first = left
            .mul(&self.cos)
            .await?
            .add(&right.neg().await?.mul(&self.sin).await?)
            .await?;
        let second = right.mul(&self.cos).await?.add(&left.mul(&self.sin).await?).await?;
        Tensor::cat(&[&first, &second, &input.narrow(2, half * 2, d - half * 2)?], 2).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_text_rotary_matches_family_oracle() -> Result<()> {
        use serde_json::Value;
        let reference: Value = serde_json::from_str(include_str!("../../tests/fixtures/rope_oracle.json"))?;
        let base: Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen3_5/config.json"))?;
        for (name, probe) in reference["probes"]["qwen3_5_text"]
            .as_object()
            .context("family probes")?
        {
            let mut json = base.clone();
            let object = json.as_object_mut().context("config")?;
            object.remove("rope_parameters");
            object.extend(
                reference["geometry"]["qwen3_5_text"]
                    .as_object()
                    .context("geometry")?
                    .clone(),
            );
            object.extend(probe["members"].as_object().context("members")?.clone());
            let c = Config::from_json(json)?;
            let frequencies = Frequencies::from_config(&ROPE, &c.rope, c.attention.head_dim);
            if name == "odd_rotated_width" {
                assert!(frequencies.is_err(), "{name}: Clumsy requires complete pairs");
                continue;
            }
            let frequencies = frequencies.with_context(|| name.clone())?;
            let expected: Vec<u32> = serde_json::from_value(probe["inv_freq"].clone())?;
            assert_eq!(frequencies.inverse.len(), expected.len(), "{name}");
            for (&f, bits) in frequencies.inverse.iter().zip(expected) {
                let target = f32::from_bits(bits);
                assert!((f - target).abs() <= target.abs() * 1e-5, "{name}: {f} != {target}");
            }
            let scale = probe["attention_scaling"].as_f64().context("scale")? as f32;
            assert!((frequencies.attention - scale).abs() <= scale.abs() * 1e-5, "{name}");
            let sections = c.rope.mrope_section.unwrap_or(DEFAULT_SECTIONS);
            let axes: Vec<usize> = serde_json::from_value(probe["axes"].clone())?;
            for (i, axis) in axes.into_iter().enumerate() {
                assert_eq!(rotary::mrope_axis(sections, i), axis, "{name}: pair {i}");
            }
            let exported = serde_json::to_value(&c)?;
            assert!(exported.get("rope_scaling").is_none());
            assert_eq!(Config::from_json(exported)?.rope, c.rope, "{name}: reload");
        }
        Ok(())
    }

    fn config(rope: serde_json::Value) -> Result<Config> {
        let mut rope = rope;
        rope["rope_theta"] = 1e7.into();
        rope["partial_rotary_factor"] = 0.5.into();
        let config = Config::from_json(serde_json::json!({
            "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 1, "eos_token_id": 2,
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 512, "initializer_range": 0.02,
            "intermediate_size": 48, "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_value_head_dim": 8, "max_position_embeddings": 16384,
            "model_type": "qwen3_5_text", "num_attention_heads": 4, "num_hidden_layers": 2,
            "num_key_value_heads": 2, "pad_token_id": 0, "rms_norm_eps": 1e-6, "rope_parameters": rope,
            "tie_word_embeddings": false, "vocab_size": 32
        }))?;
        supports(&config)?;
        Ok(config)
    }
    /// The 64-channel frequencies and the attention factor Transformers 5.20.1
    /// computes for a stretch of four past 4096 trained positions: the fast
    /// pairs as trained, the slow ones divided by four and a ramp between.
    #[test]
    fn yarn_frequencies_follow_transformers() -> Result<()> {
        let table = |c: &Config| Frequencies::from_config(&ROPE, &c.rope, c.attention.head_dim);
        let yarn = |extra: serde_json::Value| {
            let mut rope = serde_json::json!({"rope_type": "yarn", "original_max_position_embeddings": 4096});
            rope.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            config(rope)
        };
        let shared = [
            (0, 1.0),
            (13, 0.0003582531644497067),
            (16, 7.905694656074047e-05),
            (19, 1.744576366036199e-05),
            (22, 3.849816039291909e-06),
            (31, 4.1370427084075345e-08),
        ];
        let ramps = [
            (
                serde_json::json!({"factor": 4.0}),
                [(7, 0.023909658193588257), (10, 0.0034498400054872036)],
            ),
            (
                serde_json::json!({"factor": 4.0, "truncate": false}),
                [(7, 0.02616879902780056), (10, 0.0036512648221105337)],
            ),
            (
                serde_json::json!({"factor": 4.0, "truncate": null}),
                [(7, 0.02616879902780056), (10, 0.0036512648221105337)],
            ),
        ];
        for (extra, ramp) in ramps {
            let c = yarn(extra)?;
            let Frequencies {
                inverse: frequencies,
                attention,
            } = table(&c)?;
            assert_eq!(frequencies.len(), 32);
            assert!((f64::from(attention) - 1.138629436111989).abs() < 1e-6);
            for (index, expected) in shared.into_iter().chain(ramp) {
                let actual = f64::from(frequencies[index]);
                assert!(
                    (actual / expected - 1.).abs() < 1e-5,
                    "pair {index}: {actual} against {expected}"
                );
            }
        }
        let c = config(serde_json::json!({"rope_type": "default"}))?;
        let Frequencies {
            inverse: frequencies,
            attention,
        } = table(&c)?;
        assert!(attention == 1. && frequencies[31] > 4. * 4.1e-08);
        assert_eq!(
            config(serde_json::json!({"rope_type": "yarn", "factor": 4.0}))?
                .rope
                .scaling
                .original_max_position_embeddings,
            Some(16384)
        );
        assert!(table(&yarn(serde_json::json!({}))?).is_err());
        assert!(table(&yarn(serde_json::json!({"factor": 0.5}))?).is_err());
        assert!(config(serde_json::json!({"rope_type": "longrope"})).is_err());
        // A filled `rope_scaling` would replace these parameters in Transformers.
        let mut json = serde_json::to_value(yarn(serde_json::json!({"factor": 4.0}))?)?;
        json["rope_scaling"] = serde_json::Value::Null;
        Config::from_json(json.clone())?;
        json["rope_scaling"] = serde_json::json!({"rope_type": "default"});
        let replaced = serde_json::to_value(Config::from_json(json)?)?;
        assert_eq!(replaced["rope_parameters"]["rope_type"], "default");
        assert_eq!(replaced["rope_parameters"]["rope_theta"], 10_000.);
        assert!(replaced["rope_parameters"].get("factor").is_none());
        Ok(())
    }
}
