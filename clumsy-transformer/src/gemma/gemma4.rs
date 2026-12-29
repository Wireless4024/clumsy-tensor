//! Gemma 4 dense text inference, including PLE and the shared-KV suffix.
//!
//! Shared lanes own committed KV and cumulative position. Sliding producers
//! expose window-1 old entries, but shared consumers see the producer's entire current
//! attention-visible chunk. Resident and streamed weights use the same forward.
//! Token rows, PLE and layers are packed across lanes; positions and page tables
//! remain per-sequence, and shared suffix layers read their producer's pages.
//! Optional still-image loading retains the checkpoint processor, dense visual
//! tower and projector alongside the decoder; ordinary text loading omits them.
//
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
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
// Changes: Rust tensor composition, explicit request state and weight placement;
// dense text and optional resident still-image input are included; no audio or MoE.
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
    replay,
};
use crate::mlp::{
    GatedMlp,
    GatedMlpConfig,
};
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
use crate::text_config::{
    RmsConfig,
    TokenConfig,
};
use crate::weights::{
    Bf16Linear,
    TokenTable,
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
    DType,
    Device,
    ExecutionGroup,
    KvSequence,
    Linear,
    Module,
    PagedBatch,
    Placement,
    PlacementOwner,
    PlacementProfile,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    Weight,
    linear_b,
};
use clumsy_tensor::operation::shape;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::BTreeMap,
    path::Path,
    rc::Rc,
};
mod assistant;
#[cfg(feature = "ggml")]
mod gguf;
pub mod image;
pub mod vision;
mod weights;
pub use image::ImageProcessor;
pub use vision::{
    VisionConfig,
    VisionEncoder,
};

/// Visual metadata retained without loading the tower. Native image loading
/// validates it separately from the accepted text/projected-input configuration.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ImageModelConfig {
    pub vision: VisionConfig,
    pub start_token_id: Option<u32>,
    pub end_token_id: Option<u32>,
}

use crate::rotary::{
    self,
    Frequencies,
    Rope,
    RopeClass,
    RopeType,
};

const ROPE: RopeClass = RopeClass {
    theta: None,
    kinds: &[RopeType::Default, RopeType::Proportional, RopeType::Yarn],
    ..RopeClass::TEXT
};

/// Gemma names each layer kind separately. Unlike a flat Transformers class,
/// its `rope_scaling` setter replaces even a populated map with null or `{}`.
fn standardize_rope(object: &mut serde_json::Map<String, serde_json::Value>) -> Result<()> {
    let mut rules = if object.contains_key("rope_scaling") {
        rotary::filled(object, "rope_scaling")?.unwrap_or_default()
    } else if object.get("rope_parameters").is_none_or(serde_json::Value::is_null) {
        serde_json::from_value(serde_json::json!({
            "sliding_attention": {"rope_theta": 10_000.},
            "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.}
        }))?
    } else {
        rotary::filled(object, "rope_parameters")?.unwrap_or_default()
    };
    let theta = object.remove("rope_theta");
    for rule in rules.values_mut() {
        let rule = rule
            .as_object_mut()
            .context("Gemma expects one rotary rule per layer kind")?;
        rotary::name_kind(rule, ROPE.kind)?;
        if let Some(theta) = &theta {
            rule.entry("rope_theta").or_insert_with(|| theta.clone());
        }
    }
    object.insert("rope_parameters".into(), rules.into());
    Ok(())
}

fn frequencies(rope: &Rope, width: usize) -> Result<Frequencies> {
    match rope.rope_type {
        RopeType::Proportional => {
            // Use the full head for the exponent denominator; unrotated pairs
            // have frequency zero, not a smaller table.
            let fraction = rope.partial_rotary_factor.unwrap_or(1.);
            let factor = rope.scaling.factor.unwrap_or(1.);
            ensure!(
                fraction > 0. && fraction <= 1. && factor.is_finite() && factor > 0.,
                "invalid proportional RoPE fraction or factor"
            );
            let mut table = Frequencies::from_config(
                &ROPE,
                &Rope {
                    rope_type: RopeType::Default,
                    ..rope.clone()
                },
                width,
            )?;
            let rotated = (width as f64 * fraction) as usize / 2;
            for f in &mut table.inverse[..rotated] {
                *f /= factor;
            }
            table.inverse[rotated..].fill(0.);
            Ok(table)
        }
        RopeType::Yarn => {
            // Transformers' per-kind YaRN looks up truncate on the outer map,
            // not in the layer rule. Keep the saved rule intact.
            let mut rule = rope.clone();
            rule.scaling.truncate = None;
            Frequencies::from_config(&ROPE, &rule, width)
        }
        _ => Frequencies::from_config(&ROPE, rope, width),
    }
}
fn global_head_dim() -> usize {
    512
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LayerGeometry {
    pub head_dim: Option<usize>,
    pub num_key_value_heads: Option<usize>,
}

/// The dense, causal, PLE-enabled text geometry used by E2B. Composite checkpoint
/// config files retain image placeholder/PAD identity for projected visual input.
/// Visual construction metadata does not allocate a tower unless image loading
/// is explicitly selected through the ordinary model loader.
#[derive(Clone, Debug, PartialEq, clumsy_nn::ModelConfiguration)]
pub struct Config {
    pub decoder: DecoderConfig,
    pub embedding: TokenConfig,
    pub norm: RmsConfig<f32>,
    pub attention: AttentionConfig,
    pub mlp: MlpConfig,
    pub ple: PerLayerInputConfig,
    #[config(at("rope_parameters"))]
    pub rope: BTreeMap<Box<str>, Rope>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct DecoderConfig {
    pub model_type: Box<str>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_token_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_model: Option<ImageModelConfig>,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub enable_moe_block: bool,
    #[serde(default)]
    pub attention_bias: bool,
    pub use_bidirectional_attention: Option<Box<str>>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct AttentionConfig {
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "global_head_dim")]
    pub global_head_dim: usize,
    /// Without a map, full attention uses `global_head_dim` and, when
    /// `attention_k_eq_v` is set, `num_global_key_value_heads` if supplied.
    /// With a map (even `{}`), missing entries use `head_dim` and `num_key_value_heads`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "layer_overrides"
    )]
    pub per_layer_config: Option<BTreeMap<usize, LayerGeometry>>,
    pub num_kv_shared_layers: usize,
    pub layer_types: Box<[Box<str>]>,
    pub sliding_window: usize,
    pub num_hidden_layers: usize,
    pub attention_k_eq_v: bool,
    pub num_global_key_value_heads: Option<usize>,
}

fn layer_overrides<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Option<BTreeMap<usize, LayerGeometry>>, D::Error> {
    use serde::de::Error;
    let Some(entries) = Option::<BTreeMap<Box<str>, LayerGeometry>>::deserialize(de)? else {
        return Ok(None);
    };
    let mut indexed = BTreeMap::new();
    for (key, geometry) in entries {
        let index = key
            .parse::<usize>()
            .map_err(|e| D::Error::custom(format!("invalid Gemma layer index {key:?}: {e}")))?;
        if indexed.insert(index, geometry).is_some() {
            return Err(D::Error::custom(format!("duplicate Gemma layer index {index}")));
        }
    }
    Ok(Some(indexed))
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct MlpConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub hidden_activation: clumsy_nn::Activation,
    pub use_double_wide_mlp: bool,
}
impl MlpConfig {
    fn for_layer(&self, shared: bool) -> Result<GatedMlpConfig> {
        Ok(GatedMlpConfig {
            hidden_size: self.hidden_size,
            intermediate_size: if shared && self.use_double_wide_mlp {
                self.intermediate_size
                    .checked_mul(2)
                    .context("double-wide Gemma MLP extent overflow")?
            } else {
                self.intermediate_size
            },
            hidden_act: self.hidden_activation,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct PerLayerInputConfig {
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
}

impl Config {
    /// Normalize a text or composite HF configuration without interpreting other modalities.
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        let image_model =
            if json.get("text_config").is_some() && json.get("vision_config").is_some_and(|v| !v.is_null()) {
                Some(ImageModelConfig {
                    vision: VisionConfig::metadata(&json)?,
                    start_token_id: serde_json::from_value(json.get("boi_token_id").cloned().unwrap_or_default())?,
                    end_token_id: serde_json::from_value(json.get("eoi_token_id").cloned().unwrap_or_default())?,
                })
            } else {
                None
            };
        let image_token = json.get("image_token_id").cloned();
        if let Some(text) = json.get_mut("text_config") {
            ensure!(text.is_object(), "text_config must be an object");
            json = text.take();
            if let Some(image_model) = image_model {
                json["image_model"] = serde_json::to_value(image_model)?;
            }
            if let Some(image_token) = image_token {
                json["image_token_id"] = image_token;
            }
        }
        standardize_rope(json.as_object_mut().context("Gemma text config must be an object")?)?;
        let config: Self = serde_json::from_value(json)?;
        if let Some((index, _)) = config
            .attention
            .per_layer_config
            .as_ref()
            .and_then(BTreeMap::last_key_value)
        {
            ensure!(
                *index < config.attention.num_hidden_layers,
                "Gemma layer override {index} outside the layer count"
            );
        }
        Ok(config)
    }
    /// Bind projected image rows before context-aware PLE projection. Visual
    /// token identity comes from PAD, while logical placeholder IDs are retained.
    pub fn prepare_prompt(&self, tokens: Vec<U24>, images: Vec<ImageFeatures>) -> Result<PreparedPrompt> {
        let (image_token, vocab) = self.validate_image_input()?;
        ensure!(
            tokens.len() <= self.decoder.max_position_embeddings,
            "prepared prompt exceeds model context"
        );
        PreparedPrompt::new(
            tokens,
            images,
            image_token,
            vocab,
            self.embedding.hidden_size,
            ImageContext(self.projected_config()),
        )
    }
    fn validate_image_input(&self) -> Result<(u32, usize)> {
        let image_token = self
            .decoder
            .image_token_id
            .context("Gemma image-input metadata is missing (text-only checkpoint)")?;
        let pad = self
            .decoder
            .pad_token_id
            .context("Gemma image input requires pad_token_id")?;
        let vocab = self.embedding.vocab_size;
        ensure!(
            (pad as usize) < vocab && image_token < U24::MAX,
            "invalid Gemma image/PAD identity"
        );
        Ok((image_token, vocab))
    }
    fn projected_config(&self) -> Self {
        let mut config = self.clone();
        // Projected features retain the decoder contract across text-only
        // native exports, independently of visual component construction.
        config.decoder.image_model = None;
        config
    }
    /// Edit in HF coordinates so every module sees the same shared keys. A
    /// document need not describe a loadable model to be edited or exported.
    pub fn edit_hf(&mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
        crate::text_config::edit_hf(self, edit, Self::from_json)
    }
}
impl AttentionConfig {
    fn producers(&self) -> Result<&[Box<str>]> {
        ensure!(
            self.layer_types.len() == self.num_hidden_layers,
            "Gemma layer schedule differs from the layer count"
        );
        ensure!(
            self.num_kv_shared_layers < self.num_hidden_layers,
            "Gemma needs a non-shared KV prefix"
        );
        Ok(&self.layer_types[..self.shared_start()])
    }
    fn shared_start(&self) -> usize {
        self.num_hidden_layers - self.num_kv_shared_layers
    }
    fn local(&self, index: usize) -> bool {
        self.layer_types[index].as_ref() == "sliding_attention"
    }
    fn head_size(&self, index: usize) -> usize {
        match &self.per_layer_config {
            Some(map) => map.get(&index).and_then(|g| g.head_dim).unwrap_or(self.head_dim),
            None if !self.local(index) => self.global_head_dim,
            None => self.head_dim,
        }
    }
    fn kv_heads(&self, index: usize) -> usize {
        match &self.per_layer_config {
            Some(map) => map
                .get(&index)
                .and_then(|g| g.num_key_value_heads)
                .unwrap_or(self.num_key_value_heads),
            None if self.attention_k_eq_v && !self.local(index) => {
                self.num_global_key_value_heads.unwrap_or(self.num_key_value_heads)
            }
            None => self.num_key_value_heads,
        }
    }
}
struct ImageContext(Config);

/// Constructor scope of the text decoder in the selected base. GGUF binds its
/// physical tensor names to the same scopes as standalone text safetensors.
fn decoder_scope<T>(tensors: &BTreeMap<Rc<str>, T>) -> &'static str {
    if tensors.contains_key("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    }
}

fn supports(config: &Config) -> Result<()> {
    ensure!(
        config.decoder.model_type.as_ref() == "gemma4_text",
        "expected model_type=gemma4_text"
    );
    ensure!(
        !config.decoder.enable_moe_block
            && !config.decoder.attention_bias
            && config.decoder.use_bidirectional_attention.is_none(),
        "only dense causal Gemma text with unbiased projections is supported"
    );
    for kind in &config.attention.layer_types {
        ensure!(
            matches!(kind.as_ref(), "sliding_attention" | "full_attention"),
            "unsupported Gemma layer type {kind}"
        );
        ROPE.runs(
            config
                .rope
                .get(kind)
                .with_context(|| format!("missing {kind} RoPE"))?
                .rope_type,
        )?;
    }
    Ok(())
}

pub(super) static ARCHITECTURE: Architecture = Architecture {
    discovery: crate::catalog::Description {
        id: "gemma4",
        label: "Gemma 4",
        tasks: &["text"],
        roles: &[],
        requirements: &[
            "Text generation; supported image-input configurations require paired visual weights and processor assets.",
            "PEFT Linear LoRA is an attachment. Full-parameter training exports are selected as the model checkpoint.",
        ],
        examples: &[],
    },
    name: "Gemma4ForCausalLM",
    #[cfg(feature = "ggml")]
    gguf: Some(crate::model::GgufRegistration {
        architecture: "gemma4",
        config: crate::model::gguf_config::<Config>,
        tokenizer: gguf::tokenizer,
        extra_stops: &[],
    }),
    aliases: &["Gemma4ForConditionalGeneration"],
    model_type: "gemma4_text",
    capabilities: ModelCapabilities {
        training: true,
        generation: true,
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
        gguf::config(source)
    }
}
impl ModelConfig for Config {
    fn adopt_mtp(
        &self,
        target: &mut SourceArchive<'_>,
        donor: SourceArchive<'static>,
        config: Option<serde_json::Value>,
    ) -> Result<()> {
        assistant::adopt(
            self,
            target,
            donor,
            config.context("Gemma assistant needs its config.json")?,
        )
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
        self.decoder.image_model.as_ref().map(|_| "processor_config.json")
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
    fn evaluation_bos(&self) -> Result<Option<U24>> {
        let id = self.decoder.bos_token_id.context("missing Gemma bos_token_id")?;
        ensure!(
            (id as usize) < self.embedding.vocab_size,
            "BOS outside model vocabulary"
        );
        Ok(Some(U24::checked(id).context("BOS exceeds U24 capacity")?))
    }
    fn supports(&self) -> Result<()> {
        supports(self)
    }
    fn read_adapter<'a>(
        &'a self,
        weights: &'a SourceArchive<'_>,
        adapter: &'a crate::AdapterSource,
    ) -> AdapterFuture<'a> {
        let decoder = decoder_scope(weights.tensors());
        Box::pin(adapter.file().read_mapped(move |module| {
            Ok(module
                .strip_prefix("model.")
                .and_then(|relative| crate::pretrained::text_decoder_target(decoder, relative))
                .unwrap_or_else(|| module.to_owned()))
        }))
    }
    fn load<'a>(
        &'a self,
        source: SourceArchive<'a>,
        device: Device,
        options: ModelLoadOptions,
        kv_format: KvFormat,
    ) -> ModelLoadFuture<'a> {
        Box::pin(async move {
            if options.mode == clumsy_nn::LoadMode::Inference
                && let Some(lora) = &options.lora
            {
                for scope in &lora.targets {
                    ensure!(
                        !scope.starts_with("model.vision_tower."),
                        "Gemma inference adapters do not support vision tower target {scope}"
                    );
                }
            }
            let image_setup = if let Some(options) = &options.images {
                ensure!(
                    !source.is_gguf(),
                    "Gemma image input requires a safetensors visual tower"
                );
                let metadata = self
                    .decoder
                    .image_model
                    .as_ref()
                    .context("Gemma visual configuration is missing")?;
                let assets = options
                    .assets
                    .as_ref()
                    .context("Gemma image processor assets are missing")?
                    .clone();
                let processor = ImageProcessor::from_json(serde_json::from_str(assets.processor_json())?)?;
                metadata.vision.validate_processor(&processor)?;
                ensure!(
                    metadata.vision.out_hidden_size == self.embedding.hidden_size,
                    "Gemma visual/text geometry mismatch"
                );
                let start = metadata.start_token_id.context("Gemma boi_token_id is missing")?;
                let end = metadata.end_token_id.context("Gemma eoi_token_id is missing")?;
                let (image, vocab) = self.validate_image_input()?;
                ensure!(
                    [start, end].iter().all(|&id| (id as usize) < vocab),
                    "Gemma image wrapper is outside the vocabulary"
                );
                let constants = VisionEncoder::constant_dtypes(&metadata.vision, &source)?;
                Some((
                    metadata.vision.clone(),
                    processor,
                    assets,
                    constants,
                    crate::image::ImageTokens {
                        vocab_size: vocab,
                        image,
                        start,
                        end,
                        image_text: "<|image|>",
                        start_text: "<|image>",
                        end_text: "<image|>",
                        template_has_wrappers: false,
                    },
                ))
            } else {
                None
            };
            let loading = ResidentLoading::new(&source, &device, &options);
            let (mut model, factors) =
                Model::declare(self.clone(), source, device.clone(), u64::MAX, kv_format, &options).await?;
            let placement = model.placement().clone();
            let image_input = if let Some((vision, processor, assets, constants, tokens)) = image_setup {
                let encoder = VisionEncoder::declare(vision, placement.clone(), device, &constants).await?;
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
                    model.state_spec(model.kv_format).map(|(spec, ..)| spec)
                })
                .await?;
            model.global_factors = weights::read_factors(factors).await?;
            model.activation_checkpointing = options.activation_checkpointing;
            if options.mode == clumsy_nn::LoadMode::Inference {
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
        _geometry: &[crate::image::ImageGeometry],
    ) -> Result<PreparedPrompt> {
        self.config.prepare_prompt(tokens, features)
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
            |_, _| {},
        )
        .await
    }
}

pub struct Model {
    config: Config,
    assistant: Option<assistant::Head>,
    kv_format: KvFormat,
    device: Device,
    placement: Placement,
    embedding: TokenTable,
    lm_head: Linear,
    ple_embedding: TokenTable,
    ple_projection: Bf16Linear,
    ple_norm: Norm,
    ple_group: ExecutionGroup,
    layers: Vec<PlacedLayer>,
    activation_checkpointing: bool,
    norm: Norm,
    replay_weights: bool,
    native_replay: bool,
    rotary_tables: Box<[(usize, Frequencies)]>,
    global_factors: Option<Vec<f32>>,
    rotary_slots: Box<[usize]>,
}
impl Model {
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_placement(path, device, u64::MAX, None).await
    }
    /// Weight budgets account for immutable device replicas, not activations or
    /// KV. Select `Residency::Streamed` and host-byte retention in the existing
    /// PlacementProfile; completed groups are explicitly trimmed after use.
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
        let (mut model, factors) = Self::declare(
            config,
            source,
            device,
            weight_budget,
            ARCHITECTURE.capabilities.default_kv_format,
            &options,
        )
        .await?;
        loading
            .materialize(&model.placement, profile, || {
                model.state_spec(model.kv_format).map(|(spec, ..)| spec)
            })
            .await?;
        model.global_factors = weights::read_factors(factors).await?;
        model.select_decode_replay()?;
        Ok(model)
    }
    async fn declare(
        config: Config,
        mut source: SourceArchive<'_>,
        device: Device,
        weight_budget: u64,
        kv_format: KvFormat,
        options: &ModelLoadOptions,
    ) -> Result<(Self, Option<Weight>)> {
        supports(&config)?;
        let producers = config.attention.producers()?;
        for kind in &config.attention.layer_types[producers.len()..] {
            ensure!(producers.contains(kind), "shared KV has no producer of type {kind}");
        }
        if config
            .attention
            .layer_types
            .iter()
            .any(|kind| kind.as_ref() == "sliding_attention")
        {
            ensure!(
                config.attention.sliding_window > 0,
                "sliding attention requires a positive window"
            );
        }
        let assistant = assistant::Config::attached(&mut source, &config, options, kv_format)?;
        let gguf_layout = source.uses_gguf_layout()?;
        let prefix = decoder_scope(source.tensors());
        let import = Rc::new(if gguf_layout {
            weights::Import::from_gguf_layout(&config, &source, prefix)?
        } else {
            weights::Import::default()
        });
        let paired_training = options.images.is_some() && options.mode == clumsy_nn::LoadMode::Training;
        if paired_training {
            crate::vision::require_dense_training_source(&source, crate::vision::stored_state(&source)?.as_deref())?;
        }
        let replay_weights = replay::hf_weights(&source, |_| false, |_| false);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("model", device.clone(), weight_budget)],
        )?;
        let root = options.projection_builder(&placement, prefix, paired_training.then_some("model.embed_vision"))?;
        let assistant = if let Some(assistant) = assistant {
            Some(assistant::Head::load(&root, assistant, options.drafting).await?)
        } else {
            None
        };
        let factors = if let Some(n) = import.factor_count {
            Some(
                root.pp("rope_freqs")
                    .with_dtype(DType::F32)
                    .with_group("rotary", async |v| v.get_weight(&[n], "weight").await)
                    .await?,
            )
        } else {
            None
        };
        let variables = root.pp(prefix);
        let (embedding, lm_head) = variables
            .pp("embed_tokens")
            .with_group("embedding", async |v| {
                let embedding = config.embedding.table(import.packed_tokens, v.clone()).await?;
                let head = if config.decoder.tie_word_embeddings {
                    config.embedding.head(v).await?
                } else {
                    config.embedding.head(root.pp("lm_head")).await?
                };
                Ok((embedding, head))
            })
            .await?;
        ensure!(
            config
                .decoder
                .eos_token_id
                .is_none_or(|id| (id as usize) < config.embedding.vocab_size),
            "EOS token is outside the vocabulary"
        );
        ensure!(
            config
                .decoder
                .final_logit_softcapping
                .is_none_or(|cap| cap.is_finite() && cap > 0.),
            "invalid final logit softcap"
        );
        ensure!(
            config.ple.vocab_size_per_layer_input >= config.embedding.vocab_size,
            "Gemma PLE vocabulary must cover the token table"
        );
        let width = config
            .attention
            .num_hidden_layers
            .checked_mul(config.ple.hidden_size_per_layer_input)
            .context("PLE extent overflow")?;
        let (ple_embedding, ple_projection, ple_norm, ple_group) = variables
            .with_group("ple", async |v| {
                Ok((
                    TokenTable::load(
                        config.ple.vocab_size_per_layer_input,
                        width,
                        import.packed_ple,
                        v.pp("embed_tokens_per_layer"),
                    )
                    .await?,
                    Bf16Linear::load(
                        config.embedding.hidden_size,
                        width,
                        import.weight(v.pp("per_layer_model_projection")),
                    )
                    .await?,
                    Norm::load(
                        RmsConfig {
                            hidden_size: config.ple.hidden_size_per_layer_input,
                            ..config.norm
                        },
                        import.weight(v.pp("per_layer_projection_norm")),
                    )
                    .await?,
                    v.execution_group()?.context("missing PLE group")?,
                ))
            })
            .await?;
        let mut layers = Vec::new();
        for index in 0..config.attention.num_hidden_layers {
            layers.push(PlacedLayer::load(variables.pp(format!("layers.{index}")), &config, index, &import).await?);
        }
        let norm = Norm::load(config.norm, import.weight(variables.pp("norm"))).await?;
        // The rotary parameters are keyed by layer kind; layer-specific head
        // width also changes the frequencies and shape of the graph input.
        let mut rotary_tables = Vec::new();
        let mut rotary_slots = Vec::with_capacity(config.attention.num_hidden_layers);
        for i in 0..config.attention.num_hidden_layers {
            let slot = rotary_tables.iter().position(|&(j, _)| {
                config.attention.local(i) == config.attention.local(j)
                    && config.attention.head_size(i) == config.attention.head_size(j)
            });
            let slot = match slot {
                Some(slot) => slot,
                None => {
                    let rule = &config.rope[&config.attention.layer_types[i]];
                    rotary_tables.push((i, frequencies(rule, config.attention.head_size(i))?));
                    rotary_tables.len() - 1
                }
            };
            rotary_slots.push(slot);
        }
        Ok((
            Self {
                config,
                assistant,
                kv_format,
                device,
                placement,
                embedding,
                lm_head,
                ple_embedding,
                ple_projection,
                ple_norm,
                ple_group,
                layers,
                activation_checkpointing: false,
                norm,
                replay_weights,
                native_replay: false,
                rotary_tables: rotary_tables.into_boxed_slice(),
                global_factors: None,
                rotary_slots: rotary_slots.into_boxed_slice(),
            },
            factors,
        ))
    }
    fn select_decode_replay(&mut self) -> Result<()> {
        self.native_replay = self.assistant.is_none()
            && self.replay_weights
            && !matches!(self.device, Device::Cpu)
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
    pub fn session(&self, context_limit: usize) -> Result<Session<'_>> {
        ModelSession::new(self, context_limit)
    }
}

#[derive(Clone)]
struct Kv {
    key: Tensor,
    value: Tensor,
}
pub type Session<'a> = ModelSession<'a, Model>;
pub struct Cache {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    replay: replay::DecodeReplay,
    state: LaneStorage,
    producers: Vec<HistoryId>,
    feedback: Option<RecurrentId>,
    /// Epoch and input rows of the latest uncommitted verification.
    verified: Option<Verified>,
}
struct Verified {
    epoch: u64,
    lane: u32,
    tokens: Box<[U24]>,
    hidden: Option<Tensor>,
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl replay::ReplayCache for Cache {
    fn replay(&mut self) -> &mut replay::DecodeReplay {
        &mut self.replay
    }
}
impl CacheState for Cache {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn replay_stats(&self) -> crate::decoder::ReplayStats {
        self.replay.stats
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn reset_execution(&mut self) {
        self.replay.invalidate();
    }
    fn storage(&self) -> &LaneStorage {
        &self.state
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        &mut self.state
    }
}
impl Model {
    fn state_spec(&self, format: KvFormat) -> Result<(StateSpec, Vec<HistoryId>, Option<RecurrentId>)> {
        let c = &self.config;
        let mut spec = StateSpec::default();
        let mut producers = Vec::new();
        let mut last = [None; 2];
        // The assistant queries the last committed row before the anchor is
        // written: its sliding producer must retain a whole window across restore.
        let assistant_sliding = self
            .assistant
            .as_ref()
            .and_then(|_| (0..c.attention.shared_start()).rfind(|&i| c.attention.local(i)));
        for index in 0..c.attention.num_hidden_layers {
            let kind = usize::from(!c.attention.local(index));
            if index < c.attention.shared_start() {
                producers.push(
                    spec.history_with_format(
                        self.device.clone(),
                        c.attention.kv_heads(index),
                        c.attention.head_size(index),
                        c.attention
                            .local(index)
                            .then(|| c.attention.sliding_window - usize::from(Some(index) != assistant_sliding)),
                        format,
                    ),
                );
                last[kind] = Some(index);
            } else {
                let producer = last[kind].context("shared attention has no producer")?;
                ensure!(
                    c.attention.kv_heads(index) == c.attention.kv_heads(producer)
                        && c.attention.head_size(index) == c.attention.head_size(producer),
                    "shared attention producer geometry mismatch"
                );
                producers.push(producers[producer]);
            }
        }
        let feedback = self.assistant.as_ref().map(|_| {
            spec.recurrent(vec![StateTensor {
                dims: vec![1, c.embedding.hidden_size],
                dtype: DType::BF16,
                device: self.device.clone(),
            }])
        });
        Ok((spec, producers, feedback))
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
        self.config.decoder.eos_token_id.map(U24::new)
    }
    fn validate_prompt(&self, prompt: &PreparedPrompt) -> Result<()> {
        ensure!(
            prompt.context::<ImageContext>()?.0 == self.config.projected_config(),
            "prepared Gemma configuration mismatch"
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
        let (spec, producers, feedback) = self.state_spec(format)?;
        Ok(Cache {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            replay: Default::default(),
            state: LaneStorage::new(layout, spec).await?,
            producers,
            feedback,
            verified: None,
        })
    }
    async fn forward_batch(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        logits: crate::Logits,
        mut observe: Option<impl FnMut(String, &Tensor)>,
    ) -> Result<Tensor> {
        self.forward(step.lanes, Some(cache), logits, None, |name, tensor| {
            if let Some(observe) = &mut observe {
                observe(name.to_owned(), tensor);
            }
        })
        .await
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    async fn forward_generated_token(&self, cache: &mut Cache, step: &DecoderStep<'_>) -> Result<Tensor> {
        self.forward(
            step.lanes,
            Some(cache),
            Logits::Last,
            Some(Feedback::Generated(step)),
            |_, _| {},
        )
        .await
    }
    fn draft_capacity(&self) -> usize {
        self.assistant.as_ref().map_or(0, |head| head.capacity)
    }
    async fn draft(&self, cache: &mut Cache, step: &DecoderStep<'_>, count: usize) -> Result<Option<Proposals>> {
        let Some(head) = &self.assistant else { return Ok(None) };
        head.propose(self, cache, step, count).await
    }
    async fn forward_drafted(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        device_ids: Option<&DeviceProposals>,
    ) -> Result<Tensor> {
        cache.verified = None;
        let [lane] = step.lanes else {
            anyhow::bail!("Gemma verification requires one text lane")
        };
        ensure!(
            device_ids.is_none() && lane.prepared.is_none(),
            "Gemma verification requires host text tokens"
        );
        ensure!(
            cache.state.supports_drafted_prefix(),
            "Gemma verification requires independent row scales"
        );
        self.forward(
            step.lanes,
            Some(cache),
            Logits::All,
            Some(Feedback::Verify(lane)),
            |_, _| {},
        )
        .await
    }
    async fn keep_drafted(&self, cache: &mut Cache, tokens: &[U24]) -> Result<()> {
        let verified = cache.verified.as_ref().context("no verified Gemma block")?;
        ensure!(
            verified.epoch == cache.state.epoch() && !tokens.is_empty() && verified.tokens.starts_with(tokens),
            "not a prefix of the current Gemma verification"
        );
        if let (Some(hidden), Some(id)) = (&verified.hidden, cache.feedback) {
            cache
                .state
                .stage_recurrent(id, verified.lane as usize, &[hidden.narrow(0, tokens.len() - 1, 1)?])
                .await?;
        }
        // Only the producers write KV. With independent rows, even a sliding
        // consumer sees the retained prefix through the decoder's logical end;
        // the next append overwrites rejected rows in the partial tail page.
        cache.verified = None;
        Ok(())
    }
    fn enable_native_replay(&mut self, _placement: Placement) -> Result<Device> {
        self.select_decode_replay()?;
        ensure!(
            self.native_replay,
            "Gemma native replay requires resident single-device native dense inference"
        );
        Ok(self.device.clone())
    }
    fn disable_native_replay(&mut self) {
        self.native_replay = false;
    }
}
enum Feedback<'a> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Generated(&'a DecoderStep<'a>),
    Verify(&'a LaneStep<'a>),
}
impl Model {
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
            |_, _| {},
        )
        .await
    }
    async fn forward(
        &self,
        lanes: &[LaneStep<'_>],
        mut cache: Option<&mut Cache>,
        logits: crate::Logits,
        feedback: Option<Feedback<'_>>,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        if let Some(cache) = &mut cache {
            cache.verified = None;
        }
        let model = self;
        let c = &model.config;
        ensure!(!lanes.is_empty(), "Gemma batch is empty");
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut last = Vec::new();
        let mut max_len = 0;
        for lane in lanes {
            let end = lane
                .position
                .checked_add(u32::try_from(lane.tokens.len())?)
                .context("context length overflow")?;
            ensure!(
                !lane.tokens.is_empty() && end as usize <= c.decoder.max_position_embeddings,
                "empty input or context limit exceeded"
            );
            if let Some(prompt) = lane.prepared {
                self.validate_prompt(prompt)?;
                lane.validate_prepared_tokens(c.embedding.vocab_size)?;
                tokens.extend(prompt.lookup_tokens(
                    lane.position as usize,
                    lane.tokens,
                    U24::new(c.decoder.pad_token_id.context("Gemma image input requires PAD")?),
                ));
            } else {
                ensure!(
                    lane.tokens.iter().all(|t| (t.get() as usize) < c.embedding.vocab_size),
                    "token outside Gemma vocabulary"
                );
                tokens.extend_from_slice(lane.tokens);
            }
            positions.extend(lane.position..end);
            last.push(u32::try_from(tokens.len() - 1)?);
            max_len = max_len.max(end);
        }
        let ids = Tensor::from_slice_on(&tokens, &[tokens.len()], &model.device).await?;
        let embedding = model
            .embedding
            .lookup_ids(&tokens, &ids, c.decoder.pad_token_id)
            .await?;
        let mut hidden = scale_embedding(&embedding, c.embedding.hidden_size).await?;
        hidden = crate::input::merge_embeddings(hidden, lanes).await?;
        observe("embedding", &hidden);
        observe("lookup_ids", &ids);
        model.placement.trim_evictable().await?;
        let ple = model
            .ple_group
            .execute(&[hidden.clone(), ids], false, async |inputs| {
                let projection = model.ple_projection.forward_single(&inputs[0]).await?;
                let projection = scale(&projection, (c.embedding.hidden_size as f32).powf(-0.5))
                    .await?
                    .reshape(&[
                        tokens.len(),
                        c.attention.num_hidden_layers,
                        c.ple.hidden_size_per_layer_input,
                    ])?;
                let projection = model.ple_norm.forward(&projection).await?;
                let identity = model
                    .ple_embedding
                    .lookup_ids(&tokens, &inputs[1], c.decoder.pad_token_id)
                    .await?;
                let identity = scale_embedding(&identity, c.ple.hidden_size_per_layer_input)
                    .await?
                    .reshape(&[
                        tokens.len(),
                        c.attention.num_hidden_layers,
                        c.ple.hidden_size_per_layer_input,
                    ])?;
                scale(&projection.add(&identity).await?, 2f32.powf(-0.5)).await
            })
            .await?;
        observe("ple", &ple);
        model.placement.trim_evictable().await?;
        let mut rotaries = Vec::with_capacity(self.rotary_tables.len());
        for (index, table) in &self.rotary_tables {
            let factors = if c.attention.local(*index) {
                None
            } else {
                self.global_factors.as_deref()
            };
            rotaries.push(Rotary::new(table, &positions, factors, &model.device).await?);
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if self.native_replay
            && let Some(Feedback::Generated(step)) = &feedback
            && matches!(lanes, [lane] if lane.position > 0 && lane.tokens.len() == 1 && lane.prepared.is_none())
        {
            let mut parameters = vec![&ple];
            parameters.extend(rotaries.iter().flat_map(|r| [&r.cos, &r.sin]));
            return replay::run(
                cache.context("generated decode needs a cache")?,
                step,
                &hidden,
                &parameters,
                Some(&model.placement),
                async |cache, input| {
                    let rotaries = input.parameters[1..]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[cos, sin]| Rotary {
                            cos: cos.to_tensor(),
                            sin: sin.to_tensor(),
                        })
                        .collect::<Vec<_>>();
                    let (logits, _) = self
                        .forward_layers(
                            Some(cache),
                            input.hidden.to_tensor(),
                            &input.parameters[0].to_tensor(),
                            &rotaries,
                            &input.batches,
                            None,
                            |_, _| {},
                            false,
                        )
                        .await?;
                    Ok(replay::DecodeOutput::new(logits, Vec::new()))
                },
            )
            .await;
        }
        let batches = if let Some(cache) = &cache {
            let sequences = lanes
                .iter()
                .map(|lane| KvSequence {
                    position: lane.position,
                    count: lane.tokens.len(),
                    blocks: lane.blocks,
                })
                .collect::<Vec<_>>();
            cache.state.prepare_histories(&sequences, max_len).await?
        } else {
            Vec::new()
        };
        let (output, hidden) = self
            .forward_layers(
                cache.as_deref_mut(),
                hidden,
                &ple,
                &rotaries,
                &batches,
                (logits == Logits::Last).then_some(last.as_slice()),
                observe,
                true,
            )
            .await?;
        if let Some(cache) = cache {
            if let Some(Feedback::Verify(lane)) = feedback {
                cache.verified = Some(Verified {
                    epoch: cache.state.epoch(),
                    lane: lane.lane,
                    tokens: lane.tokens.into(),
                    hidden: cache.feedback.map(|_| hidden),
                });
            } else if let Some(id) = cache.feedback {
                for (i, lane) in lanes.iter().enumerate() {
                    let row = if logits == Logits::Last { i } else { last[i] as usize };
                    cache
                        .state
                        .stage_recurrent(id, lane.lane as usize, &[hidden.narrow(0, row, 1)?])
                        .await?;
                }
            }
        }
        Ok(output)
    }
    async fn forward_layers(
        &self,
        mut cache: Option<&mut Cache>,
        mut hidden: Tensor,
        ple: &Tensor,
        rotaries: &[Rotary],
        batches: &[PagedBatch],
        last: Option<&[u32]>,
        mut observe: impl FnMut(&str, &Tensor),
        trim: bool,
    ) -> Result<(Tensor, Tensor)> {
        let model = self;
        let c = &model.config;
        let rows = hidden.layout().dim(0);
        let mut shared: [Option<Kv>; 2] = [None, None];
        for (index, layer) in model.layers.iter().enumerate() {
            let kind = usize::from(!c.attention.local(index));
            let per_layer = ple
                .narrow(1, index, 1)?
                .contiguous()
                .await?
                .reshape(&[rows, c.ple.hidden_size_per_layer_input])?;
            let reused = if index >= c.attention.shared_start() {
                shared[kind].as_ref()
            } else {
                None
            };
            let history = cache.as_mut().map(|cache| {
                let id = cache.producers[index];
                (&mut cache.state.pools[id.pool], id.layer, &batches[id.pool])
            });
            let rotary = &rotaries[self.rotary_slots[index]];
            let (output, visible) = layer
                .group
                .execute(&[hidden, per_layer], false, async |inputs| {
                    if self.activation_checkpointing && history.is_none() {
                        return layer.checkpoint(&inputs[0], &inputs[1], reused, rotary, c, index).await;
                    }
                    layer
                        .body
                        .forward(
                            &inputs[0],
                            Some(&inputs[1]),
                            history,
                            reused,
                            rotary,
                            c,
                            index,
                            &mut observe,
                        )
                        .await
                })
                .await?;
            hidden = output;
            if index < c.attention.shared_start() {
                shared[kind] = visible;
            }
            observe(&format!("layer.{index}"), &hidden);
            if trim {
                model.placement.trim_evictable().await?;
            }
        }
        let hidden = if let Some(last) = last {
            hidden
                .index_select(&Tensor::from_slice_on(last, &[last.len()], &model.device).await?, 0)
                .await?
        } else {
            hidden
        };
        let hidden = model.norm.forward(&hidden).await?;
        observe("norm", &hidden);
        if trim {
            model.placement.trim_evictable().await?;
        }
        let mut logits = model.lm_head.forward_single(&hidden).await?;
        observe("head", &logits);
        if let Some(cap) = c.decoder.final_logit_softcapping {
            logits = logits
                .to_dtype(DType::F32)
                .await?
                .div_scalar(cap)
                .await?
                .to_dtype(DType::BF16)
                .await?;
            let bounded = logits.tanh().await?;
            logits = scale(&bounded, cap).await?;
        }
        observe("logits", &logits);
        if trim {
            model.placement.trim_evictable().await?;
        }
        Ok((logits, hidden))
    }
}

// BF16 tensor/scalar arithmetic works in F32 with an unrounded Python scalar,
// then stores BF16. Embedding scales instead explicitly round the scalar first.
async fn scale_embedding(input: &Tensor, width: usize) -> Result<Tensor> {
    let factor = BF16::from_f32((width as f32).sqrt());
    input.mul_scalar(factor).await
}
async fn scale(input: &Tensor, scalar: f32) -> Result<Tensor> {
    input
        .to_dtype(DType::F32)
        .await?
        .mul_scalar(scalar)
        .await?
        .to_dtype(input.dtype())
        .await
}
struct Norm {
    weight: Weight,
    epsilon: f32,
}
impl Norm {
    async fn load(config: RmsConfig<f32>, variables: VarBuilder) -> Result<Self> {
        variables
            .with_group("rms_norm", async |v| {
                Ok(Self {
                    weight: v.get_weight(&[config.hidden_size], "weight").await?,
                    epsilon: crate::weights::rms_epsilon(f64::from(config.rms_norm_eps))? as f32,
                })
            })
            .await
    }
    async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let weight = self.weight.acquire().await?;
        let output = norm(input, Some(&weight), self.epsilon).await;
        weight.finish().await?;
        output
    }
}
async fn norm(input: &Tensor, weight: Option<&Tensor>, epsilon: f32) -> Result<Tensor> {
    let x = input.to_dtype(DType::F32).await?;
    let width = x.layout().dims().last().context("RMSNorm requires a dimension")?;
    let weight = match weight {
        Some(weight) => weight.to_dtype(DType::F32).await?,
        None => clumsy_nn::TensorMut::full(1f32, &[width], &input.device().to_owned())
            .await?
            .into_tensor(),
    };
    // F32 inputs retain Gemma's affine-before-BF16 rounding while reusing the
    // shared ATen mean tree, reciprocal scaling and ordinary rsqrt primitive.
    clumsy_nn::normalization::rms_norm(&x, &weight, f64::from(epsilon))
        .await?
        .to_dtype(input.dtype())
        .await
}

struct PlacedLayer {
    group: ExecutionGroup,
    variables: VarBuilder,
    import: Rc<weights::Import>,
    body: Layer,
}
impl PlacedLayer {
    async fn load(variables: VarBuilder, c: &Config, index: usize, import: &Rc<weights::Import>) -> Result<Self> {
        variables
            .with_group("decoder_layer", async |v| {
                Ok(Self {
                    group: v.execution_group()?.context("missing layer group")?,
                    variables: variables.clone(),
                    import: import.clone(),
                    body: Layer::build(v, c, index, import).await?,
                })
            })
            .await
    }

    /// Uncached suffix layers read a previous producer's K/V. Both sides of
    /// that boundary must be replay ports so suffix losses can train the producer.
    async fn checkpoint(
        &self,
        input: &Tensor,
        ple: &Tensor,
        reused: Option<&Kv>,
        rotary: &Rotary,
        c: &Config,
        index: usize,
    ) -> Result<(Tensor, Option<Kv>)> {
        let (weights, bind) = self.group.lora_replay_inputs(&self.variables)?;
        let mut ports = vec![input.clone(), ple.clone(), rotary.cos.clone(), rotary.sin.clone()];
        if let Some(kv) = reused {
            ports.extend([kv.key.clone(), kv.value.clone()]);
        }
        let weights_at = ports.len();
        ports.extend(weights);
        let (config, import) = (c.clone(), self.import.clone());
        let [hidden, key, value] = clumsy_nn::activation_checkpoint::inferred_region(&ports, async move |p| {
            let layer = Layer::build(bind(&p[weights_at..])?, &config, index, &import).await?;
            let rotary = Rotary {
                cos: p[2].clone(),
                sin: p[3].clone(),
            };
            let reused = (index >= config.attention.shared_start()).then(|| Kv {
                key: p[4].clone(),
                value: p[5].clone(),
            });
            let (output, visible) = layer
                .forward(
                    &p[0],
                    Some(&p[1]),
                    None,
                    reused.as_ref(),
                    &rotary,
                    &config,
                    index,
                    &mut |_, _| {},
                )
                .await?;
            let kv = visible.context("uncached Gemma attention needs visible K/V")?;
            Ok([output, kv.key, kv.value])
        })
        .await?;
        Ok((hidden, Some(Kv { key, value })))
    }
}
struct Attention {
    query: Linear,
    key: Option<Linear>,
    value: Option<Linear>,
    output: Linear,
    query_norm: Norm,
    key_norm: Option<Norm>,
    value_norm_eps: f32,
}
impl Attention {
    async fn load(
        v: VarBuilder,
        c: &AttentionConfig,
        norm: RmsConfig<f32>,
        index: usize,
        import: &weights::Import,
    ) -> Result<Self> {
        let h = norm.hidden_size;
        let d = c.head_size(index);
        let kv = c.kv_heads(index).checked_mul(d).context("Gemma KV extent overflow")?;
        let q = c
            .num_attention_heads
            .checked_mul(d)
            .context("Gemma query extent overflow")?;
        let shared = index >= c.shared_start();
        let weight = |name: &str| import.weight(v.pp(name));
        Ok(Self {
            query: linear_b(h, q, false, v.pp("q_proj")).await?,
            key: if shared {
                None
            } else {
                Some(linear_b(h, kv, false, v.pp("k_proj")).await?)
            },
            value: if shared || (c.attention_k_eq_v && !c.local(index)) {
                None
            } else {
                Some(linear_b(h, kv, false, v.pp("v_proj")).await?)
            },
            output: linear_b(q, h, false, v.pp("o_proj")).await?,
            query_norm: Norm::load(RmsConfig { hidden_size: d, ..norm }, weight("q_norm")).await?,
            key_norm: if shared {
                None
            } else {
                Some(Norm::load(RmsConfig { hidden_size: d, ..norm }, weight("k_norm")).await?)
            },
            value_norm_eps: norm.rms_norm_eps,
        })
    }
    async fn forward(
        &self,
        normalized: &Tensor,
        history: Option<(&mut HistoryPool, usize, &PagedBatch)>,
        reused: Option<&Kv>,
        rotary: &Rotary,
        c: &AttentionConfig,
        index: usize,
    ) -> Result<(Tensor, Option<Kv>)> {
        let n = normalized.layout().dim(0);
        let d = c.head_size(index);
        let heads = c.num_attention_heads;
        let kv = c.kv_heads(index);
        let query = self.query.forward_single(normalized).await?.reshape(&[n, heads, d])?;
        let query = rotary.apply(&self.query_norm.forward(&query).await?).await?;
        let projected = if let Some(projection) = &self.key {
            let key = projection.forward_single(normalized).await?.reshape(&[n, kv, d])?;
            let value = if let Some(projection) = &self.value {
                projection.forward_single(normalized).await?.reshape(&[n, kv, d])?
            } else {
                key.clone()
            };
            let key = rotary
                .apply(
                    &self
                        .key_norm
                        .as_ref()
                        .context("missing key norm")?
                        .forward(&key)
                        .await?,
                )
                .await?;
            let value = norm(&value, None, self.value_norm_eps).await?;
            Some(Kv { key, value })
        } else {
            None
        };
        let window = if c.local(index) {
            Some(u32::try_from(c.sliding_window)?)
        } else {
            None
        };
        let (attention, visible) = if let Some((cache, layer, batch)) = history {
            if let Some(values) = &projected {
                cache.append_kv(layer, batch, &values.key, &values.value).await?;
            }
            (cache.attention(layer, batch, &query, 1., window).await?, None)
        } else {
            let visible = reused.or(projected.as_ref()).context("shared layer missing producer")?;
            // HF elides the explicit local mask only while the KV length is
            // strictly smaller than the window. Its masked SDPA backward rounds P.
            let attention = if let Some(w) = window.filter(|&w| n >= w as usize) {
                clumsy_nn::sdpa_masked_window(&query, &visible.key, &visible.value, 1., w).await?
            } else {
                clumsy_nn::sdpa(&query, &visible.key, &visible.value, 0, 1., window).await?
            };
            (attention, Some(visible.clone()))
        };
        let attention = attention.reshape(&[n, heads * d])?;
        let attention = self.output.forward_single(&attention).await?;
        Ok((attention, visible))
    }
}

struct Layer {
    input_norm: Norm,
    post_attention_norm: Norm,
    pre_mlp_norm: Norm,
    post_mlp_norm: Norm,
    attention: Attention,
    mlp: GatedMlp,
    ple: Option<(Bf16Linear, Bf16Linear, Norm)>,
    scalar: Weight,
}
impl Layer {
    async fn build(v: VarBuilder, c: &Config, index: usize, import: &weights::Import) -> Result<Self> {
        let h = c.norm.hidden_size;
        let shared = index >= c.attention.shared_start();
        let weight = |name: &str| import.weight(v.pp(name));
        Ok(Self {
            input_norm: Norm::load(c.norm, weight("input_layernorm")).await?,
            post_attention_norm: Norm::load(c.norm, weight("post_attention_layernorm")).await?,
            pre_mlp_norm: Norm::load(c.norm, weight("pre_feedforward_layernorm")).await?,
            post_mlp_norm: Norm::load(c.norm, weight("post_feedforward_layernorm")).await?,
            attention: Attention::load(v.pp("self_attn"), &c.attention, c.norm, index, import).await?,
            mlp: GatedMlp::load(v.pp("mlp"), &c.mlp.for_layer(shared)?).await?,
            ple: if c.ple.hidden_size_per_layer_input == 0 {
                None
            } else {
                Some((
                    Bf16Linear::load(h, c.ple.hidden_size_per_layer_input, weight("per_layer_input_gate")).await?,
                    Bf16Linear::load(c.ple.hidden_size_per_layer_input, h, weight("per_layer_projection")).await?,
                    Norm::load(c.norm, weight("post_per_layer_input_norm")).await?,
                ))
            },
            scalar: import.layer_scalar(v.clone()).await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        ple: Option<&Tensor>,
        history: Option<(&mut HistoryPool, usize, &PagedBatch)>,
        reused: Option<&Kv>,
        rotary: &Rotary,
        c: &Config,
        index: usize,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<(Tensor, Option<Kv>)> {
        let normalized = self.input_norm.forward(input).await?;
        observe(&format!("layer.{index}.input_norm"), &normalized);
        let (attention, visible) = self
            .attention
            .forward(&normalized, history, reused, rotary, &c.attention, index)
            .await?;
        observe(&format!("layer.{index}.attention"), &attention);
        let hidden = input.add(&self.post_attention_norm.forward(&attention).await?).await?;
        observe(&format!("layer.{index}.pre_mlp_input"), &hidden);
        let normalized = self.pre_mlp_norm.forward(&hidden).await?;
        observe(&format!("layer.{index}.pre_mlp_norm"), &normalized);
        let mlp = self.mlp.forward(&normalized).await?;
        observe(&format!("layer.{index}.mlp"), &mlp);
        let hidden = hidden.add(&self.post_mlp_norm.forward(&mlp).await?).await?;
        let output = if let Some((gate, projection, norm)) = &self.ple {
            let gate = gate.forward_single(&hidden).await?;
            let gated = c
                .mlp
                .hidden_activation
                .forward_single(&gate)
                .await?
                .mul(ple.context("missing per-layer embedding")?)
                .await?;
            let contribution = projection.forward_single(&gated).await?;
            hidden.add(&norm.forward(&contribution).await?).await?
        } else {
            hidden
        };
        let scalar = self.scalar.acquire().await?;
        let output = output.mul(&scalar.to_dtype(output.dtype()).await?).await?;
        scalar.finish().await?;
        Ok((output, visible))
    }
}

struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    async fn new(table: &Frequencies, positions: &[u32], factors: Option<&[f32]>, device: &Device) -> Result<Self> {
        let half = table.inverse.len();
        let scaled;
        let frequencies = if let Some(factors) = factors {
            ensure!(
                factors.len() == half,
                "Gemma global RoPE factor count differs from head width"
            );
            scaled = table
                .inverse
                .iter()
                .zip(factors)
                .map(|(f, divisor)| f / divisor)
                .collect::<Vec<_>>();
            &scaled[..]
        } else {
            &table.inverse
        };
        let angles: Vec<_> = positions
            .iter()
            .flat_map(|&p| frequencies.iter().map(move |&f| p as f32 * f))
            .collect();
        let angles = Tensor::from_slice_on(&angles, &[positions.len(), 1, half], device).await?;
        let (mut cos, mut sin) = (angles.cos().await?, angles.sin().await?);
        if table.attention != 1. {
            cos = cos.mul_scalar(table.attention).await?;
            sin = sin.mul_scalar(table.attention).await?;
        }
        Ok(Self {
            cos: cos.to_dtype(DType::BF16).await?,
            sin: sin.to_dtype(DType::BF16).await?,
        })
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        let half = input.layout().dim(2) / 2;
        let left = input.narrow(2, 0, half)?;
        let right = input.narrow(2, half, half)?;
        let first = left.mul(&self.cos).await?.sub(&right.mul(&self.sin).await?).await?;
        let second = right.mul(&self.cos).await?.add(&left.mul(&self.sin).await?).await?;
        shape::cat(&[&first, &second], 2).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[clumsy_compute_macros::test]
    async fn text_loader_requires_ple_to_cover_the_token_table() -> Result<()> {
        let mut c = Config::from_json(serde_json::from_str(include_str!(
            "../../tests/fixtures/gemma4/config.json"
        ))?)?;
        c.ple.vocab_size_per_layer_input = c.embedding.vocab_size - 1;
        let shape = [c.embedding.vocab_size, c.embedding.hidden_size];
        let data = vec![0; shape.iter().product::<usize>() * 2];
        let bytes = safetensors::serialize(
            [(
                "model.embed_tokens.weight",
                safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, shape.to_vec(), &data)?,
            )],
            None,
        )?;
        let err = Model::from_archive(c, SourceArchive::from_bytes(&bytes)?, Device::Cpu, u64::MAX, None)
            .await
            .err()
            .expect("undersized PLE vocabulary must be refused");
        assert!(err.to_string().contains("PLE vocabulary"), "{err:#}");
        Ok(())
    }

    #[test]
    fn layer_overrides_distinguish_absence_and_normalize_indices() -> Result<()> {
        let mut json: Value = serde_json::from_str(include_str!("../../tests/fixtures/gemma4/config.json"))?;
        json["global_head_dim"] = 32.into();
        json["attention_k_eq_v"] = true.into();
        json["num_global_key_value_heads"] = 1.into();
        json.as_object_mut().unwrap().remove("per_layer_config");
        let geometry = |json: &Value| -> Result<_> {
            let c = Config::from_json(json.clone())?;
            Ok((c.attention.head_size(1), c.attention.kv_heads(1)))
        };
        assert_eq!(geometry(&json)?, (32, 1));
        json["per_layer_config"] = serde_json::json!({});
        assert_eq!(geometry(&json)?, (8, 2));
        json["per_layer_config"] = serde_json::json!({"01": {"head_dim": 16}});
        assert_eq!(geometry(&json)?, (16, 2));
        for overrides in [serde_json::json!({"01": {}, "1": {}}), serde_json::json!({"4": {}})] {
            json["per_layer_config"] = overrides;
            assert!(Config::from_json(json.clone()).is_err());
        }
        Ok(())
    }

    #[test]
    fn gemma_text_rotary_matches_family_oracle() -> Result<()> {
        let reference: Value = serde_json::from_str(include_str!("../../tests/fixtures/rope_oracle.json"))?;
        let base: Value = serde_json::from_str(include_str!("../../tests/fixtures/gemma4/config.json"))?;
        let geom = &reference["geometry"]["gemma4_text"];
        for (name, probe) in reference["probes"]["gemma4_text"].as_object().context("probes")? {
            let mut json = base.clone();
            let object = json.as_object_mut().context("config")?;
            object.remove("rope_parameters");
            object.extend(probe["members"].as_object().context("members")?.clone());
            let tables = (|| -> Result<_> {
                let c = Config::from_json(json)?;
                supports(&c)?;
                let saved = serde_json::to_value(&c)?;
                assert!(saved.get("rope_scaling").is_none());
                assert_eq!(Config::from_json(saved)?.rope, c.rope, "{name}: reload");
                ["sliding_attention", "full_attention"]
                    .map(|kind| {
                        let dim = if kind == "sliding_attention" {
                            "head_dim"
                        } else {
                            "global_head_dim"
                        };
                        let rule = c.rope.get(kind).context("missing layer rule")?;
                        Ok((kind, frequencies(rule, geom[dim].as_u64().context("width")? as usize)?))
                    })
                    .into_iter()
                    .collect::<Result<Vec<_>>>()
            })();
            // HF can construct a shorter YaRN table, but this decoder rotates a full head.
            if probe["build"] != "ok" || name == "full_yarn_partial" {
                assert!(tables.is_err(), "{name} must not build");
                continue;
            }
            for (kind, table) in tables.with_context(|| name.clone())? {
                let expected = &probe["kinds"][kind];
                let bits: Vec<u32> = serde_json::from_value(expected["inv_freq"].clone())?;
                assert_eq!(table.inverse.len(), bits.len(), "{name}/{kind}");
                for (&f, bits) in table.inverse.iter().zip(bits) {
                    let target = f32::from_bits(bits);
                    assert!(
                        (f - target).abs() <= target.abs() * 1e-5,
                        "{name}/{kind}: {f} != {target}"
                    );
                }
                let scale = expected["attention_scaling"].as_f64().context("attention")? as f32;
                assert!((table.attention - scale).abs() <= scale.abs() * 1e-5, "{name}/{kind}");
            }
        }
        Ok(())
    }
}
