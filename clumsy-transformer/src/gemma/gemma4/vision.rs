//! Gemma4 still-image vision tower, spatial pooling and language projector.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: resident weight groups, immutable clipping state, checked real patch
// prefixes and native full attention; explicit projected still-image outputs.
use super::{
    Norm,
    image::{
        ImageProcessor,
        PreparedImages,
    },
};
use crate::image::product;
use crate::rotary::{
    self,
    Frequencies,
    Rope,
    RopeClass,
};
use crate::vision;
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
    VarBuilder,
    Weight,
};
use clumsy_tensor::operation::shape;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::BTreeMap,
    path::Path,
};

/// Settings shared by the vision blocks. `head_dim` is explicit: the attention
/// projection width is `num_attention_heads * head_dim`, not necessarily `hidden_size`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct BlockConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_activation: clumsy_nn::Activation,
    pub rms_norm_eps: f32,
    pub use_clipped_linears: bool,
}
impl Default for BlockConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            intermediate_size: 3072,
            num_attention_heads: 12,
            num_key_value_heads: 12,
            head_dim: 64,
            hidden_activation: clumsy_nn::Activation::GeluTanh,
            rms_norm_eps: 1e-6,
            use_clipped_linears: false,
        }
    }
}

const DEFAULT_THETA: f32 = 100.;
pub(crate) const ROPE: RopeClass = vision::axial_class(DEFAULT_THETA);

/// Dense Gemma4 vision configuration, with the projected text width retained
/// from the original composite checkpoint by [`Self::from_json`].
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct VisionConfig {
    pub model_type: String,
    #[serde(flatten)]
    pub block: BlockConfig,
    pub num_hidden_layers: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub standardize: bool,
    #[serde(rename = "rope_parameters")]
    pub rope: Rope,
    pub out_hidden_size: usize,
    pub attention_bias: Option<bool>,
    pub layer_types: Option<Vec<String>>,
}
impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: "gemma4_vision".into(),
            block: BlockConfig::default(),
            num_hidden_layers: 16,
            patch_size: 16,
            pooling_kernel_size: 3,
            position_embedding_size: 10240,
            standardize: false,
            rope: vision::axial_rule(DEFAULT_THETA),
            out_hidden_size: 1536,
            attention_bias: None,
            layer_types: None,
        }
    }
}
impl VisionConfig {
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        ensure!(
            json.get("model_type").and_then(|v| v.as_str()) == Some("gemma4"),
            "expected composite Gemma4 configuration"
        );
        Self::metadata(&json)
    }
    pub(super) fn metadata(json: &serde_json::Value) -> Result<Self> {
        let mut vision = json
            .get("vision_config")
            .context("missing Gemma vision_config")?
            .clone();
        rotary::standardize(
            vision
                .as_object_mut()
                .context("expected a Gemma vision_config object")?,
            &ROPE,
        )?;
        let mut config: Self = serde_json::from_value(vision)?;
        config.out_hidden_size = usize::try_from(
            json.pointer("/text_config/hidden_size")
                .and_then(|v| v.as_u64())
                .context("missing text hidden_size")?,
        )?;
        Ok(config)
    }
    fn supports(&self) -> Result<()> {
        ensure!(
            self.attention_bias != Some(true),
            "Gemma vision attention biases are unsupported"
        );
        ensure!(
            self.layer_types.is_none(),
            "custom Gemma vision layer types are unsupported"
        );
        ensure!(
            self.model_type == "gemma4_vision",
            "unsupported Gemma vision model type"
        );
        ensure!(
            self.pooling_kernel_size == 3,
            "Gemma vision currently supports the E2B three-by-three pool"
        );
        ROPE.runs(self.rope.rope_type)
    }
    pub fn validate_processor(&self, processor: &ImageProcessor) -> Result<()> {
        processor.validate()?;
        ensure!(
            processor.patch_size == self.patch_size && processor.pooling_kernel_size == self.pooling_kernel_size,
            "Gemma processor/vision geometry mismatch"
        );
        Ok(())
    }
}

/// Resident dense-BF16 visual inference. Standalone loading owns its placement;
/// ordinary image loading declares this component in the decoder's placement.
/// Outputs are projected BF16 rows in input image order, without padded rows
/// or an extra text-embedding scale. Constants retain checkpoint storage dtypes
/// and immutable roles during inference and resident still-image training.
/// Video and streamed vision weights are outside this owner's contract;
/// persistent preflight excludes transient activations.
pub struct VisionEncoder {
    config: VisionConfig,
    frequencies: Frequencies,
    device: Device,
    placement: Placement,
    patch: Linear,
    position: Weight,
    blocks: Vec<Block>,
    standardization: Option<[Weight; 2]>,
    projection: Linear,
}
impl VisionEncoder {
    pub async fn load(directory: impl AsRef<Path>, device: Device) -> Result<Self> {
        let directory = directory.as_ref();
        let (config, weights) = crate::pretrained::open_sidecar_directory(directory, |json| {
            let config = VisionConfig::from_json(json)?;
            config.validate_processor(&ImageProcessor::load(directory)?)?;
            Ok(config)
        })
        .await?;
        Self::from_archive(config, weights, device, u64::MAX).await
    }
    pub async fn from_archive(
        config: VisionConfig,
        source: SourceArchive<'_>,
        device: Device,
        weight_budget: u64,
    ) -> Result<Self> {
        ensure!(!source.is_gguf(), "Gemma vision requires safetensors weights");
        let constants = Self::constant_dtypes(&config, &source)?;
        let options = crate::model::ModelLoadOptions::default();
        let loading = crate::model::ResidentLoading::new(&source, &device, &options);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new("vision", device.clone(), weight_budget)],
        )?;
        let model = Self::declare(config, placement.clone(), device, &constants).await?;
        loading
            .materialize(&placement, None, || Ok(crate::decoder::StateSpec::default()))
            .await?;
        Ok(model)
    }
    pub(super) fn constant_dtypes(
        config: &VisionConfig,
        source: &SourceArchive<'_>,
    ) -> Result<BTreeMap<String, DType>> {
        config.supports()?;
        let mut constants = BTreeMap::new();
        if config.block.use_clipped_linears {
            for index in 0..config.num_hidden_layers {
                for module in [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ] {
                    for bound in BOUNDS {
                        let name = format!("model.vision_tower.encoder.layers.{index}.{module}.{bound}");
                        constants.insert(name.clone(), vision::constant_dtype(source, &name)?);
                    }
                }
            }
        }
        if config.standardize {
            for name in ["model.vision_tower.std_bias", "model.vision_tower.std_scale"] {
                constants.insert(name.into(), vision::constant_dtype(source, name)?);
            }
        }
        Ok(constants)
    }
    pub(super) async fn declare(
        config: VisionConfig,
        placement: Placement,
        device: Device,
        constants: &BTreeMap<String, DType>,
    ) -> Result<Self> {
        let root = placement.builder(DType::BF16)?;
        let variables = root.pp("model.vision_tower");
        let width = config.block.hidden_size;
        let (patch, position) = variables
            .pp("patch_embedder")
            .with_group("patch_embedder", async |v| {
                Ok((
                    vision::linear(
                        product(&[3, config.patch_size, config.patch_size])?,
                        width,
                        false,
                        v.pp("input_proj"),
                    )
                    .await?,
                    vision::weight(
                        &[2, config.position_embedding_size, width],
                        "position_embedding_table",
                        &v,
                    )
                    .await?,
                ))
            })
            .await?;
        ensure!(config.patch_size > 0, "Gemma vision needs nonzero patch size");
        crate::weights::rms_epsilon(f64::from(config.block.rms_norm_eps))?;
        let mut blocks = Vec::new();
        for index in 0..config.num_hidden_layers {
            blocks.push(
                Block::load(
                    variables.pp(format!("encoder.layers.{index}")),
                    &config.block,
                    constants,
                )
                .await?,
            );
        }
        ensure!(
            config.block.head_dim.is_multiple_of(4),
            "Gemma vision heads must contain whole axial pairs"
        );
        let frequencies = Frequencies::from_config(&ROPE, &config.rope, config.block.head_dim)?;
        let standardization = if config.standardize {
            Some(
                variables
                    .with_group("standardization", async |v| {
                        Ok([
                            vision::constant(&[width], "std_bias", constants["model.vision_tower.std_bias"], &v)
                                .await?,
                            vision::constant(&[width], "std_scale", constants["model.vision_tower.std_scale"], &v)
                                .await?,
                        ])
                    })
                    .await?,
            )
        } else {
            None
        };
        let projection = clumsy_nn::linear_b(
            width,
            config.out_hidden_size,
            false,
            root.pp("model.embed_vision.embedding_projection"),
        )
        .await?;
        Ok(Self {
            config,
            frequencies,
            device,
            placement,
            patch,
            position,
            blocks,
            standardization,
            projection,
        })
    }
    pub fn config(&self) -> &VisionConfig {
        &self.config
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    pub async fn encode(&self, images: &PreparedImages) -> Result<Vec<Tensor>> {
        self.encode_observed(images, |_, _| {}).await
    }
    /// Inspect intermediate stages on their execution device. An observer that
    /// clones tensors retains their allocations beyond the ordinary live set.
    pub async fn encode_observed(
        &self,
        images: &PreparedImages,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Vec<Tensor>> {
        self.validate_images(images)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.encode_inner(images, &mut observe).await;
        execution.finish().await?;
        result
    }
    fn validate_images(&self, images: &PreparedImages) -> Result<()> {
        let c = &self.config;
        let plan = images.plan();
        vision::check_patch_geometry(plan, c.patch_size, c.pooling_kernel_size)?;
        ensure!(
            plan.images
                .iter()
                .all(|g| g.patch_grid.iter().all(|&v| v <= c.position_embedding_size)),
            "Gemma image exceeds learned position table"
        );
        vision::tensor(&images.pixel_values, DType::F32, plan.pixel_shape(), &self.device)
    }
    async fn encode_inner(
        &self,
        images: &PreparedImages,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Vec<Tensor>> {
        let c = &self.config;
        let mut output = Vec::with_capacity(images.plan.images.len());
        for (index, image) in images.plan.images.iter().enumerate() {
            let prefix = format!("image.{index}.");
            let mut trace = |name: &str, value: &Tensor| observe(&format!("{prefix}{name}"), value);
            // Only real raster rows enter attention. This is equivalent to the
            // upstream padding-key mask and avoids computing discarded queries.
            let pixels = images
                .pixel_values
                .narrow(0, index, 1)?
                .squeeze(0)?
                .narrow(0, 0, image.patch_rows)?
                .sub_scalar(0.5f32)
                .await?
                .mul_scalar(2f32)
                .await?
                .to_dtype(DType::BF16)
                .await?;
            let mut hidden = self.patch.forward_single(&pixels).await?;
            trace("patch", &hidden);
            let (positions, cos, sin) = self.positions(image.patch_grid).await?;
            trace("position", &positions);
            trace("cos", &cos);
            trace("sin", &sin);
            hidden = hidden.add(&positions).await?;
            trace("embedding", &hidden);
            for (block_index, block) in self.blocks.iter().enumerate() {
                hidden = block
                    .forward(
                        &hidden,
                        &cos,
                        &sin,
                        &c.block,
                        image.patch_rows < images.pixel_values.layout().dim(1),
                        &mut |name, value| trace(&format!("block.{block_index}.{name}"), value),
                    )
                    .await?;
            }
            hidden = self.pool(&hidden, image.patch_grid).await?;
            trace("pool", &hidden);
            if let Some([bias, scale]) = &self.standardization {
                let bias = bias.acquire().await?;
                let scale = scale.acquire().await?;
                hidden = hidden
                    .sub(&bias.to_dtype(DType::F32).await?)
                    .await?
                    .mul(&scale.to_dtype(DType::F32).await?)
                    .await?;
                scale.finish().await?;
                bias.finish().await?;
            }
            hidden = hidden.to_dtype(DType::BF16).await?;
            trace("tower", &hidden);
            hidden = super::norm(&hidden, None, c.block.rms_norm_eps).await?;
            trace("projector.norm", &hidden);
            hidden = self.projection.forward_single(&hidden).await?;
            trace("features", &hidden);
            output.push(hidden);
        }
        Ok(output)
    }
    async fn positions(&self, [height, width]: [usize; 2]) -> Result<(Tensor, Tensor, Tensor)> {
        let count = product(&[height, width])?;
        let coordinates = (0..count)
            .map(|i| [(i % width) as f32, (i / width) as f32])
            .collect::<Vec<_>>();
        let x = (0..count).map(|i| (i % width) as i64).collect::<Vec<_>>();
        let y = (0..count).map(|i| (i / width) as i64).collect::<Vec<_>>();
        let x = Tensor::from_slice_on(&x, &[count], &self.device).await?;
        let y = Tensor::from_slice_on(&y, &[count], &self.device).await?;
        let table = self.position.acquire().await?;
        let position = table
            .narrow(0, 0, 1)?
            .squeeze(0)?
            .index_select(&x, 0)
            .await?
            .add(&table.narrow(0, 1, 1)?.squeeze(0)?.index_select(&y, 0).await?)
            .await?;
        table.finish().await?;
        let angles = vision::angles(&coordinates, &self.frequencies.inverse, &self.device).await?;
        let x = angles.narrow(1, 0, 1)?.squeeze(1)?;
        let y = angles.narrow(1, 1, 1)?.squeeze(1)?;
        let angles = shape::cat(&[&x, &x, &y, &y], 1).await?;
        Ok((
            position,
            angles.cos().await?.to_dtype(DType::BF16).await?,
            angles.sin().await?.to_dtype(DType::BF16).await?,
        ))
    }
    async fn pool(&self, input: &Tensor, [height, width]: [usize; 2]) -> Result<Tensor> {
        let c = &self.config;
        let k = c.pooling_kernel_size;
        let count = height * width / (k * k);
        let mut indices = Vec::with_capacity(height * width);
        for y in 0..height / k {
            for x in 0..width / k {
                for dy in 0..k {
                    for dx in 0..k {
                        indices.push(((y * k + dy) * width + x * k + dx) as i64);
                    }
                }
            }
        }
        let ids = Tensor::from_slice_on(&indices, &[indices.len()], &self.device).await?;
        let grouped = input
            .index_select(&ids, 0)
            .await?
            .to_dtype(DType::F32)
            .await?
            .reshape(&[count, k * k, c.block.hidden_size])?;
        let weights = Tensor::from_slice_on(&vec![1f32 / (k * k) as f32; k * k], &[1, k * k], &self.device).await?;
        // A small F32 contraction per cell keeps the multiply-before-sum rule
        // without materializing a soft_tokens × padded_patches one-hot matrix.
        weights
            .matmul(&grouped, None)
            .await?
            .squeeze(1)?
            .to_dtype(DType::BF16)
            .await?
            .to_dtype(DType::F32)
            .await?
            .mul_scalar((c.block.hidden_size as f32).sqrt())
            .await
    }
}
const BOUNDS: [&str; 4] = ["input_min", "input_max", "output_min", "output_max"];
struct Clipped {
    linear: Linear,
    bounds: Option<[Weight; 4]>,
}
async fn clip(input: &Tensor, min: &Weight, max: &Weight) -> Result<Tensor> {
    let min = min.acquire().await?;
    let max = max.acquire().await?;
    let result = input
        .clamp(&min.to_dtype(input.dtype()).await?, &max.to_dtype(input.dtype()).await?)
        .await;
    max.finish().await?;
    min.finish().await?;
    result
}
impl Clipped {
    async fn load(
        input: usize,
        output: usize,
        clipped: bool,
        v: VarBuilder,
        constants: &BTreeMap<String, DType>,
    ) -> Result<Self> {
        v.with_group("clipped_linear", async |v| {
            let linear = vision::linear(input, output, false, v.pp("linear")).await?;
            let bounds = if clipped {
                let mut bounds = Vec::with_capacity(4);
                for name in BOUNDS {
                    let dtype = *constants
                        .get(&format!("{}.{name}", v.prefix()))
                        .context("missing clipping dtype")?;
                    bounds.push(vision::constant(&[], name, dtype, &v).await?);
                }
                Some(bounds.try_into().map_err(|_| anyhow::anyhow!("clipping bound count"))?)
            } else {
                None
            };
            Ok(Self { linear, bounds })
        })
        .await
    }
    async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let Some([input_min, input_max, output_min, output_max]) = &self.bounds else {
            return self.linear.forward_single(input).await;
        };
        let input = clip(input, input_min, input_max).await?;
        clip(&self.linear.forward_single(&input).await?, output_min, output_max).await
    }
}
async fn norm(width: usize, eps: f32, v: VarBuilder) -> Result<Norm> {
    let norm = Norm::load(
        super::RmsConfig {
            hidden_size: width,
            rms_norm_eps: eps,
        },
        v,
    )
    .await?;
    ensure!(
        norm.weight.quantization().is_none(),
        "Gemma vision norms must remain dense"
    );
    Ok(norm)
}
struct Block {
    input_norm: Norm,
    post_attention_norm: Norm,
    pre_mlp_norm: Norm,
    post_mlp_norm: Norm,
    query_norm: Norm,
    key_norm: Norm,
    query: Clipped,
    key: Clipped,
    value: Clipped,
    output: Clipped,
    gate: Clipped,
    up: Clipped,
    down: Clipped,
}
impl Block {
    async fn load(v: VarBuilder, c: &BlockConfig, constants: &BTreeMap<String, DType>) -> Result<Self> {
        v.with_group("vision_block", async |v| {
            let a = v.pp("self_attn");
            let m = v.pp("mlp");
            let q = product(&[c.num_attention_heads, c.head_dim])?;
            let kv = product(&[c.num_key_value_heads, c.head_dim])?;
            Ok(Self {
                input_norm: norm(c.hidden_size, c.rms_norm_eps, v.pp("input_layernorm")).await?,
                post_attention_norm: norm(c.hidden_size, c.rms_norm_eps, v.pp("post_attention_layernorm")).await?,
                pre_mlp_norm: norm(c.hidden_size, c.rms_norm_eps, v.pp("pre_feedforward_layernorm")).await?,
                post_mlp_norm: norm(c.hidden_size, c.rms_norm_eps, v.pp("post_feedforward_layernorm")).await?,
                query_norm: norm(c.head_dim, c.rms_norm_eps, a.pp("q_norm")).await?,
                key_norm: norm(c.head_dim, c.rms_norm_eps, a.pp("k_norm")).await?,
                query: Clipped::load(c.hidden_size, q, c.use_clipped_linears, a.pp("q_proj"), constants).await?,
                key: Clipped::load(c.hidden_size, kv, c.use_clipped_linears, a.pp("k_proj"), constants).await?,
                value: Clipped::load(c.hidden_size, kv, c.use_clipped_linears, a.pp("v_proj"), constants).await?,
                output: Clipped::load(q, c.hidden_size, c.use_clipped_linears, a.pp("o_proj"), constants).await?,
                gate: Clipped::load(
                    c.hidden_size,
                    c.intermediate_size,
                    c.use_clipped_linears,
                    m.pp("gate_proj"),
                    constants,
                )
                .await?,
                up: Clipped::load(
                    c.hidden_size,
                    c.intermediate_size,
                    c.use_clipped_linears,
                    m.pp("up_proj"),
                    constants,
                )
                .await?,
                down: Clipped::load(
                    c.intermediate_size,
                    c.hidden_size,
                    c.use_clipped_linears,
                    m.pp("down_proj"),
                    constants,
                )
                .await?,
            })
        })
        .await
    }
    async fn forward(
        &self,
        input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        c: &BlockConfig,
        padding_mask: bool,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let count = input.layout().dim(0);
        let norm = self.input_norm.forward(input).await?;
        observe("norm1", &norm);
        let q = self.query.forward(&norm).await?;
        let k = self.key.forward(&norm).await?;
        let v = self.value.forward(&norm).await?;
        observe("q_proj", &q);
        observe("k_proj", &k);
        observe("v_proj", &v);
        let q = self
            .query_norm
            .forward(&q.reshape(&[count, c.num_attention_heads, c.head_dim])?)
            .await?;
        let k = self
            .key_norm
            .forward(&k.reshape(&[count, c.num_key_value_heads, c.head_dim])?)
            .await?;
        let v = super::norm(
            &v.reshape(&[count, c.num_key_value_heads, c.head_dim])?,
            None,
            c.rms_norm_eps,
        )
        .await?;
        observe("q_norm", &q);
        observe("k_norm", &k);
        observe("v_norm", &v);
        let q = rotate(&q, cos, sin).await?;
        let k = rotate(&k, cos, sin).await?;
        observe("query", &q);
        observe("key", &k);
        let attention = if padding_mask && q.requires_grad() {
            clumsy_nn::sdpa_masked_noncausal(&q, &k, &v, 1.).await?
        } else {
            clumsy_nn::sdpa_noncausal(&q, &k, &v, 1.).await?
        }
        .reshape(&[count, c.num_attention_heads * c.head_dim])?;
        observe("attention_raw", &attention);
        let attention = self.output.forward(&attention).await?;
        observe("attention", &attention);
        let hidden = input.add(&self.post_attention_norm.forward(&attention).await?).await?;
        observe("residual", &hidden);
        let norm = self.pre_mlp_norm.forward(&hidden).await?;
        observe("norm2", &norm);
        let gate = self.gate.forward(&norm).await?;
        let up = self.up.forward(&norm).await?;
        observe("gate", &gate);
        observe("up", &up);
        let gate = c.hidden_activation.forward_single(&gate).await?;
        let mlp = self.down.forward(&gate.mul(&up).await?).await?;
        observe("mlp", &mlp);
        let hidden = hidden.add(&self.post_mlp_norm.forward(&mlp).await?).await?;
        observe("output", &hidden);
        Ok(hidden)
    }
}
async fn rotate(input: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = input.layout().dim(2) / 2;
    let mut parts = Vec::with_capacity(2);
    for axis in 0..2 {
        let x = input.narrow(2, axis * half, half)?;
        let cos = cos.narrow(1, axis * half, half)?.unsqueeze(1)?;
        let sin = sin.narrow(1, axis * half, half)?.unsqueeze(1)?;
        parts.push(
            x.mul(&cos)
                .await?
                .add(&vision::rotate_half(&x).await?.mul(&sin).await?)
                .await?,
        );
    }
    shape::cat(&parts.iter().collect::<Vec<_>>(), 2).await
}
