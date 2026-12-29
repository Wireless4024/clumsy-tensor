//! Shared Qwen still-image tower geometry and execution. Each family admits its own checkpoint.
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
// Changes: checked resident weight groups, native shared operations, per-image
// full attention and explicit projected-feature outputs; a private shared
// DeepStack path serves Qwen3-VL while Qwen3.5 remains final-projection-only.
use super::qwen3_5::image::{
    ImageProcessor,
    PreparedImages,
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
    LayerNorm,
    Linear,
    Module,
    Placement,
    Result,
    Tensor,
    VarBuilder,
    Weight,
    linear_b,
};
use clumsy_tensor::operation::shape;
use serde::{
    Deserialize,
    Serialize,
};

/// Dimensions used by each full-attention vision block. The patch projection
/// and both mergers use this same hidden width; the checkpoint encodes it once.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct BlockConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub hidden_act: clumsy_nn::Activation,
}
impl Default for BlockConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            hidden_act: clumsy_nn::Activation::GeluTanh,
        }
    }
}

/// Both final and DeepStack projections merge a square group of patch rows.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct MergerConfig {
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
}
impl Default for MergerConfig {
    fn default() -> Self {
        Self {
            spatial_merge_size: 2,
            out_hidden_size: 3584,
        }
    }
}
impl MergerConfig {
    fn merged_width(&self, hidden: usize) -> Result<usize> {
        product(&[hidden, self.spatial_merge_size, self.spatial_merge_size])
    }
}

const DEFAULT_THETA: f32 = 10_000.;
pub(crate) const ROPE: RopeClass = vision::axial_class(DEFAULT_THETA);

/// Shared architecture fields, serialized as peers in HF `vision_config`.
/// The model family decides whether it can use DeepStack; the tower checks
/// the selected block indices when it is built.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Geometry {
    #[serde(flatten)]
    pub block: BlockConfig,
    #[serde(flatten)]
    pub merger: MergerConfig,
    pub depth: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub num_position_embeddings: usize,
    #[serde(rename = "rope_parameters")]
    pub rope: Rope,
    /// Tower blocks whose outputs feed a DeepStack merger, ascending. When
    /// `vision_config` omits the key, the family parser supplies its default;
    /// `Default` holds none.
    pub deepstack_visual_indexes: Box<[usize]>,
}
impl Default for Geometry {
    fn default() -> Self {
        Self {
            block: BlockConfig::default(),
            merger: MergerConfig::default(),
            depth: 27,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            num_position_embeddings: 2304,
            rope: vision::axial_rule(DEFAULT_THETA),
            deepstack_visual_indexes: Box::default(),
        }
    }
}
impl Geometry {
    /// Parse a composite config's `vision_config`. A missing `model_type` or
    /// `deepstack_visual_indexes` takes the family default.
    pub(crate) fn metadata(
        json: &serde_json::Value,
        default_family: &str,
        default_deepstack: &[usize],
    ) -> Result<(Box<str>, Self)> {
        let mut vision = json.get("vision_config").context("missing Qwen vision_config")?.clone();
        let object = vision.as_object_mut().context("expected a Qwen vision_config object")?;
        rotary::standardize(object, &ROPE)?;
        let family = match object.get("model_type") {
            Some(value) => serde_json::from_value(value.clone())?,
            None => default_family.into(),
        };
        if !object.contains_key("deepstack_visual_indexes") {
            object.insert(
                "deepstack_visual_indexes".into(),
                serde_json::to_value(default_deepstack)?,
            );
        }
        Ok((family, serde_json::from_value(vision)?))
    }
    pub(crate) fn supports(&self) -> Result<()> {
        ensure!(self.in_channels == 3, "expected three Qwen vision input channels");
        ROPE.runs(self.rope.rope_type)
    }
    pub(crate) fn validate_processor(&self, processor: &ImageProcessor) -> Result<()> {
        processor.validate()?;
        ensure!(
            processor.patch_size == self.patch_size
                && processor.temporal_patch_size == self.temporal_patch_size
                && processor.merge_size == self.merger.spatial_merge_size,
            "Qwen processor/vision geometry mismatch"
        );
        Ok(())
    }
}

pub(crate) struct Tower {
    frequencies: Frequencies,
    device: Device,
    placement: Placement,
    patch_weight: Weight,
    patch_bias: Weight,
    position: Weight,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack_mergers: Box<[Merger]>,
}
impl Tower {
    pub(crate) async fn declare(config: &Geometry, placement: Placement, device: Device) -> Result<Self> {
        let variables = placement.builder(DType::BF16)?.pp("model.visual");
        let h = config.block.hidden_size;
        let (patch_weight, patch_bias, position) = variables
            .with_group("patch_embed", async |v| {
                Ok((
                    vision::weight(
                        &[h, 3, config.temporal_patch_size, config.patch_size, config.patch_size],
                        "patch_embed.proj.weight",
                        &v,
                    )
                    .await?,
                    vision::weight(&[h], "patch_embed.proj.bias", &v).await?,
                    vision::weight(&[config.num_position_embeddings, h], "pos_embed.weight", &v).await?,
                ))
            })
            .await?;
        let side = config.num_position_embeddings.isqrt();
        ensure!(
            side > 0 && side * side == config.num_position_embeddings,
            "Qwen learned position table must be nonempty and square"
        );
        ensure!(
            config.patch_size > 0 && config.temporal_patch_size > 0 && config.merger.spatial_merge_size > 0,
            "Qwen vision patch and merge sizes must be positive"
        );
        let head_dim = h
            .checked_div(config.block.num_heads)
            .context("Qwen vision needs attention heads")?;
        ensure!(
            h.is_multiple_of(config.block.num_heads) && head_dim.is_multiple_of(4),
            "Qwen vision heads must divide the hidden width and contain whole axial pairs"
        );
        let frequencies = Frequencies::from_config(&ROPE, &config.rope, head_dim)?;
        let mut blocks = Vec::new();
        for index in 0..config.depth {
            blocks.push(Block::load(variables.pp(format!("blocks.{index}")), &config.block).await?);
        }
        ensure!(
            config.deepstack_visual_indexes.iter().all(|&i| i < blocks.len())
                && config.deepstack_visual_indexes.windows(2).all(|pair| pair[0] < pair[1]),
            "vision DeepStack indexes must be ordered, unique and within the tower"
        );
        let merger = Merger::load(&variables, config, MergerKind::Final).await?;
        let mut deepstack_mergers = Vec::with_capacity(config.deepstack_visual_indexes.len());
        for index in 0..config.deepstack_visual_indexes.len() {
            deepstack_mergers.push(Merger::load(&variables, config, MergerKind::DeepStack(index)).await?);
        }
        Ok(Self {
            frequencies,
            device,
            placement,
            patch_weight,
            patch_bias,
            position,
            blocks,
            merger,
            deepstack_mergers: deepstack_mergers.into_boxed_slice(),
        })
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    pub(crate) async fn encode_features_observed(
        &self,
        c: &Geometry,
        images: &PreparedImages,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Vec<VisionOutput>> {
        self.validate_images(c, images)?;
        vision::execute(
            &self.placement,
            &self.device,
            self.encode_inner(c, images, &mut observe),
        )
        .await
    }
    fn validate_images(&self, c: &Geometry, images: &PreparedImages) -> Result<()> {
        let plan = images.plan();
        vision::check_patch_geometry(plan, c.patch_size, c.merger.spatial_merge_size)?;
        let width = product(&[3, c.temporal_patch_size, c.patch_size, c.patch_size])?;
        ensure!(plan.pixel_shape[1] == width, "Qwen processor patch width mismatch");
        vision::tensor(&images.pixel_values, DType::F32, plan.pixel_shape(), &self.device)
    }
    async fn encode_inner(
        &self,
        c: &Geometry,
        images: &PreparedImages,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Vec<VisionOutput>> {
        let mut output = Vec::with_capacity(images.plan.images.len());
        let mut offset = 0;
        for (index, image) in images.plan.images.iter().enumerate() {
            let prefix = format!("image.{index}.");
            let mut trace = |name: &str, value: &Tensor| observe(&format!("{prefix}{name}"), value);
            let pixels = images
                .pixel_values
                .narrow(0, offset, image.patch_rows)?
                .to_dtype(DType::BF16)
                .await?;
            offset += image.patch_rows;
            let patch = self.patch_weight.acquire().await?;
            let bias = self.patch_bias.acquire().await?;
            // One Conv3d window per packed patch. Keep the checkpoint's five
            // dimensions; flatten only this execution view. CUDA Conv3d rounds
            // its BF16 contraction before its separate bias addition.
            let mut hidden = pixels
                .matmul(
                    &patch
                        .reshape(&[c.block.hidden_size, pixels.layout().dim(1)])?
                        .permute(&[1, 0])?,
                    None,
                )
                .await?
                .add(&bias)
                .await?;
            bias.finish().await?;
            patch.finish().await?;
            trace("patch", &hidden);
            let (position, cos, sin) = self.positions(c, image.patch_grid).await?;
            trace("position", &position);
            trace("cos", &cos);
            trace("sin", &sin);
            hidden = hidden.add(&position).await?;
            trace("embedding", &hidden);
            let mut deepstack = Vec::with_capacity(self.deepstack_mergers.len());
            for (block_index, block) in self.blocks.iter().enumerate() {
                hidden = block
                    .forward(&hidden, &cos, &sin, &c.block, &mut |name, value| {
                        trace(&format!("block.{block_index}.{name}"), value)
                    })
                    .await?;
                if let Some(index) = c
                    .deepstack_visual_indexes
                    .iter()
                    .position(|&layer| layer == block_index)
                {
                    deepstack.push(
                        self.deepstack_mergers[index]
                            .forward(hidden.clone(), image.visual_rows, &mut trace)
                            .await?,
                    );
                }
            }
            output.push(VisionOutput {
                hidden_states: self.merger.forward(hidden, image.visual_rows, &mut trace).await?,
                deepstack,
                grid_thw: [1, image.patch_grid[0], image.patch_grid[1]],
            });
        }
        Ok(output)
    }
    async fn positions(&self, c: &Geometry, [height, width]: [usize; 2]) -> Result<(Tensor, Tensor, Tensor)> {
        let merge = c.merger.spatial_merge_size;
        let side = c.num_position_embeddings.isqrt();
        let count = product(&[height, width])?;
        let mut coordinates = Vec::with_capacity(count);
        let mut indices = Vec::with_capacity(product(&[count, 4])?);
        let mut weights = Vec::with_capacity(indices.capacity());
        for block_y in 0..height / merge {
            for block_x in 0..width / merge {
                for inner_y in 0..merge {
                    for inner_x in 0..merge {
                        let y = block_y * merge + inner_y;
                        let x = block_x * merge + inner_x;
                        coordinates.push([y as f32, x as f32]);
                        let fy = y as f32 * (side - 1) as f32 / (height - 1).max(1) as f32;
                        let fx = x as f32 * (side - 1) as f32 / (width - 1).max(1) as f32;
                        let y0 = fy.floor() as usize;
                        let x0 = fx.floor() as usize;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                indices.push(i64::try_from((y0 + dy).min(side - 1) * side + (x0 + dx).min(side - 1))?);
                                weights.push(
                                    (1. - (fy - fy.floor() - dy as f32).abs()).max(0.)
                                        * (1. - (fx - fx.floor() - dx as f32).abs()).max(0.),
                                );
                            }
                        }
                    }
                }
            }
        }
        let ids = Tensor::from_slice_on(&indices, &[indices.len()], &self.device).await?;
        let coefficients = Tensor::from_slice_on(&weights, &[count, 4, 1], &self.device).await?;
        let table = self.position.acquire().await?;
        let position = table
            .index_select(&ids, 0)
            .await?
            .reshape(&[count, 4, c.block.hidden_size])?
            .to_dtype(DType::F32)
            .await?
            .mul(&coefficients)
            .await?
            .sum(1, false)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        table.finish().await?;
        let angles = vision::angles(&coordinates, &self.frequencies.inverse, &self.device)
            .await?
            .reshape(&[count, c.block.hidden_size / c.block.num_heads / 2])?;
        let cos = angles.cos().await?;
        let sin = angles.sin().await?;
        Ok((
            position,
            shape::cat(&[&cos, &cos], 1).await?,
            shape::cat(&[&sin, &sin], 1).await?,
        ))
    }
}
pub(crate) struct VisionOutput {
    pub hidden_states: Tensor,
    pub deepstack: Vec<Tensor>,
    pub grid_thw: [usize; 3],
}

enum MergerKind {
    Final,
    DeepStack(usize),
}

struct Merger {
    kind: MergerKind,
    width: usize,
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}
impl Merger {
    async fn load(variables: &VarBuilder, c: &Geometry, kind: MergerKind) -> Result<Self> {
        let width = c.merger.merged_width(c.block.hidden_size)?;
        let (variables, group, norm_width) = match kind {
            MergerKind::Final => (variables.pp("merger"), "merger", c.block.hidden_size),
            MergerKind::DeepStack(index) => (
                variables.pp(format!("deepstack_merger_list.{index}")),
                "deepstack_merger",
                width,
            ),
        };
        variables
            .with_group(group, async |v| {
                Ok(Self {
                    kind,
                    width,
                    norm: clumsy_nn::layer_norm(norm_width, 1e-6, v.pp("norm")).await?,
                    fc1: linear_b(width, width, true, v.pp("linear_fc1"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                    fc2: linear_b(width, c.merger.out_hidden_size, true, v.pp("linear_fc2"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                })
            })
            .await
    }
    async fn forward(
        &self,
        mut hidden: Tensor,
        rows: usize,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        // Only the final merger normalizes individual patches. DeepStack normalizes
        // a whole spatial group. The observer sees the native normalization shape.
        let shape = [rows, self.width];
        let mut trace = |final_name: &str, layer: &str, value: &Tensor| match self.kind {
            MergerKind::Final => observe(final_name, value),
            MergerKind::DeepStack(index) => observe(&format!("deepstack.{index}.{layer}"), value),
        };
        if matches!(self.kind, MergerKind::DeepStack(_)) {
            hidden = hidden.reshape(&shape)?;
        }
        hidden = self.norm.forward_single(&hidden).await?;
        trace("merger.norm", "norm", &hidden);
        if matches!(self.kind, MergerKind::Final) {
            hidden = hidden.reshape(&shape)?;
        }
        hidden = self.fc1.forward_single(&hidden).await?;
        trace("merger.fc1", "fc1", &hidden);
        hidden = hidden.gelu_erf().await?;
        trace("merger.activation", "activation", &hidden);
        hidden = self.fc2.forward_single(&hidden).await?;
        trace("features", "features", &hidden);
        Ok(hidden)
    }
}

#[cfg(test)]
#[clumsy_compute_macros::test]
async fn merger_normalizes_patches_or_spatial_groups_before_projection() -> Result<()> {
    let mut config = Geometry::default();
    config.block.hidden_size = 2;
    config.merger.out_hidden_size = 3;
    let variables = VarBuilder::from_store(clumsy_nn::VarStore::new(), DType::BF16, Device::Cpu);
    let patches = Tensor::from_slice(&[0f32, 0., 0., 0., 2., 2., 2., 2.], &[4, 2])?
        .to_dtype(DType::BF16)
        .await?;
    for (kind, prefix, shape, expected) in [
        (MergerKind::Final, "merger.norm", [4, 2], [0.; 8]),
        (
            MergerKind::DeepStack(1),
            "deepstack.1.norm",
            [1, 8],
            [-1., -1., -1., -1., 1., 1., 1., 1.],
        ),
    ] {
        let merger = Merger::load(&variables, &config, kind).await?;
        let mut normalized = None;
        let output = merger
            .forward(patches.clone(), 1, &mut |name, value| {
                if name == prefix {
                    normalized = Some(value.clone());
                }
            })
            .await?;
        let normalized = normalized.context("missing normalization trace")?;
        assert_eq!(normalized.shape(), shape);
        assert_eq!(normalized.to_dtype(DType::F32).await?.as_slice::<f32>()?, expected);
        assert_eq!(output.shape(), [1, 3]);
    }
    Ok(())
}

struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    projection: Linear,
    fc1: Linear,
    fc2: Linear,
}
impl Block {
    async fn load(variables: VarBuilder, c: &BlockConfig) -> Result<Self> {
        variables
            .with_group("vision_block", async |v| {
                Ok(Self {
                    norm1: clumsy_nn::layer_norm(c.hidden_size, 1e-6, v.pp("norm1")).await?,
                    norm2: clumsy_nn::layer_norm(c.hidden_size, 1e-6, v.pp("norm2")).await?,
                    qkv: linear_b(c.hidden_size, product(&[3, c.hidden_size])?, true, v.pp("attn.qkv"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                    projection: linear_b(c.hidden_size, c.hidden_size, true, v.pp("attn.proj"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                    fc1: linear_b(c.hidden_size, c.intermediate_size, true, v.pp("mlp.linear_fc1"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                    fc2: linear_b(c.intermediate_size, c.hidden_size, true, v.pp("mlp.linear_fc2"))
                        .await?
                        .with_bf16_bias_before_rounding(),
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
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let norm = self.norm1.forward_single(input).await?;
        observe("norm1", &norm);
        let qkv = self.qkv.forward_single(&norm).await?;
        observe("qkv", &qkv);
        let count = input.layout().dim(0);
        let dim = c.hidden_size / c.num_heads;
        let qkv = qkv.reshape(&[count, 3, c.num_heads, dim])?;
        let q = qkv.narrow(1, 0, 1)?.squeeze(1)?;
        let k = qkv.narrow(1, 1, 1)?.squeeze(1)?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?;
        let rotate = async |x: &Tensor| -> Result<Tensor> {
            let x = x.to_dtype(DType::F32).await?;
            x.mul(&cos.unsqueeze(1)?)
                .await?
                .add(&vision::rotate_half(&x).await?.mul(&sin.unsqueeze(1)?).await?)
                .await?
                .to_dtype(DType::BF16)
                .await
        };
        let q = rotate(&q).await?;
        let k = rotate(&k).await?;
        observe("query", &q);
        observe("key", &k);
        let attention = clumsy_nn::sdpa_noncausal(&q, &k, &v, 1. / (dim as f32).sqrt())
            .await?
            .reshape(&[count, c.hidden_size])?;
        observe("attention_raw", &attention);
        let attention = self.projection.forward_single(&attention).await?;
        observe("attention", &attention);
        let hidden = input.add(&attention).await?;
        let norm = self.norm2.forward_single(&hidden).await?;
        observe("norm2", &norm);
        let mlp = self.fc1.forward_single(&norm).await?;
        observe("fc1", &mlp);
        let mlp = c.hidden_act.forward_single(&mlp).await?;
        observe("activation", &mlp);
        let mlp = self.fc2.forward_single(&mlp).await?;
        observe("mlp", &mlp);
        let hidden = hidden.add(&mlp).await?;
        observe("output", &hidden);
        Ok(hidden)
    }
}
