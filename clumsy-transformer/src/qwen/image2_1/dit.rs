//! Resident Qwen-Image 2.1 velocity prediction with ordered reference images.
//!
//! One call consumes unpadded conditioning, one BF16 target latent grid and a
//! normalized timestep. References occupy their original ordered VLM image
//! slots. Text remains causal; each image block is internally bidirectional.
//! A request can retain its immutable text/reference K/V for target-only calls.
// Adapted from Hugging Face Diffusers d9586a3dc62cce5091bdb7cff981d725f4a6dfe5.
// Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust NN composition, explicit resident ownership, ordered optional
// reference images, adjacent-pair real RoPE, owned target-only velocity, and
// request-local bounded prefix caching using existing SDPA operators.
use super::source::ComponentSource;
use crate::weights::Bf16Linear;
use crate::weights::Bf16RmsNorm;
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::ops::{
    Gelu,
    GeluVariant,
};
use clumsy_nn::{
    BF16,
    DType,
    Device,
    Linear,
    LoadMode,
    Module,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    VarBuilder,
    Weight,
    linear_b,
    normalization,
};
use clumsy_tensor::operation::{
    creation,
    shape,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::collections::BTreeMap;
use std::path::Path;

mod cache;
mod lora;
mod reference;
pub use cache::PrefixCache;
use cache::{
    PrefixInput,
    PrefixKv,
};
pub use lora::LoraAdapter;
use reference::{
    PrefixLayout,
    Segment,
};
pub use reference::{
    ReferenceImage,
    ReferenceShape,
};

/// The same single-owner weight/loading policy as the text-conditioning component.
/// Execution activations and input/output tensors are outside these loading limits.
pub use crate::qwen::qwen3_vl::LoadOptions;

/// The original Image 2.1 topology. This component supports patch size one and
/// causal conditioning, with BF16 activations and optional encoded projections.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Config {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    pub patch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub attention_head_dim: usize,
    pub num_attention_heads: usize,
    pub context_in_dim: usize,
    pub mlp_ratio: usize,
    pub axes_dims_rope: [usize; 3],
    pub eps: f64,
    pub causal_condition: bool,
}

#[derive(Clone, Copy)]
struct BlockConfig {
    width: usize,
    intermediate: usize,
    heads: usize,
    head_dim: usize,
    eps: f64,
}

impl Config {
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        ensure!(json.is_object(), "Image 2.1 transformer config must be an object");
        if json.get("out_channels").is_none_or(serde_json::Value::is_null) {
            json["out_channels"] = json["in_channels"].clone();
        }
        Ok(serde_json::from_value(json)?)
    }
    pub fn hidden_size(&self) -> Result<usize> {
        extent(&[self.num_attention_heads, self.attention_head_dim])
    }
    fn block(&self) -> Result<BlockConfig> {
        let width = self.hidden_size()?;
        Ok(BlockConfig {
            width,
            intermediate: extent(&[width, self.mlp_ratio])?,
            heads: self.num_attention_heads,
            head_dim: self.attention_head_dim,
            eps: self.eps,
        })
    }
    pub(super) fn supports(&self) -> Result<()> {
        ensure!(
            self.class_name == "QwenImage21Transformer2DModel",
            "expected QwenImage21Transformer2DModel"
        );
        ensure!(
            self.patch_size == 1 && self.causal_condition,
            "Image 2.1 requires patch_size=1 and causal_condition=true"
        );
        Ok(())
    }
}
fn extent(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &v| n.checked_mul(v))
        .filter(|&n| n <= isize::MAX as usize)
        .context("Image 2.1 tensor extent overflow")
}

struct Inputs {
    image: Linear,
    text_norm: Weight,
    text_in: Linear,
    text_out: Linear,
    time_in: Linear,
    time_out: Linear,
    modulation: Linear,
    final_scale: Bf16Linear,
    output: Linear,
}
impl Inputs {
    async fn load(v: VarBuilder, c: &Config, final_dtype: DType) -> Result<Self> {
        v.with_group("input_output", async |v| {
            let d = c.hidden_size()?;
            let text_norm = v
                .pp("txt_in.text_norm")
                .get_weight(&[c.context_in_dim], "weight")
                .await?;
            ensure!(
                text_norm.quantization().is_none(),
                "Image 2.1 text normalization must remain dense"
            );
            crate::weights::rms_epsilon(c.eps)?;
            Ok(Self {
                image: linear_b(c.in_channels, d, false, v.pp("img_in")).await?,
                text_norm,
                text_in: linear_b(c.context_in_dim, d, false, v.pp("txt_in.in_layer")).await?,
                text_out: linear_b(d, d, false, v.pp("txt_in.out_layer")).await?,
                time_in: linear_b(256, d, false, v.pp("time_text_embed.timestep_embedder.linear_1")).await?,
                time_out: linear_b(d, d, false, v.pp("time_text_embed.timestep_embedder.linear_2")).await?,
                modulation: linear_b(d, extent(&[4, d])?, false, v.pp("modulation.1")).await?,
                final_scale: Bf16Linear::load(d, d, v.pp("norm_out.linear").with_dtype(final_dtype)).await?,
                output: linear_b(d, c.out_channels, false, v.pp("proj_out")).await?,
            })
        })
        .await
    }
}

/// Weights updated by the denoising loss. LoRA and QAT scopes use the same
/// logical Linear names regardless of the storage prefix.
pub enum TrainingWeights {
    Dense,
    Lora(clumsy_nn::LoraConfig),
    /// Whole packed projections of an original GGUF, not slices of a fused tensor.
    #[cfg(feature = "ggml")]
    GgufQat(Box<[Box<str>]>),
}

/// Single-owner DiT with Diffusers tensor names in safetensors, a native archive,
/// or GGUF. No token-generation capability is registered.
pub struct Transformer {
    config: Config,
    device: Device,
    placement: Placement,
    inputs: Inputs,
    blocks: Vec<PlacedBlock>,
    training: Option<clumsy_nn::VarStore>,
    activation_checkpointing: bool,
}
pub(super) async fn component_source(source: ComponentSource<'_>) -> Result<(Config, SourceArchive<'static>)> {
    ensure!(
        source.weights.is_some() || source.config.is_dir(),
        "DiT weight discovery requires a component directory"
    );
    let config = Config::from_json(source.read_config()?)?;
    config.supports()?;
    let path = source.weight_path(&["diffusion_pytorch_model.gguf", "model.gguf"])?;
    let weights = if path.extension().is_some_and(|ext| ext == "gguf") {
        #[cfg(feature = "ggml")]
        {
            clumsy_nn::GgufArchive::open(path.as_ref())
                .await?
                .into_inference_weight_source()?
        }
        #[cfg(not(feature = "ggml"))]
        anyhow::bail!("Image 2.1 GGUF loading requires the ggml feature");
    } else {
        SourceArchive::open(path.as_ref()).await?
    };
    Ok((config, weights))
}

impl Transformer {
    pub async fn load(directory: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(directory, device, LoadOptions::default()).await
    }
    /// Train the selected weights through uncached velocity prediction.
    pub async fn load_for_training(
        directory: impl AsRef<Path>,
        device: Device,
        weights: TrainingWeights,
    ) -> Result<Self> {
        let mut policy = crate::ModelLoadOptions {
            mode: LoadMode::Training,
            ..Default::default()
        };
        match weights {
            TrainingWeights::Dense => {}
            TrainingWeights::Lora(config) => policy.lora = Some(config),
            #[cfg(feature = "ggml")]
            TrainingWeights::GgufQat(scopes) => {
                ensure!(!scopes.is_empty(), "denoiser QAT requires at least one projection");
                policy.weight_qat = scopes;
            }
        }
        let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
        Self::from_archive_admitted(config, source, device, LoadOptions::default(), policy, |_| Ok(())).await
    }
    pub async fn load_with_options(directory: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
        Self::from_archive(config, source, device, options).await
    }
    /// Load resident denoiser weights and apply the adapter as frozen Linear residuals.
    pub async fn load_with_adapter(
        directory: impl AsRef<Path>,
        device: Device,
        options: LoadOptions,
        adapter: &LoraAdapter,
    ) -> Result<Self> {
        let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
        Self::from_archive_admitted(config, source, device, options, adapter.inference().await?, |_| Ok(())).await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(config, source, device, options, Default::default(), |_| Ok(())).await
    }
    pub(super) async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        config.supports()?;
        let block = config.block()?;
        options.phase_memory.validate()?;
        let gguf_layout = source.uses_gguf_layout()?;
        if policy.mode == LoadMode::Training && policy.lora.is_none() && policy.weight_qat.is_empty() {
            ensure!(
                !gguf_layout,
                "denoiser weight training requires dense BF16 weights, not GGUF"
            );
            for (name, tensor) in source.tensors() {
                ensure!(
                    tensor.tensor_dtype()? == DType::BF16,
                    "training weight {name} must be BF16"
                );
            }
        }
        // Comfy GGUF uses a model prefix and concatenates gate then up along
        // the output axis. Bind disjoint physical regions; retain packed blocks.
        let mut bindings = BTreeMap::new();
        let mut fused = Vec::new();
        let mut norm_dtypes = Vec::new();
        let mut final_dtype = DType::BF16;
        if gguf_layout {
            let prefixes: Vec<_> = ["", "model.diffusion_model."]
                .into_iter()
                .filter(|prefix| source.tensors().contains_key(format!("{prefix}img_in.weight").as_str()))
                .collect();
            ensure!(prefixes.len() == 1, "expected exactly one Image 2.1 GGUF prefix");
            let prefix = prefixes[0];
            let state = source.inspect_state()?;
            for name in source.tensors().keys() {
                if let Some(local) = name.strip_prefix(prefix) {
                    bindings.insert(local.to_owned(), name.clone());
                }
            }
            let final_info = state.state_info(&format!("{prefix}norm_out.linear.weight"))?;
            final_dtype = final_info.dtype;
            for i in 0..config.num_layers {
                let mut dtypes = [DType::BF16; 2];
                for (slot, axis) in ["q", "k"].into_iter().enumerate() {
                    let info = state.state_info(&format!("{prefix}transformer_blocks.{i}.attn.norm_{axis}.weight"))?;
                    ensure!(info.encoding.is_none(), "Image 2.1 attention norms must remain dense");
                    dtypes[slot] = info.dtype;
                }
                norm_dtypes.push(dtypes);
                let module = format!("transformer_blocks.{i}.img_mlp");
                let parent = format!("{prefix}{module}.gate_up.weight");
                if source.tensors().contains_key(parent.as_str()) {
                    let info = state.state_info(&parent)?;
                    ensure!(
                        info.shape == [extent(&[2, block.intermediate])?, block.width],
                        "Image 2.1 fused gate/up shape mismatch"
                    );
                    for name in ["gate_layer", "proj"] {
                        ensure!(
                            !source
                                .tensors()
                                .contains_key(format!("{prefix}{module}.{name}.weight").as_str()),
                            "Image 2.1 GGUF mixes fused and separate gate/up weights"
                        );
                        bindings.remove(&format!("{module}.{name}.weight"));
                    }
                    fused.push((module, info.clone()));
                }
            }
        }
        let policy = crate::ModelLoadOptions {
            weight_block_bytes: options.weight_block_bytes,
            phase_memory: options.phase_memory,
            retained_host_bytes: options.retained_host_bytes,
            progress: options.progress,
            ..policy
        };
        let loading = crate::model::ResidentLoading::new(&source, &device, &policy);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new(
                "transformer",
                device.clone(),
                options.weight_budget,
            )],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        placement.configure_qat_projections(&policy.weight_qat, None)?;
        for (module, parent) in fused {
            let hidden = block.intermediate;
            let shape = [hidden, block.width];
            placement.declare_leading_region(&format!("{module}.gate_layer.weight"), &parent, 0..hidden, &shape)?;
            placement.declare_leading_region(&format!("{module}.proj.weight"), &parent, hidden..2 * hidden, &shape)?;
        }
        let v = placement.builder(DType::BF16)?.with_bindings(&bindings)?;
        let inputs = Inputs::load(v.clone(), &config, final_dtype).await?;
        let mut blocks = Vec::new();
        for i in 0..config.num_layers {
            let dtypes = norm_dtypes.get(i).copied().unwrap_or([DType::BF16; 2]);
            blocks.push(PlacedBlock::load(v.pp(format!("transformer_blocks.{i}")), block, dtypes).await?);
        }
        ensure!(
            config.axes_dims_rope.iter().all(|&v| v > 0 && v.is_multiple_of(2))
                && config
                    .axes_dims_rope
                    .iter()
                    .try_fold(0usize, |sum, &v| sum.checked_add(v))
                    == Some(block.head_dim),
            "Image 2.1 rotary axes must be positive even widths covering a head"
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
            inputs,
            blocks,
            training,
            activation_checkpointing: false,
        })
    }
    /// Recompute each transformer block during backward instead of retaining its
    /// activations. Applies to the unobserved velocity calls of a LoRA training
    /// load; the `_observed` calls stay eager. Prefix caches refuse a training
    /// load, so no cached prediction is replayed.
    /// Block boundaries, modulation rows and rotary tables are still retained.
    /// This trades recomputation for activation memory and changes no value.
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
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    /// Resident denoiser weights used by the forward graph and the optimizer.
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("denoiser was not loaded for training")?
            .parameters())
    }
    /// Export the trained denoiser's selected projections as one component-prefixed
    /// inference file. The base weights and optimizer state are not exported.
    pub async fn save_lora(&self, file: impl AsRef<Path>) -> Result<()> {
        let config = self.placement.lora_config().context("no denoiser LoRA configuration")?;
        let factors = clumsy_nn::LoraFactors::from_parameters(&config, &self.parameters()?).await?;
        clumsy_nn::peft::save_component(file, "transformer", &config, &factors).await
    }

    /// Predict BF16 velocity `[out_channels, height, width]` from one latent grid
    /// `[in_channels, height, width]` and unpadded text `[tokens, context_in_dim]`.
    /// The normalized timestep is in `[0,1]`. Height/width are even and at most
    /// 2048; text has 1..8192 rows, matching the upstream rotary table domains.
    /// Inputs must be dense BF16 tensors on this component's device. Uncached
    /// predictions can differentiate target, conditioning and reference inputs
    /// through the frozen transformer, or its own parameters when loaded for training.
    ///
    /// This returns an independent target-only allocation. Loading admission
    /// excludes forward temporaries and input/output allocations.
    pub async fn velocity(&self, latents: &Tensor, conditioning: &Tensor, timestep: f32) -> Result<Tensor> {
        self.velocity_with_references(latents, conditioning, &[], timestep)
            .await
    }
    /// Observe ordinary intermediates. Retaining them extends their allocations'
    /// lifetimes and increases execution memory independently of the loader budget.
    pub async fn velocity_observed(
        &self,
        latents: &Tensor,
        conditioning: &Tensor,
        timestep: f32,
        observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.velocity_with_references_observed(latents, conditioning, &[], timestep, observe)
            .await
    }
    /// Predict target-only velocity from ordered normalized reference grids.
    /// Empty references are the ordinary text-only generation path. Slots are
    /// disjoint ranges in the complete system-trimmed VLM conditioning matrix;
    /// each grid is inserted at its original image-pad slots. Text and reference
    /// rows use t=0; only the target uses `timestep`.
    pub async fn velocity_with_references(
        &self,
        latents: &Tensor,
        conditioning: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
    ) -> Result<Tensor> {
        self.predict(
            latents,
            conditioning,
            references,
            timestep,
            |_, _| {},
            self.activation_checkpointing,
        )
        .await
    }
    /// Observe the ordered text/reference blocks followed by target rows.
    /// Retained observations have independent lifetimes and are outside
    /// prefix-cache payload limits.
    pub async fn velocity_with_references_observed(
        &self,
        latents: &Tensor,
        conditioning: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
        observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.predict(latents, conditioning, references, timestep, observe, false)
            .await
    }
    /// `replay` runs each block as a checkpoint region, which reports no interior values to `observe`.
    async fn predict(
        &self,
        latents: &Tensor,
        conditioning: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
        mut observe: impl FnMut(&str, &Tensor),
        replay: bool,
    ) -> Result<Tensor> {
        let layout = self.validated_layout(latents, conditioning, references, timestep, true)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self
            .forward_inner(
                latents,
                PrefixInput::Full {
                    conditioning,
                    references,
                    layout: &layout,
                    retain: false,
                },
                timestep,
                replay,
                &mut observe,
            )
            .await;
        execution.finish().await?;
        result.map(|(velocity, _)| velocity)
    }
    pub(super) fn validate_inputs_with_references(
        &self,
        latents: &Tensor,
        conditioning: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
    ) -> Result<()> {
        self.validated_layout(latents, conditioning, references, timestep, false)
            .map(|_| ())
    }
    fn validated_layout(
        &self,
        latents: &Tensor,
        text: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
        allow_tracked: bool,
    ) -> Result<PrefixLayout> {
        self.validate_latents(latents, timestep, allow_tracked)?;
        self.validate_tensor(text, allow_tracked)?;
        ensure!(text.layout().rank() == 2, "Image 2.1 expects token-feature text");
        ensure!(
            text.layout().dim(1) == self.config.context_in_dim,
            "Image 2.1 conditioning requires the configured feature width"
        );
        let mut shapes = Vec::with_capacity(references.len());
        for reference in references {
            self.validate_latents(reference.latents, 0., allow_tracked)?;
            shapes.push(ReferenceShape {
                slots: reference.slots.clone(),
                geometry: [reference.latents.layout().dim(1), reference.latents.layout().dim(2)],
            });
        }
        let layout = PrefixLayout::references(text.layout().dim(0), &shapes)?;
        let tokens = extent(&latents.shape()[1..])?
            .checked_add(layout.prefix_rows)
            .context("Image 2.1 sequence overflow")?;
        extent(&[tokens, self.config.hidden_size()?, 4])?;
        Ok(layout)
    }
    fn validate_tensor(&self, input: &Tensor, allow_tracked: bool) -> Result<()> {
        ensure!(
            input.quantization().is_none() && input.dtype() == DType::BF16,
            "Image 2.1 inputs must be dense BF16"
        );
        ensure!(
            input.device().same_device(&self.device.as_ref()),
            "Image 2.1 inputs belong to another device"
        );
        ensure!(
            allow_tracked || !input.requires_grad(),
            "tracked Image 2.1 inputs require an uncached velocity call"
        );
        Ok(())
    }
    fn validate_latents(&self, latents: &Tensor, timestep: f32, allow_tracked: bool) -> Result<()> {
        ensure!(
            timestep.is_finite() && (0. ..=1.).contains(&timestep),
            "Image 2.1 timestep must be in [0,1]"
        );
        self.validate_tensor(latents, allow_tracked)?;
        ensure!(latents.layout().rank() == 3, "Image 2.1 expects a CHW grid");
        let shape = latents.shape();
        ensure!(
            shape[0] == self.config.in_channels
                && shape[1..].iter().all(|&n| n > 0 && n <= 2048 && n.is_multiple_of(2)),
            "Image 2.1 requires matching channels and positive even latent sides at most 2048"
        );
        extent(&[shape[1], shape[2], self.config.hidden_size()?, 4])?;
        Ok(())
    }
    async fn forward_inner(
        &self,
        latents: &Tensor,
        prefix: PrefixInput<'_>,
        timestep: f32,
        replay: bool,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<(Tensor, Vec<PrefixKv>)> {
        let c = &self.config;
        let block_config = c.block()?;
        let d = block_config.width;
        let (layout, conditioning, references, cached, retain) = match prefix {
            PrefixInput::Full {
                conditioning,
                references,
                layout,
                retain,
            } => (layout, Some(conditioning), references, None, retain),
            PrefixInput::Cached { layout, layers } => (layout, None, &[][..], Some(layers), false),
        };
        let active_prefix = if cached.is_some() { 0 } else { layout.prefix_rows };
        let height = latents.layout().dim(1);
        let width = latents.layout().dim(2);
        let image_rows = height * width;
        let packed = pack_latents(latents, c.in_channels).await?;
        let packed = if references.is_empty() {
            packed
        } else {
            let mut parts = Vec::with_capacity(references.len() + 1);
            for reference in references {
                parts.push(pack_latents(reference.latents, c.in_channels).await?);
            }
            parts.push(packed);
            shape::cat(&parts.iter().collect::<Vec<_>>(), 0).await?
        };
        observe("packed_latents", &packed);
        let image = self.inputs.image.forward_single(&packed).await?;
        observe("img_in", &image);
        let mut hidden = if let Some(conditioning) = conditioning {
            let weight = self.inputs.text_norm.acquire().await?;
            let gamma = weight.to_dtype(DType::F32).await?.add_scalar(1f32).await?;
            weight.finish().await?;
            let text = normalization::rms_norm(&conditioning.to_dtype(DType::F32).await?, &gamma, c.eps)
                .await?
                .to_dtype(DType::BF16)
                .await?;
            observe("txt_in.text_norm", &text);
            let text = self.inputs.text_in.forward_single(&text).await?;
            observe("txt_in.in_layer", &text);
            let text = text.apply(Gelu::new(GeluVariant::Tanh)).await?;
            observe("txt_in.act", &text);
            let text = self.inputs.text_out.forward_single(&text).await?;
            observe("txt_in.out_layer", &text);
            if layout.references.is_empty() {
                shape::cat(&[&text, &image], 0).await?
            } else {
                let mut parts = Vec::with_capacity(layout.references.len() * 2 + 2);
                let (mut text_cursor, mut image_cursor) = (0, 0);
                for reference in &layout.references {
                    if reference.slots.start > text_cursor {
                        parts.push(text.narrow(0, text_cursor, reference.slots.start - text_cursor)?);
                    }
                    let reference_rows = reference.rows.len();
                    parts.push(image.narrow(0, image_cursor, reference_rows)?);
                    text_cursor = reference.slots.end;
                    image_cursor += reference_rows;
                }
                let suffix = layout.conditioning_rows - text_cursor;
                if suffix > 0 {
                    parts.push(text.narrow(0, text_cursor, suffix)?);
                }
                parts.push(image.narrow(0, image_cursor, image_rows)?);
                shape::cat(&parts.iter().collect::<Vec<_>>(), 0).await?
            }
        } else {
            image
        };
        observe("joint_input", &hidden);
        let rotary = Rotary::new(c, layout, active_prefix, height, width, &self.device).await?;
        observe("rotary.cos", &rotary.cos);
        observe("rotary.sin", &rotary.sin);
        let sinusoid = time_embedding(timestep, &self.device).await?;
        observe("time_text_embed.time_proj", &sinusoid);
        let temb = self
            .inputs
            .time_in
            .forward_single(&sinusoid.to_dtype(DType::BF16).await?)
            .await?;
        observe("time_text_embed.timestep_embedder.linear_1", &temb);
        let temb = temb.silu().await?;
        observe("time_text_embed.timestep_embedder.act", &temb);
        let temb = self.inputs.time_out.forward_single(&temb).await?;
        observe("time_text_embed.timestep_embedder.linear_2", &temb);
        let activated = temb.silu().await?;
        let modulation = self.inputs.modulation.forward_single(&activated).await?;
        observe("modulation.1", &modulation);
        let modulation = Modulation {
            scale1: modulation.narrow(1, 0, d)?.add_scalar(BF16::ONE).await?,
            gate1: modulation.narrow(1, d, d)?.tanh().await?,
            scale2: modulation.narrow(1, 2 * d, d)?.add_scalar(BF16::ONE).await?,
            gate2: modulation.narrow(1, 3 * d, d)?.tanh().await?,
        };
        let norm = NonAffineNorm {
            one: creation::full(BF16::from_f32(1.), &[d], &self.device).await?,
            zero: creation::full(BF16::from_f32(0.), &[d], &self.device).await?,
            epsilon: c.eps,
        };
        let segments = if cached.is_some() {
            Vec::new()
        } else {
            layout.segments()
        };
        let context = BlockContext {
            prefix: active_prefix,
            segments: &segments,
            modulation: &modulation,
            norm: &norm,
            rotary: &rotary,
            config: block_config,
        };
        let mut retained = Vec::new();
        let replay = replay && cached.is_none() && !retain;
        for (i, block) in self.blocks.iter().enumerate() {
            let (next, prefix) = if replay {
                let next = block
                    .group
                    .execute(std::slice::from_ref(&hidden), false, async |inputs| {
                        block.checkpoint(&inputs[0], &context).await
                    })
                    .await?;
                (next, None)
            } else {
                block
                    .body
                    .forward(
                        &hidden,
                        &context,
                        cached.map(|layers| &layers[i]),
                        retain,
                        &mut |name, value| {
                            observe(&format!("transformer_blocks.{i}.{name}"), value);
                        },
                    )
                    .await?
            };
            hidden = next;
            if let Some(prefix) = prefix {
                retained.push(prefix);
            }
            observe(&format!("transformer_blocks.{i}"), &hidden);
        }
        let scale = self.inputs.final_scale.forward_single(&activated).await?;
        observe("norm_out.linear", &scale);
        let normalized = norm.forward(&hidden).await?;
        observe("norm_out.norm", &normalized);
        let hidden = modulate(&normalized, &scale.add_scalar(BF16::ONE).await?, active_prefix).await?;
        observe("norm_out", &hidden);
        let output = self.inputs.output.forward_single(&hidden).await?;
        observe("proj_out", &output);
        let velocity = output
            .narrow(0, active_prefix, image_rows)?
            .reshape(&[height, width, c.out_channels])?
            .permute(&[2, 0, 1])?
            .copy()
            .await?;
        observe("velocity", &velocity);
        Ok((velocity, retained))
    }
}

async fn pack_latents(latents: &Tensor, channels: usize) -> Result<Tensor> {
    latents
        .permute(&[1, 2, 0])?
        .contiguous()
        .await?
        .reshape(&[latents.layout().dim(1) * latents.layout().dim(2), channels])
}

struct NonAffineNorm {
    one: Tensor,
    zero: Tensor,
    epsilon: f64,
}
impl NonAffineNorm {
    async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        normalization::layer_norm(input, &self.one, &self.zero, self.epsilon).await
    }
}
struct Modulation {
    scale1: Tensor,
    gate1: Tensor,
    scale2: Tensor,
    gate2: Tensor,
}
struct BlockContext<'a> {
    prefix: usize,
    segments: &'a [Segment],
    modulation: &'a Modulation,
    norm: &'a NonAffineNorm,
    rotary: &'a Rotary,
    config: BlockConfig,
}
/// Parameter row zero belongs to the target; row one is the shared t=0 prefix.
async fn modulate(input: &Tensor, rows: &Tensor, prefix_rows: usize) -> Result<Tensor> {
    if prefix_rows == 0 {
        return input.mul(&rows.narrow(0, 0, 1)?).await;
    }
    let prefix = input.narrow(0, 0, prefix_rows)?.mul(&rows.narrow(0, 1, 1)?).await?;
    let target = input
        .narrow(0, prefix_rows, input.layout().dim(0) - prefix_rows)?
        .mul(&rows.narrow(0, 0, 1)?)
        .await?;
    shape::cat(&[&prefix, &target], 0).await
}
struct Block {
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
/// A block with the residency group and builder that block replay rebuilds it from.
struct PlacedBlock {
    group: clumsy_nn::ExecutionGroup,
    variables: VarBuilder,
    norms: [DType; 2],
    body: Block,
}
impl PlacedBlock {
    async fn load(variables: VarBuilder, c: BlockConfig, norms: [DType; 2]) -> Result<Self> {
        variables
            .with_group("transformer_block", async |v| {
                Ok(Self {
                    group: v.execution_group()?.context("missing block group")?,
                    variables: variables.clone(),
                    norms,
                    body: Block::build(&v, c, norms).await?,
                })
            })
            .await
    }
    /// Run the block as an activation-checkpoint region. Everything it reads is a
    /// port: the hidden rows, the modulation rows, the norm constants, the rotary
    /// tables, and the group's weights and adapter factors.
    async fn checkpoint(&self, input: &Tensor, context: &BlockContext<'_>) -> Result<Tensor> {
        const WEIGHTS: usize = 9;
        let (weights, bind) = self.group.lora_replay_inputs(&self.variables)?;
        let modulation = context.modulation;
        let mut ports = vec![
            input.clone(),
            modulation.scale1.clone(),
            modulation.gate1.clone(),
            modulation.scale2.clone(),
            modulation.gate2.clone(),
            context.norm.one.clone(),
            context.norm.zero.clone(),
            context.rotary.cos.clone(),
            context.rotary.sin.clone(),
        ];
        ports.extend(weights);
        let (config, norms, prefix) = (context.config, self.norms, context.prefix);
        let (segments, epsilon) = (context.segments.to_vec(), context.norm.epsilon);
        let [output] = clumsy_nn::activation_checkpoint::inferred_region(&ports, async move |ports| {
            let body = Block::build(&bind(&ports[WEIGHTS..])?, config, norms).await?;
            let modulation = Modulation {
                scale1: ports[1].clone(),
                gate1: ports[2].clone(),
                scale2: ports[3].clone(),
                gate2: ports[4].clone(),
            };
            let norm = NonAffineNorm {
                one: ports[5].clone(),
                zero: ports[6].clone(),
                epsilon,
            };
            let rotary = Rotary {
                cos: ports[7].clone(),
                sin: ports[8].clone(),
            };
            let context = BlockContext {
                prefix,
                segments: &segments,
                modulation: &modulation,
                norm: &norm,
                rotary: &rotary,
                config,
            };
            let (output, _) = body.forward(&ports[0], &context, None, false, &mut |_, _| {}).await?;
            Ok([output])
        })
        .await?;
        Ok(output)
    }
}
impl Block {
    async fn build(v: &VarBuilder, c: BlockConfig, norms: [DType; 2]) -> Result<Self> {
        let d = c.width;
        let ff = c.intermediate;
        Ok(Self {
            query: linear_b(d, d, false, v.pp("attn.to_q")).await?,
            key: linear_b(d, d, false, v.pp("attn.to_k")).await?,
            value: linear_b(d, d, false, v.pp("attn.to_v")).await?,
            output: linear_b(d, d, false, v.pp("attn.to_out.0")).await?,
            query_norm: Bf16RmsNorm::load(c.head_dim, c.eps, v.pp("attn.norm_q").with_dtype(norms[0])).await?,
            key_norm: Bf16RmsNorm::load(c.head_dim, c.eps, v.pp("attn.norm_k").with_dtype(norms[1])).await?,
            gate: linear_b(d, ff, false, v.pp("img_mlp.gate_layer")).await?,
            up: linear_b(d, ff, false, v.pp("img_mlp.proj")).await?,
            down: linear_b(ff, d, false, v.pp("img_mlp.out")).await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        context: &BlockContext<'_>,
        cached: Option<&PrefixKv>,
        retain: bool,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<(Tensor, Option<PrefixKv>)> {
        let prefix_rows = context.prefix;
        let c = context.config;
        let modulation = context.modulation;
        let norm = context.norm;
        let rotary = context.rotary;
        let normalized = norm.forward(input).await?;
        observe("img_norm1", &normalized);
        let hidden = modulate(&normalized, &modulation.scale1, prefix_rows).await?;
        observe("modulated1", &hidden);
        let n = input.layout().dim(0);
        let shape = [n, c.heads, c.head_dim];
        let q = self.query.forward_single(&hidden).await?;
        let k = self.key.forward_single(&hidden).await?;
        let v = self.value.forward_single(&hidden).await?;
        observe("attn.to_q", &q);
        observe("attn.to_k", &k);
        observe("attn.to_v", &v);
        let q = self.query_norm.forward_single(&q.reshape(&shape)?).await?;
        let k = self.key_norm.forward_single(&k.reshape(&shape)?).await?;
        observe("attn.norm_q", &q);
        observe("attn.norm_k", &k);
        let q = rotary.apply(&q).await?;
        let k = rotary.apply(&k).await?;
        observe("attn.rotary_q", &q);
        observe("attn.rotary_k", &k);
        let v = v.reshape(&shape)?;
        // A contiguous prefix slice can retain the full joint allocation.
        // Copy only post-norm/post-RoPE K and projected V, without another cast.
        let retained = if retain {
            Some(PrefixKv {
                key: k.narrow(0, 0, prefix_rows)?.copy().await?,
                value: v.narrow(0, 0, prefix_rows)?.copy().await?,
            })
        } else {
            None
        };
        let (k, v) = if let Some(prefix) = cached {
            (
                shape::cat(&[&prefix.key, &k], 0).await?,
                shape::cat(&[&prefix.value, &v], 0).await?,
            )
        } else {
            (k, v)
        };
        let scale = (c.head_dim as f64).powf(-0.5) as f32;
        let mut attention = Vec::with_capacity(context.segments.len() + 1);
        for segment in context.segments {
            let query = q.narrow(0, segment.start, segment.end - segment.start)?;
            let key = k.narrow(0, 0, segment.end)?;
            let value = v.narrow(0, 0, segment.end)?;
            attention.push(if segment.text {
                clumsy_nn::sdpa(
                    &query,
                    &key,
                    &value,
                    u32::try_from(segment.start).context("Image 2.1 attention position exceeds u32")?,
                    scale,
                    None,
                )
                .await?
            } else {
                clumsy_nn::sdpa_noncausal(&query, &key, &value, scale).await?
            });
        }
        let target = clumsy_nn::sdpa_noncausal(&q.narrow(0, prefix_rows, n - prefix_rows)?, &k, &v, scale).await?;
        let attention = if attention.is_empty() {
            target
        } else {
            attention.push(target);
            shape::cat(&attention.iter().collect::<Vec<_>>(), 0).await?
        };
        observe("attn.attention", &attention);
        let attention = self.output.forward_single(&attention.reshape(&[n, c.width])?).await?;
        observe("attn.to_out.0", &attention);
        let residual = input
            .add(&modulate(&attention, &modulation.gate1, prefix_rows).await?)
            .await?;
        observe("attention_residual", &residual);
        let normalized = norm.forward(&residual).await?;
        observe("img_norm2", &normalized);
        let hidden = modulate(&normalized, &modulation.scale2, prefix_rows).await?;
        observe("modulated2", &hidden);
        let gate = self.gate.forward_single(&hidden).await?;
        let up = self.up.forward_single(&hidden).await?;
        observe("img_mlp.gate_layer", &gate);
        observe("img_mlp.proj", &up);
        let down = self.down.forward_single(&gate.silu().await?.mul(&up).await?).await?;
        observe("img_mlp.out", &down);
        Ok((
            residual
                .add(&modulate(&down, &modulation.gate2, prefix_rows).await?)
                .await?,
            retained,
        ))
    }
}
async fn time_embedding(timestep: f32, device: &Device) -> Result<Tensor> {
    let frequencies: Vec<_> = (0..128)
        .map(|i| (-(10000f64.ln() as f32) * i as f32 / 128.).exp())
        .collect();
    let time = Tensor::from_slice_on(&[timestep, 0.], &[2, 1], device)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .to_dtype(DType::F32)
        .await?
        .mul_scalar(1000f32)
        .await?;
    let angles = time
        .mul(&Tensor::from_slice_on(&frequencies, &[1, 128], device).await?)
        .await?;
    shape::cat(&[&angles.cos().await?, &angles.sin().await?], 1).await
}
struct Rotary {
    cos: Tensor,
    sin: Tensor,
}
impl Rotary {
    async fn new(
        c: &Config,
        layout: &PrefixLayout,
        active_prefix: usize,
        height: usize,
        width: usize,
        device: &Device,
    ) -> Result<Self> {
        let rows = active_prefix + height * width;
        let mut angles = Vec::with_capacity(extent(&[rows, c.attention_head_dim / 2])?);
        for index in 0..rows {
            let coordinates = if index < active_prefix {
                layout.coordinates(index)
            } else {
                let image = index - active_prefix;
                [
                    layout.target_frame as f32,
                    (image / width) as f32 - (height / 2) as f32,
                    (image % width) as f32 - (width / 2) as f32,
                ]
            };
            for (position, dim) in coordinates.into_iter().zip(c.axes_dims_rope) {
                angles.extend((0..dim / 2).map(|i| position * (1. / 10000f32.powf((2 * i) as f32 / dim as f32))));
            }
        }
        let angles = Tensor::from_slice_on(&angles, &[rows, 1, c.attention_head_dim / 2], device).await?;
        Ok(Self {
            cos: angles.cos().await?,
            sin: angles.sin().await?,
        })
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        let shape = input.shape();
        let pairs = input
            .to_dtype(DType::F32)
            .await?
            .reshape(&[shape[0], shape[1], shape[2] / 2, 2])?;
        let real = pairs.narrow(3, 0, 1)?.squeeze(3)?;
        let imaginary = pairs.narrow(3, 1, 1)?.squeeze(3)?;
        let re = real.mul(&self.cos).await?.sub(&imaginary.mul(&self.sin).await?).await?;
        let im = real.mul(&self.sin).await?.add(&imaginary.mul(&self.cos).await?).await?;
        shape::stack(&[&re, &im], 3)
            .await?
            .reshape(&shape)?
            .to_dtype(DType::BF16)
            .await
    }
}
