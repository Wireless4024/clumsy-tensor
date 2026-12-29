//! Resident, deterministic first-frame RGBA-to-latent encoding.
// Adapted from Hugging Face Diffusers d9586a3dc62cce5091bdb7cff981d725f4a6dfe5.
// Copyright 2026 The Qwen Team and The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust Tensor composition, resident encoder-only ownership, first-frame
// residual downsampling, F32 RGBA input and normalized BF16 posterior-mode output.
use super::*;
use clumsy_tensor::operation::{
    creation,
    shape,
};

#[cfg(test)]
mod tests;

/// Bound each F32 encoder attention score tensor by chunking query rows while
/// retaining every key. This is separate from activation and weight admission.
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    pub max_attention_score_bytes: usize,
}
impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            max_attention_score_bytes: DecodeOptions::default().max_attention_score_bytes,
        }
    }
}
impl EncodeOptions {
    fn attention(self) -> DecodeOptions {
        DecodeOptions {
            max_attention_score_bytes: self.max_attention_score_bytes,
        }
    }
}

async fn normalize_rgba(rgba: &Tensor) -> Result<Tensor> {
    let shape = rgba.shape();
    rgba.contiguous()
        .await?
        .reshape(&[1, 4, shape[1], shape[2]])?
        .mul_scalar(2f32)
        .await?
        .sub_scalar(1f32)
        .await?
        .to_dtype(DType::BF16)
        .await
}

/// The original AvgDown3D grouping for one frame. Spatial averaging precedes
/// channel expansion: left temporal padding places an all-zero channel before
/// each averaged channel when the temporal factor is two. The final stage has
/// unit factors and retains the original identity shortcut.
async fn average_downsample(x: &Tensor, temporal: usize, spatial: usize) -> Result<Tensor> {
    let shape = x.shape();
    let (channels, height, width) = (shape[1], shape[2] / spatial, shape[3] / spatial);
    let averaged = if spatial == 1 {
        x.clone()
    } else {
        x.contiguous()
            .await?
            .reshape(&[channels, height, spatial, width, spatial])?
            .permute(&[0, 2, 4, 1, 3])?
            .contiguous()
            .await?
            .reshape(&[channels, spatial * spatial, height, width])?
            .to_dtype(DType::F32)
            .await?
            .mean(1, false)
            .await?
            .to_dtype(DType::BF16)
            .await?
    };
    let averaged = averaged.reshape(&[channels, 1, height, width])?;
    if temporal == 1 {
        averaged.reshape(&[1, channels, height, width])
    } else {
        let zeros = creation::full(BF16::from_f32(0.), &[], &averaged.device().to_owned())
            .await?
            .broadcast_as(&averaged.shape())?;
        shape::cat(&[&zeros, &averaged], 1)
            .await?
            .reshape(&[1, channels * temporal, height, width])
    }
}

struct DownBlock {
    name: String,
    resnets: Vec<Residual>,
    downsample: Option<ObservedConv>,
    temporal: usize,
}
impl DownBlock {
    async fn load(v: VarBuilder, input: usize, output: usize, downsample: bool, temporal: usize) -> Result<Self> {
        let mut resnets = Vec::new();
        for i in 0..2 {
            resnets.push(
                Residual::load(
                    v.pp(format!("resnets.{i}")),
                    if i == 0 { input } else { output },
                    output,
                )
                .await?,
            );
        }
        Ok(Self {
            name: v.prefix().to_owned(),
            resnets,
            downsample: if downsample {
                Some(
                    ObservedConv::load_with_config(
                        v.pp("downsampler.resample.1"),
                        output,
                        output,
                        3,
                        Conv2dConfig {
                            padding: [[0, 1]; 2],
                            stride: [2; 2],
                            ..Default::default()
                        },
                    )
                    .await?,
                )
            } else {
                None
            },
            temporal,
        })
    }
    async fn forward(&self, input: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let mut x = input.clone();
        for block in &self.resnets {
            x = block.forward(&x, observe).await?;
        }
        if let Some(conv) = &self.downsample {
            x = conv.forward(&x, observe).await?;
        }
        let shortcut = average_downsample(input, self.temporal, if self.downsample.is_some() { 2 } else { 1 }).await?;
        observe_image(&format!("{}.avg_shortcut", self.name), &shortcut, observe)?;
        x = x.add(&shortcut).await?;
        observe_image(&self.name, &x, observe)?;
        Ok(x)
    }
}

/// Resident first-frame encoder. Only encoder and quantization-projection
/// weights participating in deterministic still-image encoding are loaded.
pub struct Encoder {
    config: Config,
    device: Device,
    placement: Placement,
    training: Option<clumsy_nn::VarStore>,
    input: ObservedConv,
    down: Vec<DownBlock>,
    mid_before: Residual,
    attention: Attention,
    mid_after: Residual,
    norm: ChannelNorm,
    output: ObservedConv,
    quant: ObservedConv,
}
impl Encoder {
    /// Prepare a standalone BF16 encoder artifact from dense F32/BF16 weights.
    /// Required weights must share one source dtype. Declaration selects the
    /// first-frame weights without allocating a resident model; `buffer_bytes`
    /// bounds the shared read/cast buffer, with a minimum of four bytes.
    /// Configuration is embedded, and the destination must not already exist.
    pub async fn prepare(
        source: impl AsRef<Path>,
        destination: impl AsRef<Path>,
        buffer_bytes: usize,
    ) -> Result<clumsy_nn::ExportReport> {
        let (config, source) = component_source(ComponentSource::new(source.as_ref())).await?;
        ensure!(!source.is_gguf(), "VAE requires Diffusers/native safetensors names");
        let dtype = match source.tensors().get("quant_conv.weight") {
            Some(tensor) => tensor.tensor_dtype()?,
            None => source.saved_state()?.state_info("quant_conv.weight")?.dtype,
        };
        ensure!(
            matches!(dtype, DType::F32 | DType::BF16),
            "VAE preparation requires dense F32/BF16 source weights"
        );
        let metadata = std::collections::BTreeMap::from([(
            CONFIG_METADATA_KEY.to_owned(),
            std::rc::Rc::from(serde_json::to_string(&config)?),
        )]);
        let placement = Placement::from_archive(source, vec![PlacementOwner::new("vae", Device::Cpu, u64::MAX)])?;
        let model = Self::declare(config, placement, Device::Cpu, dtype).await?;
        model.placement.resolve(Some(&clumsy_nn::PlacementProfile {
            default_residency: clumsy_nn::Residency::Deferred,
            ..Default::default()
        }))?;
        model
            .placement
            .export(
                destination,
                clumsy_nn::ExportRequest::Bf16 {
                    buffer_bytes,
                    metadata: &metadata,
                },
            )
            .await
    }
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(path, device, LoadOptions::default()).await
    }
    /// Train the dense first-frame encoder or adapters on its 1×1 convolutions on the posterior mode.
    pub async fn load_for_training(
        path: impl AsRef<Path>,
        device: Device,
        lora: Option<clumsy_nn::LoraConfig>,
    ) -> Result<Self> {
        let (config, source) = component_source(ComponentSource::new(path.as_ref())).await?;
        Self::from_archive_admitted(
            config,
            source,
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                mode: LoadMode::Training,
                lora,
                ..Default::default()
            },
            |_| Ok(()),
        )
        .await
    }
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        let (config, source) = component_source(ComponentSource::new(path.as_ref())).await?;
        Self::from_archive(config, source, device, options).await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(config, source, device, options, Default::default(), |_| Ok(())).await
    }
    pub(in crate::qwen::image2_1) async fn from_archive_admitted(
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
        options.phase_memory.validate()?;
        ensure!(!source.is_gguf(), "VAE requires Diffusers/native safetensors names");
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
            vec![PlacementOwner::new("vae", device.clone(), options.weight_budget)],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        let mut model = Self::declare(config, placement, device, DType::BF16)
            .await
            .context("declaring BF16 VAE weights; use Encoder::prepare for an original F32 checkpoint")?;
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
    async fn declare(config: Config, placement: Placement, device: Device, dtype: DType) -> Result<Self> {
        config.supports()?;
        let v = placement.builder(dtype)?;
        let width = config.base_dim;
        let widest = extent(&[width, 8])?;
        ensure!(width > 0, "VAE encoder needs a positive channel width");
        let (input, norm, output, quant) = v
            .with_group("input_output", async |v| {
                Ok((
                    ObservedConv::load(v.pp("encoder.conv_in"), 4, width, 3).await?,
                    ChannelNorm::load(v.pp("encoder.norm_out"), widest, false).await?,
                    ObservedConv::load(v.pp("encoder.conv_out"), widest, 128, 3).await?,
                    ObservedConv::load(v.pp("quant_conv"), 128, 128, 1).await?,
                ))
            })
            .await?;
        config.check_latent_statistics()?;
        let mut down = Vec::new();
        let widths = [1, 1, 2, 4, 8, 8];
        for i in 0..5 {
            down.push(
                v.pp(format!("encoder.down_blocks.{i}"))
                    .with_group("downsample_block", async |v| {
                        DownBlock::load(
                            v,
                            width * widths[i],
                            width * widths[i + 1],
                            i < 4,
                            if (1..4).contains(&i) { 2 } else { 1 },
                        )
                        .await
                    })
                    .await?,
            );
        }
        let (mid_before, attention, mid_after) = v
            .pp("encoder.mid_block")
            .with_group("mid", async |v| {
                Ok((
                    Residual::load(v.pp("resnets.0"), widest, widest).await?,
                    Attention::load(v.pp("attentions.0"), widest).await?,
                    Residual::load(v.pp("resnets.1"), widest, widest).await?,
                ))
            })
            .await?;
        Ok(Self {
            config,
            device,
            placement,
            training: None,
            input,
            down,
            mid_before,
            attention,
            mid_after,
            norm,
            output,
            quant,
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
    /// First-frame encoder and quantization-projection weights, or only the selected factors of a LoRA load;
    /// inference loads remain frozen.
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("VAE encoder was not loaded for training")?
            .parameters())
    }

    /// Encode one F32 RGBA tensor `[4,H,W]` in `[0,1]` into independently owned
    /// normalized BF16 posterior-mode latents `[64,H/16,W/16]`. Both sides must
    /// be positive multiples of sixteen. RGBA normalization uses F32 `2*x-1`
    /// before conversion to BF16; alpha remains a separate input channel.
    pub async fn encode(&self, rgba: &Tensor) -> Result<Tensor> {
        self.encode_with_options(rgba, EncodeOptions::default()).await
    }
    pub async fn encode_with_options(&self, rgba: &Tensor, options: EncodeOptions) -> Result<Tensor> {
        self.encode_observed(rgba, options, |_, _| {}).await
    }
    /// Observe CHW intermediates, including BF16 `normalized` input,
    /// `posterior_mode` before latent normalization, and `normalized_latents`.
    /// Retaining observations extends their allocation lifetimes and memory use.
    pub async fn encode_observed(
        &self,
        rgba: &Tensor,
        options: EncodeOptions,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        ensure!(
            rgba.quantization().is_none() && rgba.dtype() == DType::F32,
            "VAE encoder input must be dense F32 RGBA"
        );
        ensure!(
            rgba.device().same_device(&self.device.as_ref()),
            "VAE encoder input belongs to another device"
        );
        let shape = rgba.shape();
        ensure!(
            shape.len() == 3 && shape[0] == 4 && shape[1..].iter().all(|&side| side > 0 && side % 16 == 0),
            "VAE encoder expects one nonempty [4,H,W] RGBA image with sides divisible by sixteen"
        );
        for &side in &shape[1..] {
            ensure!(u32::try_from(side).is_ok(), "VAE encoder image side exceeds u32");
        }
        extent(&[shape[1], shape[2], self.config.base_dim, 8, 4])?;
        options
            .attention()
            .query_rows(extent(&[shape[1] / 16, shape[2] / 16])?)?;
        let values = rgba.detach();
        let minimum = values.min(.., false).await?.reshape(&[1])?;
        let maximum = values.max(.., false).await?.reshape(&[1])?;
        let limits = shape::cat(&[&minimum, &maximum], 0)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        let limits = limits.as_slice::<f32>()?;
        ensure!(
            limits[0].is_finite() && limits[1].is_finite() && limits[0] >= 0. && limits[1] <= 1.,
            "VAE encoder RGBA values must be finite and in [0,1]"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.forward_inner(rgba, options, &mut observe).await;
        execution.finish().await?;
        result
    }
    async fn forward_inner(
        &self,
        rgba: &Tensor,
        options: EncodeOptions,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let shape = rgba.shape();
        let mut x = normalize_rgba(rgba).await?;
        observe_image("normalized", &x, observe)?;
        x = self.input.forward(&x, observe).await?;
        for block in &self.down {
            x = block.forward(&x, observe).await?;
        }
        x = self.mid_before.forward(&x, observe).await?;
        x = self.attention.forward(&x, options.attention(), observe).await?;
        x = self.mid_after.forward(&x, observe).await?;
        x = self.norm.forward(&x, observe).await?.silu().await?;
        x = self.output.forward(&x, observe).await?;
        x = self.quant.forward(&x, observe).await?;
        // DiagonalGaussianDistribution.mode selects the mean half. The
        // log-variance branch and sampling do not affect deterministic encoding.
        x = x.narrow(1, 0, 64)?;
        observe_image("posterior_mode", &x, observe)?;
        let stats = |values: &[f32]| {
            Tensor::from_slice(
                &values.iter().map(|&v| BF16::from_f32(v)).collect::<Vec<_>>(),
                &[1, 64, 1, 1],
            )
        };
        let mean = stats(&self.config.latents_mean)?.to_device(&self.device).await?;
        let std = stats(&self.config.latents_std)?.to_device(&self.device).await?;
        x = x.sub(&mean).await?.div(&std).await?;
        observe_image("normalized_latents", &x, observe)?;
        x.reshape(&[64, shape[1] / 16, shape[2] / 16])
    }
}
