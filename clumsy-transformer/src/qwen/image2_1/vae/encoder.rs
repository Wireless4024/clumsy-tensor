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
component!(Encoder, "encoder", "quant_conv.weight");
impl Encoder {
    async fn declare(
        config: Config,
        placement: Placement,
        device: Device,
        dtype: DType,
        _: &crate::model::ComponentWeights,
    ) -> Result<Self> {
        config.supports()?;
        let v = placement.builder(dtype)?;
        let width = config.base_dim;
        let moments = 2 * config.z_dim;
        let widest = extent(&[width, 8])?;
        ensure!(width > 0, "VAE encoder needs a positive channel width");
        let (input, norm, output, quant) = v
            .with_group("input_output", async |v| {
                Ok((
                    ObservedConv::load(v.pp("encoder.conv_in"), 4, width, 3).await?,
                    ChannelNorm::load(v.pp("encoder.norm_out"), widest, false).await?,
                    ObservedConv::load(v.pp("encoder.conv_out"), widest, moments, 3).await?,
                    ObservedConv::load(v.pp("quant_conv"), moments, moments, 1).await?,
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
    /// Encode one F32 RGBA tensor `[4,H,W]` in `[0,1]` into independently owned
    /// normalized BF16 posterior-mode latents `[64,H/16,W/16]`. Both sides must
    /// be positive multiples of sixteen. RGBA normalization uses F32 `2*x-1`
    /// before conversion to BF16; alpha remains a separate input channel.
    pub async fn encode(&self, rgba: &Tensor) -> Result<Tensor> {
        self.encode_with_options(rgba, AttentionOptions::default()).await
    }
    pub async fn encode_with_options(&self, rgba: &Tensor, options: AttentionOptions) -> Result<Tensor> {
        self.encode_observed(rgba, options, |_, _| {}).await
    }
    /// Observe CHW intermediates, including BF16 `normalized` input,
    /// `posterior_mode` before latent normalization, and `normalized_latents`.
    /// Retaining observations extends their allocation lifetimes and memory use.
    pub async fn encode_observed(
        &self,
        rgba: &Tensor,
        options: AttentionOptions,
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
            shape.len() == 3 && shape[0] == self.config.in_channels,
            "VAE encoder expects one nonempty [4,H,W] RGBA image with sides divisible by sixteen"
        );
        let latent_shape = self.config.latent_shape([shape[1], shape[2]])?;
        for &side in &shape[1..] {
            ensure!(u32::try_from(side).is_ok(), "VAE encoder image side exceeds u32");
        }
        extent(&[shape[1], shape[2], self.config.base_dim, 8, 4])?;
        options.query_rows(extent(&latent_shape[1..])?)?;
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
        crate::vision::execute(
            &self.placement,
            &self.device,
            self.forward_inner(rgba, latent_shape, options, &mut observe),
        )
        .await
    }
    async fn forward_inner(
        &self,
        rgba: &Tensor,
        latent_shape: [usize; 3],
        options: AttentionOptions,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let mut x = normalize_rgba(rgba).await?;
        observe_image("normalized", &x, observe)?;
        x = self.input.forward(&x, observe).await?;
        for block in &self.down {
            x = block.forward(&x, observe).await?;
        }
        x = self.mid_before.forward(&x, observe).await?;
        x = self.attention.forward(&x, options, observe).await?;
        x = self.mid_after.forward(&x, observe).await?;
        x = self.norm.forward(&x, observe).await?.silu().await?;
        x = self.output.forward(&x, observe).await?;
        x = self.quant.forward(&x, observe).await?;
        // DiagonalGaussianDistribution.mode selects the mean half. The
        // log-variance branch and sampling do not affect deterministic encoding.
        x = x.narrow(1, 0, self.config.z_dim)?;
        observe_image("posterior_mode", &x, observe)?;
        let (mean, std) = self.config.statistics(&self.device).await?;
        x = x.sub(&mean).await?.div(&std).await?;
        observe_image("normalized_latents", &x, observe)?;
        x.reshape(&latent_shape)
    }
}
