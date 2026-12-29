//! Native shared-op ECAPA-TDNN layers, retaining donor dtype boundaries.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: native Tensor composition with explicit leases, reflect padding,
// explicit ATen convolution bias boundaries, and narrow output boundaries.
use anyhow::ensure;
use clumsy_compute::ops::Clamp;
use clumsy_nn::{
    BF16,
    Conv1dConfig,
    DType,
    Result,
    Tensor,
    VarBuilder,
    Weight,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::operation::{
    creation,
    shape,
};

use super::Config;

/// Reflection excludes the endpoint, matching torch.nn.functional.pad.
/// Host-built bounded indices are uploaded; sample values remain on their owner.
pub(super) async fn reflect(input: &Tensor, axis: usize, padding: [usize; 2]) -> Result<Tensor> {
    ensure!(axis < input.rank(), "speaker reflection axis outside input");
    let length = input.layout().dim(axis);
    let [left, right] = padding;
    if left == 0 && right == 0 {
        return Ok(input.clone());
    }
    ensure!(
        length > left && length > right && u32::try_from(length).is_ok(),
        "speaker reflection padding must be shorter than its input"
    );
    let ids = (1..=left)
        .rev()
        .chain((0..right).map(|offset| length - 2 - offset))
        .map(|index| index as u32)
        .collect::<Vec<_>>();
    let indices = Tensor::from_slice_on(&ids, &[ids.len()], &input.device().to_owned()).await?;
    // SAFETY: the checked padding bounds make every constructed index smaller
    // than length. The indices are immutable, local and never include a sentinel.
    let edges = unsafe { input.index_select_unchecked(&indices, axis).await? };
    let before = edges.narrow(axis, 0, left)?;
    let after = edges.narrow(axis, left, right)?;
    shape::cat(&[&before, input, &after], axis).await
}

pub(super) struct Conv {
    weight: Weight,
    pub(super) pointwise_format: Option<clumsy_compute::encoding::QuantizedFormat>,
    adapter: Option<clumsy_nn::PointwiseLora>,
    bias: Weight,
    output: usize,
    padding: usize,
    dilation: usize,
    dtype: DType,
}
impl Conv {
    pub(super) async fn load(
        v: VarBuilder,
        input: usize,
        output: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<Self> {
        v.with_group("conv", async |v| {
            let mut weight = v
                .get_weight(&[output, input, kernel], "weight", Default::default())
                .await?;
            let pointwise_format = if v.prefix() == super::OUTPUT && kernel == 1 {
                weight.bind_pointwise_weight(v.prefix())?
            } else {
                None
            };
            let bias = v.get_weight(&[output], "bias", Default::default()).await?;
            ensure!(
                matches!(v.dtype(), DType::F32 | DType::BF16)
                    && (weight.quantization().is_none() || pointwise_format.is_some())
                    && bias.quantization().is_none()
                    && weight.dtype() == v.dtype()
                    && bias.dtype() == v.dtype(),
                "speaker convolutions require uniform native F32 or BF16 weights"
            );
            // Unit stride and one group throughout: a unit kernel projects channels
            // independently at each frame, so a LoRA load that selects this scope
            // binds factors to it.
            let adapter = if kernel == 1 && pointwise_format.is_none() {
                clumsy_nn::PointwiseLora::declare(v.prefix(), &weight)?
            } else {
                None
            };
            Ok(Self {
                adapter,
                pointwise_format,
                weight,
                bias,
                output,
                padding: (kernel - 1) * dilation / 2,
                dilation,
                dtype: v.dtype(),
            })
        })
        .await
    }
    pub(super) async fn forward(
        &self,
        input: &Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let input = reflect(input, 2, [self.padding, self.padding]).await?;
        let weight = self.weight.acquire().await?;
        let bias = match self.bias.acquire().await {
            Ok(bias) => bias,
            Err(error) => {
                weight.finish().await?;
                return Err(error);
            }
        };
        let result = async {
            // The CUDA reference materializes convolution in the native dtype
            // before adding bias. Both GPU adapters preserve that boundary;
            // the CPU/oneDNN contract keeps bias in the F32 accumulator.
            // See ATen/native/Convolution.cpp, ConvBackend::Cudnn.
            let convolution_dtype = match input.device() {
                #[cfg(feature = "cuda")]
                clumsy_nn::DeviceRef::Cuda(_) => self.dtype,
                #[cfg(feature = "hip")]
                clumsy_nn::DeviceRef::Hip(_) => self.dtype,
                _ => DType::F32,
            };
            let input = input.to_dtype(convolution_dtype).await?;
            let kernel: &Tensor = &weight;
            let kernel = if let Some(format) = self.pointwise_format {
                &clumsy_tensor::quantized::pointwise_weight(kernel, format).await?
            } else {
                kernel
            };
            let widened_weight = kernel.to_dtype(convolution_dtype).await?;
            let widened_bias = bias.to_dtype(convolution_dtype).await?;
            spatial::conv1d(
                &input,
                &widened_weight,
                Conv1dConfig {
                    dilation: self.dilation,
                    ..Default::default()
                },
            )
            .await?
            .add(&widened_bias.reshape(&[1, self.output, 1])?)
            .await?
            .to_dtype(self.dtype)
            .await
        }
        .await;
        let weight_done = weight.finish().await;
        let bias_done = bias.finish().await;
        weight_done?;
        bias_done?;
        let output = result?;
        let output = match &self.adapter {
            Some(adapter) => adapter.apply(&input, output).await?,
            None => output,
        };
        observe(name, &output);
        Ok(output)
    }
}

pub(super) struct Tdnn {
    conv: Conv,
}
impl Tdnn {
    pub(super) async fn load(
        v: VarBuilder,
        input: usize,
        output: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<Self> {
        Ok(Self {
            conv: Conv::load(v.pp("conv"), input, output, kernel, dilation).await?,
        })
    }
    pub(super) async fn forward(
        &self,
        input: &Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let output = self
            .conv
            .forward(input, &format!("{name}.conv"), observe)
            .await?
            .relu()
            .await?;
        observe(&format!("{name}.activation"), &output);
        observe(name, &output);
        Ok(output)
    }
}

struct Res2Net {
    blocks: Vec<Tdnn>,
    width: usize,
}
impl Res2Net {
    async fn load(v: VarBuilder, channels: usize, scale: usize, kernel: usize, dilation: usize) -> Result<Self> {
        let width = channels / scale;
        let mut blocks = Vec::with_capacity(scale - 1);
        for index in 0..scale - 1 {
            blocks.push(Tdnn::load(v.pp(format!("blocks.{index}")), width, width, kernel, dilation).await?);
        }
        Ok(Self { blocks, width })
    }
    async fn forward(&self, input: &Tensor, name: &str, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let mut parts = vec![input.narrow(1, 0, self.width)?];
        for (index, block) in self.blocks.iter().enumerate() {
            let next = input.narrow(1, (index + 1) * self.width, self.width)?;
            let next = if index == 0 {
                next
            } else {
                next.add(parts.last().expect("first part")).await?
            };
            parts.push(block.forward(&next, &format!("{name}.blocks.{index}"), observe).await?);
        }
        let output = shape::cat(&parts, 1).await?;
        observe(name, &output);
        Ok(output)
    }
}

struct SqueezeExcitation {
    first: Conv,
    second: Conv,
}
impl SqueezeExcitation {
    async fn load(v: VarBuilder, channels: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            first: Conv::load(v.pp("conv1"), channels, hidden, 1, 1).await?,
            second: Conv::load(v.pp("conv2"), hidden, channels, 1, 1).await?,
        })
    }
    async fn forward(&self, input: &Tensor, name: &str, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        // torch.mean accumulates narrow inputs in F32 and narrows once on output.
        let mean = input
            .to_dtype(DType::F32)
            .await?
            .mean(2, true)
            .await?
            .to_dtype(input.dtype())
            .await?;
        let hidden = self
            .first
            .forward(&mean, &format!("{name}.conv1"), observe)
            .await?
            .relu()
            .await?;
        observe(&format!("{name}.relu"), &hidden);
        let gate = self
            .second
            .forward(&hidden, &format!("{name}.conv2"), observe)
            .await?
            .sigmoid()
            .await?;
        observe(&format!("{name}.sigmoid"), &gate);
        let output = input.mul(&gate).await?;
        observe(name, &output);
        Ok(output)
    }
}

pub(super) struct Residual {
    first: Tdnn,
    res2net: Res2Net,
    second: Tdnn,
    excitation: SqueezeExcitation,
}
impl Residual {
    pub(super) async fn load(v: VarBuilder, config: &Config, index: usize) -> Result<Self> {
        let input = config.enc_channels[index - 1];
        let output = config.enc_channels[index];
        Ok(Self {
            first: Tdnn::load(v.pp("tdnn1"), input, output, 1, 1).await?,
            res2net: Res2Net::load(
                v.pp("res2net_block"),
                output,
                config.enc_res2net_scale,
                config.enc_kernel_sizes[index],
                config.enc_dilations[index],
            )
            .await?,
            second: Tdnn::load(v.pp("tdnn2"), output, output, 1, 1).await?,
            excitation: SqueezeExcitation::load(v.pp("se_block"), output, config.enc_se_channels).await?,
        })
    }
    pub(super) async fn forward(
        &self,
        input: &Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let x = self.first.forward(input, &format!("{name}.tdnn1"), observe).await?;
        let x = self
            .res2net
            .forward(&x, &format!("{name}.res2net_block"), observe)
            .await?;
        let x = self.second.forward(&x, &format!("{name}.tdnn2"), observe).await?;
        let x = self
            .excitation
            .forward(&x, &format!("{name}.se_block"), observe)
            .await?;
        let output = x.add(input).await?;
        observe(name, &output);
        Ok(output)
    }
}

pub(super) struct Pool {
    tdnn: Tdnn,
    conv: Conv,
}
impl Pool {
    pub(super) async fn load(v: VarBuilder, channels: usize, attention: usize) -> Result<Self> {
        Ok(Self {
            tdnn: Tdnn::load(v.pp("tdnn"), channels * 3, attention, 1, 1).await?,
            conv: Conv::load(v.pp("conv"), attention, channels, 1, 1).await?,
        })
    }
    pub(super) async fn forward(&self, input: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let time = input.layout().dim(2);
        let mask = creation::full(1f32, &[1, 1, time], &input.device().to_owned())
            .await?
            .to_dtype(input.dtype())
            .await?;
        let uniform = mask.div(&sum_native(&mask, true).await?).await?;
        // Preserve the donor's rounded uniform weights, weighted products,
        // mean, centered square, variance clamp and square-root boundaries.
        let (global_mean, global_std) = statistics(input, &uniform).await?;
        observe("asp.global_mean", &global_mean);
        observe("asp.global_std", &global_std);
        let mean = global_mean.unsqueeze(2)?.broadcast_as(&input.shape())?;
        let std = global_std.unsqueeze(2)?.broadcast_as(&input.shape())?;
        let context = shape::cat(&[input, &mean, &std], 1).await?;
        let hidden = self.tdnn.forward(&context, "asp.tdnn", observe).await?.tanh().await?;
        observe("asp.tanh", &hidden);
        let attention = self.conv.forward(&hidden, "asp.conv", observe).await?;
        // This owner accepts one unpadded example: the donor's length mask is
        // entirely one, so masked_fill changes no element.
        let attention = attention.softmax(2).await?;
        observe("asp.attention", &attention);
        let (mean, std) = statistics(input, &attention).await?;
        observe("asp.mean", &mean);
        observe("asp.std", &std);
        let output = shape::cat(&[&mean, &std], 1).await?.unsqueeze(2)?;
        observe("asp", &output);
        Ok(output)
    }
}

async fn sum_native(input: &Tensor, keep: bool) -> Result<Tensor> {
    let wide = input.to_dtype(DType::F32).await?;
    let output = if keep {
        wide.sum(2, true).await?
    } else {
        wide.sum(2, false).await?
    };
    output.to_dtype(input.dtype()).await
}
async fn statistics(input: &Tensor, weights: &Tensor) -> Result<(Tensor, Tensor)> {
    let mean = sum_native(&weights.mul(input).await?, false).await?;
    let centered = input.sub(&mean.unsqueeze(2)?).await?;
    let variance = sum_native(&weights.mul(&centered.sqr().await?).await?, false).await?;
    let std = match input.dtype() {
        DType::BF16 => {
            variance
                .apply(Clamp::new(BF16::from_f32(1e-12), BF16::from_f32(f32::INFINITY))?)
                .await?
        }
        DType::F32 => variance.apply(Clamp::new(1e-12f32, f32::INFINITY)?).await?,
        _ => unreachable!("validated speaker dtype"),
    }
    .sqrt()
    .await?;
    Ok((mean, std))
}
