//! Causal convolution, ConvNeXt and waveform synthesis blocks.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts_tokenizer_v2.py.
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
// Changes: existing Tensor/NN operations, explicit crop configuration and leases.
use super::dense_weight;
use anyhow::Context;
use clumsy_tensor::operation::shape;
#[cfg(test)]
mod tests;
use clumsy_nn::{
    Conv1dConfig,
    Conv1dPadding,
    ConvKernel,
    ConvOptions,
    ConvTranspose1dConfig,
    LayerNorm,
    Linear,
    Module,
    Result,
    Tensor,
    VarBuilder,
    Weight,
    layer_norm,
    linear_b,
};

/// Compact input history; a stream never retains a view into a larger activation.
#[derive(Debug, Default)]
pub(super) struct ConvState {
    previous: Option<Tensor>,
}
#[cfg(test)]
impl ConvState {
    pub(super) fn compact_bytes(&self) -> usize {
        self.previous.as_ref().map_or(0, |tensor| {
            assert_eq!(tensor.start_offset(), 0);
            assert!(tensor.layout().is_contiguous());
            assert_eq!(tensor.storage().num_bytes(), tensor.layout().numel() * size_of::<f32>());
            tensor.storage().num_bytes()
        })
    }
}
#[derive(Debug)]
pub(super) struct StreamingConv {
    layer: clumsy_nn::Conv,
    history: usize,
    stride: usize,
}
impl StreamingConv {
    pub(super) async fn causal(
        v: VarBuilder,
        input: usize,
        output: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
        bias: bool,
    ) -> Result<Self> {
        let history = kernel
            .checked_sub(1)
            .and_then(|n| n.checked_mul(dilation))
            .context("invalid causal kernel extent")?;
        let config = Conv1dConfig {
            padding: Conv1dPadding::Causal,
            dilation,
            groups,
            ..Default::default()
        };
        let layer = clumsy_nn::Conv::load(
            input,
            output,
            ConvKernel::D1(kernel, config),
            ConvOptions {
                bias,
                ..Default::default()
            },
            v,
        )
        .await?;
        Ok(Self {
            layer,
            history,
            stride: 1,
        })
    }
    pub(super) async fn transpose(
        v: VarBuilder,
        input: usize,
        output: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<Self> {
        let crop = kernel - stride;
        let config = ConvTranspose1dConfig {
            stride,
            padding: [0, crop],
            ..Default::default()
        };
        let layer = clumsy_nn::Conv::load(
            input,
            output,
            ConvKernel::Transpose1d(kernel, config),
            Default::default(),
            v,
        )
        .await?;
        Ok(Self {
            layer,
            history: crop.div_ceil(stride),
            stride,
        })
    }
    pub(super) fn forward(&self, input: &Tensor) -> impl Future<Output = Result<Tensor>> {
        self.layer.forward_single(input)
    }
    pub(super) async fn forward_stream(&self, input: &Tensor, state: &mut ConvState) -> Result<Tensor> {
        let prefix = state.previous.as_ref().map_or(0, |value| value.layout().dim(2));
        let joined = if let Some(previous) = &state.previous {
            shape::cat(&[previous, input], 2).await?
        } else {
            input.clone()
        };
        // Reusing the ordinary convolution preserves padding and bias placement.
        // Only input history is replayed; no generated audio is replayed.
        let output = self.forward(&joined).await?;
        let output = if prefix == 0 {
            output
        } else {
            output
                .narrow(2, prefix * self.stride, input.layout().dim(2) * self.stride)?
                .copy()
                .await?
        };
        let keep = self.history.min(joined.layout().dim(2));
        state.previous = if keep == 0 {
            None
        } else {
            Some(joined.narrow(2, joined.layout().dim(2) - keep, keep)?.copy().await?)
        };
        Ok(output)
    }
}

pub(super) async fn scale(input: &Tensor, scale: &Weight) -> Result<Tensor> {
    let scale = scale.acquire().await?;
    let result = input.mul(&scale).await;
    scale.finish().await?;
    result
}

#[derive(Debug)]
pub(super) struct ConvNeXt {
    conv: StreamingConv,
    norm: LayerNorm,
    input: Linear,
    output: Linear,
    gamma: Weight,
}
impl ConvNeXt {
    pub(super) async fn load(v: VarBuilder, width: usize) -> Result<Self> {
        let expanded = width.checked_mul(4).context("codec pointwise width overflow")?;
        Ok(Self {
            conv: StreamingConv::causal(v.pp("dwconv.conv"), width, width, 7, 1, width, true).await?,
            norm: layer_norm(width, 1e-6, v.pp("norm")).await?,
            input: linear_b(width, expanded, true, v.pp("pwconv1")).await?,
            output: linear_b(expanded, width, true, v.pp("pwconv2")).await?,
            gamma: v
                .with_group("layer_scale", async |v| dense_weight(&v, &[width], "gamma").await)
                .await?,
        })
    }
    pub(super) async fn forward(
        &self,
        input: &Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let x = self.conv.forward(input).await?;
        self.finish(input, x, name, observe).await
    }
    pub(super) async fn forward_stream(
        &self,
        input: &Tensor,
        state: &mut ConvState,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let x = self.conv.forward_stream(input, state).await?;
        self.finish(input, x, name, observe).await
    }
    async fn finish(
        &self,
        input: &Tensor,
        x: Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        observe(&format!("{name}.dwconv"), &x);
        let x = self
            .norm
            .forward_single(&x.transpose(1, 2)?.contiguous().await?)
            .await?;
        observe(&format!("{name}.norm"), &x);
        let x = self.input.forward_single(&x).await?;
        observe(&format!("{name}.pwconv1"), &x);
        let x = x.gelu_erf().await?;
        observe(&format!("{name}.act"), &x);
        let x = self.output.forward_single(&x).await?;
        observe(&format!("{name}.pwconv2"), &x);
        let x = scale(&x, &self.gamma).await?;
        let x = input.add(&x.transpose(1, 2)?).await?;
        observe(name, &x);
        Ok(x)
    }
}

#[derive(Debug)]
pub(super) struct Snake {
    alpha: Weight,
    beta: Weight,
    width: usize,
}
impl Snake {
    pub(super) async fn load(v: VarBuilder, width: usize) -> Result<Self> {
        v.with_group("snake", async |v| {
            Ok(Self {
                alpha: dense_weight(&v, &[width], "alpha").await?,
                beta: dense_weight(&v, &[width], "beta").await?,
                width,
            })
        })
        .await
    }
    pub(super) async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let alpha = self.alpha.acquire().await?;
        let beta = self.beta.acquire().await?;
        let result = async {
            let alpha = alpha.reshape(&[1, self.width, 1])?.exp().await?;
            let beta = beta
                .reshape(&[1, self.width, 1])?
                .exp()
                .await?
                .add_scalar(1e-9f32)
                .await?
                .recip()
                .await?;
            let periodic = input.mul(&alpha).await?.sin().await?.sqr().await?;
            input.add(&beta.mul(&periodic).await?).await
        }
        .await;
        alpha.finish().await?;
        beta.finish().await?;
        result
    }
}
#[derive(Debug)]
struct Residual {
    act1: Snake,
    conv1: StreamingConv,
    act2: Snake,
    conv2: StreamingConv,
}
impl Residual {
    async fn load(v: VarBuilder, width: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            act1: Snake::load(v.pp("act1"), width).await?,
            conv1: StreamingConv::causal(v.pp("conv1.conv"), width, width, 7, dilation, 1, true).await?,
            act2: Snake::load(v.pp("act2"), width).await?,
            conv2: StreamingConv::causal(v.pp("conv2.conv"), width, width, 1, 1, 1, true).await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        state: Option<&mut ConvState>,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let x = self.act1.forward(input).await?;
        observe(&format!("{name}.act1"), &x);
        let x = if let Some(state) = state {
            self.conv1.forward_stream(&x, state).await?
        } else {
            self.conv1.forward(&x).await?
        };
        observe(&format!("{name}.conv1"), &x);
        let x = self.act2.forward(&x).await?;
        observe(&format!("{name}.act2"), &x);
        let x = self.conv2.forward(&x).await?;
        observe(&format!("{name}.conv2"), &x);
        let x = x.add(input).await?;
        observe(name, &x);
        Ok(x)
    }
}
#[derive(Debug)]
pub(super) struct VocoderBlock {
    act: Snake,
    upsample: StreamingConv,
    residuals: Vec<Residual>,
}
#[derive(Debug, Default)]
pub(super) struct VocoderState {
    upsample: ConvState,
    residuals: [ConvState; 3],
}
#[cfg(test)]
impl VocoderState {
    pub(super) fn compact_bytes(&self) -> usize {
        self.upsample.compact_bytes() + self.residuals.iter().map(ConvState::compact_bytes).sum::<usize>()
    }
}
impl VocoderBlock {
    pub(super) async fn load(v: VarBuilder, width: usize, rate: usize) -> Result<Self> {
        let mut residuals = Vec::new();
        for (i, dilation) in [1, 3, 9].into_iter().enumerate() {
            residuals.push(Residual::load(v.pp(i + 2), width / 2, dilation).await?);
        }
        Ok(Self {
            act: Snake::load(v.pp("0"), width).await?,
            upsample: StreamingConv::transpose(v.pp("1.conv"), width, width / 2, 2 * rate, rate).await?,
            residuals,
        })
    }
    pub(super) async fn forward(
        &self,
        input: &Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_inner(input, None, name, observe).await
    }
    pub(super) async fn forward_stream(
        &self,
        input: &Tensor,
        state: &mut VocoderState,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_inner(input, Some(state), name, observe).await
    }
    async fn forward_inner(
        &self,
        input: &Tensor,
        mut state: Option<&mut VocoderState>,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let x = self.act.forward(input).await?;
        observe(&format!("{name}.block.0"), &x);
        let mut x = if let Some(state) = state.as_deref_mut() {
            self.upsample.forward_stream(&x, &mut state.upsample).await?
        } else {
            self.upsample.forward(&x).await?
        };
        observe(&format!("{name}.block.1"), &x);
        for (i, residual) in self.residuals.iter().enumerate() {
            x = residual
                .forward(
                    &x,
                    state.as_deref_mut().map(|state| &mut state.residuals[i]),
                    &format!("{name}.block.{}", i + 2),
                    observe,
                )
                .await?;
        }
        observe(name, &x);
        Ok(x)
    }
}
