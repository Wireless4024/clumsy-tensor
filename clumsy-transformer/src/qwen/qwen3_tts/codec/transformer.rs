//! F32 sliding attention and full-head split-half rotary for the audio codec.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts_tokenizer_v2.py, and Transformers 4.57.3 masking_utils.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Copyright 2025 HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: F32 Tensor composition, bounded request-owned sliding K/V,
// explicit head geometry and leases.
use super::{
    TransformerConfig,
    dense_weight,
    layers::scale,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Linear,
    Module,
    Result,
    RmsNorm,
    Tensor,
    VarBuilder,
    Weight,
    linear_b,
    rms_norm,
};
use clumsy_tensor::operation::shape;

#[derive(Debug, Default)]
struct AttentionState {
    key: Option<Tensor>,
    value: Option<Tensor>,
}
#[derive(Debug)]
pub(super) struct TransformerState {
    layers: Vec<AttentionState>,
}
impl TransformerState {
    pub(super) fn new(layers: usize) -> Self {
        Self {
            layers: (0..layers).map(|_| AttentionState::default()).collect(),
        }
    }
    #[cfg(test)]
    pub(super) fn compact_bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|layer| [&layer.key, &layer.value])
            .flatten()
            .map(|tensor| {
                assert_eq!(tensor.start_offset(), 0);
                assert!(tensor.layout().is_contiguous());
                assert_eq!(tensor.storage().num_bytes(), tensor.layout().numel() * size_of::<f32>());
                tensor.storage().num_bytes()
            })
            .sum()
    }
}

#[derive(Debug)]
pub(super) struct Transformer {
    config: TransformerConfig,
    frequencies: crate::rotary::Frequencies,
    input: Linear,
    layers: Vec<Layer>,
    norm: RmsNorm,
    output: Linear,
}
impl Transformer {
    pub(super) async fn load(
        v: VarBuilder,
        c: &TransformerConfig,
        rope: &crate::rotary::Rope,
        latent_dim: usize,
    ) -> Result<Self> {
        let epsilon = crate::weights::rms_epsilon(c.rms_norm_eps)?;
        ensure!(c.sliding_window > 0, "codec attention requires a nonempty window");
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            layers.push(Layer::load(v.pp(format!("layers.{i}")), c).await?);
        }
        Ok(Self {
            config: *c,
            frequencies: crate::rotary::Frequencies::from_config(&super::super::ROPE, rope, c.head_dim)?,
            input: linear_b(latent_dim, c.hidden_size, true, v.pp("input_proj")).await?,
            output: linear_b(c.hidden_size, latent_dim, true, v.pp("output_proj")).await?,
            norm: rms_norm(c.hidden_size, epsilon, v.pp("norm")).await?,
            layers,
        })
    }
    pub(super) async fn forward(&self, input: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        self.forward_inner(input, 0, None, observe).await
    }
    pub(super) async fn forward_stream(
        &self,
        input: &Tensor,
        position: usize,
        state: &mut TransformerState,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_inner(input, position, Some(state), observe).await
    }
    async fn forward_inner(
        &self,
        input: &Tensor,
        position: usize,
        mut state: Option<&mut TransformerState>,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let batch = input.layout().dim(0);
        let frames = input.layout().dim(1);
        let c = &self.config;
        let history = if state.is_some() {
            position.min(c.sliding_window - 1)
        } else {
            0
        };
        let keys = history + frames;
        let rotary = Rotary::new(&self.frequencies.inverse, position, frames, &input.device().to_owned()).await?;
        observe("pre_transformer.cos", &rotary.cos);
        observe("pre_transformer.sin", &rotary.sin);
        let values: Vec<_> = (0..frames)
            .flat_map(|i| {
                (0..keys).map(move |j| {
                    if j <= history + i && history + i - j < c.sliding_window {
                        0f32
                    } else {
                        f32::MIN
                    }
                })
            })
            .collect();
        let mask = Tensor::from_slice_on(&values, &[1, 1, frames, keys], &input.device().to_owned())
            .await?
            .broadcast_as(&[batch, 1, frames, keys])?;
        observe("pre_transformer.mask", &mask);
        let mut x = self.input.forward_single(input).await?;
        observe("pre_transformer.input_proj", &x);
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer
                .forward(
                    &x,
                    &rotary,
                    &mask,
                    state.as_deref_mut().map(|state| &mut state.layers[i]),
                    &format!("pre_transformer.layers.{i}"),
                    observe,
                )
                .await?;
        }
        x = self.norm.forward_single(&x).await?;
        observe("pre_transformer.norm", &x);
        x = self.output.forward_single(&x).await?;
        observe("pre_transformer.output_proj", &x);
        Ok(x)
    }
}

#[derive(Debug)]
struct Layer {
    activation: clumsy_nn::Activation,
    norm1: RmsNorm,
    norm2: RmsNorm,
    attention: Attention,
    gate: Linear,
    up: Linear,
    down: Linear,
    attention_scale: Weight,
    mlp_scale: Weight,
}
impl Layer {
    async fn load(v: VarBuilder, c: &TransformerConfig) -> Result<Self> {
        Ok(Self {
            norm1: rms_norm(c.hidden_size, c.rms_norm_eps, v.pp("input_layernorm")).await?,
            norm2: rms_norm(c.hidden_size, c.rms_norm_eps, v.pp("post_attention_layernorm")).await?,
            attention: Attention::load(v.pp("self_attn"), c).await?,
            activation: c.hidden_act,
            gate: linear_b(c.hidden_size, c.intermediate_size, false, v.pp("mlp.gate_proj")).await?,
            up: linear_b(c.hidden_size, c.intermediate_size, false, v.pp("mlp.up_proj")).await?,
            down: linear_b(c.intermediate_size, c.hidden_size, false, v.pp("mlp.down_proj")).await?,
            attention_scale: v
                .pp("self_attn_layer_scale")
                .with_group("layer_scale", async |v| {
                    dense_weight(&v, &[c.hidden_size], "scale").await
                })
                .await?,
            mlp_scale: v
                .pp("mlp_layer_scale")
                .with_group("layer_scale", async |v| {
                    dense_weight(&v, &[c.hidden_size], "scale").await
                })
                .await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        rotary: &Rotary,
        mask: &Tensor,
        state: Option<&mut AttentionState>,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let x = self.norm1.forward_single(input).await?;
        observe(&format!("{name}.input_layernorm"), &x);
        let x = self.attention.forward(&x, rotary, mask, state).await?;
        observe(&format!("{name}.self_attn"), &x);
        let x = scale(&x, &self.attention_scale).await?;
        observe(&format!("{name}.self_attn_layer_scale"), &x);
        let residual = input.add(&x).await?;
        let x = self.norm2.forward_single(&residual).await?;
        observe(&format!("{name}.post_attention_layernorm"), &x);
        let gate = self.gate.forward_single(&x).await?;
        let x = self
            .activation
            .forward_single(&gate)
            .await?
            .mul(&self.up.forward_single(&x).await?)
            .await?;
        let x = self.down.forward_single(&x).await?;
        observe(&format!("{name}.mlp"), &x);
        let x = scale(&x, &self.mlp_scale).await?;
        observe(&format!("{name}.mlp_layer_scale"), &x);
        let x = residual.add(&x).await?;
        observe(name, &x);
        Ok(x)
    }
}

#[derive(Debug)]
struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    window: usize,
}
impl Attention {
    async fn load(v: VarBuilder, c: &TransformerConfig) -> Result<Self> {
        let q = c
            .num_attention_heads
            .checked_mul(c.head_dim)
            .context("codec query width overflow")?;
        let kv = c
            .num_key_value_heads
            .checked_mul(c.head_dim)
            .context("codec KV width overflow")?;
        ensure!(
            c.num_attention_heads > 0
                && c.num_key_value_heads > 0
                && c.num_attention_heads.is_multiple_of(c.num_key_value_heads),
            "codec attention needs complete KV head groups"
        );
        Ok(Self {
            query: linear_b(c.hidden_size, q, c.attention_bias, v.pp("q_proj")).await?,
            key: linear_b(c.hidden_size, kv, c.attention_bias, v.pp("k_proj")).await?,
            value: linear_b(c.hidden_size, kv, c.attention_bias, v.pp("v_proj")).await?,
            output: linear_b(q, c.hidden_size, c.attention_bias, v.pp("o_proj")).await?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            dim: c.head_dim,
            window: c.sliding_window,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        rotary: &Rotary,
        mask: &Tensor,
        state: Option<&mut AttentionState>,
    ) -> Result<Tensor> {
        let batch = input.layout().dim(0);
        let frames = input.layout().dim(1);
        let shape = |heads| [batch, frames, heads, self.dim];
        let q = rotary
            .apply(
                &self
                    .query
                    .forward_single(input)
                    .await?
                    .reshape(&shape(self.heads))?
                    .permute(&[0, 2, 1, 3])?,
            )
            .await?;
        let k = rotary
            .apply(
                &self
                    .key
                    .forward_single(input)
                    .await?
                    .reshape(&shape(self.kv_heads))?
                    .permute(&[0, 2, 1, 3])?,
            )
            .await?;
        let v = self
            .value
            .forward_single(input)
            .await?
            .reshape(&shape(self.kv_heads))?
            .permute(&[0, 2, 1, 3])?;
        let (k, v) = if let Some(state) = state {
            let k = if let Some(previous) = &state.key {
                shape::cat(&[previous, &k], 2).await?
            } else {
                k
            };
            let v = if let Some(previous) = &state.value {
                shape::cat(&[previous, &v], 2).await?
            } else {
                v
            };
            let keys = k.layout().dim(2);
            let keep = (self.window - 1).min(keys);
            // Copy compact tails: a narrow contiguous view can otherwise keep
            // the entire previous chunk alive. Keys retain their absolute RoPE.
            state.key = if keep == 0 {
                None
            } else {
                Some(k.narrow(2, keys - keep, keep)?.copy().await?)
            };
            state.value = if keep == 0 {
                None
            } else {
                Some(v.narrow(2, keys - keep, keep)?.copy().await?)
            };
            (k, v)
        } else {
            (k, v)
        };
        let keys = k.layout().dim(2);
        let k = self.repeat_kv(&k, batch, keys).await?;
        let v = self.repeat_kv(&v, batch, keys).await?;
        // Eager donor scales the score product, not Q, and keeps F32 K/V.
        let scores = q
            .matmul(&k.transpose(2, 3)?, None)
            .await?
            .mul_scalar((self.dim as f64).powf(-0.5) as f32)
            .await?
            .add(mask)
            .await?;
        let output = scores
            .softmax(-1)
            .await?
            .matmul(&v, None)
            .await?
            .permute(&[0, 2, 1, 3])?
            .contiguous()
            .await?
            .reshape(&[batch, frames, self.heads * self.dim])?;
        self.output.forward_single(&output).await
    }
    async fn repeat_kv(&self, input: &Tensor, batch: usize, frames: usize) -> Result<Tensor> {
        input
            .unsqueeze(2)?
            .broadcast_as(&[batch, self.kv_heads, self.heads / self.kv_heads, frames, self.dim])?
            .contiguous()
            .await?
            .reshape(&[batch, self.heads, frames, self.dim])
    }
}

struct Rotary {
    cos: Tensor,
    sin: Tensor,
}
impl Rotary {
    async fn new(frequencies: &[f32], start: usize, frames: usize, device: &Device) -> Result<Self> {
        let angles: Vec<_> = (start..start + frames)
            .flat_map(|position| frequencies.iter().map(move |&frequency| position as f32 * frequency))
            .collect();
        let angles = Tensor::from_slice_on(&angles, &[1, frames, frequencies.len()], device).await?;
        let angles = shape::cat(&[&angles, &angles], 2).await?;
        Ok(Self {
            cos: angles.cos().await?,
            sin: angles.sin().await?,
        })
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        let half = input.layout().dim(3) / 2;
        let rotated = shape::cat(
            &[&input.narrow(3, half, half)?.neg().await?, &input.narrow(3, 0, half)?],
            3,
        )
        .await?;
        input
            .mul(&self.cos.unsqueeze(1)?)
            .await?
            .add(&rotated.mul(&self.sin.unsqueeze(1)?).await?)
            .await
    }
}
