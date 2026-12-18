//! Whisper's pre-normalized F32 blocks and NCL convolution adapters.
// Adapted from Hugging Face Transformers 5.20.1, models/whisper/modeling_whisper.py.
// Copyright 2022 The OpenAI Authors and The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: existing F32 Tensor/NN operations and scoped resident weight ownership.
use super::{
    BlockConfig,
    LAYER_NORM_EPSILON,
    LayerNorm,
    Linear,
    Module,
    Result,
    Tensor,
    VarBuilder,
    Weight,
    dense_weight,
    f32_linear,
    layer_norm,
};
use clumsy_nn::{
    Conv1dConfig,
    Conv1dPadding,
};
use clumsy_tensor::operation::spatial;

#[derive(Debug)]
pub(super) struct Conv {
    weight: Weight,
    bias: Weight,
    config: Conv1dConfig,
    channels: usize,
}
impl Conv {
    pub(super) async fn load(v: VarBuilder, input: usize, output: usize, stride: usize) -> Result<Self> {
        Ok(Self {
            weight: dense_weight(&v, &[output, input, 3], "weight").await?,
            bias: dense_weight(&v, &[output], "bias").await?,
            config: Conv1dConfig {
                stride,
                padding: Conv1dPadding::Explicit([1, 1]),
                ..Default::default()
            },
            channels: output,
        })
    }
    pub(super) async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let weight = self.weight.acquire().await?;
        let bias = self.bias.acquire().await?;
        let result = async {
            spatial::conv1d(input, &weight, self.config)
                .await?
                .add(&bias.reshape(&[1, self.channels, 1])?)
                .await
        }
        .await;
        weight.finish().await?;
        bias.finish().await?;
        result
    }
}

#[derive(Debug)]
pub(super) struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    heads: usize,
    head_dim: usize,
}
pub(super) struct ProjectedKv {
    key: Tensor,
    value: Tensor,
}

pub(super) enum AttentionInput<'a> {
    Hidden(&'a Tensor),
    Projected(&'a ProjectedKv),
}

impl Attention {
    async fn load(v: VarBuilder, width: usize, heads: usize) -> Result<Self> {
        Ok(Self {
            query: f32_linear(width, width, true, v.pp("q_proj")).await?,
            key: f32_linear(width, width, false, v.pp("k_proj")).await?,
            value: f32_linear(width, width, true, v.pp("v_proj")).await?,
            output: f32_linear(width, width, true, v.pp("out_proj")).await?,
            heads,
            head_dim: width / heads,
        })
    }
    async fn project_kv(&self, context: &Tensor) -> Result<ProjectedKv> {
        let keys = context.layout().dim(0);
        let key = self
            .key
            .forward_single(context)
            .await?
            .reshape(&[keys, self.heads, self.head_dim])?
            .permute(&[1, 0, 2])?
            .contiguous()
            .await?;
        let value = self
            .value
            .forward_single(context)
            .await?
            .reshape(&[keys, self.heads, self.head_dim])?
            .permute(&[1, 0, 2])?
            .contiguous()
            .await?;
        Ok(ProjectedKv { key, value })
    }
    async fn forward(&self, input: &Tensor, context: AttentionInput<'_>, mask: Option<&Tensor>) -> Result<Tensor> {
        let rows = input.layout().dim(0);
        // HF Whisper scales the projected query before the dot product. Its
        // eager attention receives scaling=1.0; moving this multiplication to
        // the score tensor changes F32 rounding. Shared SDPA uses BF16 K/V.
        let query = self
            .query
            .forward_single(input)
            .await?
            .mul_scalar((self.head_dim as f64).powf(-0.5) as f32)
            .await?
            .reshape(&[rows, self.heads, self.head_dim])?
            .permute(&[1, 0, 2])?
            .contiguous()
            .await?;
        let fresh;
        let kv = match context {
            AttentionInput::Hidden(hidden) => {
                fresh = self.project_kv(hidden).await?;
                &fresh
            }
            AttentionInput::Projected(kv) => kv,
        };
        let scores = query.matmul(&kv.key.transpose(1, 2)?, None).await?;
        let scores = match mask {
            Some(mask) => scores.add(mask).await?,
            None => scores,
        };
        let probabilities = scores.softmax(-1).await?;
        let context = probabilities
            .matmul(&kv.value, None)
            .await?
            .permute(&[1, 0, 2])?
            .contiguous()
            .await?
            .reshape(&[rows, self.heads * self.head_dim])?;
        self.output.forward_single(&context).await
    }
}

#[derive(Debug)]
struct FeedForward {
    activation: clumsy_nn::Activation,
    norm: LayerNorm,
    first: Linear,
    second: Linear,
}
impl FeedForward {
    async fn load(v: VarBuilder, width: usize, intermediate: usize, activation: clumsy_nn::Activation) -> Result<Self> {
        Ok(Self {
            activation,
            norm: layer_norm(width, LAYER_NORM_EPSILON, v.pp("final_layer_norm")).await?,
            first: f32_linear(width, intermediate, true, v.pp("fc1")).await?,
            second: f32_linear(intermediate, width, true, v.pp("fc2")).await?,
        })
    }
    async fn forward(&self, input: &Tensor, name: &str, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let normalized = self.norm.forward_single(input).await?;
        observe(&format!("{name}.final_layer_norm"), &normalized);
        let hidden = self.first.forward_single(&normalized).await?;
        observe(&format!("{name}.fc1"), &hidden);
        let hidden = self.activation.forward_single(&hidden).await?;
        observe(&format!("{name}.fc1_activation"), &hidden);
        let hidden = self.second.forward_single(&hidden).await?;
        observe(&format!("{name}.fc2"), &hidden);
        let output = input.add(&hidden).await?;
        observe(&format!("{name}.output"), &output);
        Ok(output)
    }
}

#[derive(Debug)]
pub(super) struct EncoderLayer {
    norm: LayerNorm,
    attention: Attention,
    feed_forward: FeedForward,
}
impl EncoderLayer {
    pub(super) async fn load(v: VarBuilder, c: BlockConfig) -> Result<Self> {
        v.with_group("encoder_layer", async |v| {
            Ok(Self {
                norm: layer_norm(c.width, LAYER_NORM_EPSILON, v.pp("self_attn_layer_norm")).await?,
                attention: Attention::load(v.pp("self_attn"), c.width, c.heads).await?,
                feed_forward: FeedForward::load(v, c.width, c.ffn_dim, c.activation).await?,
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
        let normalized = self.norm.forward_single(input).await?;
        observe(&format!("{name}.self_attn_layer_norm"), &normalized);
        let attended = self
            .attention
            .forward(&normalized, AttentionInput::Hidden(&normalized), None)
            .await?;
        observe(&format!("{name}.self_attn"), &attended);
        self.feed_forward
            .forward(&input.add(&attended).await?, name, observe)
            .await
    }
}

#[derive(Debug)]
pub(super) struct DecoderLayer {
    self_norm: LayerNorm,
    self_attention: Attention,
    cross_norm: LayerNorm,
    cross_attention: Attention,
    feed_forward: FeedForward,
}
impl DecoderLayer {
    pub(super) async fn project_encoder(&self, encoder: &Tensor) -> Result<ProjectedKv> {
        self.cross_attention.project_kv(encoder).await
    }
    pub(super) async fn load(v: VarBuilder, c: BlockConfig) -> Result<Self> {
        v.with_group("decoder_layer", async |v| {
            Ok(Self {
                self_norm: layer_norm(c.width, LAYER_NORM_EPSILON, v.pp("self_attn_layer_norm")).await?,
                self_attention: Attention::load(v.pp("self_attn"), c.width, c.heads).await?,
                cross_norm: layer_norm(c.width, LAYER_NORM_EPSILON, v.pp("encoder_attn_layer_norm")).await?,
                cross_attention: Attention::load(v.pp("encoder_attn"), c.width, c.heads).await?,
                feed_forward: FeedForward::load(v, c.width, c.ffn_dim, c.activation).await?,
            })
        })
        .await
    }
    pub(super) async fn forward(
        &self,
        input: &Tensor,
        encoder: AttentionInput<'_>,
        mask: &Tensor,
        name: &str,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let normalized = self.self_norm.forward_single(input).await?;
        observe(&format!("{name}.self_attn_layer_norm"), &normalized);
        let attended = self
            .self_attention
            .forward(&normalized, AttentionInput::Hidden(&normalized), Some(mask))
            .await?;
        observe(&format!("{name}.self_attn"), &attended);
        let hidden = input.add(&attended).await?;
        let normalized = self.cross_norm.forward_single(&hidden).await?;
        observe(&format!("{name}.encoder_attn_layer_norm"), &normalized);
        let attended = self.cross_attention.forward(&normalized, encoder, None).await?;
        observe(&format!("{name}.encoder_attn"), &attended);
        self.feed_forward
            .forward(&hidden.add(&attended).await?, name, observe)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whisper::Config;
    use clumsy_nn::{
        DType,
        Device,
        VarStore,
    };

    #[clumsy_compute_macros::test]
    async fn asymmetric_whisper_blocks_use_their_own_geometry() -> Result<()> {
        let config = Config::from_json(serde_json::json!({
            "model_type":"whisper", "vocab_size":32, "num_mel_bins":80, "d_model":16,
            "encoder_layers":1, "decoder_layers":1, "encoder_attention_heads":2, "decoder_attention_heads":4,
            "encoder_ffn_dim":24, "decoder_ffn_dim":32, "activation_function":"gelu",
            "max_source_positions":4, "max_target_positions":4,
            "decoder_start_token_id":1, "eos_token_id":2, "pad_token_id":2, "bos_token_id":1
        }))?;
        let v = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu);
        let encoder = EncoderLayer::load(v.pp("encoder"), config.encoder_block()).await?;
        let decoder = DecoderLayer::load(v.pp("decoder"), config.decoder_block()).await?;
        let rows = Tensor::from_slice_on(&[0f32; 48], &[3, 16], &Device::Cpu).await?;
        assert_eq!(encoder.attention.project_kv(&rows).await?.key.shape(), [2, 3, 8]);
        assert_eq!(decoder.self_attention.project_kv(&rows).await?.key.shape(), [4, 3, 4]);
        assert_eq!(decoder.project_encoder(&rows).await?.key.shape(), [4, 3, 4]);
        assert_eq!(encoder.feed_forward.first.forward_single(&rows).await?.shape(), [3, 24]);
        assert_eq!(decoder.feed_forward.first.forward_single(&rows).await?.shape(), [3, 32]);
        Ok(())
    }
}
