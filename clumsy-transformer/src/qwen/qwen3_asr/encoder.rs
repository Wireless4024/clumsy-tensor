// Adapted from Transformers 5.20.1 models/qwen3_asr/modeling_qwen3_asr.py.
// Copyright 2026 The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: checked batch-one composition, bounded chunk workspace, explicit
// valid lengths, shared native operations and placement-owned weight leases.
use super::{
    AudioConfig,
    config::{
        AudioBlock,
        audio_rows,
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Conv2dConfig,
    DType,
    Device,
    LayerNorm,
    Linear,
    Module,
    Result,
    Tensor,
    VarBuilder,
    Weight,
    layer_norm,
    linear_b,
    sdpa_noncausal,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::operation::spatial;

struct Conv {
    weight: Weight,
    bias: Weight,
}
impl Conv {
    async fn load(v: VarBuilder, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            weight: v
                .get_weight(&[output, input, 3, 3], "weight", Default::default())
                .await?,
            bias: v.get_weight(&[output], "bias", Default::default()).await?,
        })
    }
    async fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let weight = self.weight.acquire().await?;
        let bias = self.bias.acquire().await?;
        let result = async {
            spatial::conv2d(
                x,
                &weight,
                Conv2dConfig {
                    stride: [2, 2],
                    padding: [[1, 1], [1, 1]],
                    ..Default::default()
                },
            )
            .await?
            .add(&bias.reshape(&[1, bias.numel(), 1, 1])?)
            .await
        }
        .await;
        bias.finish().await?;
        weight.finish().await?;
        result
    }
}

pub(super) struct Encoder {
    conv: [Conv; 3],
    conv_out: Linear,
    layers: Vec<Layer>,
    post: LayerNorm,
    project1: Linear,
    project2: Linear,
}
impl Encoder {
    pub async fn load(v: VarBuilder, c: &AudioConfig) -> Result<Self> {
        let (conv, conv_out) = v
            .pp("audio_tower")
            .with_group("audio_convolutions", async |v| {
                let d = c.downsample_hidden_size;
                Ok((
                    [
                        Conv::load(v.pp("conv2d1"), 1, d).await?,
                        Conv::load(v.pp("conv2d2"), d, d).await?,
                        Conv::load(v.pp("conv2d3"), d, d).await?,
                    ],
                    linear_b(
                        d.checked_mul(16).context("ASR flattened convolution width overflow")?,
                        c.d_model,
                        false,
                        v.pp("conv_out"),
                    )
                    .await?,
                ))
            })
            .await?;
        // The sinusoidal table uses two equal halves and divides by half - 1.
        ensure!(
            c.d_model >= 4 && c.d_model.is_multiple_of(2) && c.max_position_embeddings >= 13,
            "ASR chunk positions require an even width of at least four and thirteen rows"
        );
        ensure!(
            c.n_window_infer != 0 && c.n_window_infer.is_multiple_of(100),
            "ASR attention windows must cover whole 100-frame chunks"
        );
        let mut layers = Vec::new();
        let block = c.block();
        for index in 0..c.encoder_layers {
            layers.push(Layer::load(v.pp(format!("audio_tower.layers.{index}")), block).await?);
        }
        let post = layer_norm(c.d_model, 1e-5, v.pp("audio_tower.ln_post")).await?;
        let (project1, project2) = v
            .pp("multi_modal_projector")
            .with_group("audio_projector", async |v| {
                Ok((
                    linear_b(c.d_model, c.d_model, true, v.pp("linear_1"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                    linear_b(c.d_model, c.output_dim, true, v.pp("linear_2"))
                        .await?
                        .with_bf16_bias_before_rounding(),
                ))
            })
            .await?;
        Ok(Self {
            conv,
            conv_out,
            layers,
            post,
            project1,
            project2,
        })
    }
    pub async fn forward(
        &self,
        features: &Tensor,
        valid: usize,
        c: &AudioConfig,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let positions = positions(c.d_model, &features.device().to_owned()).await?;
        observe("positions", &positions);
        let mut chunks = Vec::with_capacity(valid.div_ceil(100));
        for index in 0..valid.div_ceil(100) {
            // Preserve the full padded receptive field through all three biased
            // convolutions. Only the final projected rows are cropped.
            let mut x = features.narrow(1, index * 100, 100)?.unsqueeze(0)?.unsqueeze(0)?;
            for (stage, conv) in self.conv.iter().enumerate() {
                x = conv.forward(&x).await?;
                observe(&format!("chunk.{index}.conv{}", stage + 1), &x);
                x = x.gelu_erf().await?;
                observe(&format!("chunk.{index}.gelu{}", stage + 1), &x);
            }
            let x = x
                .permute(&[0, 3, 1, 2])?
                .contiguous()
                .await?
                .reshape(&[13, c.downsample_hidden_size * 16])?;
            observe(&format!("chunk.{index}.flatten"), &x);
            let x = self.conv_out.forward_single(&x).await?;
            observe(&format!("chunk.{index}.projection"), &x);
            let x = x.add(&positions).await?;
            observe(&format!("chunk.{index}.positioned"), &x);
            let rows = (valid - index * 100).min(100).div_ceil(8);
            chunks.push(x.narrow(0, 0, rows)?);
        }
        let mut hidden = shape::cat(&chunks, 0).await?;
        drop(chunks);
        observe("packed", &hidden);
        let block = c.block();
        debug_assert_eq!(hidden.layout().dim(0), audio_rows(valid)?);
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = layer
                .forward(&hidden, block, &mut |name, x| {
                    observe(&format!("layers.{index}.{name}"), x)
                })
                .await?;
            observe(&format!("layers.{index}"), &hidden);
        }
        hidden = self.post.forward_single(&hidden).await?;
        observe("ln_post", &hidden);
        hidden = self.project1.forward_single(&hidden).await?;
        observe("projector.linear_1", &hidden);
        hidden = c.activation_function.forward_single(&hidden).await?;
        observe("projector.activation", &hidden);
        hidden = self.project2.forward_single(&hidden).await?;
        observe("projector.linear_2", &hidden);
        Ok(hidden)
    }
}

async fn positions(width: usize, device: &Device) -> Result<Tensor> {
    let half = width / 2;
    let increment = (10000f64.ln() / (half - 1) as f64) as f32;
    let scales = (0..half).map(|i| (-increment * i as f32).exp()).collect::<Vec<_>>();
    let mut values = Vec::with_capacity(13 * width);
    for time in 0..13 {
        values.extend(scales.iter().map(|&v| (time as f32 * v).sin()));
        values.extend(scales.iter().map(|&v| (time as f32 * v).cos()));
    }
    Tensor::from_vec(values, &[13, width])?
        .to_dtype(DType::BF16)
        .await?
        .to_device(device)
        .await
}

struct Layer {
    norm1: LayerNorm,
    norm2: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc1: Linear,
    fc2: Linear,
}
impl Layer {
    async fn load(v: VarBuilder, c: AudioBlock) -> Result<Self> {
        ensure!(
            c.heads > 0 && c.width.is_multiple_of(c.heads),
            "ASR audio attention heads must divide the encoder width"
        );
        v.with_group("audio_encoder_layer", async |v| {
            let h = c.width;
            Ok(Self {
                norm1: layer_norm(h, 1e-5, v.pp("self_attn_layer_norm")).await?,
                norm2: layer_norm(h, 1e-5, v.pp("final_layer_norm")).await?,
                q: linear_b(h, h, true, v.pp("self_attn.q_proj"))
                    .await?
                    .with_bf16_bias_before_rounding(),
                k: linear_b(h, h, true, v.pp("self_attn.k_proj"))
                    .await?
                    .with_bf16_bias_before_rounding(),
                v: linear_b(h, h, true, v.pp("self_attn.v_proj"))
                    .await?
                    .with_bf16_bias_before_rounding(),
                o: linear_b(h, h, true, v.pp("self_attn.out_proj"))
                    .await?
                    .with_bf16_bias_before_rounding(),
                fc1: linear_b(h, c.intermediate, true, v.pp("fc1"))
                    .await?
                    .with_bf16_bias_before_rounding(),
                fc2: linear_b(c.intermediate, h, true, v.pp("fc2"))
                    .await?
                    .with_bf16_bias_before_rounding(),
            })
        })
        .await
    }
    async fn forward(&self, x: &Tensor, c: AudioBlock, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let norm = self.norm1.forward_single(x).await?;
        observe("self_attn_layer_norm", &norm);
        let rows = x.layout().dim(0);
        let head = c.width / c.heads;
        let q = self.q.forward_single(&norm).await?;
        let k = self.k.forward_single(&norm).await?;
        let v = self.v.forward_single(&norm).await?;
        observe("self_attn.q_proj", &q);
        observe("self_attn.k_proj", &k);
        observe("self_attn.v_proj", &v);
        let shape = [rows, c.heads, head];
        let (q, k, v) = (q.reshape(&shape)?, k.reshape(&shape)?, v.reshape(&shape)?);
        let window = c.window_rows;
        let mut output = Vec::with_capacity(rows.div_ceil(window));
        for start in (0..rows).step_by(window) {
            let count = (rows - start).min(window);
            output.push(
                sdpa_noncausal(
                    &q.narrow(0, start, count)?,
                    &k.narrow(0, start, count)?,
                    &v.narrow(0, start, count)?,
                    (head as f64).powf(-0.5) as f32,
                )
                .await?,
            );
        }
        let attention = shape::cat(&output, 0).await?.reshape(&[rows, c.width])?;
        observe("self_attn.attention", &attention);
        let attention = self.o.forward_single(&attention).await?;
        observe("self_attn.out_proj", &attention);
        let residual = x.add(&attention).await?;
        let norm = self.norm2.forward_single(&residual).await?;
        observe("final_layer_norm", &norm);
        let hidden = self.fc1.forward_single(&norm).await?;
        observe("fc1", &hidden);
        let hidden = c.activation.forward_single(&hidden).await?;
        observe("activation", &hidden);
        let hidden = self.fc2.forward_single(&hidden).await?;
        observe("fc2", &hidden);
        residual.add(&hidden).await
    }
}
