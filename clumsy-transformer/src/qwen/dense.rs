// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py. See THIRD_PARTY_NOTICES.md.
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
// Changes: shared BF16 tensor/NN operations, explicit head geometry, request-local
// paged history and observational outputs for unpadded speech sequences.
use crate::rotary::{
    Frequencies,
    Rope,
    RopeClass,
};
use crate::weights::Bf16RmsNorm;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Bf16PagedKv,
    DType,
    Device,
    KvSequence,
    Linear,
    Module,
    PagedBatch,
    Result,
    Tensor,
    VarBuilder,
    linear_b,
};
use clumsy_tensor::operation::shape;

/// Full-causal dense Qwen arithmetic; wrappers validate checkpoint-specific
/// metadata. The norms and the rotary refuse an epsilon, base or head width
/// they cannot compute with when the stack is loaded.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub hidden_act: clumsy_nn::Activation,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub attention_bias: bool,
}

impl Config {
    pub fn cache_bytes(&self, positions: usize) -> Result<u64> {
        [
            self.num_hidden_layers,
            2,
            positions,
            self.num_key_value_heads,
            self.head_dim,
        ]
        .into_iter()
        .try_fold(2u64, |bytes, n| bytes.checked_mul(n as u64))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .context("Qwen KV byte extent overflow")
    }
}

/// Each slab belongs to one request. Only `position` publishes a valid prefix;
/// failed appends can leave private tail writes, which the next append overwrites.
pub(crate) struct Cache {
    kv: Bf16PagedKv,
    blocks: Vec<u32>,
    pub position: usize,
    capacity: usize,
}
impl Cache {
    /// Physical backing for a request, including the tail of its last page.
    pub(crate) fn bytes(c: &Config, capacity: usize) -> Result<u64> {
        c.cache_bytes(
            capacity
                .checked_next_multiple_of(16)
                .context("Qwen cache page extent overflow")?,
        )
    }
    pub async fn new(c: &Config, capacity: usize, device: &Device) -> Result<Self> {
        ensure!(
            capacity > 0 && capacity <= c.max_position_embeddings,
            "Qwen cache capacity outside model context"
        );
        Self::bytes(c, capacity)?;
        let count = u32::try_from(capacity.div_ceil(16))?;
        Ok(Self {
            kv: Bf16PagedKv::new(
                c.num_hidden_layers,
                count,
                16,
                c.num_key_value_heads,
                c.head_dim,
                device,
            )
            .await?,
            blocks: (0..count).collect(),
            position: 0,
            capacity,
        })
    }
    pub fn reset(&mut self) {
        self.position = 0;
    }
    pub fn validate_append(&self, count: usize) -> Result<()> {
        ensure!(
            count > 0 && self.position.checked_add(count).is_some_and(|end| end <= self.capacity),
            "Qwen append exceeds cache capacity"
        );
        Ok(())
    }
    pub fn publish(&mut self, count: usize) -> Result<()> {
        self.validate_append(count)?;
        self.position += count;
        Ok(())
    }
}

/// Rows of one sequence in a paged history its caller owns: `batch` describes
/// the rows a call appends, and this stack's layers are the cache's layers from
/// `first` on.
pub(crate) struct History<'a> {
    pub kv: &'a mut Bf16PagedKv,
    pub batch: &'a PagedBatch,
    pub first: usize,
    /// Positions a query sees, counting its own; `None` is the whole prefix.
    pub window: Option<u32>,
}

pub(crate) const ROPE: RopeClass = RopeClass::TEXT;

pub(crate) struct Transformer {
    frequencies: Frequencies,
    layers: Vec<PlacedLayer>,
    norm: Bf16RmsNorm,
    replay: bool,
}
impl Transformer {
    pub async fn load(v: VarBuilder, c: &Config, rope: &Rope) -> Result<Self> {
        Self::load_with_norm_dtypes(v, c, rope, DType::BF16, &vec![[DType::BF16; 4]; c.num_hidden_layers]).await
    }
    /// Packed archives keep normalization vectors dense in their stored dtype.
    pub async fn load_with_norm_dtypes(
        v: VarBuilder,
        c: &Config,
        rope: &Rope,
        final_norm: DType,
        norms: &[[DType; 4]],
    ) -> Result<Self> {
        ensure!(
            norms.len() == c.num_hidden_layers,
            "Qwen norm inventory differs from layer count"
        );
        let mut layers = Vec::new();
        for (i, &dtypes) in norms.iter().enumerate() {
            layers.push(PlacedLayer::load(v.pp(format!("layers.{i}")), c, dtypes).await?);
        }
        let frequencies = Frequencies::from_config(&ROPE, rope, c.head_dim)?;
        let norm = Bf16RmsNorm::load(
            c.hidden_size,
            f64::from(c.rms_norm_eps),
            v.pp("norm").with_dtype(final_norm),
        )
        .await?;
        Ok(Self {
            layers,
            norm,
            frequencies,
            replay: false,
        })
    }
    /// Run uncached layers as activation-checkpoint regions, recomputed during
    /// backward instead of retained. The owner enables this for a LoRA load only.
    /// A replayed layer reports its output to an observer, not its interior values.
    pub fn set_activation_checkpointing(&mut self, enabled: bool) {
        self.replay = enabled;
    }
    /// Leaves length publication to the caller, after its output projection and
    /// execution completion succeed. No state from another sequence is accepted.
    pub async fn forward(
        &self,
        input: &Tensor,
        c: &Config,
        mut cache: Option<&mut Cache>,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let count = input.layout().dim(0);
        let start = cache.as_ref().map_or(0, |cache| cache.position);
        ensure!(
            count > 0
                && start
                    .checked_add(count)
                    .is_some_and(|end| end <= c.max_position_embeddings),
            "Qwen sequence exceeds position capacity"
        );
        let batch = if let Some(cache) = cache.as_ref() {
            cache.validate_append(count)?;
            Some(
                cache
                    .kv
                    .prepare(&[KvSequence {
                        position: u32::try_from(start)?,
                        count,
                        blocks: &cache.blocks,
                    }])
                    .await?,
            )
        } else {
            None
        };
        let rotary = Rotary::new(&self.frequencies.inverse, start, count, &input.device().to_owned()).await?;
        observe("rotary.cos", &rotary.cos);
        observe("rotary.sin", &rotary.sin);
        let replay = self.replay && cache.is_none();
        let mut hidden = input.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            hidden = if replay {
                layer
                    .group
                    .execute(std::slice::from_ref(&hidden), false, async |inputs| {
                        layer.checkpoint(&inputs[0], &rotary, c).await
                    })
                    .await?
            } else {
                let history = cache
                    .as_deref_mut()
                    .map(|cache| (&mut cache.kv, batch.as_ref().unwrap(), i, None));
                layer
                    .body
                    .forward(&hidden, &rotary, c, history, &mut |name, value| {
                        observe(&format!("layers.{i}.{name}"), value)
                    })
                    .await?
            };
            observe(&format!("layers.{i}"), &hidden);
        }
        observe("pre_norm", &hidden);
        let output = self.norm.forward_single(&hidden).await?;
        observe("norm", &output);
        Ok(output)
    }
    /// Run query rows over `history`, appending their keys and values to it, and
    /// return the normalized output rows. `rotary` holds the tables of the rows'
    /// positions. Publication of those rows is the history owner's.
    pub async fn forward_queries(
        &self,
        input: &Tensor,
        c: &Config,
        rotary: &Rotary,
        history: &mut History<'_>,
    ) -> Result<Tensor> {
        let mut hidden = input.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let view = (&mut *history.kv, history.batch, history.first + i, history.window);
            hidden = layer
                .body
                .forward(&hidden, rotary, c, Some(view), &mut |_, _| {})
                .await?;
        }
        self.norm.forward_single(&hidden).await
    }
    /// Append to `history` the keys and values of `context` rows, whose
    /// positions `rotary` holds the tables of. The rows are attention context
    /// only: every layer projects the same rows with its key and value
    /// projections, and none of them passes through a layer.
    pub async fn append_context(
        &self,
        context: &Tensor,
        c: &Config,
        rotary: &Rotary,
        history: &mut History<'_>,
    ) -> Result<()> {
        let n = context.layout().dim(0);
        let shape = [n, c.num_key_value_heads, c.head_dim];
        for (i, layer) in self.layers.iter().enumerate() {
            let layer = &layer.body;
            let key = layer.key.forward_single(context).await?.reshape(&shape)?;
            let key = rotary.apply(&layer.key_norm.forward_single(&key).await?).await?;
            let value = layer.value.forward_single(context).await?.reshape(&shape)?;
            history
                .kv
                .append_kv(history.first + i, history.batch, &key, &value)
                .await?;
        }
        Ok(())
    }
}

struct Layer {
    input_norm: Bf16RmsNorm,
    post_norm: Bf16RmsNorm,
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
/// A layer with the residency group and builder that block replay rebuilds it from.
struct PlacedLayer {
    group: clumsy_nn::ExecutionGroup,
    variables: VarBuilder,
    norms: [DType; 4],
    body: Layer,
}
impl PlacedLayer {
    async fn load(variables: VarBuilder, c: &Config, norms: [DType; 4]) -> Result<Self> {
        variables
            .with_group("decoder_layer", async |v| {
                Ok(Self {
                    group: v.execution_group()?.context("missing layer group")?,
                    variables: variables.clone(),
                    norms,
                    body: Layer::build(&v, c, norms).await?,
                })
            })
            .await
    }
    /// Run the layer as an activation-checkpoint region whose ports are the hidden
    /// rows, the rotary tables, and the group's weights and adapter factors.
    async fn checkpoint(&self, input: &Tensor, rotary: &Rotary, c: &Config) -> Result<Tensor> {
        const WEIGHTS: usize = 3;
        let (weights, bind) = self.group.lora_replay_inputs(&self.variables)?;
        let mut ports = vec![input.clone(), rotary.cos.clone(), rotary.sin.clone()];
        ports.extend(weights);
        let (config, norms) = (*c, self.norms);
        let [output] = clumsy_nn::activation_checkpoint::inferred_region(&ports, async move |ports| {
            let body = Layer::build(&bind(&ports[WEIGHTS..])?, &config, norms).await?;
            let rotary = Rotary {
                cos: ports[1].clone(),
                sin: ports[2].clone(),
                paired: false,
            };
            Ok([body.forward(&ports[0], &rotary, &config, None, &mut |_, _| {}).await?])
        })
        .await?;
        Ok(output)
    }
}
impl Layer {
    async fn build(v: &VarBuilder, c: &Config, norms: [DType; 4]) -> Result<Self> {
        let h = c.hidden_size;
        let q = c
            .num_attention_heads
            .checked_mul(c.head_dim)
            .context("Qwen query width overflow")?;
        let kv = c
            .num_key_value_heads
            .checked_mul(c.head_dim)
            .context("Qwen KV width overflow")?;
        let eps = f64::from(c.rms_norm_eps);
        Ok(Self {
            input_norm: Bf16RmsNorm::load(h, eps, v.pp("input_layernorm").with_dtype(norms[0])).await?,
            post_norm: Bf16RmsNorm::load(h, eps, v.pp("post_attention_layernorm").with_dtype(norms[1])).await?,
            query: linear_b(h, q, c.attention_bias, v.pp("self_attn.q_proj"))
                .await?
                .with_bf16_bias_before_rounding(),
            key: linear_b(h, kv, c.attention_bias, v.pp("self_attn.k_proj"))
                .await?
                .with_bf16_bias_before_rounding(),
            value: linear_b(h, kv, c.attention_bias, v.pp("self_attn.v_proj"))
                .await?
                .with_bf16_bias_before_rounding(),
            output: linear_b(q, h, c.attention_bias, v.pp("self_attn.o_proj"))
                .await?
                .with_bf16_bias_before_rounding(),
            query_norm: Bf16RmsNorm::load(c.head_dim, eps, v.pp("self_attn.q_norm").with_dtype(norms[2])).await?,
            key_norm: Bf16RmsNorm::load(c.head_dim, eps, v.pp("self_attn.k_norm").with_dtype(norms[3])).await?,
            gate: linear_b(h, c.intermediate_size, false, v.pp("mlp.gate_proj")).await?,
            up: linear_b(h, c.intermediate_size, false, v.pp("mlp.up_proj")).await?,
            down: linear_b(c.intermediate_size, h, false, v.pp("mlp.down_proj")).await?,
        })
    }
    async fn forward(
        &self,
        input: &Tensor,
        rotary: &Rotary,
        c: &Config,
        history: Option<(&mut Bf16PagedKv, &PagedBatch, usize, Option<u32>)>,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let n = input.layout().dim(0);
        let norm = self.input_norm.forward_single(input).await?;
        observe("input_layernorm", &norm);
        let q = self.query.forward_single(&norm).await?;
        let k = self.key.forward_single(&norm).await?;
        let v = self.value.forward_single(&norm).await?;
        observe("self_attn.q_proj", &q);
        observe("self_attn.k_proj", &k);
        observe("self_attn.v_proj", &v);
        let q = self
            .query_norm
            .forward_single(&q.reshape(&[n, c.num_attention_heads, c.head_dim])?)
            .await?;
        let k = self
            .key_norm
            .forward_single(&k.reshape(&[n, c.num_key_value_heads, c.head_dim])?)
            .await?;
        observe("self_attn.q_norm", &q);
        observe("self_attn.k_norm", &k);
        let q = rotary.apply(&q).await?;
        let k = rotary.apply(&k).await?;
        let v = v.reshape(&[n, c.num_key_value_heads, c.head_dim])?;
        observe("self_attn.rotary_q", &q);
        observe("self_attn.rotary_k", &k);
        let scale = (c.head_dim as f64).powf(-0.5) as f32;
        let attention = if let Some((cache, batch, index, window)) = history {
            cache.append_kv(index, batch, &k, &v).await?;
            cache.attention(index, batch, &q, scale, window).await?
        } else {
            clumsy_nn::sdpa(&q, &k, &v, 0, scale, None).await?
        };
        observe("self_attn.attention", &attention);
        let attention = self
            .output
            .forward_single(&attention.reshape(&[n, c.num_attention_heads * c.head_dim])?)
            .await?;
        observe("self_attn.o_proj", &attention);
        let residual = input.add(&attention).await?;
        let norm = self.post_norm.forward_single(&residual).await?;
        observe("post_attention_layernorm", &norm);
        let gate = self.gate.forward_single(&norm).await?;
        let up = self.up.forward_single(&norm).await?;
        observe("mlp.gate_proj", &gate);
        observe("mlp.up_proj", &up);
        let mlp = self
            .down
            .forward_single(&c.hidden_act.forward_single(&gate).await?.mul(&up).await?)
            .await?;
        observe("mlp.down_proj", &mlp);
        residual.add(&mlp).await
    }
}

/// Rotation tables of consecutive positions. Unpaired tables hold one
/// `[count, 1, head_dim / 2]` cosine and sine per pair of channels. Paired
/// tables cover the whole head, `[cos, cos]` and `[-sin, sin]`, and rotate a
/// row with half the operations and the same products and sums.
pub(crate) struct Rotary {
    cos: Tensor,
    sin: Tensor,
    paired: bool,
}
impl Rotary {
    async fn new(frequencies: &[f32], start: usize, count: usize, device: &Device) -> Result<Self> {
        let half = frequencies.len();
        let mut angles = Vec::new();
        angles.try_reserve_exact(count.checked_mul(half).context("Qwen rotary extent overflow")?)?;
        angles.extend(
            (start..start + count)
                .flat_map(|position| frequencies.iter().map(move |&frequency| position as f32 * frequency)),
        );
        let angles = Tensor::from_slice_on(&angles, &[count, 1, half], device).await?;
        Ok(Self {
            cos: angles.cos().await?.to_dtype(DType::BF16).await?,
            sin: angles.sin().await?.to_dtype(DType::BF16).await?,
            paired: false,
        })
    }
    /// Paired tables of `count` positions from `start` on.
    pub async fn paired(stack: &Transformer, start: usize, count: usize, device: &Device) -> Result<Self> {
        let Self { cos, sin, .. } = Self::new(&stack.frequencies.inverse, start, count, device).await?;
        Ok(Self {
            cos: shape::cat(&[&cos, &cos], 2).await?,
            sin: shape::cat(&[&sin.neg().await?, &sin], 2).await?,
            paired: true,
        })
    }
    /// Paired tables a caller holds, as [`Self::tables`] returned them.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub fn from_paired(cos: Tensor, sin: Tensor) -> Self {
        Self { cos, sin, paired: true }
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub fn tables(&self) -> [&Tensor; 2] {
        [&self.cos, &self.sin]
    }
    async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        if self.paired {
            let half = self.cos.layout().dim(2) / 2;
            let swapped = shape::cat(&[&input.narrow(2, half, half)?, &input.narrow(2, 0, half)?], 2).await?;
            return input.mul(&self.cos).await?.add(&swapped.mul(&self.sin).await?).await;
        }
        let half = self.cos.layout().dim(2);
        let left = input.narrow(2, 0, half)?;
        let right = input.narrow(2, half, half)?;
        let first = left
            .mul(&self.cos)
            .await?
            .add(&right.neg().await?.mul(&self.sin).await?)
            .await?;
        let second = right.mul(&self.cos).await?.add(&left.mul(&self.sin).await?).await?;
        shape::cat(&[&first, &second], 2).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::VarStore;
    use serde_json::json;

    fn config(key: &str, value: serde_json::Value) -> Result<(Config, Rope)> {
        let mut document = json!({
            "hidden_act": "silu", "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 0, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6, "rope_theta": 10000
        });
        document[key] = value;
        crate::rotary::standardize(document.as_object_mut().unwrap(), &ROPE)?;
        let rope = serde_json::from_value(document["rope_parameters"].take())?;
        Ok((serde_json::from_value(document)?, rope))
    }

    #[clumsy_compute_macros::test]
    async fn cache_refuses_unrepresentable_page_count_before_allocation() -> Result<()> {
        let (settings, _) = config("max_position_embeddings", json!(usize::MAX))?;
        assert!(Cache::new(&settings, usize::MAX, &Device::Cpu).await.is_err());
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn the_stack_refuses_a_rotary_base_or_head_width_it_cannot_rotate() -> Result<()> {
        for (key, value, message) in [
            ("rope_theta", json!(0), "rotary base"),
            ("rope_theta", json!(-10000.), "rotary base"),
            // Saturates to infinity in f32.
            ("rope_theta", json!(1e39), "rotary base"),
            ("head_dim", json!(7), "rotated width"),
            ("head_dim", json!(0), "rotated width"),
        ] {
            // Parsing carries the value; the rotary and the load that will build it refuse.
            let (config, rope) = config(key, value)?;
            let variables = VarBuilder::from_store(VarStore::new(), DType::BF16, Device::Cpu);
            let error = Transformer::load(variables, &config, &rope)
                .await
                .err()
                .context("invalid rotary configuration accepted")?;
            assert!(error.to_string().contains(message), "{key}: {error}");
        }
        Ok(())
    }
}
