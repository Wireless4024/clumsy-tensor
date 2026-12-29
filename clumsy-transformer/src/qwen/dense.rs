// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py. See THIRD_PARTY_NOTICES.md.
// Also adapted from Transformers 5.20.1 Qwen3-VL (see THIRD_PARTY_NOTICES.md).
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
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
use crate::gated_mlp::{
    Mlp,
    MlpConfig,
};
use crate::rotary::{
    Frequencies,
    Rope,
    RopeClass,
    Rotary,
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
    ModuleConfiguration,
    PagedBatch,
    Result,
    Tensor,
    VarBuilder,
    linear_b,
};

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
    fn projection_widths(&self) -> Result<(usize, usize)> {
        let width = |heads: usize| {
            heads
                .checked_mul(self.head_dim)
                .context("Qwen attention projection width overflow")
        };
        Ok((width(self.num_attention_heads)?, width(self.num_key_value_heads)?))
    }
    pub(super) fn projection_shape(
        &self,
        target: &str,
        allowed: impl FnOnce(crate::EncodingRole) -> bool,
    ) -> Result<(usize, usize)> {
        use crate::EncodingRole::*;
        let invalid = || anyhow::anyhow!("unsupported Qwen adapter projection: {target}");
        let (layer, name) = target
            .strip_prefix("layers.")
            .and_then(|s| s.split_once('.'))
            .ok_or_else(invalid)?;
        let index: usize = layer.parse().map_err(|_| invalid())?;
        ensure!(
            index < self.num_hidden_layers && layer == index.to_string(),
            "invalid layer in {target}"
        );
        let role = crate::EncodingRole::attention_or_mlp(name).ok_or_else(invalid)?;
        if !allowed(role) {
            return Err(invalid());
        }
        let h = self.hidden_size;
        let (q, kv) = self.projection_widths()?;
        Ok(match role {
            AttentionQuery => (h, q),
            AttentionKey | AttentionValue => (h, kv),
            AttentionOutput => (q, h),
            FfnGate | FfnUp => (h, self.intermediate_size),
            FfnDown => (self.intermediate_size, h),
            _ => return Err(invalid()),
        })
    }
    #[cfg(feature = "ggml")]
    pub(super) fn geometry(&self, rope: &Rope) -> Result<crate::model::gguf::TextGeometry> {
        Ok(crate::model::gguf::TextGeometry {
            num_hidden_layers: self.num_hidden_layers.try_into()?,
            max_position_embeddings: self.max_position_embeddings.try_into()?,
            hidden_size: self.hidden_size.try_into()?,
            feed_forward_length: self.intermediate_size.try_into()?,
            num_attention_heads: self.num_attention_heads.try_into()?,
            num_key_value_heads: self.num_key_value_heads.try_into()?,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: rope.rope_theta,
        })
    }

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

pub(super) fn weight_info(source: &clumsy_nn::SourceArchive<'_>, name: &str) -> Result<(DType, bool)> {
    if source.is_gguf() {
        let info = source.saved_weight(name)?;
        Ok((info.dtype, info.encoding.is_some()))
    } else {
        Ok((source.tensor(name)?.tensor_dtype()?, false))
    }
}
pub(super) fn norm_dtype(source: &clumsy_nn::SourceArchive<'_>, name: &str) -> Result<DType> {
    let (dtype, packed) = weight_info(source, name)?;
    ensure!(
        !packed && matches!(dtype, DType::BF16 | DType::F32),
        "normalization {name} must be dense BF16/F32"
    );
    Ok(dtype)
}
pub(super) fn norm_dtypes(
    source: &clumsy_nn::SourceArchive<'_>,
    prefix: &str,
    layers: usize,
) -> Result<Box<[[DType; 4]]>> {
    let mut norms = Vec::new();
    for index in 0..layers {
        let mut dtypes = [DType::BF16; 4];
        for (slot, name) in dtypes.iter_mut().zip([
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ]) {
            *slot = norm_dtype(source, &format!("{prefix}layers.{index}.{name}.weight"))?;
        }
        norms.push(dtypes);
    }
    Ok(norms.into_boxed_slice())
}

pub(crate) struct Transformer {
    frequencies: Frequencies,
    layers: Box<[PlacedLayer]>,
    norm: Bf16RmsNorm,
    replay: bool,
}
impl Transformer {
    pub(crate) async fn paired_rotary(&self, start: usize, count: usize, device: &Device) -> Result<Rotary> {
        Rotary::paired(&self.frequencies.inverse, start, count, device).await
    }
    pub async fn load(v: VarBuilder, c: &Config, rope: &Rope) -> Result<Self> {
        Self::load_with_norm_dtypes(v, c, rope, DType::BF16, None).await
    }
    /// Packed archives keep normalization vectors dense in their stored dtype.
    pub async fn load_with_norm_dtypes(
        v: VarBuilder,
        c: &Config,
        rope: &Rope,
        final_norm: DType,
        norms: Option<&[[DType; 4]]>,
    ) -> Result<Self> {
        let layers = load_layers(&v, c, norms, Bias::BeforeRounding).await?;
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
        let rotary = Rotary::text(
            &self.frequencies.inverse,
            1.,
            (start..start + count).map(|p| p as f32),
            &input.device().to_owned(),
        )
        .await?;
        observe("rotary.cos", &rotary.cos);
        observe("rotary.sin", &rotary.sin);
        let replay = self.replay && cache.is_none();
        let mut hidden = input.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let history = cache
                .as_deref_mut()
                .map(|cache| (&mut cache.kv, batch.as_ref().unwrap(), i, None));
            hidden = layer.run(&hidden, &rotary, c, history, replay, observe).await?;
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

pub(super) struct Layer {
    input_norm: Bf16RmsNorm,
    post_norm: Bf16RmsNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: Bf16RmsNorm,
    key_norm: Bf16RmsNorm,
    mlp: Mlp,
}
/// VL adds a projection bias after rounding; speech and embedding checkpoints
/// add it before rounding. Keep that choice on replay too.
#[derive(Clone, Copy)]
pub(super) enum Bias {
    BeforeRounding,
    AfterRounding,
}
#[derive(Clone, Copy)]
pub(super) struct LayerWeights {
    norms: [DType; 4],
    bias: Bias,
    index: usize,
}
pub(super) type PlacedLayer = crate::placed::PlacedLayer<Layer, LayerWeights>;
pub(super) async fn load_layers(
    v: &VarBuilder,
    c: &Config,
    norms: Option<&[[DType; 4]]>,
    bias: Bias,
) -> Result<Box<[PlacedLayer]>> {
    ensure!(
        norms.is_none_or(|n| n.len() == c.num_hidden_layers),
        "Qwen norm inventory differs from layer count"
    );
    let mut layers = Vec::new();
    for index in 0..c.num_hidden_layers {
        let policy = LayerWeights {
            norms: norms.map_or([DType::BF16; 4], |n| n[index]),
            bias,
            index,
        };
        layers.push(
            PlacedLayer::new(
                v.pp(format!("layers.{index}")),
                "decoder_layer",
                policy,
                async |v, p| Layer::build(&v, c, *p).await,
            )
            .await?,
        );
    }
    Ok(layers.into_boxed_slice())
}
impl PlacedLayer {
    pub(super) async fn run(
        &self,
        input: &Tensor,
        rotary: &Rotary,
        c: &Config,
        history: Option<(&mut Bf16PagedKv, &PagedBatch, usize, Option<u32>)>,
        replay: bool,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let index = self.policy.index;
        let hidden = if replay {
            self.group
                .execute(std::slice::from_ref(input), false, async |inputs| {
                    self.checkpoint(&inputs[0], rotary, c).await
                })
                .await?
        } else {
            self.body
                .forward(input, rotary, c, history, &mut |name, value| {
                    observe(&format!("layers.{index}.{name}"), value)
                })
                .await?
        };
        observe(&format!("layers.{index}"), &hidden);
        Ok(hidden)
    }
    async fn checkpoint(&self, input: &Tensor, rotary: &Rotary, c: &Config) -> Result<Tensor> {
        let ports = vec![input.clone(), rotary.cos.clone(), rotary.sin.clone()];
        let (config, policy) = (*c, self.policy);
        let [output] = self
            .region(ports, async move |v, ports| {
                let body = Layer::build(&v, &config, policy).await?;
                let rotary = Rotary::split(ports[1].clone(), ports[2].clone(), false);
                Ok([body.forward(&ports[0], &rotary, &config, None, &mut |_, _| {}).await?])
            })
            .await?;
        Ok(output)
    }
}
impl Layer {
    async fn build(v: &VarBuilder, c: &Config, LayerWeights { norms, bias, .. }: LayerWeights) -> Result<Self> {
        let h = c.hidden_size;
        let (q, kv) = c.projection_widths()?;
        let projection = async |input, output, name: &str| -> Result<Linear> {
            let layer = linear_b(input, output, c.attention_bias, v.pp(name)).await?;
            Ok(match bias {
                Bias::BeforeRounding => layer.with_bf16_bias_before_rounding(),
                Bias::AfterRounding => layer,
            })
        };
        let eps = f64::from(c.rms_norm_eps);
        Ok(Self {
            input_norm: Bf16RmsNorm::load(h, eps, v.pp("input_layernorm").with_dtype(norms[0])).await?,
            post_norm: Bf16RmsNorm::load(h, eps, v.pp("post_attention_layernorm").with_dtype(norms[1])).await?,
            query: projection(h, q, "self_attn.q_proj").await?,
            key: projection(h, kv, "self_attn.k_proj").await?,
            value: projection(h, kv, "self_attn.v_proj").await?,
            output: projection(q, h, "self_attn.o_proj").await?,
            query_norm: Bf16RmsNorm::load(c.head_dim, eps, v.pp("self_attn.q_norm").with_dtype(norms[2])).await?,
            key_norm: Bf16RmsNorm::load(c.head_dim, eps, v.pp("self_attn.k_norm").with_dtype(norms[3])).await?,
            mlp: MlpConfig::new(h, c.intermediate_size, c.hidden_act)?
                .load(v.pp("mlp"))
                .await?,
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
        let mlp = self
            .mlp
            .forward_observed(&norm, false, ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"], observe)
            .await?;
        residual.add(&mlp).await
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

    #[test]
    fn adapter_scopes_respect_grouped_heads_and_projection_policy() -> Result<()> {
        let (mut c, _) = config("num_hidden_layers", json!(2))?;
        c.head_dim = 16;
        let shape = |scope| c.projection_shape(scope, |_| true);
        assert_eq!(shape("layers.1.self_attn.q_proj")?, (32, 64));
        assert_eq!(shape("layers.1.self_attn.v_proj")?, (32, 32));
        assert_eq!(shape("layers.0.self_attn.o_proj")?, (64, 32));
        assert_eq!(shape("layers.0.mlp.down_proj")?, (48, 32));
        for scope in [
            "layers.01.self_attn.q_proj",
            "layers.2.self_attn.q_proj",
            "layers.1.linear_attn.in_proj_a",
        ] {
            assert!(shape(scope).is_err(), "{scope}");
        }
        assert!(c.projection_shape("layers.0.self_attn.o_proj", |_| false).is_err());
        Ok(())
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
