//! DSpark draft model: a small Qwen3 decoder stack that proposes a block of
//! tokens in one pass from hidden states of the model it drafts for, and a
//! Markov head that makes each proposal depend on the one before it. The
//! drafter proposes; it neither verifies nor commits a token.
// Adapted from vLLM 0.34.0, qwen3_dspark.py and qwen3_dflash.py; see
// THIRD_PARTY_NOTICES.md at the package root.
// Copyright contributors to the vLLM project.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust tensor composition over the shared dense Qwen layers, context
// keys and values in a caller-owned paged history and greedy proposals only.

use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_tensor::operation::shape;
mod history;
pub(crate) mod inference;
pub mod training;

use crate::qwen::dense;
use crate::rotary::Rotary;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Init,
    Linear,
    Module,
    RmsNorm,
    Tensor,
    VarBuilder,
    Weight,
    WeightLease,
    linear_b,
    no_grad,
    rms_norm,
};
use serde::Deserialize;

/// The scope a DSpark draft model's tensors take in the archive of the model
/// it drafts for.
pub(crate) const SCOPE: &str = "dspark.";
/// The portable document holding the draft model's `config.json`.
pub(crate) const CONFIG_KEY: &str = "clumsy.dspark.config";

/// The `config.json` of a DSpark draft model, as the `speculators` library
/// writes it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Config {
    pub speculators_model_type: Box<str>,
    /// Hidden states of the target the drafter reads, as indices into the
    /// target's hidden-state list: entry `k` is the output of decoder layer
    /// `k - 1`.
    pub aux_hidden_state_layer_ids: Box<[usize]>,
    /// Rows of the query block the drafter was trained with. A round proposes
    /// at most this many tokens, and the trainer scores whole blocks.
    pub block_size: usize,
    /// Absent when the drafter scores the target's whole vocabulary.
    pub draft_vocab_size: Option<usize>,
    /// The target-vocabulary token whose embedding fills the query rows after
    /// the first.
    pub mask_token_id: u32,
    pub markov_rank: usize,
    pub markov_head_type: Box<str>,
    /// The first query row is the newest chosen token.
    pub sample_from_anchor: bool,
    /// Width of one target hidden state; the drafter's own width when absent.
    pub target_hidden_size: Option<usize>,
    pub transformer_layer_config: LayerConfig,
}
/// The Qwen3 decoder stack of a DSpark draft model.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct LayerConfig {
    #[serde(flatten)]
    pub backbone: dense::Config,
    #[serde(flatten)]
    pub policy: LayerPolicy,
    pub rope_parameters: Rope,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct LayerPolicy {
    pub model_type: Box<str>,
    pub vocab_size: usize,
    pub layer_types: Box<[Box<str>]>,
    pub sliding_window: Option<u32>,
    /// Decides whether every layer is causal, in place of `layer_types`.
    #[serde(default)]
    pub is_causal: Option<bool>,
    /// False rotates adjacent dimensions instead of the two halves of a head.
    #[serde(default)]
    pub is_neox_style: Option<bool>,
}
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Rope {
    #[serde(flatten)]
    pub rule: crate::rotary::Rope,
    /// Each of these turns the default kind into another rotation.
    #[serde(default)]
    pub rope_dim: Option<serde_json::Value>,
    #[serde(default)]
    pub use_fope: Option<serde_json::Value>,
}
impl Config {
    /// Whether `config`, a parsed `config.json`, describes a DSpark draft model.
    pub fn describes(config: &serde_json::Value) -> bool {
        config["speculators_model_type"] == "dspark"
    }
    /// Reject a draft model [`Drafter`] does not implement: its layers are
    /// causal sliding-window Qwen3 layers over one window with the plain
    /// rotation over the two halves of a head, it reads the target's layers in
    /// ascending order, its first query row is the newest token and its Markov
    /// head is the low-rank one.
    pub(crate) fn validate(&self) -> Result<MarkovShape> {
        let layers = &self.transformer_layer_config.backbone;
        let policy = &self.transformer_layer_config.policy;
        let rope = &self.transformer_layer_config.rope_parameters;
        ensure!(
            self.speculators_model_type.as_ref() == "dspark"
                && self.markov_head_type.as_ref() == "vanilla"
                && self.sample_from_anchor
                && self.block_size > 0,
            "unsupported DSpark draft model"
        );
        // The target hands over its hidden states in layer order, whatever
        // order the list names them in.
        ensure!(
            self.aux_hidden_state_layer_ids.first().is_some_and(|&id| id > 0)
                && self.aux_hidden_state_layer_ids.is_sorted_by(|a, b| a < b),
            "a DSpark draft model reads decoder layer outputs of its target in ascending order"
        );
        ensure!(
            policy.model_type.as_ref() == "qwen3"
                && !layers.attention_bias
                && rope.rule.partial_rotary_factor == Some(1.)
                && rope.rope_dim.is_none()
                && rope.rule.mrope_section.is_none()
                && rope
                    .use_fope
                    .as_ref()
                    .is_none_or(|fope| fope == &serde_json::Value::Bool(false))
                && policy.is_neox_style != Some(false),
            "unsupported DSpark decoder layers"
        );
        // A sliding layer is the causal kind; a draft model with any other
        // layer attends to later rows of its own block.
        ensure!(
            policy.layer_types.len() == layers.num_hidden_layers
                && policy
                    .layer_types
                    .iter()
                    .all(|kind| kind.as_ref() == "sliding_attention")
                && policy.sliding_window.is_some_and(|window| window > 0)
                && policy.is_causal != Some(false),
            "DSpark drafting supports causal sliding-window layers"
        );
        dense::ROPE.runs(rope.rule.rope_type)?;
        MarkovShape::new(
            policy.vocab_size,
            self.draft_vocab_size.unwrap_or(policy.vocab_size),
            self.markov_rank,
        )
    }
    /// Decoder layers of the target whose outputs the drafter reads, by
    /// zero-based layer index.
    pub fn taps(&self) -> Vec<usize> {
        self.aux_hidden_state_layer_ids.iter().map(|id| id - 1).collect()
    }
}

/// The paged attention history one sequence's drafting uses: `layers` cache
/// layers from `first` on, each `[kv_heads, head_dim]` per position.
type History<'a> = dense::History<'a>;

/// A loaded DSpark draft model. It keeps no state: the history a call names
/// holds the context it has read.
pub struct Drafter {
    config: Config,
    features: Linear,
    feature_norm: RmsNorm,
    transformer: dense::Transformer,
    head: Linear,
    /// The Markov head's embedding of target tokens and its projection to
    /// draft-vocabulary scores, acquired where proposals are made.
    markov_embedding: Weight,
    markov_projection: Weight,
    /// Checkpoint offsets, acquired lazily unless the loader supplied decoded IDs.
    offsets: Option<Weight>,
    /// The target ID of every draft ID where the load was given them instead
    /// of the offsets.
    host_ids: Option<Box<[u32]>>,
    /// The target ID of every draft ID, decoded from the offsets on first use.
    target_ids: std::cell::OnceCell<Tensor>,
    target_vocab: usize,
}
impl Drafter {
    /// Whether `name`, a tensor of a DSpark checkpoint, is one this drafter
    /// loads. The target-to-draft mask and the confidence head serve training
    /// and sampling policies it does not run.
    pub fn reads(name: &str) -> bool {
        name != "t2d" && !name.starts_with("confidence_head.")
    }
    /// Load the drafter from its checkpoint root. It shares the target's token
    /// embeddings, so a checkpoint with its own is not one this loads.
    pub async fn load(variables: VarBuilder, config: &Config) -> Result<Self> {
        Self::build(variables, config, config.validate()?, None).await
    }
    /// [`Self::load`]; `host_ids`, the target ID of every draft ID, stands in
    /// for the checkpoint's `d2t`, which is then not requested.
    async fn build(
        variables: VarBuilder,
        config: &Config,
        shape: MarkovShape,
        host_ids: Option<Box<[u32]>>,
    ) -> Result<Self> {
        ensure!(
            !variables.contains("embed_tokens.weight")?,
            "DSpark drafting shares the target's token embeddings"
        );
        let layers = &config.transformer_layer_config.backbone;
        let width = layers.hidden_size;
        let input = config
            .aux_hidden_state_layer_ids
            .len()
            .checked_mul(config.target_hidden_size.unwrap_or(width))
            .context("DSpark feature width overflow")?;
        let offset_width = if host_ids.is_some() {
            None
        } else {
            shape.d2t_width(variables.contains("d2t")?)?
        };
        let (markov_embedding, markov_projection, offsets) = variables
            .clone()
            .with_group("dspark_markov", async |variables| {
                Ok((
                    variables
                        .get_weight(&[shape.target, shape.rank], MARKOV_EMBEDDING, Default::default())
                        .await?,
                    variables
                        .get_weight(&[shape.draft, shape.rank], MARKOV_PROJECTION, Default::default())
                        .await?,
                    if let Some(width) = offset_width {
                        Some(
                            variables
                                .with_dtype(DType::I64)
                                .get_weight(&[width], "d2t", Default::default())
                                .await?,
                        )
                    } else {
                        None
                    },
                ))
            })
            .await?;
        Ok(Self {
            features: linear_b(input, width, false, variables.pp("fc")).await?,
            feature_norm: rms_norm(
                width,
                crate::weights::rms_epsilon(f64::from(layers.rms_norm_eps))?,
                variables.pp("hidden_norm"),
            )
            .await?,
            transformer: dense::Transformer::load(
                variables.clone(),
                layers,
                &config.transformer_layer_config.rope_parameters.rule,
            )
            .await?,
            head: linear_b(width, shape.draft, false, variables.pp("lm_head")).await?,
            markov_embedding,
            markov_projection,
            offsets,
            host_ids,
            target_ids: Default::default(),
            target_vocab: shape.target,
            config: config.clone(),
        })
    }
    async fn target_ids(&self, device: &Device) -> Result<Tensor> {
        if let Some(ids) = self.target_ids.get() {
            return Ok(ids.clone());
        }
        let decoded;
        let ids = if let Some(ids) = &self.host_ids {
            ids
        } else {
            let offsets = if let Some(offsets) = &self.offsets {
                let lease = offsets.acquire().await?;
                let host = async { lease.to_device(&Device::Cpu).await?.contiguous().await }.await;
                lease.finish().await?;
                Some(host?)
            } else {
                None
            };
            decoded = target_ids(offsets.as_ref(), self.target_vocab)?;
            &decoded
        };
        let ids = Tensor::from_slice_on(ids, &[ids.len()], device).await?;
        Ok(self.target_ids.get_or_init(|| ids).clone())
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    fn layers(&self) -> &dense::Config {
        &self.config.transformer_layer_config.backbone
    }
    /// Positions a query row attends to, counting its own.
    fn window(&self) -> Option<u32> {
        self.config.transformer_layer_config.policy.sliding_window
    }
    /// One context row per position from the target's hidden states there:
    /// `features` joins the tapped layer outputs of each position in
    /// [`Config::taps`] order, `[rows, taps * target_hidden]`.
    async fn context(&self, features: &Tensor) -> Result<Tensor> {
        self.feature_norm
            .forward_single(&self.features.forward_single(features).await?)
            .await
    }
    /// Rotation tables of `count` rows at positions from `start` on.
    fn rotary(&self, start: usize, count: usize, device: &Device) -> impl Future<Output = Result<Rotary>> {
        self.transformer.paired_rotary(start, count, device)
    }
    /// Append `context` rows, from [`Self::context`], to `history` at positions
    /// from `start` on. A query attends to them and to nothing else of those
    /// positions.
    async fn extend(&self, context: &Tensor, start: usize, history: &mut History<'_>) -> Result<()> {
        let rotary = self
            .rotary(start, context.layout().dim(0), &context.device().to_owned())
            .await?;
        self.transformer
            .append_context(context, self.layers(), &rotary, history)
            .await
    }
    /// Hold the Markov head's weights on `device` for the passes that follow.
    async fn markov(&self, device: &Device) -> Result<Markov> {
        let target_ids = self.target_ids(device).await?;
        let embedding = self.markov_embedding.acquire().await?;
        let projection = self.markov_projection.acquire().await?;
        Ok(Markov {
            head: MarkovHead {
                embedding: (*embedding).clone(),
                projection: (*projection).clone(),
                target_ids,
            },
            leases: [embedding, projection],
        })
    }
    /// Propose one target-vocabulary token per query row. `queries` holds the
    /// target's embedding of the newest chosen token, then its embedding of the
    /// mask token in every later row, and `previous` that token's ID as one U32
    /// on the queries' device, a token of the target vocabulary. The rows sit
    /// at the positions `rotary` holds the tables of, from the first position
    /// `history` holds no context for, and row `i` proposes the token after
    /// row `i`'s position. Their own keys and values are appended to `history`
    /// at those positions and are provisional: context appended there later
    /// replaces them.
    ///
    /// The pass reads nothing from the host and returns nothing to it, so a
    /// caller can record it once and launch the recording with new values in
    /// the same tensors.
    async fn propose(
        &self,
        queries: &Tensor,
        previous: &Tensor,
        rotary: &Rotary,
        markov: &Markov,
        history: &mut History<'_>,
    ) -> Result<Tensor> {
        let hidden = self
            .transformer
            .forward_queries(queries, self.layers(), rotary, history)
            .await?;
        let base = self.head.forward_single(&hidden).await?;
        markov.head.propose_after(previous, &base).await
    }
    /// [`Self::propose`] before selection, for a loss: F32 scores over the
    /// draft vocabulary, one row per query row. `previous` holds one U32 per
    /// row, the token at that row's position, in place of the proposal before
    /// it. Gradients reach every weight the pass and the history's context
    /// read.
    async fn scores(
        &self,
        queries: &Tensor,
        previous: &Tensor,
        rotary: &Rotary,
        markov: &Markov,
        history: &mut History<'_>,
    ) -> Result<Tensor> {
        let hidden = self
            .transformer
            .forward_queries(queries, self.layers(), rotary, history)
            .await?;
        let base = self.head.forward_single(&hidden).await?;
        markov.head.scores(previous, &base).await
    }
}
/// A drafter's Markov head with its weights held; see [`Drafter::markov`].
struct Markov {
    head: MarkovHead,
    leases: [WeightLease; 2],
}
impl Markov {
    /// Release the weights once the passes that used them are submitted.
    async fn finish(self) -> Result<()> {
        for lease in self.leases {
            lease.finish().await?;
        }
        Ok(())
    }
}
const MARKOV_EMBEDDING: &str = "markov_head.markov_w1.weight";
const MARKOV_PROJECTION: &str = "markov_head.markov_w2.weight";

/// The placed drafter declares these dimensions from its config. Standalone
/// scoring infers them from the two resident matrices instead.
pub(crate) struct MarkovShape {
    target: usize,
    draft: usize,
    rank: usize,
}
impl MarkovShape {
    fn new(target: usize, draft: usize, rank: usize) -> Result<Self> {
        ensure!(rank != 0, "invalid Markov projection dimensions");
        ensure!(
            (1..=u32::MAX as usize).contains(&target) && (1..=target).contains(&draft),
            "invalid DSpark vocabulary sizes"
        );
        Ok(Self { target, draft, rank })
    }
    /// Even a full vocabulary may supply a non-identity map.
    fn d2t_width(&self, present: bool) -> Result<Option<usize>> {
        ensure!(present || self.draft == self.target, "missing DSpark d2t offsets");
        Ok(present.then_some(self.draft))
    }
}

/// Draft ID `i` maps to `i + offsets[i]`, which must be a target token.
fn target_ids(offsets: Option<&Tensor>, target_vocab: usize) -> Result<Box<[u32]>> {
    let Some(offsets) = offsets else {
        return Ok((0..target_vocab as u32).collect());
    };
    offsets
        .as_slice::<i64>()?
        .iter()
        .enumerate()
        .map(|(draft, &offset)| {
            offset
                .checked_add(draft as i64)
                .and_then(|id| u32::try_from(id).ok())
                .filter(|&id| (id as usize) < target_vocab)
                .with_context(|| format!("d2t maps draft ID {draft} outside the target vocabulary"))
        })
        .collect()
}

/// Resident low-rank Markov head. The embedding is indexed in the **target**
/// vocabulary; the projection and the base logits use the **draft** vocabulary.
#[derive(Debug)]
pub struct MarkovHead {
    embedding: Tensor,
    projection: Tensor,
    target_ids: Tensor,
}

impl MarkovHead {
    /// Read both BF16 weight matrices and any I64 `d2t` offsets from the
    /// drafter's checkpoint root. Only a full vocabulary can omit the offsets.
    /// Decode and bounds-check the ID map once,
    /// retaining a private U32 lookup table on the weights' device.
    pub async fn load(variables: &VarBuilder) -> Result<Self> {
        let embedding = variables.get_existing(MARKOV_EMBEDDING).await?;
        let projection = variables.get_existing(MARKOV_PROJECTION).await?;
        for weight in [&embedding, &projection] {
            ensure!(
                weight.quantization().is_none() && weight.dtype() == DType::BF16 && weight.layout().rank() == 2,
                "Markov weights must be dense BF16 matrices"
            );
        }
        let shape = MarkovShape::new(
            embedding.layout().dim(0),
            projection.layout().dim(0),
            embedding.layout().dim(1),
        )?;
        ensure!(
            projection.layout().dim(1) == shape.rank,
            "invalid Markov projection dimensions"
        );
        let offsets = match shape.d2t_width(variables.contains("d2t")?)? {
            Some(width) => Some(
                variables
                    .with_dtype(DType::I64)
                    .get_buffer(&[width], "d2t", Init::Zeros)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?
                    .contiguous()
                    .await?,
            ),
            None => None,
        };
        let ids = target_ids(offsets.as_ref(), shape.target)?;
        let target_ids = Tensor::from_slice_on(&ids, &[shape.draft], variables.device()).await?;
        Ok(Self {
            embedding,
            projection,
            target_ids,
        })
    }

    fn check_rows(&self, base: &Tensor) -> Result<usize> {
        ensure!(
            base.device().same_device(&self.embedding.device())
                && base.quantization().is_none()
                && base.dtype() == DType::BF16
                && base.layout().rank() == 2
                && base.layout().dim(1) == self.target_ids.numel(),
            "expected [rows, draft_vocab] BF16 logits on the Markov head's device"
        );
        Ok(base.layout().dim(0))
    }

    /// `base` holds F32 logits.
    async fn add_bias(&self, base: &Tensor, selected: &Tensor) -> Result<Tensor> {
        let bias = selected.matmul(&self.projection.transpose(-2, -1)?, None).await?;
        base.add(&bias.to_dtype(DType::F32).await?).await
    }

    /// Teacher-forced scores, before discrete selection. Each row of BF16 base
    /// logits is paired with one U32 previous target ID on the same device.
    /// Lookup follows [`Tensor::index_select`] (including its padding sentinel).
    /// The BF16 projection rounds before addition in F32; gradients can flow
    /// through both weights and the logits, not the IDs.
    pub async fn scores(&self, previous_targets: &Tensor, base: &Tensor) -> Result<Tensor> {
        let rows = self.check_rows(base)?;
        ensure!(
            previous_targets.device().same_device(&base.device())
                && previous_targets.dtype() == DType::U32
                && previous_targets.layout().dims().eq([rows]),
            "expected one U32 previous target ID per logit row"
        );
        self.add_bias(
            &base.to_dtype(DType::F32).await?,
            &self.embedding.index_select(previous_targets, 0).await?,
        )
        .await
    }

    /// Return one U32 target-vocabulary proposal per row, starting from the
    /// committed target `anchor`. All intermediate IDs remain on the device.
    pub async fn propose(&self, anchor: u32, base: &Tensor) -> Result<Tensor> {
        ensure!(
            (anchor as usize) < self.embedding.layout().dim(0),
            "target anchor out of range"
        );
        let previous = Tensor::from_slice_on(&[anchor], &[1], &base.device().to_owned()).await?;
        self.propose_after(&previous, base).await
    }
    /// [`Self::propose`] with the anchor already on the device: `previous`
    /// holds one U32, which the caller has checked is a token of the target
    /// vocabulary.
    async fn propose_after(&self, previous: &Tensor, base: &Tensor) -> Result<Tensor> {
        let rows = self.check_rows(base)?;
        ensure!(
            rows != 0
                && previous.device().same_device(&base.device())
                && previous.dtype() == DType::U32
                && previous.layout().dims().eq([1]),
            "expected a nonempty proposal block and one U32 anchor on its device"
        );
        no_grad(async {
            let base = base.to_dtype(DType::F32).await?;
            let mut previous = previous.clone();
            let mut proposals = Vec::with_capacity(rows);
            for i in 0..rows {
                // SAFETY: the caller checked the anchor and all subsequent IDs
                // come from the private, validated target_ids table.
                let selected = unsafe { self.embedding.index_select_unchecked(&previous, 0).await? };
                let scores = self.add_bias(&base.narrow(0, i, 1)?, &selected).await?;
                let draft = extreme_index(&scores, 1, Extremum::Max, true)?.reshape(&[1])?;
                // SAFETY: strict argmax of a nonempty draft_vocab row is in bounds.
                previous = unsafe { self.target_ids.index_select_unchecked(&draft, 0).await? };
                proposals.push(previous.clone());
            }
            shape::cat(&proposals, 0).await
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Config,
        MarkovShape,
    };
    use clumsy_nn::Result;
    use serde_json::{
        Value,
        json,
    };

    /// A draft model as the `speculators` library describes one.
    fn config() -> Value {
        json!({
            "speculators_model_type": "dspark",
            "aux_hidden_state_layer_ids": [2, 8, 16, 22],
            "block_size": 8,
            "draft_vocab_size": 32,
            "mask_token_id": 7,
            "markov_rank": 4,
            "markov_head_type": "vanilla",
            "sample_from_anchor": true,
            "target_hidden_size": null,
            "transformer_layer_config": {
                "model_type": "qwen3",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 1.0},
                "hidden_act": "silu",
                "layer_types": ["sliding_attention", "sliding_attention"],
                "sliding_window": 6
            }
        })
    }
    #[test]
    fn dense_layers_take_the_rotary_base_from_rope_parameters() -> Result<()> {
        let mut fields = config();
        fields["transformer_layer_config"]["rope_theta"] = json!(123.);
        let parsed: Config = serde_json::from_value(fields.clone())?;
        assert_eq!(
            parsed.transformer_layer_config.rope_parameters.rule.rope_theta,
            10_000_000.
        );
        fields["transformer_layer_config"]["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("rope_theta");
        assert!(serde_json::from_value::<Config>(fields).is_err());
        Ok(())
    }

    #[test]
    fn raw_checkpoint_rejects_repeated_known_layer_fields() {
        let json = config().to_string();
        for (field, duplicate) in [
            (
                "\"model_type\":\"qwen3\"",
                "\"is_causal\":false,\"is_causal\":true,\"model_type\":\"qwen3\"",
            ),
            ("\"head_dim\":8", "\"head_dim\":4,\"head_dim\":8"),
            ("\"rope_theta\":10000000", "\"rope_theta\":32,\"rope_theta\":10000000"),
        ] {
            let raw = json.replace(field, duplicate);
            let error = serde_json::from_slice::<Config>(raw.as_bytes()).unwrap_err();
            assert!(error.to_string().contains("duplicate field"), "{error}");
        }
    }

    #[test]
    fn validation_rejects_what_the_drafter_does_not_implement() -> Result<()> {
        let validate = |edit: &dyn Fn(&mut Value)| -> Result<Result<MarkovShape>> {
            let mut config = config();
            edit(&mut config);
            Ok(serde_json::from_value::<Config>(config)?.validate())
        };
        validate(&|_| ())??;
        // Saying what the port already does changes nothing.
        validate(&|c| c["transformer_layer_config"]["is_causal"] = json!(true))??;
        validate(&|c| c["transformer_layer_config"]["is_neox_style"] = json!(true))??;
        validate(&|c| c["transformer_layer_config"]["rope_parameters"]["use_fope"] = json!(false))??;
        // The dense stack, not format admission, builds the rotary table.
        validate(&|c| c["transformer_layer_config"]["head_dim"] = json!(7))??;
        let rejected: [(&str, &dyn Fn(&mut Value)); 11] = [
            ("missing full-head declaration", &|c| {
                c["transformer_layer_config"]["rope_parameters"]
                    .as_object_mut()
                    .unwrap()
                    .remove("partial_rotary_factor");
            }),
            ("empty query block", &|c| c["block_size"] = json!(0)),
            ("biased attention", &|c| {
                c["transformer_layer_config"]["attention_bias"] = json!(true)
            }),
            ("another rotation", &|c| {
                c["transformer_layer_config"]["rope_parameters"]["rope_type"] = json!("yarn")
            }),
            ("a rotated width", &|c| {
                c["transformer_layer_config"]["rope_parameters"]["rope_dim"] = json!(4)
            }),
            ("sectioned positions", &|c| {
                c["transformer_layer_config"]["rope_parameters"]["mrope_section"] = json!([2, 1, 1])
            }),
            ("a Fourier rotation", &|c| {
                c["transformer_layer_config"]["rope_parameters"]["use_fope"] = json!(true)
            }),
            ("adjacent rotated pairs", &|c| {
                c["transformer_layer_config"]["is_neox_style"] = json!(false)
            }),
            ("layers that see later rows", &|c| {
                c["transformer_layer_config"]["is_causal"] = json!(false)
            }),
            ("taps out of layer order", &|c| {
                c["aux_hidden_state_layer_ids"] = json!([8, 2, 16, 22])
            }),
            ("a repeated tap", &|c| {
                c["aux_hidden_state_layer_ids"] = json!([2, 2, 16, 22])
            }),
        ];
        for (name, edit) in rejected {
            assert!(validate(edit)?.is_err(), "validation accepted {name}");
        }
        Ok(())
    }
}
