//! Multi-token prediction head of a Qwen3.5 checkpoint: one full-attention
//! decoder layer that drafts the tokens after the next one from the target's
//! final hidden states. Its weights are the checkpoint's `mtp.*` tensors.
// Adapted from vLLM 0.34.0; see THIRD_PARTY_NOTICES.md at the package root.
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
// Changes: Rust tensor composition over the Qwen3.5 decoder layer, a paged
// attention history in the request cache and greedy drafts only.
use super::{
    Bf16RmsNorm,
    Cache,
    Config,
    Model,
    PlacedLayer,
    Rotary,
    WeightLayout,
    load_norm,
};
use crate::decoder::{
    DecoderStep,
    DeviceProposals,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    KvSequence,
    Linear,
    Module,
    Result,
    Tensor,
    VarBuilder,
    linear_b,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index_on_owner,
};
use clumsy_tensor::operation::shape;

pub(super) struct Mtp {
    fc: Linear,
    embedding_norm: Bf16RmsNorm,
    hidden_norm: Bf16RmsNorm,
    norm: Bf16RmsNorm,
    layer: PlacedLayer,
    /// A full-attention layer index of the target, which names the layer kind.
    kind: usize,
}
impl Mtp {
    /// The target layer whose attention geometry the single, embedding-sharing
    /// MTP layer uses.
    pub(super) fn target_layer(c: &Config) -> Option<usize> {
        if c.decoder.mtp_num_hidden_layers.unwrap_or(1) != 1 || c.decoder.mtp_use_dedicated_embeddings {
            return None;
        }
        c.decoder
            .layer_types
            .iter()
            .position(|&kind| kind == super::LayerKind::FullAttention)
    }
    /// Whether `name`, a tensor under `mtp.`, belongs to the head this module
    /// loads. A head with a tensor outside it, such as a second layer or its
    /// own embeddings, is one the weights describe and drafting does not.
    pub(super) fn reads(name: &str) -> bool {
        [
            "fc.",
            "pre_fc_norm_embedding.",
            "pre_fc_norm_hidden.",
            "norm.",
            "layers.0.",
        ]
        .iter()
        .any(|scope| name["mtp.".len()..].starts_with(scope))
    }
    /// The head keeps its checkpoint's names and norm convention whatever
    /// layout the model's own weights have, because a GGUF import takes it from
    /// an HF checkpoint.
    pub(super) async fn load(v: VarBuilder, c: &Config, kind: usize) -> Result<Self> {
        let layout = WeightLayout::Hf;
        let width = c.embedding.hidden_size;
        Ok(Self {
            fc: linear_b(2 * width, width, false, v.pp("fc")).await?,
            embedding_norm: load_norm(c.norm, v.pp("pre_fc_norm_embedding"), layout).await?,
            hidden_norm: load_norm(c.norm, v.pp("pre_fc_norm_hidden"), layout).await?,
            norm: load_norm(c.norm, v.pp("norm"), layout).await?,
            layer: PlacedLayer::load(v.pp("layers.0"), c, kind, [DType::BF16; 3], layout).await?,
            kind,
        })
    }
}
impl Model {
    /// Whether this load can draft with a multi-token prediction head: a
    /// resident inference load whose weights, or whose draft model, carry a
    /// supported one.
    pub fn has_mtp(&self) -> bool {
        self.speculator.mtp().is_some()
    }
    /// Draft `count` tokens for the single text lane of `step` with the
    /// checkpoint's MTP head. For every position the target has kept since the
    /// previous draft, the lane supplies the token that follows it, ending with
    /// the newest chosen token, and `hidden` supplies the target's final
    /// normalized hidden state at that position, one row each. Rows of a
    /// position the target rejected do not belong here. The first draft is the
    /// token after the newest one.
    ///
    /// The head keeps its own attention history at those positions. Each draft
    /// after the first appends one provisional row at the next position, so the
    /// lane's page table must cover every position below
    /// `position + rows + count - 1`. A later call rewrites the rows from its
    /// own position on before it attends to them, which replaces the
    /// provisional rows of drafts the target did not keep.
    ///
    /// `observe` receives, for draft `i`, the head's normalized output
    /// `mtp.{i}.norm.output` and its vocabulary logits `mtp.{i}.lm_head.output`.
    pub async fn draft_mtp(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        hidden: &Tensor,
        count: usize,
        observe: Option<impl FnMut(String, &Tensor)>,
    ) -> Result<Vec<u32>> {
        let ids = self
            .speculator
            .mtp()
            .context("checkpoint has no MTP head")?
            .propose(self, cache, step, hidden, count, observe)
            .await?;
        Ok(ids.to_device(&Device::Cpu).await?.as_slice::<u32>()?.to_vec())
    }
}
impl Mtp {
    pub(super) async fn propose(
        &self,
        model: &Model,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        hidden: &Tensor,
        count: usize,
        mut observe: Option<impl FnMut(String, &Tensor)>,
    ) -> Result<Tensor> {
        let [lane] = step.lanes else {
            anyhow::bail!("MTP drafting takes one lane");
        };
        let c = &model.config;
        let rows = lane.tokens.len();
        ensure!(
            count > 0 && rows > 0 && lane.prepared.is_none(),
            "MTP drafting needs text rows and a draft count"
        );
        ensure!(
            hidden.dtype() == DType::BF16 && hidden.layout().dims().eq([rows, c.embedding.hidden_size]),
            "expected one BF16 final hidden row per MTP input token"
        );
        ensure!(
            lane.tokens.iter().all(|t| (t.get() as usize) < c.embedding.vocab_size),
            "token outside Qwen vocabulary"
        );
        let end = (lane.position as usize)
            .checked_add(rows + count - 1)
            .filter(|&end| end <= c.decoder.max_position_embeddings && end <= step.max_seq_len as usize)
            .context("MTP drafts exceed the context limit")?;
        ensure!(
            step.block_size > 0 && lane.blocks.len() >= end.div_ceil(step.block_size as usize),
            "page table does not reach the last MTP draft"
        );
        let mut embedded = model.embedding.lookup(lane.tokens, &model.device).await?;
        let mut hidden = hidden.clone();
        let mut position = lane.position;
        let mut drafts = Vec::with_capacity(count);
        for index in 0..count {
            let n = embedded.layout().dim(0);
            let output = self
                .rows(model, cache, position, lane.blocks, &embedded, &hidden)
                .await?;
            let last = self.norm.forward_single(&output.narrow(0, n - 1, 1)?).await?;
            let logits = model.lm_head.forward_single(&last).await?;
            if let Some(observe) = &mut observe {
                observe(format!("mtp.{index}.norm.output"), &last);
                observe(format!("mtp.{index}.lm_head.output"), &logits);
            }
            // A strict argmax over the target vocabulary is an in-bounds embedding ID.
            let draft = extreme_index_on_owner(&logits, 1, Extremum::Max, true)
                .await?
                .reshape(&[1])?;
            if index + 1 < count {
                embedded = DeviceProposals::from_head(draft.clone(), c.embedding.vocab_size)?
                    .feedback(&model.embedding, &model.device)
                    .await?;
            }
            drafts.push(draft);
            hidden = last;
            position += u32::try_from(n)?;
        }
        model.placement.trim_evictable().await?;
        match drafts.as_slice() {
            [single] => Ok(single.clone()),
            _ => shape::cat(&drafts, 0).await,
        }
    }
}

impl Mtp {
    /// Join each token embedding with its hidden row and write the head's history
    /// starting at `position`. The caller supplies the lane's page table.
    pub(super) async fn rows(
        &self,
        model: &Model,
        cache: &mut Cache,
        position: u32,
        blocks: &[u32],
        embedding: &Tensor,
        hidden: &Tensor,
    ) -> Result<Tensor> {
        let id = cache.draft.history()?;
        let c = &model.config;
        let n = embedding.layout().dim(0);
        let stop = position + u32::try_from(n)?;
        let input = shape::cat(
            &[
                &self.embedding_norm.forward_single(embedding).await?,
                &self.hidden_norm.forward_single(hidden).await?,
            ],
            1,
        )
        .await?;
        let input = self.fc.forward_single(&input).await?;
        let positions: Vec<_> = (position..stop).map(|position| [position; 3]).collect();
        let rotary = Rotary::mrope(
            &model.rotary,
            c.rope.mrope_section.unwrap_or(super::DEFAULT_SECTIONS),
            positions.iter().copied(),
            &model.device,
            false,
        )
        .await?;
        let sequences = [KvSequence {
            position,
            count: n,
            blocks,
        }];
        let batches = cache.state.prepare_histories(&sequences, stop).await?;
        let history = Some((&mut cache.state.pools[id.pool], id.layer, &batches[id.pool]));
        let past = [None];
        let (output, _) = self
            .layer
            .group
            .execute(&[input], false, async |inputs| {
                self.layer
                    .body
                    .forward(
                        &inputs[0],
                        &[n],
                        &past,
                        history,
                        &rotary,
                        c,
                        self.kind,
                        &mut |_, _| {},
                        None,
                    )
                    .await
            })
            .await?;
        Ok(output)
    }
}
