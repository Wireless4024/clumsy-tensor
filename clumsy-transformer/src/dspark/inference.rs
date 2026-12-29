//! A DSpark head attached to a target for inference. The target supplies token
//! embeddings and kept layer outputs; only the drafter builds and executes queries.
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
// Changes: paged query execution over a target lane's kept positions, with
// optional native graph capture and replay on the resident execution stream.
use super::{
    Config,
    Drafter,
    History,
    Markov,
    Rotary,
    history::history_rows,
};
use crate::{
    DraftOptions,
    decoder::{
        DecoderStep,
        HistoryId,
        HistoryPool,
        LaneStorage,
    },
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    PagedBatch,
    SourceArchive,
    Tensor,
    VarBuilder,
};
use clumsy_tensor::operation::shape;
#[cfg(any(feature = "cuda", feature = "hip"))]
use {
    crate::decoder::ReplayStats,
    clumsy_nn::{
        KvSequence,
        NativeGraph,
        NativeGraphCapture,
        Placement,
        TensorMut,
    },
};

pub(crate) struct Target {
    pub width: usize,
    pub layers: usize,
    pub vocab: usize,
    pub max_positions: usize,
}
pub(crate) struct Attached {
    pub(super) drafter: Drafter,
    pub taps: Box<[usize]>,
    pub limit: usize,
    max_positions: usize,
    /// The target's immutable mask embedding, reused across rounds and recordings.
    mask: std::cell::OnceCell<Tensor>,
}
impl Attached {
    pub(crate) fn metadata(source: &mut SourceArchive<'_>, selected: bool) -> Result<Option<Config>> {
        // Placement exports only the weights we declare. Keep the document on
        // the consumed archive (not the reusable load plan) in step with them.
        if !selected {
            source.detach_metadata(super::CONFIG_KEY);
            return Ok(None);
        }
        source
            .metadata()
            .document(super::CONFIG_KEY)
            .map(|_| source.deserialize_metadata(super::CONFIG_KEY))
            .transpose()
            .map_err(Into::into)
    }
    pub(crate) async fn load(root: &VarBuilder, draft: &Config, target: Target, options: DraftOptions) -> Result<Self> {
        ensure!(
            draft.transformer_layer_config.backbone.hidden_size == target.width
                && draft.target_hidden_size.is_none_or(|w| w == target.width)
                && draft.aux_hidden_state_layer_ids.iter().all(|&id| id <= target.layers)
                && draft.transformer_layer_config.policy.vocab_size == target.vocab
                && (draft.mask_token_id as usize) < target.vocab,
            "DSpark draft model does not fit the target"
        );
        let drafter = Drafter::load(root.pp(super::SCOPE.trim_end_matches('.')), draft).await?;
        Ok(Self {
            drafter,
            taps: draft.taps().into_boxed_slice(),
            limit: draft
                .block_size
                .min(options.max_tokens.unwrap_or(DraftOptions::DSPARK_TOKENS)),
            max_positions: target.max_positions,
            mask: Default::default(),
        })
    }
    pub(crate) async fn context_from_layers(&self, layers: &[Tensor]) -> Result<Tensor> {
        self.drafter.context(&shape::cat(layers, 1).await?).await
    }
    /// Propose after the lane's newest token. Query KV from its position on is
    /// provisional; later kept context replaces it. IDs stay on the history device.
    pub(crate) async fn propose(
        &self,
        state: &mut LaneStorage,
        id: HistoryId,
        step: &DecoderStep<'_>,
        count: usize,
        embed: impl AsyncFn(u32, &Tensor) -> Result<Tensor>,
        #[cfg(any(feature = "cuda", feature = "hip"))] replay: Option<Replay<'_>>,
    ) -> Result<Tensor> {
        let [lane] = step.lanes else {
            anyhow::bail!("DSpark drafting takes one lane")
        };
        let [anchor] = lane.tokens else {
            anyhow::bail!("DSpark drafting follows one chosen token")
        };
        ensure!(
            (anchor.get() as usize) < self.drafter.target_vocab,
            "DSpark drafting follows a token of the target vocabulary"
        );
        let (sequences, end) = history_rows(lane.position, count, lane.blocks, step.block_size)?;
        ensure!(
            end as usize <= self.max_positions && end <= step.max_seq_len,
            "DSpark drafts exceed the context limit"
        );
        let device = state.pools[id.pool].device();
        let previous = Tensor::from_slice_on(&[anchor.get()], &[1], device).await?;
        let anchor_row = embed(anchor.get(), &previous).await?;
        let masks = if count > 1 {
            let mask = match self.mask.get() {
                Some(mask) => mask,
                None => {
                    let token = self.drafter.config.mask_token_id;
                    let id = Tensor::from_slice_on(&[token], &[1], device).await?;
                    let row = embed(token, &id).await?;
                    self.mask.get_or_init(|| row)
                }
            };
            Some(mask.broadcast_as(&[count - 1, mask.layout().dim(1)])?)
        } else {
            None
        };
        let query = Query {
            anchor: anchor_row,
            masks,
            rotary: self.drafter.rotary(lane.position as usize, count, device).await?,
            previous,
            window: self.drafter.window().filter(|&window| end > window),
        };
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if let Some(replay) = replay.filter(|_| !state.has_transfers()) {
            let capacity = state.replay_capacity(end, step.max_seq_len)?;
            return replay
                .propose(
                    &self.drafter,
                    &query,
                    &mut state.pools[id.pool],
                    id.layer,
                    &sequences,
                    capacity,
                )
                .await;
        }
        let pool = &mut state.pools[id.pool];
        let batch = pool.prepare_capacity(&sequences, end).await?;
        let markov = self.drafter.markov(pool.device()).await?;
        let proposals = query.run(&self.drafter, pool, id.layer, &batch, &markov).await;
        markov.finish().await?;
        proposals
    }
}
struct Query {
    anchor: Tensor,
    masks: Option<Tensor>,
    previous: Tensor,
    rotary: Rotary,
    window: Option<u32>,
}
impl Query {
    async fn run(
        &self,
        drafter: &Drafter,
        pool: &mut HistoryPool,
        first: usize,
        batch: &PagedBatch,
        markov: &Markov,
    ) -> Result<Tensor> {
        let rows = match &self.masks {
            Some(masks) => shape::cat(&[&self.anchor, masks], 0).await?,
            None => self.anchor.clone(),
        };
        let mut history = History {
            kv: pool.dense_mut()?,
            batch,
            first,
            window: self.window,
        };
        drafter
            .propose(&rows, &self.previous, &self.rotary, markov, &mut history)
            .await
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) struct Replay<'a> {
    pub recording: &'a mut Option<Recording>,
    pub stats: &'a mut ReplayStats,
    pub placement: &'a Placement,
}
/// Per-cache graph and the stable addresses it reads and writes.
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) struct Recording {
    graph: NativeGraph,
    capacity: u32,
    count: usize,
    window: Option<u32>,
    anchor: TensorMut,
    previous: TensorMut,
    cos: TensorMut,
    sin: TensorMut,
    batch: PagedBatch,
    proposals: Tensor,
}
#[cfg(any(feature = "cuda", feature = "hip"))]
impl Replay<'_> {
    async fn propose(
        self,
        drafter: &Drafter,
        query: &Query,
        pool: &mut HistoryPool,
        first: usize,
        sequences: &[KvSequence<'_>; 1],
        capacity: u32,
    ) -> Result<Tensor> {
        let count = sequences[0].count;
        let window = query.window;
        let [cos, sin] = query.rotary.tables();
        if self
            .recording
            .as_ref()
            .is_some_and(|r| r.capacity != capacity || r.count != count || r.window != window)
        {
            *self.recording = None;
        }
        if let Some(recording) = self.recording {
            recording.anchor.set(&query.anchor).await?;
            recording.previous.set(&query.previous).await?;
            recording.cos.set(cos).await?;
            recording.sin.set(sin).await?;
            recording.batch.update(sequences).await?;
            // SAFETY: the cache exclusively owns the recording's tensors. They hold
            // this pass's values and the caller runs on the resident execution stream.
            unsafe {
                recording.graph.launch()?;
            }
            self.stats.replays += 1;
            return Ok(recording.proposals.clone());
        }
        let batch = pool.prepare_capacity(sequences, capacity).await?;
        let anchor = TensorMut::copy(&query.anchor).await?;
        let previous = TensorMut::copy(&query.previous).await?;
        let (cos, sin) = (TensorMut::copy(cos).await?, TensorMut::copy(sin).await?);
        let device = pool.device().clone();
        let execution = self.placement.prepare_execution(&device).await?;
        let markov = drafter.markov(&device).await?;
        let pass = Query {
            anchor: anchor.to_tensor(),
            previous: previous.to_tensor(),
            masks: query.masks.clone(),
            rotary: Rotary::from_paired(cos.to_tensor(), sin.to_tensor()),
            window,
        };
        // Warm the operations, record their allocations, then capture the same pass.
        drop(pass.run(drafter, pool, first, &batch, &markov).await?);
        let mut frame = NativeGraphCapture::record(&device)?;
        drop(pass.run(drafter, pool, first, &batch, &markov).await?);
        // SAFETY: provisional results were dropped and only the pass below runs
        // on this stream until the frame finishes.
        unsafe {
            frame.begin_capture()?;
        }
        let proposals = pass.run(drafter, pool, first, &batch, &markov).await;
        let graph = frame.finish();
        let proposals = proposals?;
        let mut graph = graph?;
        // SAFETY: capture enqueued no arithmetic; staged inputs still hold this pass's values.
        unsafe {
            graph.launch()?;
        }
        markov.finish().await?;
        execution.finish().await?;
        self.stats.captures += 1;
        *self.recording = Some(Recording {
            graph,
            capacity,
            count,
            window,
            anchor,
            previous,
            cos,
            sin,
            batch,
            proposals: proposals.clone(),
        });
        Ok(proposals)
    }
}
