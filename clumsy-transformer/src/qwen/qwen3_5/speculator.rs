//! The attached Qwen draft head consumes committed features and proposes IDs.
//! Target verification and rollback do not depend on which head produced them.
use super::{
    Cache,
    Config,
    Model,
    SpeculativeBlock,
    mtp::Mtp,
};
use crate::{
    DraftOptions,
    Drafter,
    decoder::{
        DecoderStep,
        DeviceProposals,
        HistoryId,
        KvFormat,
        LaneStep,
        Proposals,
        StateSpec,
    },
    draft_layer::DraftInputs,
    dspark::{
        self,
        inference::{
            Attached,
            Target,
        },
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
};
use clumsy_tensor::operation::shape;

pub(super) enum Speculator {
    None,
    Mtp(Box<Mtp>, usize),
    Dspark(Box<Attached>),
}

pub(super) struct HeadMetadata {
    draft: Option<dspark::Config>,
    foreign_mtp: bool,
}

impl HeadMetadata {
    pub(super) fn read(source: &SourceArchive<'_>) -> Result<Self> {
        let draft = Attached::metadata(source).context("parse the attached DSpark configuration")?;
        let foreign_mtp = source
            .tensors()
            .keys()
            .any(|name| name.starts_with("mtp.") && !Mtp::reads(name));
        Ok(Self { draft, foreign_mtp })
    }

    pub(super) async fn attach(
        self,
        options: Option<DraftOptions>,
        root: &VarBuilder,
        c: &Config,
    ) -> Result<Speculator> {
        let Some(options) = options.filter(|o| o.drafter != Drafter::None) else {
            return Ok(Speculator::None);
        };
        if let Some(draft) = self.draft.filter(|_| options.drafter != Drafter::Mtp) {
            let head = Attached::load(
                root,
                &draft,
                Target {
                    width: c.embedding.hidden_size,
                    layers: c.decoder.num_hidden_layers,
                    vocab: c.embedding.vocab_size,
                    max_positions: c.decoder.max_position_embeddings,
                },
                options,
            )
            .await?;
            return Ok(Speculator::Dspark(Box::new(head)));
        }
        ensure!(
            options.drafter != Drafter::Dspark,
            "DSpark drafting needs a DSpark draft model"
        );
        let v = root.pp("mtp");
        let required = options.drafter == Drafter::Mtp;
        if v.contains("fc.weight")? {
            if let Some(kind) = Mtp::target_layer(c).filter(|_| !self.foreign_mtp) {
                return Ok(Speculator::Mtp(
                    Box::new(Mtp::load(v, c, kind).await?),
                    options.max_tokens.unwrap_or(DraftOptions::MTP_TOKENS),
                ));
            }
            let reason = "MTP drafting needs a full-attention target layer and a single MTP layer that shares the model's embeddings";
            ensure!(!required, "{reason}");
            log::warn!("MTP head is not loaded: {reason}");
        } else {
            ensure!(
                !required,
                "MTP drafting needs an MTP head in the model's weights or in a draft model"
            );
        }
        Ok(Speculator::None)
    }
}

impl Speculator {
    pub(super) fn mtp(&self) -> Option<&Mtp> {
        if let Self::Mtp(head, _) = self {
            Some(head)
        } else {
            None
        }
    }
    pub(super) fn active(&self) -> bool {
        !matches!(self, Self::None)
    }
    pub(super) fn limit(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Mtp(_, n) => *n,
            Self::Dspark(head) => head.limit,
        }
    }
    pub(super) fn inputs(&self) -> DraftInputs<'_> {
        match self {
            Self::None => DraftInputs::Layers(&[]),
            Self::Mtp(..) => DraftInputs::FinalNorm,
            Self::Dspark(head) => DraftInputs::Layers(&head.taps),
        }
    }
    pub(super) fn declare(
        &self,
        spec: &mut StateSpec,
        c: &Config,
        device: &Device,
        format: KvFormat,
    ) -> Option<HistoryId> {
        Some(match self {
            Self::None => return None,
            Self::Mtp(..) => spec.history_with_format(
                device.clone(),
                c.attention.num_key_value_heads,
                c.attention.head_dim,
                None,
                format,
            ),
            Self::Dspark(head) => head.declare_history(spec, device),
        })
    }
    /// MTP consumes a row with its following committed token; DSpark consumes the row itself.
    fn unread(&self) -> usize {
        usize::from(matches!(self, Self::Mtp(..)))
    }
    async fn context(&self, captured: &[Tensor]) -> Result<Tensor> {
        match self {
            Self::None => anyhow::bail!("no draft head to consume features"),
            Self::Mtp(..) => Ok(captured[0].clone()),
            Self::Dspark(head) => head.context_from_layers(captured).await,
        }
    }
    pub(super) async fn record(
        &self,
        cache: &mut Cache,
        lane: &LaneStep<'_>,
        captured: Box<[Option<Tensor>]>,
    ) -> Result<()> {
        let captured = DraftInputs::collect(captured)?;
        let rows = self.context(&captured).await?;
        let revision = cache.state.lane_revision(lane.lane as usize);
        if let Some(state) = cache.draft.lane(lane.lane) {
            state
                .record(revision, lane.position, lane.tokens, &rows, self.unread())
                .await?;
        }
        Ok(())
    }

    /// Advance only through committed rows. Never advertise history a failed head pass did not write.
    async fn catch_up(
        &self,
        model: &Model,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        lane: &LaneStep<'_>,
    ) -> Result<()> {
        loop {
            let state = cache.draft.lane(lane.lane).context("drafting lane")?;
            let count = state.tokens.len().saturating_sub(self.unread()).min(CATCH_UP_ROWS);
            if count == 0 {
                return Ok(());
            }
            let rows = state.rows.clone().context("recorded tokens without their rows")?;
            let position = state.seeded;
            let prefix = rows.narrow(0, 0, count)?;
            let read = match self {
                Self::None => return Ok(()),
                Self::Mtp(head, _) => match model.embedding.lookup(&state.tokens[1..=count], &model.device).await {
                    Ok(embedded) => head
                        .rows(model, cache, position, lane.blocks, &embedded, &prefix)
                        .await
                        .map(drop),
                    Err(error) => Err(error),
                },
                Self::Dspark(head) => {
                    head.extend_history(
                        &mut cache.state,
                        cache.draft.history()?,
                        position,
                        lane.blocks,
                        step.block_size,
                        &prefix,
                    )
                    .await
                }
            };
            let state = cache.draft.lane(lane.lane).context("drafting lane")?;
            if let Err(error) = read {
                state.lose();
                return Err(error);
            }
            state.seeded += count as u32;
            state.rows = match state.tokens.len() - count {
                0 => None,
                left => Some(rows.narrow(0, count, left)?),
            };
            state.tokens.drain(..count);
        }
    }
    /// Bound the rows a lane keeps for its drafter before a forward adds more.
    pub(super) async fn settle(&self, model: &Model, cache: &mut Cache, step: &DecoderStep<'_>) -> Result<()> {
        // A block still staged belongs to a round that never kept it.
        cache.draft.staged = None;
        let [lane] = step.lanes else {
            return Ok(());
        };
        let revision = cache.state.lane_revision(lane.lane as usize);
        let Some(state) = cache.draft.lane(lane.lane) else {
            return Ok(());
        };
        if lane.prepared.is_none()
            && state.settle(revision, lane.position, self.unread())?
            && state.tokens.len() >= PENDING_ROWS
        {
            self.catch_up(model, cache, step, lane).await?;
        }
        Ok(())
    }
    pub(super) async fn propose(
        &self,
        model: &Model,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        count: usize,
    ) -> Result<Option<Proposals>> {
        let [lane] = step.lanes else {
            return Ok(None);
        };
        let [next] = lane.tokens else {
            anyhow::bail!("drafting follows one chosen token");
        };
        cache.draft.staged = None;
        let revision = cache.state.lane_revision(lane.lane as usize);
        let Some(state) = cache.draft.lane(lane.lane) else {
            return Ok(None);
        };
        if lane.prepared.is_some() || !state.settle(revision, lane.position, self.unread())? {
            return Ok(None);
        }
        if count == 0 {
            return Ok(Some(Proposals::Host(Vec::new())));
        }
        let drafts = match self {
            Self::None => return Ok(None),
            Self::Dspark(head) => {
                self.catch_up(model, cache, step, lane).await?;
                let ids = model.dspark_proposals(head, cache, step, count).await?;
                model.placement.trim_evictable().await?;
                Proposals::Device(DeviceProposals::from_head(ids, model.config.embedding.vocab_size)?)
            }
            Self::Mtp(head, _) => {
                if state.tokens.len() > CATCH_UP_ROWS {
                    self.catch_up(model, cache, step, lane).await?;
                }
                let state = cache.draft.lane(lane.lane).context("drafting lane")?;
                // Row `p` pairs the token after position `p` with the state at `p`.
                let mut shifted = state.tokens[1..].to_vec();
                shifted.push(*next);
                let rows = state.rows.clone().context("recorded tokens without their rows")?;
                let lanes = [LaneStep {
                    lane: lane.lane,
                    position: state.seeded,
                    tokens: &shifted,
                    blocks: lane.blocks,
                    prepared: None,
                    prepared_prefix: None,
                }];
                let step = DecoderStep {
                    lanes: &lanes,
                    block_size: step.block_size,
                    max_seq_len: step.max_seq_len,
                };
                let ids = head
                    .propose(model, cache, &step, &rows, count, None::<fn(String, &Tensor)>)
                    .await?;
                Proposals::Device(DeviceProposals::from_head(ids, model.config.embedding.vocab_size)?)
            }
        };
        Ok(Some(drafts))
    }
}

/// Pending rows a lane holds before its drafter reads them.
const PENDING_ROWS: usize = 64;
/// Most rows a drafter reads in one pass while it catches up.
const CATCH_UP_ROWS: usize = 512;

/// What a drafter has yet to read for one text lane: one row per position the
/// target has passed since the drafter's last pass. The MTP head's rows are the
/// target's final hidden states, and it leaves the newest unread until the
/// token after it is chosen; a DSpark draft model's rows are its context rows,
/// and it reads them all. Rows come from single-lane forwards that keep every
/// row; a lane that advances any other way can no longer be drafted for until
/// it starts over.
#[derive(Default)]
struct DraftState {
    /// The storage revision of the lane these rows belong to.
    revision: u64,
    /// The drafter's history holds every position below this.
    seeded: u32,
    /// Rows of the positions from `seeded` on.
    rows: Option<Tensor>,
    /// The tokens at those positions.
    tokens: Vec<U24>,
    /// The lane holds positions whose final state was never recorded.
    lost: bool,
}
impl DraftState {
    fn lose(&mut self) {
        *self = Self {
            revision: self.revision,
            lost: true,
            ..Default::default()
        };
    }
    /// Describe the lane at `position` under storage `revision`: drop rows of
    /// forwards the lane did not keep, and report whether the rows then reach
    /// `position` with at least `least` left for the drafter to read.
    fn settle(&mut self, revision: u64, position: u32, least: usize) -> Result<bool> {
        if self.lost || revision != self.revision || position < self.seeded {
            return Ok(false);
        }
        let keep = (position - self.seeded) as usize;
        if keep < least {
            return Ok(false);
        }
        if keep < self.tokens.len() {
            self.rows = match keep {
                0 => None,
                _ => self.rows.take().map(|rows| rows.narrow(0, 0, keep)).transpose()?,
            };
            self.tokens.truncate(keep);
        }
        Ok(keep == self.tokens.len())
    }
    /// Take the `rows` a forward produced for `tokens` at `position`. A lane
    /// restarts at position zero. Rows from an earlier forward at or after
    /// `position` were not kept, and neither a gap before it nor a row the
    /// drafter already read can be produced again. `least` is the number of
    /// rows the drafter leaves unread.
    pub(super) async fn record(
        &mut self,
        revision: u64,
        position: u32,
        tokens: &[U24],
        rows: &Tensor,
        least: usize,
    ) -> Result<()> {
        if position == 0 {
            *self = Self {
                revision,
                ..Default::default()
            };
        } else if !self.settle(revision, position, least)? {
            self.revision = revision;
            self.lose();
            return Ok(());
        }
        self.rows = Some(match self.rows.take() {
            Some(earlier) => shape::cat(&[&earlier, rows], 0).await?,
            None => rows.clone(),
        });
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }
}
/// A drafted block between its forward and the rows kept from it.
struct StagedBlock {
    lane: u32,
    position: u32,
    /// The drafter read every pending row to draft for this block.
    drafted: bool,
    block: SpeculativeBlock,
}
/// Drafting state of a cache: one entry per lane when the model has a drafter.
#[derive(Default)]
pub(super) struct Drafting {
    history: Option<HistoryId>,
    lanes: Box<[DraftState]>,
    staged: Option<StagedBlock>,
    /// The DSpark draft model's recorded query pass, once one has run.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(super) recording: Option<dspark::inference::Recording>,
}
impl Drafting {
    pub(super) fn new(lanes: usize, history: Option<HistoryId>) -> Self {
        Self {
            history,
            lanes: std::iter::repeat_with(DraftState::default)
                .take(if history.is_some() { lanes } else { 0 })
                .collect(),
            ..Default::default()
        }
    }
    pub(super) fn history(&self) -> Result<HistoryId> {
        self.history.context("cache has no draft history")
    }
    fn lane(&mut self, lane: u32) -> Option<&mut DraftState> {
        self.lanes.get_mut(lane as usize)
    }
}

impl Model {
    pub(super) async fn forward_block(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        ids: Option<&DeviceProposals>,
    ) -> Result<Tensor> {
        let [lane] = step.lanes else {
            anyhow::bail!("a drafted block takes one lane");
        };
        let final_layer = [self.layers.len()];
        let layers = match self.speculator.inputs() {
            DraftInputs::Layers(layers) => layers,
            DraftInputs::FinalNorm => &final_layer,
        };
        let block = self.verify_block(cache, step, layers, ids).await?;
        let logits = block.logits.clone();
        cache.draft.staged = Some(StagedBlock {
            lane: lane.lane,
            position: lane.position,
            drafted: block.rows > 1,
            block,
        });
        Ok(logits)
    }
    /// Keep the target state at the end of the accepted prefix and make only
    /// that prefix's features available to the head for the next round.
    pub(super) async fn keep_block(&self, cache: &mut Cache, tokens: &[U24]) -> Result<()> {
        let rows = tokens.len();
        let staged = cache.draft.staged.take().context("no drafted block is staged")?;
        ensure!(
            (1..=staged.block.rows).contains(&rows),
            "kept rows outside the drafted block"
        );
        if rows < staged.block.rows {
            cache.keep_rows(&staged.block, rows).await?;
        }
        let mut kept = Vec::with_capacity(staged.block.hidden.len());
        for hidden in &staged.block.hidden {
            kept.push(hidden.narrow(0, 0, rows)?);
        }
        let kept = self.speculator.context(&kept).await?;
        let state = cache.draft.lane(staged.lane).context("drafting lane")?;
        let pending = match (&state.rows, staged.drafted) {
            (Some(earlier), false) => Some(shape::cat(&[earlier, &kept], 0).await?),
            _ => None,
        };
        // Nothing waits from here to the caller's commit.
        let state = cache.draft.lane(staged.lane).context("drafting lane")?;
        match pending {
            Some(rows) => state.rows = Some(rows),
            None => {
                state.seeded = staged.position;
                state.tokens.clear();
                state.rows = Some(kept);
            }
        }
        state.tokens.extend_from_slice(tokens);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::DType;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn target() -> Result<Config> {
        Config::from_json(serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen3_5/config.json"
        ))?)
    }

    #[clumsy_compute_macros::test]
    async fn explicit_mtp_does_not_load_an_embedded_dspark() -> Result<()> {
        let c = target()?;
        let mut layer = serde_json::to_value(&c)?;
        layer["model_type"] = "qwen3".into();
        layer["layer_types"] = json!(["sliding_attention", "sliding_attention"]);
        layer["sliding_window"] = 8.into();
        layer["rope_parameters"] = json!({"rope_theta":10000., "partial_rotary_factor":1.});
        let draft: dspark::Config = serde_json::from_value(json!({
            "speculators_model_type":"dspark", "aux_hidden_state_layer_ids":[1], "block_size":2,
            "mask_token_id":1, "markov_rank":1, "markov_head_type":"vanilla", "sample_from_anchor":true,
            "transformer_layer_config":layer
        }))?;
        draft.validate()?;
        let metadata = HeadMetadata {
            draft: Some(draft),
            foreign_mtp: false,
        };
        let root = VarBuilder::new(BTreeMap::new(), DType::BF16, Device::Cpu);
        let options = DraftOptions {
            drafter: Drafter::Mtp,
            ..Default::default()
        };
        let err = metadata
            .attach(Some(options), &root, &c)
            .await
            .err()
            .expect("MTP weights are absent");
        assert!(err.to_string().contains("needs an MTP head"), "{err:#}");
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn auto_skips_mtp_when_the_target_has_no_full_attention() -> Result<()> {
        let mut c = target()?;
        c.decoder.layer_types.fill("linear_attention".into());
        let weight = Tensor::from_slice_on(&[0f32], &[1], &Device::Cpu).await?;
        let root = VarBuilder::new(
            BTreeMap::from([("mtp.fc.weight".into(), weight)]),
            DType::BF16,
            Device::Cpu,
        );
        let metadata = || HeadMetadata {
            draft: None,
            foreign_mtp: false,
        };
        assert!(
            !metadata()
                .attach(Some(DraftOptions::default()), &root, &c)
                .await?
                .active()
        );
        let options = DraftOptions {
            drafter: Drafter::Mtp,
            ..Default::default()
        };
        let error = metadata()
            .attach(Some(options), &root, &c)
            .await
            .err()
            .expect("MTP requires a full-attention target layer");
        assert!(error.to_string().contains("full-attention"), "{error:#}");
        Ok(())
    }
}
