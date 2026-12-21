//! Inference features live with the lane: one committed final row for MTP,
//! or projected layer outputs in DSpark's own BF16 pages. A verification block
//! is provisional until the decoder tells us how many target rows to keep.
use super::*;
use crate::decoder::{
    HistoryId,
    RecurrentId,
    StateTensor,
};
use crate::{
    Drafter,
    dspark::{
        self,
        inference::{
            Attached,
            Target,
        },
    },
};
use clumsy_nn::linear_b;
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_tensor::operation::shape;
use std::rc::Rc;

/// The tensors of the one-step head under its `mtp.` scope: the projection of
/// the final hidden row joined with the next token's embedding, and the norm
/// after it. A donor holds exactly these, and drafting reads no others.
pub(super) const MTP_TENSORS: [&str; 2] = ["fc.weight", "norm.weight"];

pub(super) struct Mtp {
    fc: Linear,
    norm: RmsNorm,
}
pub(super) enum Head {
    Mtp(Box<Mtp>),
    Dspark(Box<Attached>),
}
/// What the archive holds for the heads a load may draft with, read before
/// its tensors move into the placement.
pub(super) struct HeadMetadata {
    /// The configuration an explicit DSpark request attaches with.
    dspark: Option<dspark::Config>,
    /// The first tensor under `mtp.` outside `MTP_TENSORS`. The weights then
    /// describe a head the one-step module does not implement.
    foreign: Option<Rc<str>>,
}
impl Head {
    pub(super) fn metadata(source: &SourceArchive<'_>, options: &ModelLoadOptions) -> Result<HeadMetadata> {
        let dspark = if options.drafting.drafter == Drafter::Dspark {
            Attached::metadata(source).context("parse SmolLM3 DSpark configuration")?
        } else {
            None
        };
        let foreign = source
            .tensors()
            .keys()
            .find(|name| {
                name.strip_prefix("mtp.")
                    .is_some_and(|rest| !MTP_TENSORS.contains(&rest))
            })
            .cloned();
        Ok(HeadMetadata { dspark, foreign })
    }
    pub(super) fn inputs(&self) -> DraftInputs<'_> {
        match self {
            Self::Mtp(_) => DraftInputs::FinalNorm,
            Self::Dspark(head) => DraftInputs::Layers(&head.taps),
        }
    }
    /// The head an inference load drafts with. `Auto` loads the one-step MTP
    /// head when the weights hold one under `mtp.`, as a native export of a load
    /// with an attached MTP head does, and is otherwise headless. Weights with
    /// any other tensor under `mtp.` describe a head the one-step module does
    /// not implement, so `Auto` warns and stays headless and `Mtp` fails. That
    /// check precedes the presence probe, because a native export keeps a
    /// probed tensor even when no head loads.
    pub(super) async fn load(
        target: Target,
        options: &ModelLoadOptions,
        metadata: HeadMetadata,
        root: VarBuilder,
    ) -> Result<Option<Self>> {
        if options.mode != LoadMode::Inference {
            return Ok(None);
        }
        let mtp = root.pp("mtp");
        let unsupported = "drafting supports a one-step head of mtp.fc.weight and mtp.norm.weight";
        Ok(match (options.drafting.drafter, metadata.foreign) {
            (Drafter::None, _) => None,
            (Drafter::Mtp, Some(name)) => anyhow::bail!("SmolLM3 MTP {unsupported}, not {name}"),
            (Drafter::Auto, Some(name)) => {
                log::warn!("SmolLM3 MTP head is not loaded: {unsupported}, not {name}");
                None
            }
            (Drafter::Auto, None) if !mtp.contains("fc.weight")? => None,
            (Drafter::Auto | Drafter::Mtp, None) => {
                let w = target.width;
                let input = w.checked_mul(2).context("SmolLM3 MTP input width overflow")?;
                Some(Self::Mtp(Box::new(Mtp {
                    fc: linear_b(input, w, false, mtp.pp("fc")).await?,
                    norm: rms_norm(w, 1e-6, mtp.pp("norm")).await?,
                })))
            }
            (Drafter::Dspark, _) => {
                let c = metadata.dspark.context("DSpark needs an attached draft model")?;
                Some(Self::Dspark(Box::new(
                    Attached::load(&root, &c, target, options.drafting).await?,
                )))
            }
        })
    }
    pub(super) fn capacity(&self) -> usize {
        match self {
            Self::Mtp(_) => 1,
            Self::Dspark(head) => head.limit,
        }
    }
}
#[derive(Clone, Copy)]
pub(super) enum HeadState {
    None,
    Mtp(RecurrentId),
    Dspark(HistoryId),
}
pub(super) struct Declaration {
    pub spec: StateSpec,
    pub layers: Vec<(usize, usize)>,
    pub head: HeadState,
}
impl HeadState {
    pub(super) fn declare<M: Module>(model: &Model<M>, spec: &mut StateSpec) -> Self {
        match &model.head {
            None => Self::None,
            Some(Head::Mtp(_)) => Self::Mtp(spec.recurrent(vec![StateTensor {
                dims: vec![1, model.config.decoder.hidden_size],
                dtype: DType::BF16,
                device: model.device.clone(),
            }])),
            Some(Head::Dspark(draft)) => Self::Dspark(draft.declare_history(spec, &model.device)),
        }
    }
}
pub(super) struct Staged {
    pub lane: u32,
    pub position: u32,
    pub blocks: Vec<u32>,
    pub block_size: u32,
    pub features: Tensor,
}

impl<M: Module> Model<M> {
    pub(super) async fn forward_with_head(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        logits: crate::Logits,
        mut observe: Option<&mut dyn FnMut(ForwardPoint, &Tensor)>,
        staged: bool,
        proposals: Option<&DeviceProposals>,
    ) -> Result<Tensor> {
        let head = self.head.as_ref().context("no SmolLM3 head")?;
        let input = HostInput::new(self, step, proposals)?;
        let hidden = match proposals {
            Some(ids) => {
                let TokenTable::Dense(table) = &self.embedding else {
                    anyhow::bail!("device proposals require a dense token table")
                };
                ids.embed(table, input.tokens[0]).await?
            }
            None => self.lookup_rows(&input).await?,
        };
        let inputs = head.inputs();
        let mut captured = inputs.capture();
        let mut capture = |point, value: &Tensor| {
            if let Some(f) = &mut observe {
                f(point, value);
            }
            match point {
                ForwardPoint::FinalNorm if inputs.final_norm() => captured[0] = Some(value.clone()),
                ForwardPoint::LayerOutput(layer) => self.layers[layer].capture_output(value, &mut captured),
                _ => (),
            }
        };
        let result = self
            .forward_eager(cache, &input, hidden, logits, Some(&mut capture))
            .await?;
        let captured = DraftInputs::collect(captured)?;
        let features = match head {
            Head::Mtp(_) => captured.into_iter().next().unwrap(),
            Head::Dspark(head) => head.context_from_layers(&captured).await?,
        };
        if staged {
            let [lane] = step.lanes else {
                anyhow::bail!("a drafted round needs one lane")
            };
            cache.staged = Some(Staged {
                lane: lane.lane,
                position: lane.position,
                blocks: lane.blocks.to_vec(),
                block_size: step.block_size,
                features,
            });
        } else {
            let mut start = 0;
            for lane in step.lanes {
                let n = if inputs.final_norm() && logits == crate::Logits::Last {
                    1
                } else {
                    lane.tokens.len()
                };
                self.keep_features(
                    cache,
                    lane.lane,
                    lane.position,
                    lane.blocks,
                    step.block_size,
                    &features.narrow(0, start, n)?,
                )
                .await?;
                start += n;
            }
        }
        Ok(result)
    }
    pub(super) async fn keep_features(
        &self,
        cache: &mut Cache,
        lane: u32,
        position: u32,
        blocks: &[u32],
        block_size: u32,
        features: &Tensor,
    ) -> Result<()> {
        let n = features.layout().dim(0);
        match (&self.head, cache.draft) {
            (Some(Head::Mtp(_)), HeadState::Mtp(id)) => {
                cache
                    .state
                    .stage_recurrent(id, lane as usize, &[features.narrow(0, n - 1, 1)?])
                    .await
            }
            (Some(Head::Dspark(head)), HeadState::Dspark(id)) => {
                head.extend_history(&mut cache.state, id, position, blocks, block_size, features)
                    .await
            }
            _ => anyhow::bail!("no SmolLM3 draft state"),
        }
    }
    pub(super) async fn propose(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        count: usize,
    ) -> Result<Option<Proposals>> {
        cache.staged = None;
        let [lane] = step.lanes else { return Ok(None) };
        let [_] = lane.tokens else { return Ok(None) };
        if count == 0 {
            return Ok(Some(Proposals::Host(Vec::new())));
        }
        ensure!(count <= self.draft_capacity(), "too many SmolLM3 proposals");
        let choices = match (&self.head, cache.draft) {
            (Some(Head::Mtp(head)), HeadState::Mtp(id)) => {
                let Some(rows) = cache.state.recurrent(id, lane.lane as usize)? else {
                    return Ok(None);
                };
                let embedded = self
                    .embedding
                    .lookup(lane.tokens, &self.device)
                    .await?
                    .to_device(&self.device)
                    .await?;
                let input = shape::cat(&[&rows[0], &embedded], 1).await?;
                let predicted = head.norm.forward_single(&head.fc.forward_single(&input).await?).await?;
                extreme_index(&self.lm_head.forward_single(&predicted).await?, 1, Extremum::Max, true)?.reshape(&[1])?
            }
            (Some(Head::Dspark(head)), HeadState::Dspark(id)) => {
                head.propose(
                    &mut cache.state,
                    id,
                    step,
                    count,
                    async |token, id| {
                        self.embedding
                            .lookup_ids(&[U24::new(token)], id, None)
                            .await?
                            .to_device(&self.device)
                            .await
                    },
                    #[cfg(any(feature = "cuda", feature = "hip"))]
                    None,
                )
                .await?
            }
            _ => return Ok(None),
        };
        let ids = Proposals::Device(DeviceProposals::from_head(choices, self.config.embedding.vocab_size)?);
        Ok(Some(ids.for_table(&self.embedding).await?))
    }
}
