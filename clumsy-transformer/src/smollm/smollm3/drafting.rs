//! Inference features live with the lane: one committed final row for MTP,
//! or projected layer outputs in DSpark's own BF16 pages. A verification block
//! is provisional until the decoder tells us how many target rows to keep.
use super::*;
use crate::decoder::drafting::DraftHead;
use crate::decoder::{
    HistoryId,
    RecurrentId,
};
use clumsy_nn::linear_b;
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_tensor::operation::shape;

/// The tensors of the one-step head under its `mtp.` scope: the projection of
/// the final hidden row joined with the next token's embedding, and the norm
/// after it. A donor holds exactly these, and drafting reads no others.
pub(super) const MTP_TENSORS: [&str; 2] = ["fc.weight", "norm.weight"];

pub(super) struct Mtp {
    fc: Linear,
    norm: RmsNorm,
}
pub(super) type Head = DraftHead<Mtp>;
impl Head {
    pub(super) async fn attach(metadata: HeadMetadata, root: &VarBuilder, config: &Config) -> Result<Self> {
        let w = config.decoder.hidden_size;
        metadata
            .attach(root, config, w, async |mtp, required, foreign| {
                if let Some(name) = foreign {
                    let unsupported = "drafting supports a one-step head of mtp.fc.weight and mtp.norm.weight";
                    ensure!(!required, "SmolLM3 MTP {unsupported}, not {name}");
                    log::warn!("SmolLM3 MTP head is not loaded: {unsupported}, not {name}");
                    return Ok(None);
                }
                if !required && !mtp.contains("fc.weight")? {
                    return Ok(None);
                }
                let input = w.checked_mul(2).context("SmolLM3 MTP input width overflow")?;
                Ok(Some(Mtp {
                    fc: linear_b(input, w, false, mtp.pp("fc")).await?,
                    norm: rms_norm(w, 1e-6, mtp.pp("norm")).await?,
                }))
            })
            .await
    }
}
pub(super) struct Declaration {
    pub spec: StateSpec,
    pub layers: Box<[HistoryId]>,
    pub head: HeadState<RecurrentId>,
}
pub(super) struct Pages {
    blocks: Box<[u32]>,
    block_size: u32,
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
        let head = &self.head;
        let input = HostInput::text(self, step.lanes, proposals, None)?;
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
        if staged {
            let [lane] = step.lanes else {
                anyhow::bail!("a drafted round needs one lane")
            };
            let pages = Pages {
                blocks: if inputs.final_norm() {
                    Box::default()
                } else {
                    lane.blocks.into()
                },
                block_size: step.block_size,
            };
            cache.staged = Some(Pending::new(lane, captured.into_vec(), pages));
        } else {
            let features = head.context(&captured).await?;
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
    pub(super) async fn keep_block(&self, cache: &mut Cache, tokens: &[U24]) -> Result<()> {
        let staged = Pending::take(&mut cache.staged, tokens.len())?;
        let features = self.head.context(&staged.hidden).await?;
        self.keep_features(
            cache,
            staged.lane,
            staged.position,
            &staged.target.blocks,
            staged.target.block_size,
            &features,
        )
        .await
    }
    async fn keep_features(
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
            (Head::Mtp(..), HeadState::Mtp(id)) => {
                cache
                    .state
                    .stage_recurrent(id, lane as usize, &[features.narrow(0, n - 1, 1)?])
                    .await
            }
            (Head::Dspark(head), HeadState::Dspark(id)) => {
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
            (Head::Mtp(head, _), HeadState::Mtp(id)) => {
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
            (Head::Dspark(head), HeadState::Dspark(id)) => {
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
        Ok(Some(
            Proposals::from_head(choices, self.config.embedding.vocab_size, &self.embedding).await?,
        ))
    }
}
