//! Pack logical lanes for embedding, rotary coordinates and paged attention.
use super::{
    DeviceProposals,
    LaneStep,
    LaneStorage,
    TokenModel,
};
use crate::PreparedPrompt;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    KvSequence,
    PagedBatch,
    Result,
    Tensor,
    U24,
};
use std::{
    borrow::Cow,
    ops::Range,
};

pub(crate) struct HostInput<'a, P = u32> {
    pub tokens: Cow<'a, [U24]>,
    pub positions: Box<[P]>,
    pub rows: PackedRows<'a>,
}

/// Device proposals add physical rows after the anchor, not host token IDs.
/// KV addresses use physical positions, never a prompt's rotary coordinates.
pub(crate) struct PackedRows<'a> {
    pub lanes: &'a [LaneStep<'a>],
    extra: usize,
    pub max_len: u32,
    pub last: Box<[u32]>,
}

impl<'a> HostInput<'a> {
    pub fn text(
        model: &impl TokenModel,
        lanes: &'a [LaneStep<'a>],
        proposals: Option<&DeviceProposals>,
        pad: Option<u32>,
    ) -> Result<Self> {
        Self::new(model, lanes, proposals, pad, |_, range, positions| {
            positions.extend(range);
            Ok(())
        })
    }
}

impl<'a, P> HostInput<'a, P> {
    /// Full forwards and direct model calls can enter without a TokenDecoder.
    /// Validate before the first lookup, including SmolLM3's unchecked gather.
    pub fn new(
        model: &impl TokenModel,
        lanes: &'a [LaneStep<'a>],
        proposals: Option<&DeviceProposals>,
        image_lookup: Option<u32>,
        map_positions: impl Fn(Option<&PreparedPrompt>, Range<u32>, &mut Vec<P>) -> Result<()>,
    ) -> Result<Self> {
        ensure!(!lanes.is_empty(), "decoder batch is empty");
        ensure!(
            proposals.is_none() || matches!(lanes, [lane] if lane.tokens.len() == 1 && lane.prepared.is_none()),
            "device proposals need one text anchor"
        );
        let extra = proposals.map_or(0, DeviceProposals::count);
        let mut tokens = match lanes {
            [lane] if lane.prepared.is_none() => Cow::Borrowed(lane.tokens),
            _ => Cow::Owned(Vec::new()),
        };
        let mut positions = Vec::new();
        let mut last = Vec::with_capacity(lanes.len());
        let mut max_len = 0;
        for lane in lanes {
            let count = lane
                .tokens
                .len()
                .checked_add(extra)
                .context("context length overflow")?;
            let end = lane
                .position
                .checked_add(u32::try_from(count)?)
                .context("context length overflow")?;
            ensure!(
                !lane.tokens.is_empty() && end as usize <= model.max_seq_len(),
                "empty input or context limit exceeded"
            );
            if let Some(prompt) = lane.prepared {
                model.validate_prompt(prompt)?;
                prompt.validate_append(
                    lane.position as usize,
                    lane.tokens,
                    model.vocab_size(),
                    lane.prepared_prefix,
                )?;
            } else {
                ensure!(
                    crate::input::tokens_in_vocab(lane.tokens, model.vocab_size()),
                    "token outside model vocabulary"
                );
            }
            if let Cow::Owned(ids) = &mut tokens {
                let start = ids.len();
                ids.extend_from_slice(lane.tokens);
                if let Some(prompt) = lane.prepared {
                    let lookup = image_lookup.context("image input requires a lookup token")?;
                    prompt.fill_image_ids(lane.position as usize, &mut ids[start..], U24::new(lookup));
                }
            }
            map_positions(lane.prepared, lane.position..end, &mut positions)?;
            last.push(u32::try_from(tokens.len() + extra - 1)?);
            max_len = max_len.max(end);
        }
        Ok(Self {
            tokens,
            positions: positions.into_boxed_slice(),
            rows: PackedRows {
                lanes,
                extra,
                max_len,
                last: last.into_boxed_slice(),
            },
        })
    }
}

impl PackedRows<'_> {
    pub fn counts(&self) -> impl Iterator<Item = usize> + '_ {
        self.lanes.iter().map(|lane| lane.tokens.len() + self.extra)
    }

    pub fn selection(&self, logits: crate::Logits) -> Option<&[u32]> {
        // With one packed row per lane, the hidden states are already in
        // output order. Count device proposals as rows, not just host IDs.
        (logits == crate::Logits::Last && self.counts().any(|rows| rows > 1)).then_some(&self.last)
    }

    // A full forward without a cache doesn't need a page table.
    pub(super) fn sequences(&self) -> Box<[KvSequence<'_>]> {
        self.lanes
            .iter()
            .zip(self.counts())
            .map(|(lane, count)| KvSequence {
                position: lane.position,
                count,
                blocks: lane.blocks,
            })
            .collect()
    }

    pub async fn prepare(&self, state: &LaneStorage) -> Result<Vec<PagedBatch>> {
        state.prepare_histories(&self.sequences(), self.max_len).await
    }
}

pub(crate) async fn select_rows(hidden: Tensor, last: Option<&[u32]>, device: &Device) -> Result<Tensor> {
    let Some(last) = last else { return Ok(hidden) };
    hidden
        .index_select(&Tensor::from_slice_on(last, &[last.len()], device).await?, 0)
        .await
}

#[test]
fn last_logits_skip_only_identity_selection() {
    use crate::Logits;

    let tokens = [U24::new(1), U24::new(2)];
    let lane = |lane, n| LaneStep {
        lane,
        ..LaneStep::fresh(&tokens[..n], None, &[])
    };
    let decode = PackedRows {
        lanes: &[lane(1, 1), lane(0, 1)],
        extra: 0,
        max_len: 1,
        last: Box::new([0, 1]),
    };
    assert_eq!(decode.selection(Logits::Last), None);

    let mixed = PackedRows {
        lanes: &[lane(1, 2), lane(0, 1)],
        extra: 0,
        max_len: 2,
        last: Box::new([1, 2]),
    };
    assert_eq!(mixed.selection(Logits::Last), Some([1, 2].as_slice()));
    assert_eq!(mixed.selection(Logits::All), None);
}
