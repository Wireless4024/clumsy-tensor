//! A DSpark drafter uses the target lane's page table, but its own dense KV layers.
use super::{
    History,
    inference::Attached,
};
use crate::decoder::{
    HistoryId,
    LaneStorage,
    StateSpec,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    KvSequence,
    Tensor,
};

impl Attached {
    /// Declare consecutive BF16 histories in the same pool. The first ID addresses
    /// the run; the target's KV format does not change the drafter's representation.
    pub(crate) fn declare_history(&self, spec: &mut StateSpec, device: &Device) -> HistoryId {
        let c = self.drafter.layers();
        let mut layer = || spec.history(device.clone(), c.num_key_value_heads, c.head_dim, None);
        let first = layer();
        for _ in 1..c.num_hidden_layers {
            layer();
        }
        first
    }

    /// Write only the context rows the target kept, replacing provisional query KV
    /// at those positions. The caller decides which prefix has been accepted.
    pub(crate) async fn extend_history(
        &self,
        state: &mut LaneStorage,
        id: HistoryId,
        position: u32,
        blocks: &[u32],
        block_size: u32,
        context: &Tensor,
    ) -> Result<()> {
        let (sequences, end) = history_rows(position, context.layout().dim(0), blocks, block_size)?;
        let pool = &mut state.pools[id.pool];
        let batch = pool.prepare_capacity(&sequences, end).await?;
        let mut history = History {
            kv: pool.dense_mut()?,
            batch: &batch,
            first: id.layer,
            window: None,
        };
        self.drafter.extend(context, position as usize, &mut history).await
    }
}

/// Restrict the lane's table to the pages through the last row. `end` is the
/// logical end, even when a replay recording reserves a larger capacity.
pub(super) fn history_rows(
    position: u32,
    count: usize,
    blocks: &[u32],
    block_size: u32,
) -> Result<([KvSequence<'_>; 1], u32)> {
    ensure!(block_size != 0, "DSpark needs a nonzero page size");
    let end = position
        .checked_add(u32::try_from(count)?)
        .context("DSpark position overflow")?;
    let blocks = blocks
        .get(..end.div_ceil(block_size) as usize)
        .context("DSpark page table too short")?;
    Ok((
        [KvSequence {
            position,
            count,
            blocks,
        }],
        end,
    ))
}
