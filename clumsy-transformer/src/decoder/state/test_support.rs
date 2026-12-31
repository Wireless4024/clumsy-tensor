//! Exercise the storage plans without constructing a model or a decoder.
use super::*;
use crate::decoder::BackingStore;
use std::rc::Rc;

impl LaneStorage {
    pub(in crate::decoder) async fn write_history(
        &mut self,
        id: HistoryId,
        blocks: &[u32],
        start: usize,
        values: [&Tensor; 2],
    ) -> Result<()> {
        self.pools[id.pool]
            .dense_mut()?
            .write_history(id.layer, blocks, start, values)
            .await
    }

    pub(in crate::decoder) async fn download(
        &self,
        lane: usize,
        blocks: &[u32],
        end: usize,
    ) -> Result<StateCheckpoint> {
        let queue = self.transfer_queue()?;
        let permit = queue.reserve(self.checkpoint_bytes(lane, end)?)?;
        let host = BackingStore::new(u64::MAX);
        let versions = blocks.iter().map(|_| Rc::new(())).collect::<Vec<_>>();
        let plan = self
            .prepare_checkpoint(lane, blocks, end, &host, &versions, &Rc::new(()))
            .await?;
        permit
            .spawn(async move { plan.execute(&queue).await })
            .await?
            .into_result()
    }

    pub(in crate::decoder) async fn restore(
        &mut self,
        lane: usize,
        blocks: &[u32],
        checkpoint: &StateCheckpoint,
    ) -> Result<()> {
        let validated = self.validate_checkpoint(checkpoint.clone(), checkpoint.manifest.end)?;
        self.validate_parameters(&validated).await?;
        let queue = self.transfer_queue()?;
        let permit = queue.reserve(checkpoint.transfer_bytes()?)?;
        let plan = self.prepare_restore(lane, blocks, &validated).await?;
        let ready = permit
            .spawn(async move { plan.execute(&queue).await })
            .await?
            .into_result()?;
        self.stage_restore(lane, ready).await?.finish();
        Ok(())
    }
}
