//! Reusable targets shared by PPO policies of any observation/action type.

use super::{
    PpoTargets,
    TrainablePolicy,
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    BatchBuffer,
    Device,
};

pub(super) struct MinibatchBuffer {
    advantages: BatchBuffer<f32>,
    returns: BatchBuffer<f32>,
    old_log_probability: BatchBuffer<f32>,
}

impl MinibatchBuffer {
    pub async fn new(batch_size: usize, device: &Device) -> Result<Self> {
        ensure!(batch_size > 0, "PPO minibatch capacity must be positive");
        Ok(Self {
            advantages: BatchBuffer::new(batch_size, 1, device).await?,
            returns: BatchBuffer::new(batch_size, 1, device).await?,
            old_log_probability: BatchBuffer::new(batch_size, 1, device).await?,
        })
    }

    /// Validate and fill host targets before policy-specific packing or upload.
    pub fn prepare<P: TrainablePolicy>(
        &mut self,
        records: &[P::Record],
        indices: &[usize],
        advantages: &[f32],
        returns: &[f32],
    ) -> Result<()> {
        let rows = indices.len();
        let count = records.len();
        ensure!(
            rows > 0 && rows <= self.advantages.capacity(),
            "invalid PPO minibatch size"
        );
        ensure!(
            advantages.len() == count && returns.len() == count,
            "rollout minibatch fields have different lengths"
        );
        let host_advantages = self.advantages.rows_mut(rows)?;
        let host_returns = self.returns.rows_mut(rows)?;
        let host_log_probability = self.old_log_probability.rows_mut(rows)?;
        for (row, &index) in indices.iter().enumerate() {
            ensure!(index < count, "minibatch row index is outside rollout");
            let log_probability = P::log_probability(&records[index]);
            ensure!(
                [log_probability, advantages[index], returns[index]]
                    .iter()
                    .all(|value| value.is_finite()),
                "nonfinite PPO minibatch target"
            );
            host_advantages[row] = advantages[index];
            host_returns[row] = returns[index];
            host_log_probability[row] = log_probability;
        }
        Ok(())
    }

    /// Publish a successfully prepared prefix. Views share mutable backing;
    /// complete this minibatch's backward before the next preparation/upload.
    pub async fn upload(&mut self, rows: usize) -> Result<PpoTargets> {
        Ok(PpoTargets {
            advantages: self.advantages.upload(rows).await?.reshape(&[rows])?,
            returns: self.returns.upload(rows).await?.reshape(&[rows])?,
            old_log_probability: self.old_log_probability.upload(rows).await?.reshape(&[rows])?,
        })
    }
}
