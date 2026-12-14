//! Fixed-capacity observation and typed-action packing for the policy.

use super::{
    PolicyHead,
    PolicyRecord,
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    BatchBuffer,
    Device,
    Tensor,
};

/// Reusable capacity for one typed policy. Packed views must finish forward and
/// backward before the next call overwrites this workspace.
pub struct PolicyWorkspace<H: PolicyHead, const FEATURES: usize> {
    observations: BatchBuffer<f32>,
    actions: H::Workspace,
    head: H,
    device: Device,
}

/// A minibatch whose tensors share the workspace's backing.
pub struct PolicyBatch<H: PolicyHead> {
    pub(super) observations: Tensor,
    pub(super) actions: H::Batch,
}

impl<H: PolicyHead, const FEATURES: usize> PolicyWorkspace<H, FEATURES> {
    pub(super) async fn new(head: &H, device: &Device, capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "policy minibatch capacity must be positive");
        Ok(Self {
            observations: BatchBuffer::new(capacity, FEATURES, device).await?,
            actions: head.workspace(capacity, device).await?,
            head: head.clone(),
            device: device.clone(),
        })
    }

    pub(super) async fn pack(
        &mut self,
        head: &H,
        device: &Device,
        observations: &[[f32; FEATURES]],
        records: &[PolicyRecord<H::Latent>],
        indices: &[usize],
        validate_observation: impl Fn(&[f32; FEATURES]) -> Result<()>,
    ) -> Result<PolicyBatch<H>> {
        let rows = indices.len();
        ensure!(
            rows > 0 && rows <= self.observations.capacity(),
            "invalid policy minibatch size"
        );
        ensure!(
            observations.len() == records.len(),
            "policy observation/record count mismatch"
        );
        ensure!(
            &self.head == head && self.device.as_ref().same_device(&device.as_ref()),
            "workspace belongs to different action bounds or an execution owner"
        );
        // Validate all source rows before any tensor backing is overwritten.
        for &index in indices {
            ensure!(index < observations.len(), "minibatch index is outside the rollout");
            validate_observation(&observations[index])?;
            head.validate_record(&records[index])?;
        }
        for (row, &index) in self
            .observations
            .rows_mut(rows)?
            .as_chunks_mut::<FEATURES>()
            .0
            .iter_mut()
            .zip(indices)
        {
            row.copy_from_slice(&observations[index]);
        }
        let actions = head.pack(&mut self.actions, records, indices).await?;
        Ok(PolicyBatch {
            observations: self.observations.upload(rows).await?,
            actions,
        })
    }
}
