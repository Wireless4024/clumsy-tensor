//! Policy-owned observation/action preparation for local training algorithms.

use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Parameters,
    Tensor,
};
use std::future::{
    Future,
    ready,
};

/// Differentiable policy quantities for the selected rollout rows.
///
/// Each tensor has dtype F32, shape `[rows]`, and the policy's execution owner.
/// Values estimate discounted return in the same units used by the rollout and
/// reward scaling. Entropy is the policy's chosen exploration regularizer.
/// The trainer validates shape, dtype and owner before computing its objective.
pub struct PolicyEvaluation {
    pub log_probability: Tensor,
    pub values: Tensor,
    pub entropy: Tensor,
}

impl PolicyEvaluation {
    pub(super) fn validate(&self, rows: usize, device: &Device) -> Result<()> {
        for (name, value) in [
            ("log probability", &self.log_probability),
            ("value", &self.values),
            ("entropy", &self.entropy),
        ] {
            ensure!(value.dtype() == DType::F32, "policy {name} output must use F32");
            ensure!(
                value.layout().rank() == 1 && value.layout().dim(0) == rows,
                "policy {name} output must have shape [{rows}]"
            );
            ensure!(
                value.device().same_device(&device.as_ref()),
                "policy {name} output belongs to a different execution owner"
            );
        }
        Ok(())
    }
}

/// Adapt a policy to training without fixing its observation or action type.
///
/// The policy owns action encoding, observation packing and evaluation. The
/// trainer owns return/advantage targets, the chosen objective and the shared NN
/// optimizer. Sampling can independently use
/// [`crate::rollout::BatchPolicy`] with the same observation and record types.
///
/// Workspaces retain allocation across minibatches. Batches can contain tensor
/// views into that workspace; their forward and backward complete before the
/// next packing call. Types and futures need not implement Send, Sync or Clone.
pub trait TrainablePolicy {
    type Observation;
    type Record;
    type Workspace;
    type Batch;

    /// Stable canonical parameters. A trainer binds to their actual TensorIds.
    fn parameters(&self) -> Parameters;

    /// One execution owner for parameters, minibatch tensors and optimizer state.
    fn device(&self) -> &Device;

    /// Log probability recorded by the policy that collected this action.
    /// PPO uses this for its likelihood ratio; REINFORCE does not read it.
    fn log_probability(record: &Self::Record) -> f32;

    /// Prepare reusable policy-specific capacity for at most this many rows.
    fn new_workspace(&self, capacity: usize) -> impl Future<Output = Result<Self::Workspace>>;

    /// Select rows in exactly the supplied order and prepare their action data.
    /// Validate policy-specific shapes and values before overwriting published
    /// tensor backing. No per-record cloning is required by this interface.
    /// Successful completion makes every prepared upload available to evaluation.
    fn pack_batch(
        &self,
        workspace: &mut Self::Workspace,
        observations: &[Self::Observation],
        records: &[Self::Record],
        indices: &[usize],
    ) -> impl Future<Output = Result<Self::Batch>>;

    /// Reevaluate recorded actions with gradients for the current parameters.
    fn evaluate_batch(&self, batch: &Self::Batch) -> impl Future<Output = Result<PolicyEvaluation>>;

    /// Apply policy-specific constraints or update provenance after a committed
    /// optimizer step. If this fails, that optimizer update is not rolled back.
    fn after_optimizer_step(&mut self) -> impl Future<Output = Result<()>> {
        ready(Ok(()))
    }
}
