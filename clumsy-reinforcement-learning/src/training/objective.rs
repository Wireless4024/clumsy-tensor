//! Explicit learning objectives over a policy evaluation and fixed rollout targets.

use super::PolicyEvaluation;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
};
use clumsy_tensor::operation::creation;

/// Fixed collection data for the selected minibatch, each with shape `[rows]`.
///
/// Advantages are normalized across the rollout. Returns retain the configured
/// reward scale, and old log probabilities belong to the collection policy.
/// These tensors share the trainer's reusable backing. Complete the loss and
/// backward before the next minibatch upload; retaining a handle is not a snapshot.
pub struct PpoTargets {
    pub advantages: Tensor,
    pub returns: Tensor,
    pub old_log_probability: Tensor,
}

impl PpoTargets {
    /// Require the same row count, F32 dtype, and execution owner as the policy.
    pub fn validate(&self, rows: usize, device: &Device) -> Result<()> {
        for (name, tensor) in [
            ("advantages", &self.advantages),
            ("returns", &self.returns),
            ("old log probability", &self.old_log_probability),
        ] {
            ensure!(tensor.dtype() == DType::F32, "PPO {name} target must use F32");
            ensure!(
                tensor.layout().dims().eq([rows]),
                "PPO {name} target must have shape [{rows}]"
            );
            ensure!(
                tensor.device().same_device(&device.as_ref()),
                "PPO {name} target belongs to a different execution owner"
            );
        }
        Ok(())
    }
}

/// A differentiable total and scalar diagnostics on the policy's execution owner.
///
/// Only `total` is backpropagated. The other terms populate the trainer's named
/// metrics and need not require gradients. All five must be finite F32 scalars;
/// the trainer checks that contract before its optimizer writes any state.
pub struct PpoLoss {
    pub total: Tensor,
    pub policy: Tensor,
    pub value: Tensor,
    pub entropy: Tensor,
    pub clip_fraction: Tensor,
}

impl PpoLoss {
    /// Wrap a custom scalar objective without a PPO-specific metric breakdown.
    /// Auxiliary metrics start at zero and can be replaced with meaningful terms.
    pub async fn from_total(total: Tensor) -> Result<Self> {
        let zero = creation::full(0f32, &[], &total.device().to_owned()).await?;
        Ok(Self {
            total,
            policy: zero.clone(),
            value: zero.clone(),
            entropy: zero.clone(),
            clip_fraction: zero,
        })
    }

    pub(super) async fn validated_values(&self, device: &Device) -> Result<[f32; 5]> {
        let mut values = [0.0; 5];
        for ((name, tensor), value) in [
            ("total", &self.total),
            ("policy", &self.policy),
            ("value", &self.value),
            ("entropy", &self.entropy),
            ("clip fraction", &self.clip_fraction),
        ]
        .into_iter()
        .zip(&mut values)
        {
            *value = scalar_loss_value(tensor, device)
                .await
                .with_context(|| format!("PPO {name} loss"))?;
        }
        Ok(values)
    }
}

/// Choose the differentiable objective independently of model and environment.
///
/// The trainer supplies evaluated policy quantities and fixed targets, then
/// differentiates the returned total. An implementation may keep local state;
/// neither it nor its future needs `Send`. Async closures implement this trait.
pub trait PpoObjective {
    fn loss(&mut self, evaluation: &PolicyEvaluation, targets: &PpoTargets) -> impl Future<Output = Result<PpoLoss>>;
}

impl<F: AsyncFnMut(&PolicyEvaluation, &PpoTargets) -> Result<PpoLoss>> PpoObjective for F {
    async fn loss(&mut self, evaluation: &PolicyEvaluation, targets: &PpoTargets) -> Result<PpoLoss> {
        self(evaluation, targets).await
    }
}

pub(super) async fn scalar_loss_value(tensor: &Tensor, device: &Device) -> Result<f32> {
    ensure!(tensor.dtype() == DType::F32, "loss must use F32");
    ensure!(tensor.layout().rank() == 0, "loss must be scalar");
    ensure!(
        tensor.device().same_device(&device.as_ref()),
        "loss belongs to a different execution owner"
    );
    // Reporting reads a scalar. GPU execution therefore synchronizes here before
    // backward and optimizer mutation, including for a custom async objective.
    let value = tensor.to_device(&Device::Cpu).await?.get::<f32>(&[])?;
    ensure!(value.is_finite(), "nonfinite loss");
    Ok(value)
}
