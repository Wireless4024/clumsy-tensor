//! Shared optimizer ownership; each training algorithm chooses its update schedule.

use super::TrainablePolicy;
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    MomentPolicy,
    StepSchedules,
    Tensor,
    VarBuilder,
    VarStore,
    optim::clip_grad_norm,
};
use clumsy_tensor::{
    GradStore,
    PoolStats,
    TensorPool,
};

pub(super) struct TrainingState {
    device: Device,
    optimizer: AdamW,
    gradients: GradStore,
    gradient_pool: TensorPool,
}

impl TrainingState {
    pub(super) async fn new<P: TrainablePolicy>(
        policy: &P,
        learning_rate: f32,
        gradient_cache_bytes: usize,
    ) -> Result<Self> {
        let device = policy.device().clone();
        // Optimizer moments and counters belong to training, so keep them out of
        // the policy's inference checkpoint. A new trainer starts fresh state.
        let state = VarBuilder::from_store(VarStore::new(), DType::F32, device.clone());
        let optimizer = AdamW::new_with_options(
            policy.parameters(),
            AdamWConfig {
                learning_rate,
                // Raise the denominator floor to reduce sensitivity to tiny
                // running squared gradients in this teaching preset.
                epsilon: 1e-5,
                // Learning follows the explicit objective without decoupled
                // parameter shrinkage. Parameters missing a gradient stay idle.
                weight_decay: 0.0,
                ..AdamWConfig::default()
            },
            StepSchedules::default(),
            AdamWOptions {
                // Dense moments make these small models' optimizer state directly
                // inspectable. MomentPolicy::Dense owns the storage contract.
                moments: MomentPolicy::Dense,
                ..Default::default()
            },
            state.pp("adamw"),
        )
        .await?;
        // TensorPool retains released backward scratch up to its byte budget.
        // Fixed-capacity input workspaces remain live separately; caching one
        // does not replace the other. GradStore::with_pool owns gradient reuse.
        let gradient_pool = TensorPool::new(gradient_cache_bytes);
        Ok(Self {
            device,
            optimizer,
            gradients: GradStore::with_pool(gradient_pool.clone()),
            gradient_pool,
        })
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    pub(super) fn optimizer(&self) -> &AdamW {
        &self.optimizer
    }

    pub(super) fn gradient_pool_stats(&self) -> PoolStats {
        self.gradient_pool.stats()
    }

    pub(super) fn validate_policy<P: TrainablePolicy>(&self, policy: &P) -> Result<()> {
        ensure!(
            policy.device().same_device(&self.device),
            "trainer belongs to a different execution owner"
        );
        let parameters = policy.parameters();
        // Matching names/shapes could attach this optimizer to a separately
        // loaded model. Bind the actual leaves whose state it was built to update.
        ensure!(
            self.optimizer.parameters().len() == parameters.len()
                && self
                    .optimizer
                    .parameters()
                    .iter()
                    .zip(parameters.iter())
                    .all(|(expected, actual)| {
                        expected.name() == actual.name()
                            && expected.variable().tensor().id().is_some()
                            && expected.variable().tensor().id() == actual.variable().tensor().id()
                    }),
            "trainer belongs to a different policy"
        );
        Ok(())
    }

    pub(super) fn reset_gradients(&mut self) {
        self.gradients.reset();
    }

    pub(super) async fn backward_step(&mut self, loss: &Tensor, max_grad_norm: f32) -> Result<f64> {
        loss.backward_into(None, &mut self.gradients).await?;
        // Clipping bounds the combined gradients independently of the objective.
        // Missing gradients remain absent, including an unused critic head.
        let gradients = clip_grad_norm(self.optimizer.parameters(), &self.gradients, f64::from(max_grad_norm)).await?;
        // Report the norm before scaling; AdamW receives a clipped view while
        // the original accumulation window remains unchanged.
        let norm = gradients.norm();
        self.optimizer
            .step_with(async |parameter| gradients.get(parameter))
            .await?;
        Ok(norm)
    }
}
