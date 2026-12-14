//! Policy training over bounded rollouts with explicit learning objectives.
//!
//! [`ReinforceTrainer`] takes one update from complete episodes; [`PpoTrainer`]
//! builds GAE targets and revisits shuffled minibatches. The training examples
//! implement their learning losses directly. [`clumsy_gymnasium::Env`] or [`clumsy_gymnasium::Reward`]
//! supplies the rewards defining desired behavior.
//!
//! [`TrainablePolicy`] owns observation/action representation. Both trainers use
//! the shared NN optimizer and retain input capacity and backward scratch.

use crate::rollout::RolloutBatch;
use anyhow::{
    Result,
    ensure,
};
use clumsy_gymnasium::random::SeededRng;
use clumsy_nn::AdamW;
use clumsy_tensor::PoolStats;
use rand::seq::SliceRandom;

mod batch;
use batch::MinibatchBuffer;
pub mod objective;
mod optimizer;
mod policy;
mod reinforce;
pub use objective::{
    PpoLoss,
    PpoObjective,
    PpoTargets,
};
use optimizer::TrainingState;
pub use policy::{
    PolicyEvaluation,
    TrainablePolicy,
};
pub use reinforce::{
    ReinforceConfig,
    ReinforceStats,
    ReinforceTargets,
    ReinforceTrainer,
};
#[cfg(test)]
mod tests;

/// Optimizer, target construction, and batching settings for one PPO update.
/// Loss coefficients belong to the explicit [`PpoObjective`].
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PpoConfig {
    /// AdamW step scale; the trainer retains its own moment/epsilon/decay preset.
    pub learning_rate: f32,
    /// Discount factor for future value in return and advantage targets.
    pub gamma: f32,
    /// Trace coefficient combining temporal-difference residuals within episodes.
    pub gae_lambda: f32,
    /// Global gradient norm bound applied after backward and before AdamW.
    pub max_grad_norm: f32,
    /// Shuffled passes over each fixed rollout before collecting new data.
    pub epochs: usize,
    /// Maximum rows per update step and capacity of retained batch buffers.
    pub minibatch_size: usize,
    /// Idle-backward-scratch budget for [`clumsy_tensor::TensorPool`]; zero disables retention.
    pub gradient_cache_bytes: usize,
    /// Scale environment rewards for value learning; see [`RolloutBatch::advantages_scaled`].
    pub reward_scale: f32,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            gamma: 0.99,
            gae_lambda: 0.95,
            max_grad_norm: 0.5,
            epochs: 4,
            minibatch_size: 256,
            gradient_cache_bytes: 16 * 1024 * 1024,
            reward_scale: 1.0,
        }
    }
}

impl PpoConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate > 0.0,
            "learning rate must be positive"
        );
        ensure!(
            self.gamma.is_finite() && (0.0..=1.0).contains(&self.gamma),
            "gamma must be in [0,1]"
        );
        ensure!(
            self.gae_lambda.is_finite() && (0.0..=1.0).contains(&self.gae_lambda),
            "GAE lambda must be in [0,1]"
        );
        ensure!(
            self.max_grad_norm.is_finite() && self.max_grad_norm > 0.0,
            "gradient norm bound must be positive"
        );
        ensure!(
            self.reward_scale.is_finite() && self.reward_scale > 0.0,
            "reward scale must be positive"
        );
        ensure!(
            self.epochs > 0 && (1..=1_048_576).contains(&self.minibatch_size),
            "epochs must be positive and minibatch size must be in 1..=1,048,576"
        );
        Ok(())
    }
}

/// Sample-weighted metrics across all minibatches and epochs.
#[derive(Clone, Copy, Debug, Default)]
pub struct UpdateStats {
    pub loss: f64,
    pub policy_loss: f64,
    pub value_loss: f64,
    pub entropy: f64,
    pub clip_fraction: f64,
    pub gradient_norm: f64,
    pub minibatches: usize,
}

/// Reusable PPO training bound to one policy's canonical parameter identities.
///
/// [`Self::new`] defines its state ownership and preset. [`TrainablePolicy`] owns
/// observation/action encoding, checkpoint metadata and post-update constraints.
pub struct PpoTrainer<P: TrainablePolicy, L: PpoObjective> {
    objective: L,
    config: PpoConfig,
    state: TrainingState,
    minibatch: MinibatchBuffer,
    workspace: P::Workspace,
    order: Vec<usize>,
    shuffle: SeededRng,
}

impl<P: TrainablePolicy, L: PpoObjective> PpoTrainer<P, L> {
    /// Bind one policy's parameter identities and allocate reusable batch capacity.
    ///
    /// This starts fresh AdamW moments and counters in an independent store.
    /// Saving the policy alone therefore supports inference, not exact training
    /// continuation. The shared optimizer retains its moment, epsilon and decay
    /// preset; [`PpoConfig`] exposes learning rate but not those options.
    pub async fn new(policy: &P, objective: L, config: PpoConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let state = TrainingState::new(policy, config.learning_rate, config.gradient_cache_bytes).await?;
        let minibatch = MinibatchBuffer::new(config.minibatch_size, state.device()).await?;
        let workspace = policy.new_workspace(config.minibatch_size).await?;
        Ok(Self {
            objective,
            config,
            state,
            minibatch,
            workspace,
            order: Vec::new(),
            shuffle: SeededRng::new(seed),
        })
    }

    pub fn config(&self) -> PpoConfig {
        self.config
    }

    pub fn objective(&self) -> &L {
        &self.objective
    }

    pub fn objective_mut(&mut self) -> &mut L {
        &mut self.objective
    }

    /// Inspect the shared optimizer's named parameters, moments and counters.
    pub fn optimizer(&self) -> &AdamW {
        self.state.optimizer()
    }

    /// Observed reuse of backward scratch, separate from input-buffer reuse.
    pub fn gradient_pool_stats(&self) -> PoolStats {
        self.state.gradient_pool_stats()
    }

    /// Apply minibatch updates to this trainer's policy.
    ///
    /// Updates are committed per minibatch. If a later minibatch fails, earlier
    /// parameter and optimizer changes remain; the entire call is not atomic.
    pub async fn update(
        &mut self,
        policy: &mut P,
        rollout: &RolloutBatch<P::Observation, P::Record>,
    ) -> Result<UpdateStats> {
        self.state.validate_policy(policy)?;
        let (mut advantages, returns) =
            rollout.advantages_scaled(self.config.gamma, self.config.gae_lambda, self.config.reward_scale)?;
        let count = advantages.len();
        ensure!(
            count > 1,
            "PPO requires at least two transitions for advantage normalization"
        );
        ensure!(
            rollout.observations.len() == count && rollout.records.len() == count,
            "rollout policy data length mismatch"
        );
        // Normalize policy advantages once for the rollout. Critic targets keep
        // their reward-scaled units so values and returns stay comparable.
        let mean = advantages.iter().map(|v| f64::from(*v)).sum::<f64>() / count as f64;
        let variance = advantages.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / count as f64;
        let scale = (variance + 1e-8).sqrt();
        for value in &mut advantages {
            *value = ((f64::from(*value) - mean) / scale) as f32;
        }
        // Keep rollout records in place and reuse index capacity. The policy
        // packs only selected rows, so this interface does not require Clone.
        self.order.clear();
        self.order.extend(0..count);
        let mut stats = UpdateStats::default();
        let mut weight = 0usize;
        for _ in 0..self.config.epochs {
            self.order.shuffle(&mut self.shuffle);
            for indices in self.order.chunks(self.config.minibatch_size) {
                // Each minibatch starts its own gradient accumulation window.
                self.state.reset_gradients();
                // Packing rewrites fixed-capacity host/device buffers. The
                // preceding minibatch's graph has left scope before this upload.
                self.minibatch
                    .prepare::<P>(&rollout.records, indices, &advantages, &returns)?;
                let prepared = policy
                    .pack_batch(&mut self.workspace, &rollout.observations, &rollout.records, indices)
                    .await?;
                let batch = self.minibatch.upload(indices.len()).await?;
                let evaluation = policy.evaluate_batch(&prepared).await?;
                evaluation.validate(indices.len(), self.state.device())?;
                let loss = self.objective.loss(&evaluation, &batch).await?;
                let [loss_value, policy_value, value_value, entropy_value, clip_fraction] =
                    loss.validated_values(self.state.device()).await?;
                let norm = self.state.backward_step(&loss.total, self.config.max_grad_norm).await?;
                policy.after_optimizer_step().await?;
                // A short final minibatch contributes by its actual row count.
                let n = indices.len() as f64;
                stats.loss += f64::from(loss_value) * n;
                stats.policy_loss += f64::from(policy_value) * n;
                stats.value_loss += f64::from(value_value) * n;
                stats.entropy += f64::from(entropy_value) * n;
                stats.clip_fraction += f64::from(clip_fraction) * n;
                stats.gradient_norm += norm * n;
                stats.minibatches += 1;
                weight += indices.len();
            }
        }
        let weight = weight as f64;
        stats.loss /= weight;
        stats.policy_loss /= weight;
        stats.value_loss /= weight;
        stats.entropy /= weight;
        stats.clip_fraction /= weight;
        stats.gradient_norm /= weight;
        Ok(stats)
    }
}
