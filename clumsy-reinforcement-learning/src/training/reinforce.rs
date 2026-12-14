//! One policy-gradient update from complete, freshly collected episodes.

use super::{
    PolicyEvaluation,
    TrainablePolicy,
    objective::scalar_loss_value,
    optimizer::TrainingState,
};
use crate::rollout::EpisodeBatch;
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    BatchBuffer,
    Tensor,
};
use clumsy_tensor::PoolStats;

/// Monte Carlo reward-to-go normalized across the selected complete episodes.
///
/// This F32 `[rows]` tensor uses the policy's execution owner. It contains no
/// critic prediction or bootstrap. Termination and truncation both end the
/// finite episode return; unfinished collection tails never enter its mean or
/// variance. A constant batch becomes zero after centering.
///
/// Targets share the trainer's retained input backing. Complete the objective
/// and backward before another update; a retained handle is not a snapshot.
pub struct ReinforceTargets {
    pub normalized_returns: Tensor,
}

/// Optimizer and bounded full-batch settings for one REINFORCE update.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ReinforceConfig {
    pub learning_rate: f32,
    /// Discount applied to pure reward-to-go within each completed episode.
    pub gamma: f32,
    /// Global gradient norm bound before the single AdamW step.
    pub max_grad_norm: f32,
    /// Maximum collected transitions, including unused tails, and input capacity.
    pub max_transitions: usize,
    /// Idle-backward-scratch budget for [`clumsy_tensor::TensorPool`].
    pub gradient_cache_bytes: usize,
}

impl Default for ReinforceConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            gamma: 1.0,
            max_grad_norm: 0.5,
            max_transitions: 16_384,
            gradient_cache_bytes: 16 * 1024 * 1024,
        }
    }
}

impl ReinforceConfig {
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
            self.max_grad_norm.is_finite() && self.max_grad_norm > 0.0,
            "gradient norm bound must be positive"
        );
        ensure!(
            (2..=1_048_576).contains(&self.max_transitions),
            "REINFORCE transition capacity must be in 2..=1,048,576"
        );
        Ok(())
    }
}

/// Metrics from one full-batch update; no training rows are revisited.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReinforceStats {
    pub loss: f64,
    /// Global norm before clipping.
    pub gradient_norm: f64,
    /// Transitions belonging to complete episodes and used in the objective.
    pub transitions: usize,
    /// Collected transitions, including discarded unfinished tails.
    pub collected_transitions: usize,
    pub episodes: usize,
}

/// One full-batch policy-gradient update, bound to one policy's parameter identities.
///
/// Supply an async objective returning a differentiable F32 scalar on the policy's
/// execution owner. The trainer constructs reward-to-go targets, validates the
/// scalar, and applies the shared NN optimizer. The example owns the actual loss.
/// Neither the objective nor its future needs `Send`.
pub struct ReinforceTrainer<P: TrainablePolicy, L> {
    objective: L,
    config: ReinforceConfig,
    state: TrainingState,
    returns: BatchBuffer<f32>,
    workspace: P::Workspace,
}

impl<P, L> ReinforceTrainer<P, L>
where
    P: TrainablePolicy,
    L: AsyncFnMut(&PolicyEvaluation, &ReinforceTargets) -> Result<Tensor>,
{
    /// Allocate bounded reusable inputs and fresh optimizer state for this policy.
    /// Saving the policy alone does not save optimizer moments or exact training
    /// continuation. There is no shuffle seed: every selected row is used once.
    pub async fn new(policy: &P, objective: L, config: ReinforceConfig) -> Result<Self> {
        config.validate()?;
        let state = TrainingState::new(policy, config.learning_rate, config.gradient_cache_bytes).await?;
        let returns = BatchBuffer::new(config.max_transitions, 1, state.device()).await?;
        let workspace = policy.new_workspace(config.max_transitions).await?;
        Ok(Self {
            objective,
            config,
            state,
            returns,
            workspace,
        })
    }

    pub fn config(&self) -> ReinforceConfig {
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

    pub fn gradient_pool_stats(&self) -> PoolStats {
        self.state.gradient_pool_stats()
    }

    /// Consume complete episodes and apply one full-batch backward/optimizer step.
    ///
    /// Collect this batch with the current policy and collect again after each
    /// update. Consuming the batch prevents accidentally passing it through
    /// several epochs after its collection policy has changed.
    ///
    /// The collector's unfinished tails are excluded before normalization and
    /// packing. Reward-to-go has no critic bootstrap, including at truncation.
    /// One full batch keeps every evaluated action under the same parameters;
    /// there are no intermediate minibatch updates or repeated passes.
    ///
    /// Parameter identity, target validity and scalar-loss checks precede optimizer
    /// writes. An optimizer/backend error or failed post-update policy hook follows
    /// those components' ordinary partial-write contract, without rollback.
    pub async fn update(
        &mut self,
        policy: &mut P,
        episodes: EpisodeBatch<P::Observation, P::Record>,
    ) -> Result<ReinforceStats> {
        self.state.validate_policy(policy)?;
        let rows = episodes.len();
        let collected_transitions = episodes.collected_transitions();
        ensure!(
            collected_transitions <= self.config.max_transitions,
            "episode batch exceeds REINFORCE transition capacity"
        );
        ensure!(
            rows > 1,
            "REINFORCE requires at least two transitions for return normalization"
        );
        let returns = episodes.returns(self.config.gamma)?;
        let mean = episodes
            .indices
            .iter()
            .map(|&index| f64::from(returns[index]))
            .sum::<f64>()
            / rows as f64;
        let variance = episodes
            .indices
            .iter()
            .map(|&index| (f64::from(returns[index]) - mean).powi(2))
            .sum::<f64>()
            / rows as f64;
        let scale = (variance + 1e-8).sqrt();
        self.state.reset_gradients();
        let host = self.returns.rows_mut(rows)?;
        for (target, &index) in host.iter_mut().zip(&episodes.indices) {
            *target = ((f64::from(returns[index]) - mean) / scale) as f32;
        }
        let prepared = policy
            .pack_batch(
                &mut self.workspace,
                &episodes.rollout.observations,
                &episodes.rollout.records,
                &episodes.indices,
            )
            .await?;
        let targets = ReinforceTargets {
            normalized_returns: self.returns.upload(rows).await?.reshape(&[rows])?,
        };
        let evaluation = policy.evaluate_batch(&prepared).await?;
        evaluation.validate(rows, self.state.device())?;
        let loss = (self.objective)(&evaluation, &targets).await?;
        let loss_value = scalar_loss_value(&loss, self.state.device()).await?;
        let gradient_norm = self.state.backward_step(&loss, self.config.max_grad_norm).await?;
        policy.after_optimizer_step().await?;
        Ok(ReinforceStats {
            loss: f64::from(loss_value),
            gradient_norm,
            transitions: rows,
            collected_transitions,
            episodes: episodes.episodes().len(),
        })
    }
}
