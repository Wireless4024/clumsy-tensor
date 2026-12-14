//! Task objectives composed around a simulation, before rollout collection.
//!
//! A reward says which behavior the task wants. A learning algorithm converts
//! the collected rewards into parameter gradients. The example defines the
//! reward choice alongside its model and learning objective.

use crate::{
    Env,
    Step,
};
use anyhow::{
    Result,
    ensure,
};

/// A task's scalar objective, evaluated after the physical transition.
///
/// Implement this trait for a named objective, or use a closure with
/// [`Env::with_reward`]. The environment and transition are borrowed, so reward
/// computation does not require cloneable observations or actions. A cost can be
/// expressed as a negative reward. Rewards must be finite.
///
/// A callback for one environment cannot be applied to another:
///
/// ```compile_fail
/// use clumsy_gymnasium::{CartPole, Env, Pendulum, Step};
/// let cart_reward = |_: &CartPole, step: &Step<[f32; 4]>| Ok(step.reward);
/// let env = Pendulum::new(Default::default()).unwrap().with_reward(cart_reward);
/// ```
pub trait Reward<E: Env> {
    fn reward(&mut self, env: &E, transition: &Step<E::Observation>) -> Result<f32>;

    /// Clear episode-local objective state after a successful environment reset.
    /// Closures use this no-op default; use a named implementation for resettable state.
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

impl<E, F> Reward<E> for F
where
    E: Env,
    F: FnMut(&E, &Step<E::Observation>) -> Result<f32>,
{
    fn reward(&mut self, env: &E, transition: &Step<E::Observation>) -> Result<f32> {
        self(env, transition)
    }
}

/// An environment with a replaceable task reward and unchanged physical dynamics.
///
/// Only the reward field is replaced; observations and both episode-ending flags
/// come from the inner environment. A callback error occurs after the simulation
/// advances and does not roll it back. Parallel execution requires `Send` only
/// where [`crate::Simulation`] requires it; local objectives may own local state.
#[derive(Clone, Debug)]
pub struct WithReward<E, R> {
    env: E,
    reward: R,
}

impl<E, R> WithReward<E, R> {
    pub(crate) fn new(env: E, reward: R) -> Self {
        Self { env, reward }
    }

    /// Inspect the physical environment, for example to render its current state.
    pub fn inner(&self) -> &E {
        &self.env
    }

    pub fn objective(&self) -> &R {
        &self.reward
    }

    pub fn into_inner(self) -> E {
        self.env
    }
}

impl<E: Env, R: Reward<E>> Env for WithReward<E, R> {
    type Observation = E::Observation;
    type Action = E::Action;

    fn reset(&mut self, seed: u64) -> Result<Self::Observation> {
        let observation = self.env.reset(seed)?;
        self.reward.reset()?;
        Ok(observation)
    }

    fn step(&mut self, action: Self::Action) -> Result<Step<Self::Observation>> {
        let mut transition = self.env.step(action)?;
        let reward = self.reward.reward(&self.env, &transition)?;
        ensure!(reward.is_finite(), "task reward must be finite");
        transition.reward = reward;
        Ok(transition)
    }
}
