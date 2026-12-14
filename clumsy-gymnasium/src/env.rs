//! One simulation and synchronous episode adapters.

use anyhow::Result;
use std::iter::FusedIterator;

/// The result of one action, before any episode reset.
///
/// `observation` is the final observation when the episode ends. Consumers must
/// preserve it before resetting, particularly when bootstrapping a truncated
/// episode.
#[derive(Clone, Debug, PartialEq)]
pub struct Step<O> {
    pub observation: O,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

impl<O> Step<O> {
    /// Whether a reset is required before the next action.
    pub fn ended(&self) -> bool {
        self.terminated || self.truncated
    }

    /// Change the observation representation without changing episode semantics.
    pub fn map_observation<U>(self, map: impl FnOnce(O) -> U) -> Step<U> {
        Step {
            observation: map(self.observation),
            reward: self.reward,
            terminated: self.terminated,
            truncated: self.truncated,
        }
    }
}

/// A synchronous simulation, independent of policy execution and rendering.
///
/// Parallel adapters impose their own `Send` bounds. A single environment does
/// not need to be `Send`, `Sync`, or `Clone`.
pub trait Env {
    type Observation;
    type Action;

    /// Start an episode from an explicit seed and return its first observation.
    fn reset(&mut self, seed: u64) -> Result<Self::Observation>;

    /// Advance by one action. Ended environments require an explicit reset.
    fn step(&mut self, action: Self::Action) -> Result<Step<Self::Observation>>;

    /// Compose a task objective without changing the simulation or the trainer.
    /// See [`crate::Reward`] for named objectives and resettable reward state.
    fn with_reward<R: crate::Reward<Self>>(self, reward: R) -> crate::WithReward<Self, R>
    where
        Self: Sized,
    {
        crate::WithReward::new(self, reward)
    }

    /// Reset and replay actions until their iterator ends or the episode ends.
    fn episode<I>(&mut self, seed: u64, actions: I) -> Result<ActionEpisode<'_, Self, I::IntoIter>>
    where
        Self: Sized,
        I: IntoIterator<Item = Self::Action>,
    {
        self.reset(seed)?;
        Ok(ActionEpisode {
            env: self,
            actions: actions.into_iter(),
            finished: false,
        })
    }

    /// Reset and run a synchronous policy until the episode ends.
    ///
    /// An asynchronous tensor policy should use an async collector instead of
    /// blocking a runtime inside this iterator.
    fn rollout<F>(&mut self, seed: u64, policy: F) -> Result<PolicyEpisode<'_, Self, F>>
    where
        Self: Sized,
        Self::Observation: Clone,
        F: FnMut(&Self::Observation) -> Result<Self::Action>,
    {
        let observation = self.reset(seed)?;
        Ok(PolicyEpisode {
            env: self,
            policy,
            observation,
            finished: false,
        })
    }
}

/// A finite episode driven by a supplied sequence of actions.
///
/// The terminal step and the first error are yielded once; subsequent calls
/// return `None`.
pub struct ActionEpisode<'a, E: Env, I> {
    env: &'a mut E,
    actions: I,
    finished: bool,
}

impl<E: Env, I> ActionEpisode<'_, E, I> {
    /// Read the environment's current state, for example to draw a completed step.
    pub fn env(&self) -> &E {
        self.env
    }
}

impl<E, I> Iterator for ActionEpisode<'_, E, I>
where
    E: Env,
    I: Iterator<Item = E::Action>,
{
    type Item = Result<Step<E::Observation>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let Some(action) = self.actions.next() else {
            self.finished = true;
            return None;
        };
        let step = self.env.step(action);
        self.finished = match &step {
            Ok(step) => step.ended(),
            Err(_) => true,
        };
        Some(step)
    }
}

impl<E, I> FusedIterator for ActionEpisode<'_, E, I>
where
    E: Env,
    I: Iterator<Item = E::Action>,
{
}

/// A finite episode whose controller sees the latest observation.
pub struct PolicyEpisode<'a, E: Env, F> {
    env: &'a mut E,
    policy: F,
    observation: E::Observation,
    finished: bool,
}

impl<E: Env, F> PolicyEpisode<'_, E, F> {
    /// Read the current simulation without advancing it.
    pub fn env(&self) -> &E {
        self.env
    }

    /// The observation used for the next controller call.
    pub fn observation(&self) -> &E::Observation {
        &self.observation
    }
}

impl<E, F> Iterator for PolicyEpisode<'_, E, F>
where
    E: Env,
    E::Observation: Clone,
    F: FnMut(&E::Observation) -> Result<E::Action>,
{
    type Item = Result<Step<E::Observation>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let step = (self.policy)(&self.observation).and_then(|action| self.env.step(action));
        match &step {
            Ok(step) => {
                self.observation = step.observation.clone();
                self.finished = step.ended();
            }
            Err(_) => self.finished = true,
        }
        Some(step)
    }
}

impl<E, F> FusedIterator for PolicyEpisode<'_, E, F>
where
    E: Env,
    E::Observation: Clone,
    F: FnMut(&E::Observation) -> Result<E::Action>,
{
}
