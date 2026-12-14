//! Classic-control dynamics adapted from Gymnasium's MIT-licensed reference.
//!
//! See `THIRD_PARTY_NOTICES.md` for the exact source revision and retained
//! OpenAI/Farama notices. Dynamics use `f64` internally and observations use
//! `f32`; reset randomness follows Clumsy's own reproducible stream.

use crate::env::{
    Env,
    Step,
};
use crate::random::SeededRng;
use anyhow::{
    Result,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};

clumsy_nn::discrete_actions! {
    /// Horizontal force applied to the cart.
    pub enum CartPoleAction { Left, Right }
}

/// Episode limit for the standard explicit-Euler cart-pole dynamics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartPoleConfig {
    pub max_episode_steps: usize,
}

impl Default for CartPoleConfig {
    fn default() -> Self {
        Self { max_episode_steps: 500 }
    }
}

/// A cart-pole controlled by [`CartPoleAction::Left`] and [`CartPoleAction::Right`].
///
/// Observations are `[position, velocity, angle, angular_velocity]`. The pole
/// fails beyond 12 degrees or a cart position beyond 2.4. Every completed step,
/// including the terminating step, receives reward one.
///
/// Other action types cannot be passed to this environment:
///
/// ```compile_fail
/// use clumsy_gymnasium::{Env, envs::{CartPole, CartPoleConfig}};
/// let mut cart = CartPole::new(CartPoleConfig::default()).unwrap();
/// cart.step([0.0]); // A continuous torque is not a CartPoleAction.
/// ```
#[derive(Clone, Debug)]
pub struct CartPole {
    config: CartPoleConfig,
    state: [f64; 4],
    steps: usize,
    ready: bool,
    ended: bool,
}

impl CartPole {
    pub const TIME_STEP: f32 = 0.02;
    pub const POSITION_LIMIT: f64 = 2.4;
    pub const ANGLE_LIMIT: f64 = std::f64::consts::PI / 15.0;

    pub fn new(config: CartPoleConfig) -> Result<Self> {
        ensure!(config.max_episode_steps > 0, "episode limit must be positive");
        Ok(Self {
            config,
            state: [0.0; 4],
            steps: 0,
            ready: false,
            ended: false,
        })
    }

    pub fn config(&self) -> CartPoleConfig {
        self.config
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Last reset/step state. Before the first reset this is the zero state.
    pub fn state(&self) -> [f64; 4] {
        self.state
    }

    /// Start from a specified nonterminal state, for controlled experiments.
    pub fn reset_to(&mut self, state: [f64; 4]) -> Result<[f32; 4]> {
        ensure!(
            state
                .iter()
                .all(|value| value.is_finite() && (*value as f32).is_finite()),
            "cart-pole state must be finite and representable as f32"
        );
        ensure!(
            state[0].abs() <= Self::POSITION_LIMIT,
            "initial cart position is outside the episode bounds"
        );
        ensure!(
            state[2].abs() <= Self::ANGLE_LIMIT,
            "initial pole angle is outside the episode bounds"
        );
        self.state = state;
        self.steps = 0;
        self.ready = true;
        self.ended = false;
        Ok(self.observation())
    }

    fn observation(&self) -> [f32; 4] {
        self.state.map(|value| value as f32)
    }
}

impl Env for CartPole {
    type Observation = [f32; 4];
    type Action = CartPoleAction;

    fn reset(&mut self, seed: u64) -> Result<Self::Observation> {
        let mut rng = SeededRng::new(seed);
        self.reset_to(std::array::from_fn(|_| 0.1 * f64::from(rng.uniform()) - 0.05))
    }

    fn step(&mut self, action: CartPoleAction) -> Result<Step<Self::Observation>> {
        ensure!(self.ready, "reset cart-pole before stepping");
        ensure!(!self.ended, "reset cart-pole after an ended episode");

        let [position, velocity, angle, angular_velocity] = self.state;
        let force = match action {
            CartPoleAction::Left => -10.0,
            CartPoleAction::Right => 10.0,
        };
        let (sin_angle, cos_angle) = angle.sin_cos();
        let total_mass = 1.1;
        let pole_mass_length = 0.05;
        let temp = (force + pole_mass_length * angular_velocity.powi(2) * sin_angle) / total_mass;
        let angular_acceleration =
            (9.8 * sin_angle - cos_angle * temp) / (0.5 * (4.0 / 3.0 - 0.1 * cos_angle.powi(2) / total_mass));
        let acceleration = temp - pole_mass_length * angular_acceleration * cos_angle / total_mass;
        // Both positions use the velocities from the beginning of this step.
        let next = [
            position + 0.02 * velocity,
            velocity + 0.02 * acceleration,
            angle + 0.02 * angular_velocity,
            angular_velocity + 0.02 * angular_acceleration,
        ];
        ensure!(
            next.iter()
                .all(|value| value.is_finite() && (*value as f32).is_finite()),
            "cart-pole step produced a nonfinite observation"
        );
        self.state = next;
        self.steps += 1;
        let terminated = next[0].abs() > Self::POSITION_LIMIT || next[2].abs() > Self::ANGLE_LIMIT;
        let truncated = self.steps >= self.config.max_episode_steps;
        self.ended = terminated || truncated;
        Ok(Step {
            observation: self.observation(),
            reward: 1.0,
            terminated,
            truncated,
        })
    }
}

/// Episode limit for the standard torque-controlled pendulum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendulumConfig {
    pub max_episode_steps: usize,
}

impl Default for PendulumConfig {
    fn default() -> Self {
        Self { max_episode_steps: 200 }
    }
}

/// A pendulum whose angle is zero when upright.
///
/// Observations are `[cos(angle), sin(angle), angular_velocity]`. Finite torque
/// is supplied as `[torque]` and clipped to `[-2, 2]`, speed to `[-8, 8]`;
/// episodes end at the time limit.
#[derive(Clone, Debug)]
pub struct Pendulum {
    config: PendulumConfig,
    state: [f64; 2],
    steps: usize,
    ready: bool,
    ended: bool,
}

impl Pendulum {
    pub const TIME_STEP: f32 = 0.05;
    pub const MAX_TORQUE: f32 = 2.0;
    pub const MAX_SPEED: f64 = 8.0;

    pub fn new(config: PendulumConfig) -> Result<Self> {
        ensure!(config.max_episode_steps > 0, "episode limit must be positive");
        Ok(Self {
            config,
            state: [0.0; 2],
            steps: 0,
            ready: false,
            ended: false,
        })
    }

    pub fn config(&self) -> PendulumConfig {
        self.config
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Last reset/step angle and angular velocity, or zeros before the first reset.
    pub fn state(&self) -> [f64; 2] {
        self.state
    }

    /// Start from an angle in `[-pi, pi]` and an admissible angular velocity.
    pub fn reset_to(&mut self, state: [f64; 2]) -> Result<[f32; 3]> {
        ensure!(
            state.iter().all(|value| value.is_finite()),
            "pendulum state must be finite"
        );
        ensure!(
            state[0].abs() <= std::f64::consts::PI,
            "initial pendulum angle must be in [-pi, pi]"
        );
        ensure!(
            state[1].abs() <= Self::MAX_SPEED,
            "initial pendulum speed exceeds the limit"
        );
        self.state = state;
        self.steps = 0;
        self.ready = true;
        self.ended = false;
        Ok(self.observation())
    }

    fn observation(&self) -> [f32; 3] {
        let [angle, velocity] = self.state;
        [angle.cos() as f32, angle.sin() as f32, velocity as f32]
    }
}

impl Env for Pendulum {
    type Observation = [f32; 3];
    type Action = [f32; 1];

    fn reset(&mut self, seed: u64) -> Result<Self::Observation> {
        let mut rng = SeededRng::new(seed);
        self.reset_to([
            (2.0 * f64::from(rng.uniform()) - 1.0) * std::f64::consts::PI,
            2.0 * f64::from(rng.uniform()) - 1.0,
        ])
    }

    fn step(&mut self, [action]: [f32; 1]) -> Result<Step<Self::Observation>> {
        ensure!(self.ready, "reset pendulum before stepping");
        ensure!(!self.ended, "reset pendulum after an ended episode");
        ensure!(action.is_finite(), "pendulum torque must be finite");

        let [angle, velocity] = self.state;
        let torque = f64::from(action.clamp(-Self::MAX_TORQUE, Self::MAX_TORQUE));
        let normalized_angle = (angle + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        let cost = normalized_angle.powi(2) + 0.1 * velocity.powi(2) + 0.001 * torque.powi(2);
        let next_velocity =
            (velocity + (15.0 * angle.sin() + 3.0 * torque) * 0.05).clamp(-Self::MAX_SPEED, Self::MAX_SPEED);
        // The angular update uses the already clipped new velocity.
        self.state = [angle + next_velocity * 0.05, next_velocity];
        self.steps += 1;
        let truncated = self.steps >= self.config.max_episode_steps;
        self.ended = truncated;
        Ok(Step {
            observation: self.observation(),
            reward: -cost as f32,
            terminated: false,
            truncated,
        })
    }
}
