//! Typed environments, task rewards, and parallel CPU simulations.
//!
//! [`Env`] is a synchronous single-simulation contract. [`Simulation`] owns a
//! batch on a dedicated coordinator thread, with finite Rayon work and bounded
//! Kanal messages. Policy learning and example objectives live in the separate
//! `clumsy-reinforcement-learning` crate.

pub mod env;
pub mod envs;
pub mod random;
pub mod reward;
pub mod simulation;

pub use env::{
    Env,
    Step,
};
pub use envs::{
    CartPole,
    CartPoleAction,
    CartPoleConfig,
    Pendulum,
    PendulumConfig,
};
pub use reward::{
    Reward,
    WithReward,
};
pub use simulation::{
    PoolSelector,
    Simulation,
    SimulationConfig,
    StepBatch,
};
