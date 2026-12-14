//! Typed policies, bounded rollout collection, and explicit learning objectives.
//!
//! Environments and task rewards belong to `clumsy-gymnasium`. This crate owns
//! learning from their trajectories, while examples define the differentiable
//! loss. Tensors and optimizers stay on the caller's Clumsy execution owner.

pub mod policy;
pub mod rollout;
pub mod training;

pub use policy::{
    ContinuousModel,
    DiscreteModel,
    LinearPolicy,
    ModelConfig,
};
pub use rollout::{
    EpisodeBatch,
    RolloutCollector,
};
