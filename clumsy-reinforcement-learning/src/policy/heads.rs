//! Action-family math. Concrete records keep discrete indices and Gaussian
//! latents separate throughout collection, packing, and reevaluation.

use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    BatchBuffer,
    Device,
    DiscreteAction,
    Tensor,
    no_grad,
};
use std::{
    fmt::Debug,
    marker::PhantomData,
};

use super::{
    HeadSpec,
    PolicyRecord,
};
use clumsy_gymnasium::random::SeededRng;

mod sealed {
    pub trait Sealed {}
}

/// Implementation contract shared by the provided typed policy heads.
/// Users choose [`super::DiscreteModel`] or [`super::ContinuousModel`]; a custom
/// learning distribution can implement [`crate::training::TrainablePolicy`] directly.
#[doc(hidden)]
pub trait PolicyHead: sealed::Sealed + Sized + Clone + PartialEq {
    type Action;
    type Latent: Copy + Debug;
    type Workspace;
    type Batch;
    const CONTINUOUS: bool;
    const OUTPUTS: usize;
    const LOG_STD_WIDTH: usize;

    fn spec(&self) -> HeadSpec;
    fn from_spec(spec: &HeadSpec) -> Result<Self>;
    fn prepare_output(&self, output: &Tensor) -> impl Future<Output = Result<Tensor>>;
    fn draw(
        &self,
        output: &[f32],
        log_std: &[f32],
        deterministic: bool,
        rng: &mut SeededRng,
    ) -> Result<(Self::Action, PolicyRecord<Self::Latent>)>;
    fn validate_record(&self, record: &PolicyRecord<Self::Latent>) -> Result<()>;
    fn workspace(&self, capacity: usize, device: &Device) -> impl Future<Output = Result<Self::Workspace>>;
    fn pack(
        &self,
        workspace: &mut Self::Workspace,
        records: &[PolicyRecord<Self::Latent>],
        indices: &[usize],
    ) -> impl Future<Output = Result<Self::Batch>>;
    fn evaluate(
        &self,
        output: &Tensor,
        log_std: &Tensor,
        batch: &Self::Batch,
    ) -> impl Future<Output = Result<(Tensor, Tensor)>>;
}

/// Categorical head whose sampled indices decode to `A` at the policy boundary.
pub struct Categorical<A>(PhantomData<fn() -> A>);
impl<A> Clone for Categorical<A> {
    fn clone(&self) -> Self {
        Self::default()
    }
}
impl<A> PartialEq for Categorical<A> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl<A> Default for Categorical<A> {
    fn default() -> Self {
        Self(PhantomData)
    }
}
impl<A: DiscreteAction> sealed::Sealed for Categorical<A> {}

async fn log_softmax(logits: &Tensor) -> Result<Tensor> {
    let maximum = no_grad(logits.max(1, true)).await?;
    let shifted = logits.sub(&maximum).await?;
    let normalizer = shifted.exp().await?.sum(1, true).await?.log().await?;
    shifted.sub(&normalizer).await
}

impl<A: DiscreteAction> Categorical<A> {
    pub(super) fn draw_action(
        &self,
        log_probabilities: &[f32],
        deterministic: bool,
        rng: &mut SeededRng,
    ) -> Result<(A, PolicyRecord<A>)> {
        ensure!(
            log_probabilities.len() == A::ACTIONS && A::ACTIONS > 0,
            "categorical output width mismatch"
        );
        let index = if deterministic {
            (1..A::ACTIONS).fold(0, |best, i| {
                if log_probabilities[i] > log_probabilities[best] {
                    i
                } else {
                    best
                }
            })
        } else {
            let total: f64 = log_probabilities.iter().map(|x| f64::from(*x).exp()).sum();
            ensure!(total.is_finite() && total > 0.0, "invalid categorical probabilities");
            let threshold = f64::from(rng.uniform()) * total;
            let mut accumulated = 0.0;
            log_probabilities
                .iter()
                .position(|logp| {
                    accumulated += f64::from(*logp).exp();
                    threshold < accumulated
                })
                .unwrap_or(A::ACTIONS - 1)
        };
        let action = A::from_logit(u32::try_from(index)?)?;
        Ok((
            action,
            PolicyRecord {
                raw_action: action,
                log_probability: log_probabilities[index],
            },
        ))
    }

    pub(super) async fn evaluate_logits(&self, output: &Tensor, actions: &Tensor) -> Result<(Tensor, Tensor)> {
        let log_all = log_softmax(output).await?;
        let rows = output.layout().dim(0);
        let probability = log_all.gather(actions, 1).await?.reshape(&[rows])?;
        let entropy = log_all
            .exp()
            .await?
            .mul(&log_all)
            .await?
            .sum(1, false)
            .await?
            .neg()
            .await?;
        Ok((probability, entropy))
    }
}

impl<A: DiscreteAction> PolicyHead for Categorical<A> {
    type Action = A;
    type Latent = A;
    type Workspace = BatchBuffer<u32>;
    type Batch = Tensor;
    const CONTINUOUS: bool = false;
    const OUTPUTS: usize = A::ACTIONS;
    const LOG_STD_WIDTH: usize = 1;

    fn spec(&self) -> HeadSpec {
        HeadSpec::Categorical { actions: A::ACTIONS }
    }
    fn from_spec(spec: &HeadSpec) -> Result<Self> {
        ensure!(
            spec == &Self::default().spec(),
            "checkpoint discrete action count differs from this action type"
        );
        Ok(Self::default())
    }
    async fn prepare_output(&self, output: &Tensor) -> Result<Tensor> {
        log_softmax(output).await
    }

    fn draw(
        &self,
        log_probabilities: &[f32],
        _: &[f32],
        deterministic: bool,
        rng: &mut SeededRng,
    ) -> Result<(A, PolicyRecord<A>)> {
        self.draw_action(log_probabilities, deterministic, rng)
    }

    fn validate_record(&self, record: &PolicyRecord<A>) -> Result<()> {
        ensure!(record.log_probability.is_finite(), "nonfinite recorded log probability");
        ensure!(
            (record.raw_action.to_logit() as usize) < A::ACTIONS,
            "discrete action encoding is outside its declared action space"
        );
        Ok(())
    }
    async fn workspace(&self, capacity: usize, device: &Device) -> Result<Self::Workspace> {
        BatchBuffer::new(capacity, 1, device).await
    }
    async fn pack(
        &self,
        workspace: &mut Self::Workspace,
        records: &[PolicyRecord<A>],
        indices: &[usize],
    ) -> Result<Tensor> {
        for (target, &index) in workspace.rows_mut(indices.len())?.iter_mut().zip(indices) {
            *target = records[index].raw_action.to_logit();
        }
        workspace.upload(indices.len()).await
    }
    async fn evaluate(&self, output: &Tensor, _: &Tensor, actions: &Tensor) -> Result<(Tensor, Tensor)> {
        self.evaluate_logits(output, actions).await
    }
}

/// Independent Gaussian controls, each mapped through tanh into its own bounds.
#[derive(Clone, PartialEq)]
pub struct Gaussian<const ACTIONS: usize> {
    bounds: [[f32; 2]; ACTIONS],
}
impl<const ACTIONS: usize> sealed::Sealed for Gaussian<ACTIONS> {}

impl<const ACTIONS: usize> Gaussian<ACTIONS> {
    pub(super) fn new(bounds: [[f32; 2]; ACTIONS]) -> Result<Self> {
        let head = Self { bounds };
        head.spec().validate()?;
        Ok(head)
    }
    pub fn bounds(&self) -> &[[f32; 2]; ACTIONS] {
        &self.bounds
    }
}

/// Reusable storage for Gaussian latent rows and their fixed-action Jacobians.
#[doc(hidden)]
pub struct GaussianWorkspace {
    latent: BatchBuffer<f32>,
    jacobian: BatchBuffer<f32>,
}
/// Packed fixed-action inputs; each tensor shares its workspace's backing.
#[doc(hidden)]
pub struct GaussianBatch {
    pub(super) latent: Tensor,
    pub(super) jacobian: Tensor,
}

impl<const ACTIONS: usize> PolicyHead for Gaussian<ACTIONS> {
    type Action = [f32; ACTIONS];
    type Latent = [f32; ACTIONS];
    type Workspace = GaussianWorkspace;
    type Batch = GaussianBatch;
    const CONTINUOUS: bool = true;
    const OUTPUTS: usize = ACTIONS;
    const LOG_STD_WIDTH: usize = ACTIONS;

    fn spec(&self) -> HeadSpec {
        HeadSpec::Gaussian {
            bounds: self.bounds.to_vec(),
        }
    }
    fn from_spec(spec: &HeadSpec) -> Result<Self> {
        let HeadSpec::Gaussian { bounds } = spec else {
            anyhow::bail!("checkpoint is not a continuous policy");
        };
        Self::new(
            bounds
                .as_slice()
                .try_into()
                .map_err(|_| anyhow::anyhow!("checkpoint continuous action width differs from this policy type"))?,
        )
    }
    async fn prepare_output(&self, output: &Tensor) -> Result<Tensor> {
        Ok(output.clone())
    }
    fn draw(
        &self,
        means: &[f32],
        log_std: &[f32],
        deterministic: bool,
        rng: &mut SeededRng,
    ) -> Result<([f32; ACTIONS], PolicyRecord<[f32; ACTIONS]>)> {
        ensure!(
            means.len() == ACTIONS && log_std.len() == ACTIONS,
            "Gaussian output width mismatch"
        );
        let mut action = [0.0; ACTIONS];
        let mut latent = [0.0; ACTIONS];
        let mut log_probability = 0.0;
        for i in 0..ACTIONS {
            latent[i] = means[i]
                + if deterministic {
                    0.0
                } else {
                    log_std[i].exp() * rng.normal()
                };
            let [min, max] = self.bounds[i];
            let scale = action_scale(min, max);
            log_probability += gaussian_log_probability(latent[i], means[i], log_std[i], scale);
            let center = (f64::from(min) + f64::from(max)) * 0.5;
            action[i] = (center + scale * f64::from(latent[i].tanh())).clamp(f64::from(min), f64::from(max)) as f32;
        }
        ensure!(
            latent.iter().all(|x| x.is_finite()) && log_probability.is_finite(),
            "nonfinite sampled Gaussian action"
        );
        Ok((
            action,
            PolicyRecord {
                raw_action: latent,
                log_probability,
            },
        ))
    }
    fn validate_record(&self, record: &PolicyRecord<[f32; ACTIONS]>) -> Result<()> {
        ensure!(record.log_probability.is_finite(), "nonfinite recorded log probability");
        let mut jacobian = 0.0;
        for (&latent, &[min, max]) in record.raw_action.iter().zip(&self.bounds) {
            ensure!(latent.is_finite(), "nonfinite recorded Gaussian latent");
            jacobian += log_action_jacobian(latent, action_scale(min, max));
        }
        ensure!(jacobian.is_finite(), "nonfinite action-transform Jacobian");
        Ok(())
    }
    async fn workspace(&self, capacity: usize, device: &Device) -> Result<Self::Workspace> {
        Ok(GaussianWorkspace {
            latent: BatchBuffer::new(capacity, ACTIONS, device).await?,
            jacobian: BatchBuffer::new(capacity, 1, device).await?,
        })
    }
    async fn pack(
        &self,
        workspace: &mut Self::Workspace,
        records: &[PolicyRecord<[f32; ACTIONS]>],
        indices: &[usize],
    ) -> Result<Self::Batch> {
        let latent = workspace.latent.rows_mut(indices.len())?;
        let jacobian = workspace.jacobian.rows_mut(indices.len())?;
        for (row, &index) in indices.iter().enumerate() {
            let raw = &records[index].raw_action;
            latent[row * ACTIONS..(row + 1) * ACTIONS].copy_from_slice(raw);
            jacobian[row] = raw
                .iter()
                .zip(&self.bounds)
                .map(|(&x, &[min, max])| log_action_jacobian(x, action_scale(min, max)))
                .sum();
        }
        Ok(GaussianBatch {
            latent: workspace.latent.upload(indices.len()).await?,
            jacobian: workspace
                .jacobian
                .upload(indices.len())
                .await?
                .reshape(&[indices.len()])?,
        })
    }
    async fn evaluate(&self, means: &Tensor, log_std: &Tensor, batch: &Self::Batch) -> Result<(Tensor, Tensor)> {
        let normalized = batch.latent.sub(means).await?.div(&log_std.exp().await?).await?;
        let probability = normalized
            .sqr()
            .await?
            .mul_scalar(-0.5f32)
            .await?
            .sub(log_std)
            .await?
            .sub_scalar(0.5f32 * (2.0 * std::f32::consts::PI).ln())
            .await?
            .sum(1, false)
            .await?
            .sub(&batch.jacobian)
            .await?;
        // PPO reevaluates fixed latent actions. The Jacobian is constant with
        // respect to policy parameters here; pathwise actor learning needs a
        // different sampling interface. Entropy is the unsquashed Gaussian's.
        let entropy = log_std
            .add_scalar(0.5f32 * (2.0 * std::f32::consts::PI * std::f32::consts::E).ln())
            .await?
            .sum(.., false)
            .await?
            .broadcast_as(&[means.layout().dim(0)])?;
        Ok((probability, entropy))
    }
}

pub(super) fn action_scale(min: f32, max: f32) -> f64 {
    (f64::from(max) - f64::from(min)) * 0.5
}

pub(super) fn log_action_jacobian(latent: f32, scale: f64) -> f32 {
    let magnitude = latent.abs();
    scale.ln() as f32 + 2.0 * (std::f32::consts::LN_2 - magnitude - (-2.0 * magnitude).exp().ln_1p())
}

pub(super) fn gaussian_log_probability(latent: f32, mean: f32, log_std: f32, scale: f64) -> f32 {
    let normalized = (latent - mean) / log_std.exp();
    -0.5 * normalized * normalized
        - log_std
        - 0.5 * (2.0 * std::f32::consts::PI).ln()
        - log_action_jacobian(latent, scale)
}
