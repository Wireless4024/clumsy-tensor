//! A categorical linear controller with one fixed reference logit.

use super::{
    Categorical,
    PolicyBatch,
    PolicyHead,
    PolicyRecord,
    PolicyWorkspace,
    STEPS_METADATA,
    host_values,
};
use crate::{
    rollout::{
        BatchPolicy,
        PolicyDecision,
    },
    training::{
        PolicyEvaluation,
        TrainablePolicy,
    },
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_gymnasium::random::SeededRng;
use clumsy_nn::{
    DType,
    Device,
    DiscreteAction,
    Init,
    Linear,
    LoadMode,
    Model,
    Module,
    ModuleImpl,
    ModuleRegistry,
    Parameters,
    Rng,
    SerializableModule,
    Tensor,
    VarBuilder,
    linear_b,
    module,
    no_grad,
    with_linear_init,
};
use clumsy_tensor::operation::{
    creation,
    shape,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LinearConfig {
    features: usize,
    actions: usize,
}

impl LinearConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.features > 0, "linear policy needs at least one feature");
        ensure!(
            self.actions >= 2 && u32::try_from(self.actions - 1).is_ok(),
            "linear policy needs at least two actions with indices representable as U32"
        );
        Ok(())
    }
}

struct LinearNetwork {
    config: LinearConfig,
    linear: Linear,
    reference: Tensor,
}

#[module(outputs("policy"))]
impl ModuleImpl for LinearNetwork {
    async fn forward_impl_t(&self, [observations]: &[Tensor; 1], train: bool) -> Result<[Tensor; 1]> {
        ensure!(
            observations.layout().rank() == 2 && observations.layout().dims().nth(1) == Some(self.config.features),
            "linear policy input must have shape [batch, features]"
        );
        let logits = self.linear.forward_single_t(observations, train).await?;
        let reference = self.reference.broadcast_as(&[observations.layout().dim(0), 1])?;
        Ok([shape::cat(&[&reference, &logits], 1).await?])
    }
}

impl SerializableModule for LinearNetwork {
    type Config = LinearConfig;
    const KEY: &'static str = "clumsy.rl.linear_policy";
    const VERSION: u32 = 1;

    fn config(&self) -> &LinearConfig {
        &self.config
    }

    async fn load(config: LinearConfig, _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        config.validate()?;
        ensure!(vb.dtype() == DType::F32, "linear policy requires F32");
        let linear = with_linear_init(
            Init::Zeros,
            linear_b(config.features, config.actions - 1, false, vb.pp("linear")),
        )
        .await?;
        let reference = creation::full(0f32, &[1, 1], vb.device()).await?;
        Ok(Self {
            config,
            linear,
            reference,
        })
    }
}

fn registry() -> Result<ModuleRegistry> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<LinearNetwork>()?;
    Ok(registry)
}

/// A bias-free categorical policy with `FEATURES * (A::ACTIONS - 1)` parameters.
///
/// The logits are `[0, W x]`. Adding the same quantity to every logit would not
/// change the probabilities, so the first logit is fixed instead of learning a
/// redundant weight row. Two actions and four features therefore use exactly
/// four trainable weights, with no hidden layer or value network.
///
/// Weights start at zero, giving a uniform stochastic policy. The supplied seed
/// selects its Philox sampling stream; it does not encode a hand-tuned controller.
/// The common training interface receives zero values, suitable for Monte Carlo
/// policy-gradient targets that do not bootstrap from a critic.
pub struct LinearPolicy<A: DiscreteAction, const FEATURES: usize> {
    network: Model,
    device: Device,
    head: Categorical<A>,
    sampler: SeededRng,
    optimizer_steps: u64,
}

impl<A: DiscreteAction, const FEATURES: usize> LinearPolicy<A, FEATURES> {
    pub async fn new(seed: u64, device: Device) -> Result<Self> {
        let config = LinearConfig {
            features: FEATURES,
            actions: A::ACTIONS,
        };
        config.validate()?;
        let network =
            Model::for_training::<LinearNetwork>(config, DType::F32, device.clone(), &registry()?, Rng::new(seed))
                .await?;
        Ok(Self {
            network,
            device,
            head: Categorical::default(),
            sampler: SeededRng::new(seed),
            optimizer_steps: 0,
        })
    }

    pub fn model(&self) -> &Model {
        &self.network
    }
    pub fn parameters(&self) -> Parameters {
        self.network.parameters()
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn optimizer_steps(&self) -> u64 {
        self.optimizer_steps
    }
    pub fn seed_sampling(&mut self, seed: u64) {
        self.sampler = SeededRng::new(seed);
    }

    fn validate_observation(observation: &[f32; FEATURES]) -> Result<()> {
        ensure!(
            observation.iter().all(|value| value.is_finite()),
            "observation must be finite"
        );
        Ok(())
    }

    async fn logits(&self, observations: &[[f32; FEATURES]]) -> Result<Tensor> {
        ensure!(!observations.is_empty(), "policy batch must not be empty");
        for observation in observations {
            Self::validate_observation(observation)?;
        }
        let input = Tensor::from_slice_on(
            observations.as_flattened(),
            &[observations.len(), FEATURES],
            &self.device,
        )
        .await?;
        let [logits]: [Tensor; 1] = self
            .network
            .forward_single_t(&input, false)
            .await?
            .try_into()
            .map_err(|_| anyhow::anyhow!("linear policy must return one logits tensor"))?;
        Ok(logits)
    }

    async fn distribution(&self, observations: &[[f32; FEATURES]]) -> Result<Vec<f32>> {
        no_grad(async {
            let logits = self.logits(observations).await?;
            host_values(&self.head.prepare_output(&logits).await?).await
        })
        .await
    }

    /// Select an action with a sampler independent of training collection.
    pub async fn act(&self, observation: &[f32; FEATURES], deterministic: bool, rng: &mut SeededRng) -> Result<A> {
        let output = self.distribution(std::slice::from_ref(observation)).await?;
        Ok(self.head.draw_action(&output, deterministic, rng)?.0)
    }

    /// Reevaluate fixed records with gradients using the common categorical loss path.
    pub async fn evaluate(
        &self,
        observations: &[[f32; FEATURES]],
        records: &[PolicyRecord<A>],
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let mut workspace = self.new_workspace(observations.len()).await?;
        let indices = (0..observations.len()).collect::<Vec<_>>();
        let batch = self.pack_batch(&mut workspace, observations, records, &indices).await?;
        let evaluation = self.evaluate_batch(&batch).await?;
        Ok((evaluation.log_probability, evaluation.values, evaluation.entropy))
    }

    /// Save the shared NN recipe and weights, without optimizer or simulator state.
    pub async fn save(&self, path: &Path) -> Result<()> {
        super::validate_finite_parameters(&self.network).await?;
        self.network
            .store()
            .put_metadata(STEPS_METADATA, self.optimizer_steps.to_string())?;
        self.network.save(path).await
    }

    /// Restore this exact feature/action shape. Sampling and optimizer state restart.
    pub async fn load(path: &Path, device: Device) -> Result<Self> {
        let archive = clumsy_nn::SourceArchive::open(path).await?;
        let inventory = archive.inspect_model()?;
        let spec = inventory.model.context("checkpoint has no model recipe")?;
        ensure!(
            spec.dtype == DType::F32
                && spec.lora.is_none()
                && spec.root.kind == LinearNetwork::KEY
                && spec.root.version == LinearNetwork::VERSION
                && spec.root.scope.is_empty()
                && spec.root.bindings.is_empty()
                && inventory.aliases.is_empty()
                && inventory.state.len() == 1,
            "checkpoint is not a supported single-layer linear policy"
        );
        let config: LinearConfig = serde_json::from_value(spec.root.config)?;
        config.validate()?;
        ensure!(
            config.features == FEATURES && config.actions == A::ACTIONS,
            "checkpoint feature/action dimensions differ from this policy type"
        );
        let network = Model::from_archive(archive, device.clone(), LoadMode::Training, &registry()?).await?;
        let optimizer_steps = network
            .store()
            .metadata()
            .get(STEPS_METADATA)
            .context("checkpoint has no optimizer update count")?
            .parse()
            .context("invalid optimizer update count")?;
        super::validate_finite_parameters(&network).await?;
        Ok(Self {
            network,
            device,
            head: Categorical::default(),
            sampler: SeededRng::new(0),
            optimizer_steps,
        })
    }
}

impl<A: DiscreteAction, const FEATURES: usize> BatchPolicy<[f32; FEATURES]> for LinearPolicy<A, FEATURES> {
    type Action = A;
    type Record = PolicyRecord<A>;

    async fn sample(&mut self, observations: &[[f32; FEATURES]]) -> Result<PolicyDecision<A, Self::Record>> {
        let output = self.distribution(observations).await?;
        let mut actions = Vec::with_capacity(observations.len());
        let mut records = Vec::with_capacity(observations.len());
        for row in output.chunks_exact(A::ACTIONS) {
            let (action, record) = self.head.draw_action(row, false, &mut self.sampler)?;
            actions.push(action);
            records.push(record);
        }
        Ok(PolicyDecision {
            actions,
            values: vec![0.0; observations.len()],
            records,
        })
    }

    async fn values(&self, observations: &[[f32; FEATURES]]) -> Result<Vec<f32>> {
        for observation in observations {
            Self::validate_observation(observation)?;
        }
        Ok(vec![0.0; observations.len()])
    }
}

impl<A: DiscreteAction, const FEATURES: usize> TrainablePolicy for LinearPolicy<A, FEATURES> {
    type Observation = [f32; FEATURES];
    type Record = PolicyRecord<A>;
    type Workspace = PolicyWorkspace<Categorical<A>, FEATURES>;
    type Batch = PolicyBatch<Categorical<A>>;

    fn parameters(&self) -> Parameters {
        self.parameters()
    }
    fn device(&self) -> &Device {
        self.device()
    }
    fn log_probability(record: &Self::Record) -> f32 {
        record.log_probability
    }
    async fn new_workspace(&self, capacity: usize) -> Result<Self::Workspace> {
        PolicyWorkspace::new(&self.head, &self.device, capacity).await
    }
    async fn pack_batch(
        &self,
        workspace: &mut Self::Workspace,
        observations: &[Self::Observation],
        records: &[Self::Record],
        indices: &[usize],
    ) -> Result<Self::Batch> {
        workspace
            .pack(
                &self.head,
                &self.device,
                observations,
                records,
                indices,
                Self::validate_observation,
            )
            .await
    }
    async fn evaluate_batch(&self, batch: &Self::Batch) -> Result<PolicyEvaluation> {
        let [logits]: [Tensor; 1] = self
            .network
            .forward_single_t(&batch.observations, true)
            .await?
            .try_into()
            .map_err(|_| anyhow::anyhow!("linear policy must return one logits tensor"))?;
        let (log_probability, entropy) = self.head.evaluate_logits(&logits, &batch.actions).await?;
        let values = creation::full(0f32, &[batch.observations.layout().dim(0)], &self.device).await?;
        Ok(PolicyEvaluation {
            log_probability,
            values,
            entropy,
        })
    }
    async fn after_optimizer_step(&mut self) -> Result<()> {
        self.optimizer_steps = self
            .optimizer_steps
            .checked_add(1)
            .context("policy update count overflow")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
