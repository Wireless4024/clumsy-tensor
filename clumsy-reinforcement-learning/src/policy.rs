//! Typed policies for fixed-size observations.
//!
//! [`LinearPolicy`] learns categorical actions without a hidden layer or critic.
//! [`DiscreteModel`] and [`ContinuousModel`] provide MLP actor-critics for the
//! advanced training path. All use shared NN modules and typed action records;
//! none knows which environment consumes its actions.

use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_gymnasium::random::SeededRng;
use clumsy_nn::{
    Device,
    DiscreteAction,
    LoadMode,
    Model,
    Parameters,
    SerializableModule,
    Tensor,
    no_grad,
};
use clumsy_tensor::Clamp;
use std::path::Path;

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

mod batch;
mod heads;
mod linear;
mod network;
#[cfg(test)]
mod tests;

pub use linear::LinearPolicy;

pub use batch::{
    PolicyBatch,
    PolicyWorkspace,
};
pub use heads::{
    Categorical,
    Gaussian,
    PolicyHead,
};
#[doc(hidden)]
pub use network::HeadSpec;
use network::{
    NetworkConfig,
    PolicyNetwork,
};

const STEPS_METADATA: &str = "clumsy.gymnasium.optimizer_steps";
const LOG_STD_MIN: f32 = -5.0;
const LOG_STD_MAX: f32 = 1.0;

/// Network choices independent of the action representation.
///
/// Features are multiplied by `observation_scale` inside the saved NN module.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig<const FEATURES: usize> {
    pub hidden: usize,
    pub observation_scale: [f32; FEATURES],
}

impl<const FEATURES: usize> Default for ModelConfig<FEATURES> {
    fn default() -> Self {
        Self {
            hidden: 64,
            observation_scale: [1.0; FEATURES],
        }
    }
}

impl<const FEATURES: usize> ModelConfig<FEATURES> {
    pub fn validate(&self) -> Result<()> {
        ensure!(FEATURES > 0 && self.hidden > 0, "network widths must be positive");
        ensure!(
            self.observation_scale.iter().all(|x| x.is_finite() && *x > 0.0),
            "observation scale must be finite and positive"
        );
        Ok(())
    }
}

/// The fixed action sampled during collection and its probability under that policy.
/// Gaussian records contain the latent before tanh; discrete records contain the enum.
#[derive(Clone, Copy, Debug)]
pub struct PolicyRecord<A> {
    pub raw_action: A,
    pub log_probability: f32,
}

/// A discrete policy whose action count comes from `A`, not a runtime integer.
pub type DiscreteModel<A, const FEATURES: usize> = ActorCritic<Categorical<A>, FEATURES>;
/// A policy for `ACTIONS` continuous controls with one Gaussian latent per control.
pub type ContinuousModel<const FEATURES: usize, const ACTIONS: usize> = ActorCritic<Gaussian<ACTIONS>, FEATURES>;

/// Shared model ownership for the typed discrete and continuous policy aliases.
///
/// `H` selects action sampling and encoding at compile time. Models and tensors
/// stay on the caller's execution thread; only plain observations/actions cross
/// into the parallel simulation.
pub struct ActorCritic<H: PolicyHead, const FEATURES: usize> {
    network: Model,
    device: Device,
    config: ModelConfig<FEATURES>,
    head: H,
    sampler: SeededRng,
    optimizer_steps: u64,
}

impl<A: DiscreteAction, const FEATURES: usize> DiscreteModel<A, FEATURES> {
    pub async fn new(config: ModelConfig<FEATURES>, seed: u64, device: Device) -> Result<Self> {
        Self::build(config, Categorical::default(), seed, device).await
    }
}

impl<const FEATURES: usize, const ACTIONS: usize> ContinuousModel<FEATURES, ACTIONS> {
    /// Bounds are `[minimum, maximum]` for each output control.
    pub async fn new(
        config: ModelConfig<FEATURES>,
        bounds: [[f32; 2]; ACTIONS],
        seed: u64,
        device: Device,
    ) -> Result<Self> {
        Self::build(config, Gaussian::new(bounds)?, seed, device).await
    }

    pub fn bounds(&self) -> &[[f32; 2]; ACTIONS] {
        self.head.bounds()
    }
}

impl<H: PolicyHead, const FEATURES: usize> ActorCritic<H, FEATURES> {
    async fn build(config: ModelConfig<FEATURES>, head: H, seed: u64, device: Device) -> Result<Self> {
        config.validate()?;
        let recipe = NetworkConfig {
            features: FEATURES,
            hidden: config.hidden,
            observation_scale: config.observation_scale.to_vec(),
            head: head.spec(),
        };
        recipe.validate()?;
        let network = network::build(recipe, seed, device.clone()).await?;
        Ok(Self {
            network,
            device,
            config,
            head,
            sampler: SeededRng::new(seed ^ 0x706f_6c69_6379),
            optimizer_steps: 0,
        })
    }

    pub fn config(&self) -> &ModelConfig<FEATURES> {
        &self.config
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn model(&self) -> &Model {
        &self.network
    }
    pub fn parameters(&self) -> Parameters {
        self.network.parameters()
    }
    pub fn optimizer_steps(&self) -> u64 {
        self.optimizer_steps
    }
    pub fn seed_sampling(&mut self, seed: u64) {
        self.sampler = SeededRng::new(seed);
    }

    fn validate_observation(&self, observation: &[f32; FEATURES]) -> Result<()> {
        ensure!(
            observation
                .iter()
                .zip(self.config.observation_scale)
                .all(|(x, scale)| x.is_finite() && (x * scale).is_finite()),
            "observation or scaled observation is not finite"
        );
        Ok(())
    }

    async fn forward(&self, observations: &[[f32; FEATURES]], train: bool) -> Result<[Tensor; 3]> {
        ensure!(!observations.is_empty(), "policy batch must not be empty");
        for observation in observations {
            self.validate_observation(observation)?;
        }
        // Arrays already form a contiguous batch; no per-observation Vec is needed.
        let input = Tensor::from_slice_on(
            observations.as_flattened(),
            &[observations.len(), FEATURES],
            &self.device,
        )
        .await?;
        self.network
            .forward_single_t(&input, train)
            .await?
            .try_into()
            .map_err(|_| anyhow::anyhow!("actor-critic module must return policy, value and log_std"))
    }

    async fn distribution(&self, observations: &[[f32; FEATURES]]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        no_grad(async {
            let [output, values, log_std] = self.forward(observations, false).await?;
            ensure!(
                output.layout().dims().eq([observations.len(), H::OUTPUTS])
                    && values.layout().dims().eq([observations.len()])
                    && log_std.layout().dims().eq([H::LOG_STD_WIDTH]),
                "policy output shape mismatch"
            );
            let output = self.head.prepare_output(&output).await?;
            Ok((
                host_values(&output).await?,
                host_values(&values).await?,
                host_values(&log_std).await?,
            ))
        })
        .await
    }

    /// Evaluate one observation using a sampler independent of training collection.
    pub async fn act(
        &self,
        observation: &[f32; FEATURES],
        deterministic: bool,
        rng: &mut SeededRng,
    ) -> Result<H::Action> {
        let (output, _, log_std) = self.distribution(std::slice::from_ref(observation)).await?;
        Ok(self.head.draw(&output, &log_std, deterministic, rng)?.0)
    }

    /// Reevaluate fixed collection records with gradients. Repeated training calls
    /// use the reusable workspace provided by [`TrainablePolicy`].
    pub async fn evaluate(
        &self,
        observations: &[[f32; FEATURES]],
        records: &[PolicyRecord<H::Latent>],
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let mut workspace = self.new_workspace(observations.len()).await?;
        let indices = (0..observations.len()).collect::<Vec<_>>();
        let batch = self.pack_batch(&mut workspace, observations, records, &indices).await?;
        let evaluation = self.evaluate_batch(&batch).await?;
        Ok((evaluation.log_probability, evaluation.values, evaluation.entropy))
    }

    async fn project_log_std(&self) -> Result<()> {
        if H::CONTINUOUS {
            let mut parameter = self.network.store().get_mutable("actor.log_std")?;
            let host = parameter.detach().to_device(&Device::Cpu).await?;
            let values = host.as_slice::<f32>()?;
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "nonfinite policy log standard deviation"
            );
            let needs_projection = values.iter().any(|x| !(LOG_STD_MIN..=LOG_STD_MAX).contains(x));
            drop(values);
            if needs_projection {
                let projected = no_grad(parameter.apply(Clamp::new(LOG_STD_MIN, LOG_STD_MAX)?)).await?;
                parameter.set(&projected).await?;
            }
        }
        Ok(())
    }

    /// Save the NN recipe and weights. The destination's parent must exist.
    /// Optimizer, environment, and sampling state are not included.
    pub async fn save(&self, path: &Path) -> Result<()> {
        self.validate_finite_parameters().await?;
        self.network
            .store()
            .put_metadata(STEPS_METADATA, self.optimizer_steps.to_string())?;
        self.network.save(path).await
    }

    /// Load a native checkpoint into this exact observation/action shape.
    /// The saved update count is provenance; optimizer and RNG state start fresh.
    pub async fn load(path: &Path, device: Device) -> Result<Self> {
        let archive = clumsy_nn::SourceArchive::open(path).await?;
        let inventory = archive.inspect_model()?;
        let spec = inventory.model.context("checkpoint has no model recipe")?;
        ensure!(
            spec.root.kind == PolicyNetwork::KEY && spec.root.version == PolicyNetwork::VERSION,
            "checkpoint is not a supported typed actor-critic"
        );
        let recipe: NetworkConfig = serde_json::from_value(spec.root.config)?;
        recipe.validate()?;
        ensure!(
            recipe.features == FEATURES,
            "checkpoint observation width differs from this policy type"
        );
        let head = H::from_spec(&recipe.head)?;
        let config = ModelConfig {
            hidden: recipe.hidden,
            observation_scale: recipe
                .observation_scale
                .try_into()
                .map_err(|_| anyhow::anyhow!("checkpoint observation width mismatch"))?,
        };
        let network = Model::from_archive(archive, device.clone(), LoadMode::Training, &network::registry()?).await?;
        let optimizer_steps = network
            .store()
            .metadata()
            .get(STEPS_METADATA)
            .context("checkpoint has no optimizer update count")?
            .parse()
            .context("invalid optimizer update count")?;
        let policy = Self {
            network,
            device,
            config,
            head,
            sampler: SeededRng::new(0),
            optimizer_steps,
        };
        policy.validate_finite_parameters().await?;
        policy.project_log_std().await?;
        Ok(policy)
    }

    async fn validate_finite_parameters(&self) -> Result<()> {
        validate_finite_parameters(&self.network).await
    }
}

impl<H: PolicyHead, const FEATURES: usize> BatchPolicy<[f32; FEATURES]> for ActorCritic<H, FEATURES> {
    type Action = H::Action;
    type Record = PolicyRecord<H::Latent>;

    async fn sample(&mut self, observations: &[[f32; FEATURES]]) -> Result<PolicyDecision<H::Action, Self::Record>> {
        let (output, values, log_std) = self.distribution(observations).await?;
        let mut actions = Vec::with_capacity(observations.len());
        let mut records = Vec::with_capacity(observations.len());
        for row in output.chunks_exact(H::OUTPUTS) {
            let (action, record) = self.head.draw(row, &log_std, false, &mut self.sampler)?;
            actions.push(action);
            records.push(record);
        }
        Ok(PolicyDecision {
            actions,
            values,
            records,
        })
    }

    async fn values(&self, observations: &[[f32; FEATURES]]) -> Result<Vec<f32>> {
        if observations.is_empty() {
            return Ok(Vec::new());
        }
        no_grad(async {
            let [_, values, _] = self.forward(observations, false).await?;
            let result = values.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec();
            ensure!(result.iter().all(|x| x.is_finite()), "nonfinite value prediction");
            Ok(result)
        })
        .await
    }
}

impl<H: PolicyHead, const FEATURES: usize> TrainablePolicy for ActorCritic<H, FEATURES> {
    type Observation = [f32; FEATURES];
    type Record = PolicyRecord<H::Latent>;
    type Workspace = PolicyWorkspace<H, FEATURES>;
    type Batch = PolicyBatch<H>;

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
                |observation| self.validate_observation(observation),
            )
            .await
    }
    async fn evaluate_batch(&self, batch: &Self::Batch) -> Result<PolicyEvaluation> {
        let [output, values, log_std]: [Tensor; 3] = self
            .network
            .forward_single_t(&batch.observations, true)
            .await?
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing actor-critic outputs"))?;
        let (log_probability, entropy) = self.head.evaluate(&output, &log_std, &batch.actions).await?;
        Ok(PolicyEvaluation {
            log_probability,
            values,
            entropy,
        })
    }
    async fn after_optimizer_step(&mut self) -> Result<()> {
        self.project_log_std().await?;
        self.optimizer_steps = self
            .optimizer_steps
            .checked_add(1)
            .context("policy update count overflow")?;
        Ok(())
    }
}

async fn host_values(tensor: &Tensor) -> Result<Vec<f32>> {
    let data = tensor
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f32>()?
        .to_vec();
    ensure!(data.iter().all(|x| x.is_finite()), "policy produced nonfinite outputs");
    Ok(data)
}

async fn validate_finite_parameters(network: &Model) -> Result<()> {
    for parameter in network.parameters().iter() {
        ensure!(
            parameter
                .variable()
                .tensor()
                .detach()
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|x| x.is_finite()),
            "nonfinite policy parameter {}",
            parameter.name()
        );
    }
    Ok(())
}
