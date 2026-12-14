//! The serializable NN recipe. Environment and action types live in the adapter.

use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Init,
    Linear,
    Model,
    Module,
    ModuleImpl,
    ModuleRegistry,
    Rng,
    Sequential,
    SerializableModule,
    Tensor,
    VarBuilder,
    builtin::Tanh,
    linear,
    module,
    seq,
    with_linear_init,
};
use clumsy_tensor::Clamp;
use serde::{
    Deserialize,
    Serialize,
};

use super::{
    LOG_STD_MAX,
    LOG_STD_MIN,
};

/// Persisted head geometry; typed policies validate this once when loading.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HeadSpec {
    Categorical { actions: usize },
    Gaussian { bounds: Vec<[f32; 2]> },
}

impl HeadSpec {
    pub fn width(&self) -> usize {
        match self {
            Self::Categorical { actions } => *actions,
            Self::Gaussian { bounds } => bounds.len(),
        }
    }

    pub fn log_std_width(&self) -> usize {
        match self {
            Self::Categorical { .. } => 1,
            Self::Gaussian { bounds } => bounds.len(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Categorical { actions } => ensure!(
                *actions > 0 && u32::try_from(actions - 1).is_ok(),
                "discrete action count must fit U32 indices"
            ),
            Self::Gaussian { bounds } => ensure!(
                !bounds.is_empty()
                    && bounds
                        .iter()
                        .all(|[min, max]| min.is_finite() && max.is_finite() && min < max),
                "each continuous action needs finite, increasing bounds"
            ),
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NetworkConfig {
    pub features: usize,
    pub hidden: usize,
    pub observation_scale: Vec<f32>,
    pub head: HeadSpec,
}

impl NetworkConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.features > 0 && self.hidden > 0, "network widths must be positive");
        ensure!(
            self.observation_scale.len() == self.features
                && self.observation_scale.iter().all(|x| x.is_finite() && *x > 0.0),
            "observation scale must contain one finite positive value per feature"
        );
        self.head.validate()
    }
}

pub(super) struct PolicyNetwork {
    config: NetworkConfig,
    observation_scale: Tensor,
    trunk: Sequential,
    actor: Linear,
    critic: Linear,
    log_std: Tensor,
}

#[module(outputs("policy", "value", "log_std"))]
impl ModuleImpl for PolicyNetwork {
    async fn forward_impl_t(&self, [observations]: &[Tensor; 1], train: bool) -> Result<[Tensor; 3]> {
        ensure!(
            observations.layout().rank() == 2 && observations.layout().dims().nth(1) == Some(self.config.features),
            "policy input must have shape [batch, features]"
        );
        let normalized = observations.mul(&self.observation_scale).await?;
        let features = self.trunk.forward_single_t(&normalized, train).await?;
        let policy = self.actor.forward_single_t(&features, train).await?;
        let value = self.critic.forward_single_t(&features, train).await?.squeeze(1)?;
        let log_std = match self.config.head {
            HeadSpec::Gaussian { .. } => self.log_std.apply(Clamp::new(LOG_STD_MIN, LOG_STD_MAX)?).await?,
            HeadSpec::Categorical { .. } => self.log_std.clone(),
        };
        Ok([policy, value, log_std])
    }
}

impl SerializableModule for PolicyNetwork {
    type Config = NetworkConfig;
    const KEY: &'static str = "clumsy.gymnasium.actor_critic";
    const VERSION: u32 = 3;

    fn config(&self) -> &NetworkConfig {
        &self.config
    }

    async fn load(config: NetworkConfig, _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        config.validate()?;
        ensure!(vb.dtype() == DType::F32, "actor-critic policy requires F32");
        let hidden = config.hidden;
        let actions = config.head.width();
        for (name, width) in [
            ("trunk.linear1", hidden),
            ("trunk.linear2", hidden),
            ("actor", actions),
            ("critic", 1),
        ] {
            vb.pp(name).get_with_hints(&[width], "bias", Init::Zeros).await?;
        }
        let trunk = with_linear_init(Init::XavierUniform { gain: 1.0 }, async {
            Ok::<_, clumsy_nn::Error>(
                seq()
                    .add(linear(config.features, hidden, vb.pp("trunk.linear1")).await?)
                    .add(Tanh::default())
                    .add(linear(hidden, hidden, vb.pp("trunk.linear2")).await?)
                    .add(Tanh::default()),
            )
        })
        .await?;
        // A small actor head starts close to a uniform discrete policy or zero torque.
        let actor = with_linear_init(
            Init::XavierUniform { gain: 0.01 },
            linear(hidden, actions, vb.pp("actor")),
        )
        .await?;
        let critic = with_linear_init(Init::XavierUniform { gain: 1.0 }, linear(hidden, 1, vb.pp("critic"))).await?;
        let log_std = match config.head {
            HeadSpec::Gaussian { .. } => {
                vb.pp("actor")
                    .get_with_hints(&[actions], "log_std", Init::Const((-0.5f32).into()))
                    .await?
            }
            HeadSpec::Categorical { .. } => Tensor::from_slice_on(&[0f32], &[1], vb.device()).await?,
        };
        let observation_scale =
            Tensor::from_slice_on(&config.observation_scale, &[config.features], vb.device()).await?;
        Ok(Self {
            config,
            observation_scale,
            trunk,
            actor,
            critic,
            log_std,
        })
    }
}

pub(super) fn registry() -> Result<ModuleRegistry> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<PolicyNetwork>()?;
    Ok(registry)
}

pub(super) async fn build(config: NetworkConfig, seed: u64, device: clumsy_nn::Device) -> Result<Model> {
    Model::for_training::<PolicyNetwork>(config, DType::F32, device, &registry()?, Rng::new(seed)).await
}
