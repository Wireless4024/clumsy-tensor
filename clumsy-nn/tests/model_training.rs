use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScaleConfig {
    initial_gain: f32,
}

struct Scale {
    config: ScaleConfig,
    gain: Tensor,
}

#[module(outputs("scaled"))]
impl ModuleImpl for Scale {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
        input.mul(&self.gain).await
    }
}

impl SerializableModule for Scale {
    type Config = ScaleConfig;
    const KEY: &'static str = "test.training_scale";

    fn config(&self) -> &Self::Config {
        &self.config
    }

    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        let gain = variables
            .get_with_hints(&[], "gain", Init::Const(config.initial_gain.into()))
            .await?;
        Ok(Self { config, gain })
    }
}

#[clumsy_compute_macros::test]
async fn training_factory_uses_the_supplied_registry_and_accepts_builtins() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let missing = Model::for_training::<Scale>(
        ScaleConfig { initial_gain: 3. },
        DType::F32,
        Device::Cpu,
        &registry,
        Rng::new(0),
    )
    .await;
    assert!(missing.err().unwrap().to_string().contains("unregistered module"));
    assert!(!registry.contains(Scale::KEY, Scale::VERSION));
    let builtin =
        Model::for_training::<builtin::Relu>(builtin::Empty {}, DType::F32, Device::Cpu, &registry, Rng::new(0))
            .await?;
    let input = Tensor::from_slice(&[-2f32, 3.], &[2])?;
    assert_eq!(builtin.forward_single(&input).await?[0].as_slice::<f32>()?, [0., 3.]);
    assert!(builtin.parameters().is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn registered_model_owns_trainable_parameters_and_reloads_recipe_and_values() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Scale>()?;
    let model = Model::for_training::<Scale>(
        ScaleConfig { initial_gain: 3. },
        DType::F32,
        Device::Cpu,
        &registry,
        Rng::new(0),
    )
    .await?;
    let parameters = model.parameters();
    assert_eq!(parameters.len(), 1);
    let gain = parameters.iter().next().unwrap().variable();
    assert_eq!(gain.name(), "gain");
    assert!(gain.tensor().requires_grad());
    let input = Tensor::from_slice(&[2f32], &[])?;
    let prediction = model.forward_single_t(&input, true).await?.remove(0);
    assert_eq!(prediction.as_slice::<f32>()?, [6.]);
    let gradients = backward(&prediction, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(gain.tensor())?.unwrap().as_slice::<f32>()?, [2.]);

    gain.mutable().fill(4f32).await?;
    let bytes = model.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.spec().root.kind, Scale::KEY);
    assert_eq!(loaded.spec().root.config["initial_gain"], 3.);
    assert_eq!(loaded.forward_single(&input).await?[0].as_slice::<f32>()?, [8.]);
    assert!(
        !loaded
            .parameters()
            .iter()
            .next()
            .unwrap()
            .variable()
            .tensor()
            .requires_grad()
    );
    gain.mutable().fill(9f32).await?;
    model.restore_safetensors(&bytes).await?;
    assert_eq!(model.forward_single(&input).await?[0].as_slice::<f32>()?, [8.]);
    assert!(gain.tensor().shares_storage(&model.store().get("gain")?));
    Ok(())
}
