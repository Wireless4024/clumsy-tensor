//! Captured policy graphs reload with builtins and preserve native checkpoints.
use anyhow::Result;
use clumsy_nn::{
    Device,
    LoadMode,
    Model,
    ModuleRegistry,
    Role,
    Tensor,
    capture,
    discrete_actions,
    no_grad,
};
use clumsy_reinforcement_learning::{
    ContinuousModel,
    DiscreteModel,
    ModelConfig,
    policy::{
        ActorCritic,
        PolicyHead,
    },
};
use std::path::PathBuf;

struct TemporaryDirectory(PathBuf);
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn values(outputs: &[Tensor]) -> Result<Vec<Vec<f32>>> {
    let mut result = Vec::with_capacity(outputs.len());
    for output in outputs {
        let host = output.detach().contiguous().await?.to_device(&Device::Cpu).await?;
        result.push(host.as_slice::<f32>()?.to_vec());
    }
    Ok(result)
}

async fn round_trip<H: PolicyHead>(policy: ActorCritic<H, 3>, constants: usize, label: &str) -> Result<()> {
    let device = policy.device().clone();
    let directory = std::env::temp_dir().join(format!("clumsy-policy-capture-{label}-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let directory = TemporaryDirectory(directory);
    let graph_path = directory.0.join("graph.safetensors");
    let native_path = directory.0.join("native.safetensors");
    let input = Tensor::from_slice_on(&[0.1f32, 0.2, -0.3, -0.4, 0.5, 0.6], &[2, 3], &device).await?;
    let source_info = policy.model().store().info();
    let source_aliases = policy.model().store().aliases();
    let source_metadata = policy.model().store().metadata().clone();

    let captured = no_grad(capture::with_capture(policy.model().forward_single(&input))).await?;
    assert_eq!(captured.unnamed_state().len(), constants);
    let observed = values(&captured.output).await?;
    captured.save_with_state(policy.model().store(), &graph_path).await?;
    assert_eq!(policy.model().store().info(), source_info);
    assert_eq!(policy.model().store().aliases(), source_aliases);
    assert_eq!(*policy.model().store().metadata(), source_metadata);

    // No actor-critic factory is registered in the graph's consumer.
    let registry = ModuleRegistry::with_builtins()?;
    let loaded = Model::load(&graph_path, device.clone(), LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.signature(), policy.model().signature());
    assert_eq!(
        loaded.signature().outputs.iter().collect::<Vec<_>>(),
        ["policy", "value", "log_std"]
    );
    assert_eq!(
        loaded
            .store()
            .info()
            .iter()
            .filter(|info| info.role == Role::Constant)
            .count(),
        constants
    );
    assert_eq!(values(&loaded.forward_single(&input).await?).await?, observed);

    // New inputs must execute the saved program, not return captured activations.
    let input = Tensor::from_slice_on(&[0.7f32, -0.2, 0.9, 0.4, -0.8, 0.1], &[2, 3], &device).await?;
    let expected = values(&no_grad(policy.model().forward_single(&input)).await?).await?;
    assert_ne!(expected[0], observed[0]);
    assert_ne!(expected[1], observed[1]);
    assert_eq!(values(&loaded.forward_single(&input).await?).await?, expected);

    // Exporting a separate graph must not add constants to the native policy's
    // parameter-only checkpoint or change its constructor/configuration contract.
    policy.save(&native_path).await?;
    let native = ActorCritic::<H, 3>::load(&native_path, device.clone()).await?;
    assert_eq!(native.config(), policy.config());
    assert_eq!(
        values(&no_grad(native.model().forward_single(&input)).await?).await?,
        expected
    );
    device.synchronize().await?;
    println!("POLICY_CAPTURE_PASS policy={label} anonymous_constants={constants} device={device:?}");
    Ok(())
}

discrete_actions! {
    enum Choice { Left, Stay, Right }
}

fn config() -> ModelConfig<3> {
    ModelConfig {
        hidden: 8,
        observation_scale: [0.5, 2.0, 0.25],
    }
}

#[clumsy_tensor::test]
async fn categorical_graph_exports_unnamed_constants() -> Result<()> {
    let policy = DiscreteModel::<Choice, 3>::new(config(), 42, Device::from_env()?).await?;
    round_trip(policy, 2, "categorical").await
}

#[clumsy_tensor::test]
async fn gaussian_graph_exports_unnamed_constants() -> Result<()> {
    let policy = ContinuousModel::<3, 2>::new(config(), [[-1.5, 2.5], [-2.0, 2.0]], 42, Device::from_env()?).await?;
    round_trip(policy, 1, "gaussian").await
}
