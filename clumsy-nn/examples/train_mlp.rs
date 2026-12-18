//! Learn y = sin(x) with a registered module, then save and reload its model.
//!
//! Run from the workspace root:
//! `cargo run --locked -p clumsy-nn --example train_mlp -- target/examples/mlp.safetensors`
//! CPU is the default. Select `CLUMSY_DEVICE='cuda(0)'` with `--features cuda`,
//! or `CLUMSY_DEVICE='hip(0)'` with `--features hip`, after backend setup.
//! The checkpoint stores the registered architecture recipe and inference weights.
//! It does not contain optimizer state for training continuation.

use anyhow::ensure;
use clumsy_nn::{
    builtin::Tanh,
    *,
};
use clumsy_tensor::GradStore;
use serde::{
    Deserialize,
    Serialize,
};
use std::path::PathBuf;

const HIDDEN: usize = 16;
const UPDATES: usize = 300;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MlpConfig {
    hidden: usize,
}

struct Mlp {
    config: MlpConfig,
    layers: Sequential,
}

// The module describes its numerical forward. Parameters are owned by its layers.
#[module(outputs("prediction"))]
impl ModuleImpl for Mlp {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.layers.forward_single_t(input, train).await
    }
}

// The same constructor initializes new layers or strictly loads existing values.
impl SerializableModule for Mlp {
    type Config = MlpConfig;
    const KEY: &'static str = "example.sine_mlp";

    fn config(&self) -> &Self::Config {
        &self.config
    }

    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        ensure!((1..=256).contains(&config.hidden), "hidden width must be in 1..=256");
        let layers = with_linear_init(Init::XavierUniform { gain: 1.0 }, async {
            Ok::<_, Error>(
                seq()
                    .add(linear(1, config.hidden, variables.pp("hidden")).await?)
                    .add(Tanh::default())
                    .add(linear(config.hidden, 1, variables.pp("output")).await?),
            )
        })
        .await?;
        Ok(Self { config, layers })
    }
}

/// Mean squared error averages over the whole batch: one scalar to differentiate.
async fn objective(model: &Model, input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let prediction = model.forward_single_t(input, true).await?.remove(0);
    prediction.sub(target).await?.sqr().await?.mean(.., false).await
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let checkpoint = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/examples/mlp.safetensors"));
    // One execution owner is shared by data, model weights and optimizer state.
    let device = Device::from_env()?;

    // Each row is one training example; the final dimension is the feature width.
    let inputs = (0..65).map(|i| -2.0 + i as f32 / 16.0).collect::<Vec<_>>();
    let targets = inputs.iter().map(|x| x.sin()).collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&inputs, &[inputs.len(), 1], &device).await?;
    let target = Tensor::from_slice_on(&targets, &[targets.len(), 1], &device).await?;
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Mlp>()?;
    let model = Model::for_training::<Mlp>(
        MlpConfig { hidden: HIDDEN },
        DType::F32,
        device.clone(),
        &registry,
        Rng::new(42),
    )
    .await?;

    println!("Task: fit sin(x) from 65 examples in [-2, 2], using {device} F32.");
    println!("Model: [batch, 1] -> Linear(1, {HIDDEN}) -> Tanh -> Linear({HIDDEN}, 1).");
    let parameters = model.parameters();
    let mut elements = 0;
    for parameter in parameters.iter() {
        let tensor = parameter.variable().tensor();
        let shape = tensor.layout().dims().collect::<Vec<_>>();
        elements += tensor.numel();
        println!("  {}: {shape:?}, {} parameters", parameter.name(), tensor.numel());
    }
    println!("Total: {elements} trainable parameters; objective: mean squared error.");

    // A separate store owns Adam's moments and counters. Saving `model` below
    // therefore exports its architecture and parameters, without optimizer state.
    let optimizer_state = VarBuilder::from_store(VarStore::new(), DType::F32, device.clone());
    let mut optimizer = AdamW::<f32>::new_with_options(
        parameters,
        AdamWConfig {
            learning_rate: 0.01,
            weight_decay: 0.0,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            // Keep an inspectable F32 AdamW baseline: 49 parameters need only
            // 392 bytes of moment payload. Auto can quantize even tiny tensors.
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        optimizer_state,
    )
    .await?;
    // Read back only the scalar metrics needed for progress reporting.
    let initial_loss = no_grad(objective(&model, &input, &target))
        .await?
        .to_device(&Device::Cpu)
        .await?
        .get::<f32>(&[])?;
    println!("Before training: MSE = {initial_loss:.6}");
    println!("Training: {UPDATES} full-batch AdamW updates, learning rate 0.01, no weight decay.");
    let mut gradients = GradStore::new();
    for update in 1..=UPDATES {
        gradients.reset(); // One accumulation window per optimizer update.
        let loss = objective(&model, &input, &target).await?; // Forward + objective.
        loss.backward_into(None, &mut gradients).await?; // Differentiate all named leaves.
        drop(loss); // Finish using the old values before updating shared storage.
        optimizer.step(&gradients).await?;
        if update % 50 == 0 {
            let value = no_grad(objective(&model, &input, &target))
                .await?
                .to_device(&Device::Cpu)
                .await?
                .get::<f32>(&[])?;
            println!("  update {update:3}/{UPDATES}: MSE = {value:.6}");
        }
    }
    let final_loss = no_grad(objective(&model, &input, &target))
        .await?
        .to_device(&Device::Cpu)
        .await?
        .get::<f32>(&[])?;
    ensure!(
        final_loss.is_finite() && final_loss < initial_loss,
        "training did not reduce MSE"
    );

    // Loading reconstructs the registered module from its saved configuration.
    // Missing or mismatched values fail instead of receiving new initialization.
    if let Some(parent) = checkpoint.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    model.save(&checkpoint).await?;
    // The checkpoint is portable; choose the execution owner when loading it.
    // Reuse this owner so the exact round-trip check compares the same backend.
    let restored = Model::load(&checkpoint, device.clone(), LoadMode::Inference, &registry).await?;
    let probes = [-1.9f32, -0.7, 0.3, 1.4];
    let probe_input = Tensor::from_slice_on(&probes, &[probes.len(), 1], &device).await?;
    let expected = no_grad(model.forward_single(&probe_input))
        .await?
        .remove(0)
        .to_device(&Device::Cpu)
        .await?;
    let actual = restored
        .forward_single(&probe_input)
        .await?
        .remove(0)
        .to_device(&Device::Cpu)
        .await?;
    ensure!(
        expected.as_slice::<f32>()?.as_ref() == actual.as_slice::<f32>()?.as_ref(),
        "checkpoint reload changed predictions"
    );
    println!(
        "Saved and reloaded {} with identical predictions.",
        checkpoint.display()
    );
    println!("       x    target sin(x)    prediction");
    for (&x, &prediction) in probes.iter().zip(actual.as_slice::<f32>()?.iter()) {
        println!("  {x:6.2}        {:8.5}      {prediction:8.5}", x.sin());
    }
    device.synchronize().await?;
    println!("MLP_TRAINING_PASS: MSE {initial_loss:.6} -> {final_loss:.6}; checkpoint round trip passed.");
    Ok(())
}
