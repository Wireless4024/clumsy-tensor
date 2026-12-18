//! Run with: cargo run -p clumsy-nn --release --example train_linear
//! CPU is the default. For CUDA or HIP, enable the matching Cargo feature and
//! set CLUMSY_DEVICE to cuda(0) or hip(0).
//! Pass `-- --bf16-amp` to autocast the training projection, keeping the loss,
//! parameters and optimizer in F32.
use clumsy_nn::*;
use clumsy_tensor::GradStore;

/// Sum of squared errors; operators await like the named methods they call.
async fn objective(layer: &Linear, input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let prediction = layer.forward_single(input).await?.to_dtype(target.dtype()).await?;
    let difference = (prediction - target).await?;
    (&difference * &difference).await?.sum(.., false).await
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let bf16_amp = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [arg] if arg == "--bf16-amp" => true,
        _ => anyhow::bail!("usage: train_linear [--bf16-amp]"),
    };
    // ANCHOR: optimizer_setup
    let store = VarStore::for_training()?;
    let variables = VarBuilder::from_store(store.clone(), DType::F32, device.clone()).with_rng(Rng::new(42));
    let layer = linear(2, 1, variables.pp("linear")).await?;
    let mut optimizer = AdamW::new(
        store.parameters(),
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        variables.pp("optimizer"),
    )
    .await?;
    // ANCHOR_END: optimizer_setup
    let input = Tensor::from_slice_on(
        &[1f32, 0., -1., 0., 0., 1., 0., -1., 1., 1., -1., -1.],
        &[6, 2],
        &device,
    )
    .await?;
    let target = Tensor::from_slice_on(&[2.5f32, -1.5, -2.5, 3.5, -0.5, 1.5], &[6, 1], &device).await?;
    let initial = no_grad(objective(&layer, &input, &target))
        .await?
        .to_device(&Device::Cpu)
        .await?
        .get::<f32>(&[])?;
    // ANCHOR: optimizer_step
    let mut gradients = GradStore::new();
    for _ in 0..300 {
        gradients.reset();
        let forward = objective(&layer, &input, &target);
        let loss = if bf16_amp {
            amp::autocast_bf16(forward).await?
        } else {
            forward.await?
        };
        loss.backward_into(None, &mut gradients).await?;
        drop(loss);
        optimizer.step(&gradients).await?;
    }
    // ANCHOR_END: optimizer_step
    let final_loss = no_grad(objective(&layer, &input, &target))
        .await?
        .to_device(&Device::Cpu)
        .await?
        .get::<f32>(&[])?;
    println!(
        "{device}: loss {initial} -> {final_loss}; updates {}",
        optimizer.step_count()?
    );
    let weight = layer.weight().as_tensor()?.detach().to_device(&Device::Cpu).await?;
    let bias = layer
        .bias()
        .unwrap()
        .as_tensor()?
        .detach()
        .to_device(&Device::Cpu)
        .await?;
    println!(
        "weight {:?}; bias {:?}",
        &*weight.as_slice::<f32>()?,
        &*bias.as_slice::<f32>()?
    );
    // The same store includes named Buffer moments and current host counters.
    // `store.save(path)` saves state; a Model checkpoint can also carry its recipe.
    device.synchronize().await?;
    Ok(())
}
