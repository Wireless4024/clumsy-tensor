//! Two resident owners, ordinary autograd and one existing AdamW per owner.
use clumsy_nn::*;
use clumsy_tensor::operation::shape;
use std::{
    fs,
    path::PathBuf,
};

fn device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(feature = "hip")]
        "hip" => Device::hip(0),
        _ => anyhow::bail!("select cpu, or enable the cuda/hip feature for that owner"),
    }
}
struct Source(PathBuf);
impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
async fn prediction(a: &Linear, b: &Linear, input: &Tensor) -> Result<Tensor> {
    let rows = shape::gather_rows(input, &[2, 0, 3, 1]).await?;
    let y = b
        .forward_single_t(&a.forward_single_t(&rows, true).await?, true)
        .await?;
    shape::cat(&[&y.narrow(0, 0, 2)?, &y.narrow(0, 2, 2)?], 0).await
}
async fn objective(a: &Linear, b: &Linear, input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let d = prediction(a, b, input).await?.sub(target).await?;
    d.mul(&d).await?.sum(.., false).await
}
async fn number(t: &Tensor) -> Result<f32> {
    Ok(t.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0])
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let first_name = args.first().map_or("cpu", String::as_str);
    let second_name = args.get(1).map_or(first_name, String::as_str);
    let first = device(first_name)?;
    let second = if second_name == first_name {
        first.clone()
    } else {
        device(second_name)?
    };
    let root = std::env::temp_dir().join(format!("clumsy-resident-training-example-{}", std::process::id()));
    fs::create_dir(&root)?;
    let source = Source(root);
    let path = source.0.join("weights.safetensors");
    let initial = VarStore::new();
    initial.insert_parameter("a.weight", TensorMut::from_slice(&[0.5f32, 0., 0., 0.5], &[2, 2])?)?;
    initial.insert_parameter("a.bias", TensorMut::from_slice(&[0f32; 2], &[2])?)?;
    initial.insert_parameter("b.weight", TensorMut::from_slice(&[0.25f32, -0.5], &[1, 2])?)?;
    initial.insert_parameter("b.bias", TensorMut::from_slice(&[0f32], &[1])?)?;
    fs::write(&path, initial.to_safetensors().await?)?;

    let mut devices = vec![first.clone()];
    let mut owners = vec![PlacementOwner::new("first", first.clone(), 36)];
    let mut profile = PlacementProfile::default();
    if !first.same_device(&second) {
        devices.push(second.clone());
        owners.push(PlacementOwner::new("second", second.clone(), 36));
        profile.rules.push(PlacementRule {
            select: PlacementSelector::Group("b".into()),
            compute: "second".into(),
            residency: Residency::Resident,
        });
    }
    let placement = Placement::new(SourceArchive::open(&path).await?, owners)?;
    let builder = placement.builder(DType::F32)?;
    let a = linear(2, 2, builder.pp("a")).await?;
    let b = linear(2, 1, builder.pp("b")).await?;
    placement.resolve(Some(&profile))?;
    let state = placement.materialize_training().await?;
    let mut optimizers = Vec::new();
    for owner in &devices {
        let parameters = state
            .parameters()
            .select(|p| p.variable().tensor().device().same_device(&owner.as_ref()))?;
        let moments = VarStore::new();
        optimizers.push(
            AdamW::new(
                parameters,
                AdamWConfig {
                    learning_rate: 0.05,
                    weight_decay: 0.,
                    ..Default::default()
                },
                VarBuilder::from_store(moments, DType::F32, owner.clone()).pp("optimizer"),
            )
            .await?,
        );
    }
    // Group placement is explicit, so the convenience switch remains off.
    clumsy_tensor::transfer::set_auto_transfer(false);
    let input = Tensor::from_slice(&[1f32, 0., -1., 0., 0., 1., 0., -1.], &[4, 2])?.with_grad()?;
    let target = shape::gather_rows(&Tensor::from_slice(&[2.5f32, -1.5, -2.5, 3.5], &[4, 1])?, &[2, 0, 3, 1])
        .await?
        .to_device(&second)
        .await?;
    let initial_loss = number(&objective(&a, &b, &input, &target).await?).await?;
    let mut gradients = clumsy_tensor::GradStore::new();
    for _ in 0..120 {
        gradients.reset();
        let loss = objective(&a, &b, &input, &target).await?;
        loss.backward_into(None, &mut gradients).await?;
        drop(loss);
        for parameter in state.parameters().iter() {
            let value = parameter.variable().tensor();
            let gradient = gradients.get(value)?.expect("original parameter gradient");
            anyhow::ensure!(
                gradient.device().same_device(&value.device()),
                "gradient left its canonical owner"
            );
        }
        for optimizer in &mut optimizers {
            optimizer.step(&gradients).await?;
        }
    }
    let final_loss = number(&objective(&a, &b, &input, &target).await?).await?;
    anyhow::ensure!(
        final_loss < initial_loss * 0.001,
        "resident training did not fit the fixture"
    );
    anyhow::ensure!(gradients.get(&input)?.is_some(), "input gradient was lost");
    let restored = VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Training).await?;
    let vb = VarBuilder::from_store(restored, DType::F32, Device::Cpu);
    let ar = linear(2, 2, vb.pp("a")).await?;
    let br = linear(2, 1, vb.pp("b")).await?;
    let reload_loss =
        number(&objective(&ar, &br, &input, &target.detach().to_device(&Device::Cpu).await?).await?).await?;
    anyhow::ensure!(
        (reload_loss - final_loss).abs() < 1e-4,
        "saved authoritative weights differ"
    );
    let stats = placement.stats()?;
    anyhow::ensure!(
        stats.source.payload_bytes == 36 && stats.active_leases == 0 && stats.cache.evictions == 0,
        "resident lifetime/read accounting changed"
    );
    println!(
        "RESIDENT_TRAINING_PASS {first_name} -> {second_name}: loss {initial_loss:.6} -> {final_loss:.6}; 120 updates; 36 source bytes; original-owner gradients; state round trip"
    );
    Ok(())
}
