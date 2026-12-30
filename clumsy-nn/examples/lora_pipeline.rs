//! Run with: cargo run -p clumsy-nn --release --example lora_pipeline
use clumsy_nn::*;
use clumsy_tensor::GradStore;
use clumsy_tensor::bytes::to_le_bytes;

// Existing dense models keep their field types, constructor and forward code.
struct Network {
    first: Linear,
    second: Linear,
}
#[module]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        let hidden = self.first.forward_single_t(input, train).await?;
        self.second.forward_single_t(&hidden, train).await
    }
}
impl SerializableModule for Network {
    type Config = ();
    const KEY: &'static str = "example.lora.pipeline";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            first: linear(4, 3, vb.pp("first")).await?,
            second: linear(3, 3, vb.pp("second")).await?,
        })
    }
}
async fn dense(registry: &ModuleRegistry) -> Result<Model> {
    // A tiny stand-in for an existing pretrained dense checkpoint.
    let store = VarStore::new();
    store.insert_parameter(
        "model.first.weight",
        TensorMut::from_slice(
            &[1f32, 0.25, -0.5, 0., 0.5, -1., 0.25, 0.75, -0.25, 0.5, 1., -0.5],
            &[3, 4],
        )?,
    )?;
    store.insert_parameter(
        "model.first.bias",
        TensorMut::from_slice(&[0.5f32, -0.25, 0.125], &[3])?,
    )?;
    store.insert_parameter(
        "model.second.weight",
        TensorMut::from_slice(&[0f32, 1., 0., 0., 0., -1., 1., 0., 0.], &[3, 3])?,
    )?;
    store.insert_parameter("model.second.bias", TensorMut::from_slice(&[0.25f32, -0.5, 1.], &[3])?)?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Network>(())?.scoped("model"), DType::F32);
    Model::build(spec, store, Device::Cpu, registry, clumsy_nn::Rng::new(0)).await
}
async fn optimizer(model: &Model, device: &Device) -> Result<AdamW> {
    let vb = VarBuilder::from_store(model.store().clone(), DType::F32, device.clone()).pp("optimizer");
    AdamW::new(
        model.adapter_parameters()?,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        vb,
    )
    .await
}
async fn loss(model: &Model, input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let difference = model
        .forward_single_t(input, true)
        .await?
        .remove(0)
        .sub_same_shape(target)
        .await?;
    difference.mul_same_shape(&difference).await?.sum(.., false).await
}
async fn train(model: &Model, adam: &mut AdamW, input: &Tensor, target: &Tensor, steps: usize) -> Result<()> {
    let mut gradients = GradStore::new();
    for _ in 0..steps {
        gradients.reset();
        let objective = loss(model, input, target).await?;
        gradients.accumulate(&objective, None).await?;
        drop(objective);
        adam.step(&gradients).await?;
    }
    Ok(())
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let label = match &device {
        Device::Cpu => "cpu".to_owned(),
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => format!("cuda-{}", device.ordinal()),
        #[cfg(feature = "hip")]
        Device::Hip(device) => format!("hip-{}", device.ordinal()),
        other => anyhow::bail!("unsupported LoRA example device {other}"),
    };
    println!("LoRA execution: {device:?}");
    let mut registry = ModuleRegistry::new();
    registry.register::<Network>()?;
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../target/lora-pipeline-example")
        .join(label);
    std::fs::create_dir_all(&directory)?;
    let dense_path = directory.join("dense.safetensors");
    let resume_path = directory.join("training-137.safetensors");
    let merged_path = directory.join("merged.safetensors");
    let pretrained = dense(&registry).await?;
    pretrained.save(&dense_path).await?;
    let original = std::fs::read(&dense_path)?;

    // This is the startup knob. Native Network::load does not need LoRA logic.
    let rng = Rng::new(42);
    let model = Model::load_with_lora(
        &dense_path,
        device.clone(),
        &registry,
        LoraConfig {
            targets: Box::new(["model.first".into()]),
            rank: 1,
            alpha: 2.,
        },
        async |request: &Request<'_>| {
            Init::KaimingUniform {
                fan: Fan::In,
                gain: 1. / 3f64.sqrt(),
            }
            .tensor(request.shape, request.dtype, request.device, &rng)
            .await
        },
    )
    .await?;
    assert_eq!(rng.position(), 1);
    let adapter_scalars: usize = model
        .adapter_parameters()?
        .iter()
        .map(|p| p.variable().tensor().numel())
        .sum();
    let mut adam = optimizer(&model, &device).await?;
    // Independent target: add 2*B*A to first.weight, with A=[1,-2,.5,1.5]
    // and B=[2,-1,.5]^T, then apply the unchanged second dense layer.
    let input = Tensor::from_slice_on(
        &[
            1f32, 0., 0., 0., -1., 0., 0., 0., 0., 1., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0., 0., 0., -1., 0., 0.,
            0., 0., 1., 0., 0., 0., -1.,
        ],
        &[8, 4],
        &device,
    )
    .await?;
    let target = Tensor::from_slice_on(
        &[
            -1.5f32, -1.375, 6.5, 1.5, 0.125, -3.5, 3., 0.875, -6.25, -3., -2.125, 9.25, -0.75, -2.125, 3., 0.75,
            0.875, 0., -2.25, -1.625, 7.5, 2.25, 0.375, -4.5,
        ],
        &[8, 3],
        &device,
    )
    .await?;
    anyhow::ensure!(
        to_le_bytes(&model.forward_single(&input).await?.remove(0)).await?
            == to_le_bytes(
                &pretrained
                    .forward_single(&input.detach().to_device(&Device::Cpu).await?)
                    .await?
                    .remove(0)
            )
            .await?,
        "startup changed the dense output"
    );
    let initial_loss = loss(&model, &input, &target)
        .await?
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f32>()?[0];

    train(&model, &mut adam, &input, &target, 137).await?;
    model.save(&resume_path).await?;
    // Resume uses the persisted plan and the loaded source: no initializer or resume flag.
    let resumed = Model::load(&resume_path, device.clone(), LoadMode::Training, &registry).await?;
    let mut resumed_adam = optimizer(&resumed, &device).await?;
    anyhow::ensure!(resumed_adam.step_count()? == 137, "optimizer counter was not restored");
    train(&model, &mut adam, &input, &target, 363).await?;
    train(&resumed, &mut resumed_adam, &input, &target, 363).await?;
    anyhow::ensure!(
        model.to_safetensors().await? == resumed.to_safetensors().await?,
        "resume diverged"
    );
    let final_loss = loss(&model, &input, &target)
        .await?
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f32>()?[0];
    anyhow::ensure!(final_loss < 1e-6, "training did not converge: {final_loss}");
    for info in pretrained.store().info() {
        anyhow::ensure!(
            to_le_bytes(&model.store().get(&info.name)?).await?
                == to_le_bytes(&pretrained.store().get(&info.name)?).await?,
            "frozen parameter changed: {}",
            info.name
        );
    }
    model.save(directory.join("adapted.safetensors")).await?;

    // Export is a new dense Model. The source remains trainable and resumable.
    let source = model.to_safetensors().await?;
    let merged = model.merge_lora(&registry).await?;
    anyhow::ensure!(
        merged.to_safetensors().await? == model.merge_lora(&registry).await?.to_safetensors().await?,
        "repeated export changed values"
    );
    merged.save(&merged_path).await?;
    let loaded = Model::load(&merged_path, device.clone(), LoadMode::Inference, &registry).await?;
    let difference = loaded
        .forward_single(&input)
        .await?
        .remove(0)
        .sub_same_shape(&model.forward_single(&input).await?.remove(0))
        .await?;
    let max_error = difference
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f32>()?
        .iter()
        .map(|value| value.abs())
        .fold(0f32, f32::max);
    anyhow::ensure!(
        max_error < 1e-5 && loaded.spec().lora.is_none(),
        "dense export mismatch: {max_error}"
    );
    anyhow::ensure!(
        loaded.store().len() == 4,
        "adapter or optimizer state leaked into dense export"
    );
    for info in merged.store().info() {
        anyhow::ensure!(
            !merged
                .store()
                .get(&info.name)?
                .shares_storage(&model.store().get(&info.name)?),
            "export shares source storage"
        );
    }
    anyhow::ensure!(
        model.to_safetensors().await? == source && std::fs::read(&dense_path)? == original,
        "export mutated the source"
    );
    device.synchronize().await?;
    println!(
        "LORA_PIPELINE_EXAMPLE_PASS loss={initial_loss}->{final_loss} updates={} split=137",
        resumed_adam.step_count()?
    );
    println!(
        "trainable_scalars={adapter_scalars} frozen_scalars=27 exact_resume=true independent_dense_export=true max_export_error={max_error}"
    );
    println!("checkpoints: {}", directory.display());
    Ok(())
}
