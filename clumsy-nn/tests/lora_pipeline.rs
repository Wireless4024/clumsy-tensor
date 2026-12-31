use clumsy_nn::*;
use clumsy_tensor::GradStore;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use serde_json::Value;
use std::collections::BTreeMap;

// These are ordinary Linear fields. The native constructor does not mention LoRA.
#[derive(Clone)]
struct Network {
    first: Linear,
    second: Linear,
    offset: Tensor,
    gain: Tensor,
}
impl Network {
    async fn new(vb: VarBuilder) -> Result<Self> {
        let first = linear(4, 3, vb.pp("first")).await?;
        let second = linear(3, 3, vb.pp("second")).await?;
        let offset = vb.get_buffer(&[3], "offset", Init::Zeros).await?;
        let gain = vb.get_existing("gain").await?;
        anyhow::ensure!(
            vb.get_metadata::<String>("label")?.as_deref() == Some("dense-fixture"),
            "missing model label"
        );
        vb.get_metadata::<String>("tag")?;
        Ok(Self {
            first,
            second,
            offset,
            gain,
        })
    }
}
#[module]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        let hidden = self.first.forward_single_t(input, train).await?;
        self.second
            .forward_single_t(&hidden, train)
            .await?
            .add(&self.offset)
            .await?
            .mul(&self.gain)
            .await
    }
}
impl SerializableModule for Network {
    type Config = ();
    const KEY: &'static str = "test.lora.pipeline";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        Self::new(variables).await
    }
}
fn registry() -> Result<ModuleRegistry> {
    // Native loading and merged export do not need a LoRA factory registration.
    let mut registry = ModuleRegistry::new();
    registry.register::<Network>()?;
    Ok(registry)
}
async fn dense() -> Result<Model> {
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
    store.insert_buffer("model.offset", TensorMut::full(0f32, &[3], &Device::Cpu).await?)?;
    store.insert_constant("model.gain", Tensor::from_slice(&[1f32], &[])?)?;
    store.put_metadata("model.label", serde_json::to_string("dense-fixture")?)?;
    store.put_metadata("model.tag", serde_json::to_string("original")?)?;
    // Combined input archives may contain unrelated parameters/optimizer state.
    store.insert_parameter("unused.weight", TensorMut::from_slice(&[19f32], &[1])?)?;
    store.insert_buffer("old_optimizer.moment", TensorMut::from_slice(&[23f32], &[1])?)?;
    store.put_metadata("old_optimizer.record", "not model configuration")?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Network>(())?.scoped("model"), DType::F32);
    Model::build(spec, store, Device::Cpu, &registry()?, clumsy_nn::Rng::new(0)).await
}
fn config() -> LoraConfig {
    LoraConfig {
        targets: Box::new(["model.first".into()]),
        rank: 1,
        alpha: 2.,
    }
}
async fn initialize(request: &Request<'_>) -> Result<TensorMut> {
    assert_eq!(request.shape, [1, 4]);
    assert_eq!(request.dtype, DType::F32);
    TensorMut::from_slice_on(&[0.2f32, -0.1, 0.3, 0.15], request.shape, request.device).await
}
async fn fresh() -> Result<Model> {
    fresh_on(&Device::Cpu).await
}
async fn fresh_on(device: &Device) -> Result<Model> {
    Model::from_safetensors_with_lora(
        &dense().await?.to_safetensors().await?,
        device.clone(),
        &registry()?,
        config(),
        initialize,
    )
    .await
}
async fn optimizer(model: &Model) -> Result<AdamW> {
    let device = model.store().get("model.first.lora.a.weight")?.device().to_owned();
    let variables = VarBuilder::from_store(model.store().clone(), DType::F32, device).pp("optimizer");
    AdamW::new_with_options(
        model.adapter_parameters()?,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        variables,
    )
    .await
}
async fn data_on(device: &Device) -> Result<(Tensor, Tensor)> {
    Ok((
        Tensor::from_slice_on(
            &[
                1f32, 0., 0., 0., -1., 0., 0., 0., 0., 1., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0., 0., 0., -1., 0.,
                0., 0., 0., 1., 0., 0., 0., -1.,
            ],
            &[8, 4],
            device,
        )
        .await?,
        // Independently expanded through the frozen signed-permutation second layer.
        Tensor::from_slice_on(
            &[
                -1.5f32, -1.375, 6.5, 1.5, 0.125, -3.5, 3., 0.875, -6.25, -3., -2.125, 9.25, -0.75, -2.125, 3., 0.75,
                0.875, 0., -2.25, -1.625, 7.5, 2.25, 0.375, -4.5,
            ],
            &[8, 3],
            device,
        )
        .await?,
    ))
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
async fn base_values(model: &Model) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut values = BTreeMap::new();
    for info in model.spec().lora.as_ref().unwrap().retained_state() {
        values.insert(
            info.name.to_string(),
            to_le_bytes(&model.store().get(&info.name)?).await?,
        );
    }
    Ok(values)
}
async fn run(model: &Model, optimizer: &mut AdamW, steps: usize) -> Result<()> {
    let device = model.store().get("model.first.lora.a.weight")?.device().to_owned();
    let (input, target) = data_on(&device).await?;
    let base = base_values(model).await?;
    let mut gradients = GradStore::new();
    for _ in 0..steps {
        gradients.reset();
        let objective = loss(model, &input, &target).await?;
        gradients.accumulate(&objective, None).await?;
        drop(objective);
        for info in model.spec().lora.as_ref().unwrap().retained_state() {
            let value = model.store().get(&info.name)?;
            assert!(!value.requires_grad());
            assert!(gradients.get(&value).unwrap().is_none());
        }
        assert_eq!(optimizer.step(&gradients).await?, 2);
        assert_eq!(base_values(model).await?, base);
    }
    Ok(())
}
async fn close(a: &Tensor, b: &Tensor, tolerance: f32) -> Result<()> {
    assert_eq!(
        a.layout().dims().collect::<Vec<_>>(),
        b.layout().dims().collect::<Vec<_>>()
    );
    let a = a.detach().to_device(&Device::Cpu).await?;
    let b = b.detach().to_device(&Device::Cpu).await?;
    for (a, b) in a.as_slice::<f32>()?.iter().zip(b.as_slice::<f32>()?.iter()) {
        assert!(
            (*a - *b).abs() <= tolerance * (1. + a.abs().max(b.abs())),
            "{a} differs from {b}"
        );
    }
    Ok(())
}
fn rewrite(bytes: &[u8], omit: Option<&str>, change: impl FnOnce(&mut Value)) -> Result<Vec<u8>> {
    let (_, metadata) = safetensors::SafeTensors::read_metadata(bytes)?;
    let mut manifest: Value = serde_json::from_str(&metadata.metadata().as_ref().unwrap()[MODEL_METADATA_KEY])?;
    if let Some(name) = omit {
        manifest["state"]
            .as_array_mut()
            .unwrap()
            .retain(|info| info["name"] != name);
        manifest["aliases"]
            .as_object_mut()
            .unwrap()
            .retain(|alias, target| alias != name && target != name);
    }
    change(&mut manifest);
    let tensors = safetensors::SafeTensors::deserialize(bytes)?;
    let metadata = [(MODEL_METADATA_KEY.to_string(), serde_json::to_string(&manifest)?)]
        .into_iter()
        .collect();
    Ok(safetensors::serialize(
        tensors.iter().filter(|(name, _)| omit != Some(*name)),
        Some(metadata),
    )?)
}
fn failed(result: Result<Model>) -> String {
    match result {
        Ok(_) => panic!("invalid LoRA operation succeeded"),
        Err(error) => format!("{error:#}"),
    }
}

#[clumsy_compute_macros::test]
async fn startup_preserves_dense_output_and_only_adapters_receive_gradients() -> Result<()> {
    startup_on(&Device::Cpu).await
}
async fn startup_on(device: &Device) -> Result<()> {
    let dense = dense().await?;
    let bytes = dense.to_safetensors().await?;
    let mut calls = Vec::new();
    let model = Model::from_safetensors_with_lora(&bytes, device.clone(), &registry()?, config(), async |request| {
        calls.push(request.name.to_owned());
        initialize(request).await
    })
    .await?;
    assert_eq!(calls, ["model.first.lora.a.weight"]);
    assert_eq!(model.spec().root, dense.spec().root);
    assert_eq!(model.adapter_parameters()?.active_len(), 2);
    assert_eq!(model.store().len(), 8);
    assert!(!model.store().contains("unused.weight")?);
    assert!(!model.store().contains("old_optimizer.moment")?);
    assert_eq!(
        model.store().metadata().keys().map(String::as_str).collect::<Vec<_>>(),
        ["model.label", "model.tag"]
    );
    let (input, target) = data_on(device).await?;
    let input = input.with_grad()?;
    close(
        &model.forward_single(&input).await?.remove(0),
        &dense
            .forward_single(&input.detach().to_device(&Device::Cpu).await?)
            .await?
            .remove(0),
        0.,
    )
    .await?;
    let objective = loss(&model, &input, &target).await?;
    assert_eq!(
        objective.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [315.]
    );
    let gradients = backward(&objective, None, BackwardMode::Detached).await?;
    assert!(
        gradients.get(&input).unwrap().is_some(),
        "input derivatives must pass through the frozen layers"
    );
    for info in model.spec().lora.as_ref().unwrap().retained_state() {
        let value = model.store().get(&info.name)?;
        assert!(!value.requires_grad());
        assert!(gradients.get(&value).unwrap().is_none());
    }
    let a = model.store().get("model.first.lora.a.weight")?;
    let b = model.store().get("model.first.lora.b.weight")?;
    assert!(a.requires_grad() && b.requires_grad());
    assert_eq!(
        gradients
            .get(&a)
            .unwrap()
            .unwrap()
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [0.; 4]
    );
    close(
        gradients.get(&b).unwrap().unwrap(),
        &Tensor::from_slice(&[-24.8f32, 12.4, -6.2], &[3, 1])?,
        2e-6,
    )
    .await?;
    let rebuilt = Model::build(
        model.spec().clone(),
        model.store().clone(),
        device.clone(),
        &registry()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    close(
        &rebuilt.forward_single(&input).await?.remove(0),
        &model.forward_single(&input).await?.remove(0),
        0.,
    )
    .await?;
    assert_eq!(dense.to_safetensors().await?, bytes);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn zero_b_learns_first_then_a_learns_on_the_second_update() -> Result<()> {
    first_updates_on(&Device::Cpu).await
}
async fn first_updates_on(device: &Device) -> Result<()> {
    let model = fresh_on(device).await?;
    let mut adam = optimizer(&model).await?;
    let a = model.store().get("model.first.lora.a.weight")?;
    let b = model.store().get("model.first.lora.b.weight")?;
    let initial_a = to_le_bytes(&a).await?;
    let initial_b = to_le_bytes(&b).await?;
    let (input, target) = data_on(device).await?;
    run(&model, &mut adam, 1).await?;
    assert_eq!(to_le_bytes(&a).await?, initial_a);
    assert_ne!(to_le_bytes(&b).await?, initial_b);
    let gradients = backward(&loss(&model, &input, &target).await?, None, BackwardMode::Detached).await?;
    assert!(
        gradients
            .get(&a)
            .unwrap()
            .unwrap()
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?
            .iter()
            .any(|value| *value != 0.)
    );
    run(&model, &mut adam, 1).await?;
    assert_ne!(to_le_bytes(&a).await?, initial_a);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn training_resume_live_restore_and_repeated_dense_export_complete_the_pipeline() -> Result<()> {
    pipeline_on(&Device::Cpu).await
}
async fn pipeline_on(device: &Device) -> Result<()> {
    let registry = registry()?;
    let model = fresh_on(device).await?;
    let mut adam = optimizer(&model).await?;
    let initial_base = base_values(&model).await?;
    let (input, target) = data_on(device).await?;
    let ids: Vec<_> = model
        .store()
        .info()
        .iter()
        .map(|info| model.store().get(&info.name).map(|value| value.id()))
        .collect::<Result<_>>()?;
    run(&model, &mut adam, 137).await?;
    let checkpoint = model.to_safetensors().await?;
    let moment = adam.moments("model.first.lora.a.weight")?.0.clone();
    let resumed = Model::from_safetensors(&checkpoint, device.clone(), LoadMode::Training, &registry).await?;
    let mut resumed_adam = optimizer(&resumed).await?;
    assert_eq!(resumed_adam.step_count()?, 137);
    run(&model, &mut adam, 363).await?;
    run(&resumed, &mut resumed_adam, 363).await?;
    assert_eq!(model.to_safetensors().await?, resumed.to_safetensors().await?);
    let final_loss = loss(&model, &input, &target)
        .await?
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f32>()?[0];
    assert!(final_loss < 1e-6, "final loss {final_loss}");
    assert_eq!(base_values(&model).await?, initial_base);
    model.store().get_mutable("model.offset")?.fill(0.125f32).await?;
    model
        .store()
        .put_metadata("model.tag", serde_json::to_string("updated")?)?;
    let before_export = model.to_safetensors().await?;
    let merged = model.merge_lora(&registry).await?;
    let again = model.merge_lora(&registry).await?;
    assert!(merged.spec().lora.is_none());
    assert_eq!(merged.spec().root, model.spec().root);
    assert_eq!(merged.to_safetensors().await?, again.to_safetensors().await?);
    assert_eq!(merged.store().len(), 6);
    assert_eq!(
        merged
            .store()
            .info()
            .iter()
            .filter(|info| info.role == Role::Buffer)
            .count(),
        1
    );
    assert_eq!(
        merged
            .store()
            .info()
            .iter()
            .filter(|info| info.role == Role::Constant)
            .count(),
        1
    );
    assert_eq!(
        merged.store().metadata().keys().map(String::as_str).collect::<Vec<_>>(),
        ["model.label", "model.tag"]
    );
    assert_eq!(
        merged
            .store()
            .get("model.offset")?
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [0.125; 3]
    );
    assert_eq!(
        merged
            .store()
            .get_metadata("model.tag")
            .as_deref()
            .map(|value| value.as_ref()),
        Some("\"updated\"")
    );
    close(
        &merged.store().get("model.first.weight")?,
        &Tensor::from_slice(
            &[5f32, -7.75, 1.5, 6., -1.5, 3., -0.75, -2.25, 0.75, -1.5, 1.5, 1.],
            &[3, 4],
        )?,
        1e-4,
    )
    .await?;
    let loaded = Model::from_safetensors(
        &merged.to_safetensors().await?,
        device.clone(),
        LoadMode::Inference,
        &registry,
    )
    .await?;
    for probe in [
        input,
        Tensor::from_slice(&[0.5f32, -1.25, 0.75, 2., -2., 0.5, 1., -0.25], &[2, 4])?,
        Tensor::from_slice(&[0.5f32, -1.25, 0.75, 2.], &[4])?,
    ] {
        let probe = probe.to_device(device).await?;
        close(
            &loaded.forward_single(&probe).await?.remove(0),
            &model.forward_single(&probe).await?.remove(0),
            2e-6,
        )
        .await?;
    }
    for info in merged.store().info() {
        assert!(
            !merged
                .store()
                .get(&info.name)?
                .shares_storage(&model.store().get(&info.name)?)
        );
    }
    merged.store().get_mutable("model.second.weight")?.fill(91f32).await?;
    assert_eq!(model.to_safetensors().await?, before_export);
    model.restore_safetensors(&checkpoint).await?;
    assert_eq!(
        model.to_safetensors().await?,
        checkpoint,
        "live restore must reproduce every saved tensor and host record"
    );
    assert_eq!(adam.step_count()?, 137);
    assert_eq!(
        ids,
        model
            .store()
            .info()
            .iter()
            .map(|info| model.store().get(&info.name).map(|value| value.id()))
            .collect::<Result<Vec<_>>>()?
    );
    assert!(adam.moments("model.first.lora.a.weight")?.0.shares_storage(&moment));
    run(&model, &mut adam, 363).await?;
    assert_eq!(model.to_safetensors().await?, resumed.to_safetensors().await?);
    device.synchronize().await?;
    println!(
        "LORA_PIPELINE_PASS loss=315->{final_loss} updates=500 split=137 trainable_scalars=7 frozen_parameter_scalars=27 exact_resume=true live_restore=true independent_dense_export=true"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn fresh_start_is_strict_and_rejects_invalid_targets_before_initializing() -> Result<()> {
    let bytes = dense().await?.to_safetensors().await?;
    let registry = registry()?;
    for config in [
        LoraConfig {
            targets: Box::new([]),
            ..config()
        },
        LoraConfig {
            targets: Box::new(["model.first".into(), "model.first".into()]),
            ..config()
        },
        LoraConfig {
            targets: Box::new(["model.first_extra".into()]),
            ..config()
        },
        LoraConfig { rank: 0, ..config() },
        LoraConfig {
            alpha: f64::NAN,
            ..config()
        },
        LoraConfig {
            alpha: f64::INFINITY,
            ..config()
        },
        LoraConfig {
            alpha: f64::NEG_INFINITY,
            ..config()
        },
        LoraConfig {
            alpha: f64::MAX,
            ..config()
        },
        LoraConfig {
            alpha: f64::MIN_POSITIVE,
            ..config()
        },
    ] {
        let mut calls = 0;
        failed(
            Model::from_safetensors_with_lora(&bytes, Device::Cpu, &registry, config, async |request| {
                calls += 1;
                initialize(request).await
            })
            .await,
        );
        assert_eq!(calls, 0);
    }
    for missing in ["model.first.weight", "model.second.bias"] {
        let incomplete = rewrite(&bytes, Some(missing), |_| {})?;
        let mut calls = 0;
        let error = failed(
            Model::from_safetensors_with_lora(&incomplete, Device::Cpu, &registry, config(), async |request| {
                calls += 1;
                initialize(request).await
            })
            .await,
        );
        assert!(error.contains(missing), "{error}");
        assert_eq!(calls, 0);
    }
    let existing = dense().await?;
    existing
        .store()
        .insert_parameter("model.first.lora.a.weight", TensorMut::from_slice(&[1f32; 4], &[1, 4])?)?;
    let error = failed(
        Model::from_safetensors_with_lora(
            &existing.to_safetensors().await?,
            Device::Cpu,
            &registry,
            config(),
            initialize,
        )
        .await,
    );
    assert!(error.contains("already exists"), "{error}");
    let adapted = fresh().await?;
    let error = failed(
        Model::from_safetensors_with_lora(
            &adapted.to_safetensors().await?,
            Device::Cpu,
            &registry,
            config(),
            initialize,
        )
        .await,
    );
    assert!(error.contains("resume"), "{error}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn initializer_and_persisted_binding_contracts_are_validated() -> Result<()> {
    let bytes = dense().await?.to_safetensors().await?;
    let registry = registry()?;
    for kind in 0..5 {
        failed(
            Model::from_safetensors_with_lora(&bytes, Device::Cpu, &registry, config(), async |_| match kind {
                0 => TensorMut::from_slice(&[1f64; 4], &[1, 4]),
                1 => TensorMut::from_slice(&[1f32; 4], &[4]),
                2 => TensorMut::from_slice(&[0f32; 4], &[1, 4]),
                3 => TensorMut::from_slice(&[f32::NAN; 4], &[1, 4]),
                _ => TensorMut::from_slice(&[1f32; 4], &[1, 4])?.with_grad(),
            })
            .await,
        );
    }
    let model = fresh().await?;
    let checkpoint = model.to_safetensors().await?;
    for kind in 0..4 {
        let malformed = rewrite(&checkpoint, None, |manifest| match kind {
            0 => manifest["model"]["lora"]["layers"][0]["a"] = Value::String("model.first.weight".into()),
            1 => manifest["model"]["lora"]["layers"][0]["scale"] = serde_json::json!(3.),
            2 => manifest["model"]["lora"]["config"]["rank"] = serde_json::json!(2),
            _ => manifest["model"]["lora"]["layers"][0]["scope"] = Value::String("model.second".into()),
        })?;
        failed(Model::from_safetensors(&malformed, Device::Cpu, LoadMode::Training, &registry).await);
    }
    // Generic state-only loading retains its old all-parameter training behavior.
    let tracked =
        VarStore::from_safetensors(&model.store().to_safetensors().await?, Device::Cpu, LoadMode::Training).await?;
    assert!(tracked.get("model.first.weight")?.requires_grad());
    let error = failed(
        Model::build(
            model.spec().clone(),
            tracked,
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await,
    );
    assert!(error.contains("untracked"), "{error}");
    let inference = Model::from_safetensors(&checkpoint, Device::Cpu, LoadMode::Inference, &registry).await?;
    for info in inference.store().info() {
        assert!(!inference.store().get(&info.name)?.requires_grad());
    }
    inference.merge_lora(&registry).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn strict_resume_rejects_factor_shapes_in_an_otherwise_valid_checkpoint() -> Result<()> {
    let registry = registry()?;
    let model = fresh().await?;
    let checkpoint = model.to_safetensors().await?;
    for (name, shape) in [
        ("model.first.lora.a.weight", vec![4, 1]),
        ("model.first.lora.b.weight", vec![1, 3]),
    ] {
        let changed = rewrite(&checkpoint, None, |manifest| {
            let info = manifest["state"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|info| info["name"] == name)
                .unwrap();
            info["shape"] = serde_json::json!(shape);
        })?;
        let (_, metadata) = safetensors::SafeTensors::read_metadata(&changed)?;
        let archive = safetensors::SafeTensors::deserialize(&changed)?;
        let tensors = archive
            .iter()
            .map(|(key, tensor)| {
                let shape = if key == name {
                    shape.clone()
                } else {
                    tensor.shape().to_vec()
                };
                Ok((
                    key,
                    safetensors::tensor::TensorView::new(tensor.dtype(), shape, tensor.data())?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let malformed = safetensors::serialize(tensors, metadata.metadata().clone())?;
        let error = failed(Model::from_safetensors(&malformed, Device::Cpu, LoadMode::Training, &registry).await);
        assert!(
            error.contains("missing or incompatible LoRA factor") && error.contains(name),
            "{error}"
        );
        assert!(model.restore_safetensors(&malformed).await.is_err());
        assert_eq!(model.to_safetensors().await?, checkpoint);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn strict_resume_and_failed_export_do_not_modify_live_training_state() -> Result<()> {
    let registry = registry()?;
    let model = fresh().await?;
    let mut adam = optimizer(&model).await?;
    run(&model, &mut adam, 3).await?;
    let checkpoint = model.to_safetensors().await?;
    for missing in ["model.first.lora.a.weight", "model.first.lora.b.weight"] {
        let incomplete = rewrite(&checkpoint, Some(missing), |_| {})?;
        let error = failed(Model::from_safetensors(&incomplete, Device::Cpu, LoadMode::Training, &registry).await);
        assert!(error.contains(missing), "{error}");
        assert!(model.restore_safetensors(&incomplete).await.is_err());
        assert_eq!(model.to_safetensors().await?, checkpoint);
    }
    let moment = model
        .store()
        .info()
        .into_iter()
        .find(|info| info.name.starts_with("optimizer.") && info.role == Role::Buffer)
        .unwrap()
        .name;
    let incomplete = rewrite(&checkpoint, Some(&moment), |_| {})?;
    let loaded = Model::from_safetensors(&incomplete, Device::Cpu, LoadMode::Training, &registry).await?;
    assert!(optimizer(&loaded).await.is_err());
    let no_optimizer = rewrite(&checkpoint, None, |manifest| {
        manifest["metadata"]
            .as_object_mut()
            .unwrap()
            .retain(|key, _| key == "model.label" || key == "model.tag");
    })?;
    let loaded = Model::from_safetensors(&no_optimizer, Device::Cpu, LoadMode::Training, &registry).await?;
    assert!(optimizer(&loaded).await.is_err());
    let no_label = rewrite(&checkpoint, None, |manifest| {
        manifest["metadata"].as_object_mut().unwrap().remove("model.label");
    })?;
    assert!(model.restore_safetensors(&no_label).await.is_err());
    assert_eq!(model.to_safetensors().await?, checkpoint);
    let changed = rewrite(&checkpoint, None, |manifest| {
        manifest["model"]["lora"]["config"]["alpha"] = serde_json::json!(4.);
    })?;
    assert!(model.restore_safetensors(&changed).await.is_err());
    assert_eq!(model.to_safetensors().await?, checkpoint);
    model
        .store()
        .get_mutable("model.first.lora.b.weight")?
        .fill(f32::NAN)
        .await?;
    let before = model.to_safetensors().await?;
    assert!(failed(model.merge_lora(&registry).await).contains("non-finite"));
    assert_eq!(model.to_safetensors().await?, before);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn adapter_aliases_cannot_overlap_the_base_or_tie_both_factors() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    for kind in 0..3 {
        let store = VarStore::new();
        store.insert_parameter("proj.weight", TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?)?;
        let mut root = ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 2,
            out_features: 2,
            bias: false,
            activation: Default::default(),
        })?
        .scoped("proj");
        match kind {
            0 => store.alias("proj.lora.a.weight", "proj.weight")?,
            1 => store.alias("proj.lora.b.weight", "proj.weight")?,
            _ => {
                root = root
                    .bind("lora.a.weight", "adapter.shared")
                    .bind("lora.b.weight", "adapter.shared")
            }
        }
        let dense = Model::build(
            ModelSpec::new(root, DType::F32),
            store,
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        let bytes = dense.to_safetensors().await?;
        let mut calls = 0;
        let error = failed(
            Model::from_safetensors_with_lora(
                &bytes,
                Device::Cpu,
                &registry,
                LoraConfig {
                    targets: Box::new(["proj".into()]),
                    rank: 2,
                    alpha: 1.,
                },
                async |request| {
                    calls += 1;
                    TensorMut::full(1f32, request.shape, request.device).await
                },
            )
            .await,
        );
        assert!(
            error.contains(if kind == 2 {
                "distinct canonical names"
            } else {
                "already exists"
            }),
            "{error}"
        );
        assert_eq!(calls, 0);
        assert_eq!(dense.to_safetensors().await?, bytes);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn canonical_bindings_and_an_empty_root_scope_survive_dense_export() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    store.insert_parameter("backbone", TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?)?;
    store.alias("weight_alias", "backbone")?;
    let root = ModuleSpec::typed::<Linear>(LinearConfig {
        in_features: 2,
        out_features: 2,
        bias: false,
        activation: Default::default(),
    })?
    .bind("weight", "weight_alias")
    .bind("lora.a.weight", "adapter.down")
    .bind("lora.b.weight", "adapter.up");
    let dense = Model::build(
        ModelSpec::new(root, DType::F32),
        store,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let model = Model::from_safetensors_with_lora(
        &dense.to_safetensors().await?,
        Device::Cpu,
        &registry,
        LoraConfig {
            targets: Box::new([Box::default()]),
            rank: 1,
            alpha: 0.75,
        },
        async |request| TensorMut::from_slice(&[0.5f32, -0.25], request.shape),
    )
    .await?;
    assert_eq!(
        model.adapter_parameters()?.iter().map(|p| p.name()).collect::<Vec<_>>(),
        ["adapter.down", "adapter.up"]
    );
    assert_eq!(
        model.spec().lora.as_ref().unwrap().layers()[0].weight.as_ref(),
        "backbone"
    );
    model.store().get_mutable("adapter.up")?.fill(2f32).await?;
    let merged = model.merge_lora(&registry).await?;
    assert!(
        merged
            .store()
            .get("backbone")?
            .shares_storage(&merged.store().get("weight_alias")?)
    );
    let input = Tensor::from_slice(&[3f32, 7.], &[2])?;
    close(
        &merged.forward_single(&input).await?.remove(0),
        &model.forward_single(&input).await?.remove(0),
        1e-6,
    )
    .await?;
    assert!(!merged.store().contains("adapter.down")? && !merged.store().contains("adapter.up")?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn a_weight_shared_by_adapted_and_dense_uses_rejects_merge() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    store.insert_parameter("shared", TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?)?;
    store.alias("shared_alias", "shared")?;
    let linear = LinearConfig {
        in_features: 2,
        out_features: 2,
        bias: false,
        activation: Default::default(),
    };
    let graph = GraphConfig {
        inputs: vec![InputSpec::new("input")],
        state: vec![],
        evaluation_only: false,
        nodes: vec![
            GraphNode {
                name: "diagnostic_first".into(),
                module: ModuleSpec::typed::<Linear>(linear.clone())?
                    .scoped("first")
                    .bind("weight", "shared"),
                inputs: vec![ValueRef::input(0)],
            },
            GraphNode {
                name: "diagnostic_second".into(),
                module: ModuleSpec::typed::<Linear>(linear)?
                    .scoped("second")
                    .bind("weight", "shared_alias"),
                inputs: vec![ValueRef::node("diagnostic_first")],
            },
        ],
        outputs: vec![ValueRef::node("diagnostic_second")],
        output_names: vec![],
    };
    let dense = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(graph)?, DType::F32),
        store,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    for targets in [vec!["first".into()], vec!["first".into(), "second".into()]] {
        let model = Model::from_safetensors_with_lora(
            &dense.to_safetensors().await?,
            Device::Cpu,
            &registry,
            LoraConfig {
                targets: targets.into(),
                rank: 1,
                alpha: 2.,
            },
            async |request| TensorMut::from_slice(&[0.5f32, -0.25], request.shape),
        )
        .await?;
        model.store().get_mutable("first.lora.b.weight")?.fill(1f32).await?;
        let before = model.to_safetensors().await?;
        let error = failed(model.merge_lora(&registry).await);
        assert!(error.contains("shared base weight shared"), "{error}");
        assert_eq!(model.to_safetensors().await?, before);
    }
    let error = failed(
        Model::from_safetensors_with_lora(
            &dense.to_safetensors().await?,
            Device::Cpu,
            &registry,
            LoraConfig {
                targets: Box::new(["diagnostic_first".into()]),
                rank: 1,
                alpha: 2.,
            },
            async |_| panic!("unmatched diagnostic name initialized"),
        )
        .await,
    );
    assert!(
        error.contains("LoRA target \"diagnostic_first\" was not constructed"),
        "{error}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn transparent_capture_preserves_both_frozen_linears_and_adapter_gradients() -> Result<()> {
    capture_on(&Device::Cpu).await
}
async fn capture_on(device: &Device) -> Result<()> {
    let model = fresh_on(device).await?;
    model
        .store()
        .get_mutable("model.first.lora.b.weight")?
        .fill(0.5f32)
        .await?;
    let input = Tensor::from_slice_on(&[0.5f32, -1.25, 0.75, 2.], &[4], device)
        .await?
        .with_grad()?;
    let captured = capture::with_capture(async { model.forward_single(&input).await }).await?;
    assert!(captured.spec.lora.is_none());
    let registry = ModuleRegistry::with_builtins()?;
    let graph = Model::build(
        captured.spec,
        model.store().clone(),
        device.clone(),
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let loaded = Model::from_safetensors(
        &graph.to_safetensors().await?,
        device.clone(),
        LoadMode::Training,
        &registry,
    )
    .await?;
    let actual = loaded.forward_single(&input).await?.remove(0);
    close(&actual, &captured.output[0], 0.).await?;
    let gradients = backward(&actual.sum(.., false).await?, None, BackwardMode::Detached).await?;
    let expected = backward(&captured.output[0].sum(.., false).await?, None, BackwardMode::Detached).await?;
    close(
        gradients.get(&input).unwrap().unwrap(),
        expected.get(&input).unwrap().unwrap(),
        0.,
    )
    .await?;
    for name in [
        "model.first.weight",
        "model.first.bias",
        "model.second.weight",
        "model.second.bias",
    ] {
        assert!(
            gradients.get(&loaded.store().get(name)?).unwrap().is_none(),
            "{name} became trainable on replay"
        );
    }
    for name in ["model.first.lora.a.weight", "model.first.lora.b.weight"] {
        close(
            gradients.get(&loaded.store().get(name)?).unwrap().unwrap(),
            expected.get(&model.store().get(name)?).unwrap().unwrap(),
            0.,
        )
        .await?;
    }
    Ok(())
}

struct PresenceNetwork {
    inner: Network,
    flag: bool,
}
#[module]
impl ModuleImpl for PresenceNetwork {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.inner
            .forward_single_t(input, train)
            .await?
            .apply(clumsy_compute::ops::UAdd(if self.flag { 1f32 } else { 0f32 }))
            .await
    }
}
impl SerializableModule for PresenceNetwork {
    type Config = ();
    const KEY: &'static str = "test.lora.presence_pipeline";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        let flag = variables.contains("flag")?;
        anyhow::ensure!(variables.pp("first").contains("weight")?, "first weight is absent");
        anyhow::ensure!(!variables.contains("absent")?, "optional absent state changed");
        anyhow::ensure!(
            variables.get_metadata::<String>("optional")?.is_none(),
            "optional metadata changed"
        );
        // Automatic adaptation must remain strict even if a module resets this hint.
        let inner = Network::new(variables.with_init(Init::Zeros)).await?;
        Ok(Self { inner, flag })
    }
}
#[clumsy_compute_macros::test]
async fn presence_queries_retain_construction_choices_and_cannot_relax_strict_loading() -> Result<()> {
    let mut registry = registry()?;
    registry.register::<PresenceNetwork>()?;
    let store = dense().await?.store().clone();
    store.insert_constant("model.flag", Tensor::from_slice(&[0u32], &[])?)?;
    let dense = Model::build(
        ModelSpec::new(ModuleSpec::typed::<PresenceNetwork>(())?.scoped("model"), DType::F32),
        store,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let bytes = dense.to_safetensors().await?;
    let model = Model::from_safetensors_with_lora(&bytes, Device::Cpu, &registry, config(), initialize).await?;
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[4])?;
    close(
        &model.forward_single(&input).await?.remove(0),
        &dense.forward_single(&input).await?.remove(0),
        0.,
    )
    .await?;
    assert!(model.store().contains("model.flag")?);
    let merged = model.merge_lora(&registry).await?;
    close(
        &merged.forward_single(&input).await?.remove(0),
        &dense.forward_single(&input).await?.remove(0),
        0.,
    )
    .await?;
    let incomplete = rewrite(&bytes, Some("model.second.bias"), |_| {})?;
    failed(
        Model::from_safetensors_with_lora(&incomplete, Device::Cpu, &registry, config(), async |_| {
            panic!("missing base initialized adapters")
        })
        .await,
    );
    let changed = model.store().clone();
    changed.insert_constant("model.absent", Tensor::from_slice(&[1u32], &[])?)?;
    assert!(
        model.to_safetensors().await.is_err(),
        "changed presence choices must not be saved"
    );
    let model = Model::from_safetensors_with_lora(&bytes, Device::Cpu, &registry, config(), initialize).await?;
    model
        .store()
        .put_metadata("model.optional", serde_json::to_string("appeared")?)?;
    let error = model.to_safetensors().await.unwrap_err();
    assert!(
        format!("{error:#}").contains("absent model metadata appeared"),
        "{error:#}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn capture_freezes_custom_base_parameters_and_clears_the_session_afterward() -> Result<()> {
    let bytes = rewrite(&dense().await?.to_safetensors().await?, None, |manifest| {
        let gain = manifest["state"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|info| info["name"] == "model.gain")
            .unwrap();
        gain["role"] = serde_json::to_value(Role::Parameter).unwrap();
    })?;
    let registry = registry()?;
    let model = Model::from_safetensors_with_lora(&bytes, Device::Cpu, &registry, config(), initialize).await?;
    model
        .store()
        .get_mutable("model.first.lora.b.weight")?
        .fill(0.5f32)
        .await?;
    let input = Tensor::from_slice(&[0.5f32, -1.25, 0.75, 2.], &[4])?.with_grad()?;
    let native_gradients = backward(
        &model.forward_single(&input).await?.remove(0).sum(.., false).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert!(
        native_gradients
            .get(&model.store().get("model.gain")?)
            .unwrap()
            .is_none()
    );
    let captured = capture::with_capture(async { model.forward_single(&input).await }).await?;
    let builtins = ModuleRegistry::with_builtins()?;
    let graph = Model::build(
        captured.spec,
        model.store().clone(),
        Device::Cpu,
        &builtins,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let loaded = Model::from_safetensors(
        &graph.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Training,
        &builtins,
    )
    .await?;
    let output = loaded.forward_single(&input).await?.remove(0);
    close(&output, &captured.output[0], 0.).await?;
    let gradients = backward(&output.sum(.., false).await?, None, BackwardMode::Detached).await?;
    assert!(loaded.store().get("model.gain")?.requires_grad());
    assert!(gradients.get(&loaded.store().get("model.gain")?).unwrap().is_none());
    close(
        gradients.get(&input).unwrap().unwrap(),
        native_gradients.get(&input).unwrap().unwrap(),
        0.,
    )
    .await?;
    for name in ["model.first.lora.a.weight", "model.first.lora.b.weight"] {
        close(
            gradients.get(&loaded.store().get(name)?).unwrap().unwrap(),
            native_gradients.get(&model.store().get(name)?).unwrap().unwrap(),
            0.,
        )
        .await?;
    }
    // A raw Tensor capture has no NN lowering step to retain this freeze contract.
    assert!(
        clumsy_tensor::capture::with_capture(async { model.forward_single(&input).await })
            .await
            .is_err()
    );
    assert!(
        clumsy_tensor::capture::with_capture(async {
            let _ = model.forward_single(&input).await;
            Ok(input.clone())
        })
        .await
        .is_err()
    );
    // The previous automatic capture and both failed captures must not freeze an
    // independent ordinary model which happens to use the same canonical names.
    let ordinary = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Training, &registry).await?;
    let captured = capture::with_capture(async { ordinary.forward_single(&input).await }).await?;
    let graph = Model::build(
        captured.spec,
        ordinary.store().clone(),
        Device::Cpu,
        &builtins,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let gradients = backward(
        &graph.forward_single(&input).await?.remove(0).sum(.., false).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert!(gradients.get(&ordinary.store().get("model.gain")?).unwrap().is_some());
    Ok(())
}

struct OpaqueNetwork(Network);
struct UnusedStateNetwork(Network);
#[module]
impl ModuleImpl for UnusedStateNetwork {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.0.forward_single_t(input, train).await
    }
}
impl SerializableModule for UnusedStateNetwork {
    type Config = ();
    const KEY: &'static str = "test.lora.unused_state";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        variables.get(&[1], "unused", Default::default()).await?;
        Ok(Self(Network::new(variables).await?))
    }
}
#[clumsy_compute_macros::test]
async fn capture_frozen_names_are_bound_to_actual_handles_even_when_unused() -> Result<()> {
    let mut registry = registry()?;
    registry.register::<UnusedStateNetwork>()?;
    let store = dense().await?.store().clone();
    store.insert_parameter("model.unused", TensorMut::from_slice(&[2f32], &[1])?)?;
    let dense = Model::build(
        ModelSpec::new(ModuleSpec::typed::<UnusedStateNetwork>(())?.scoped("model"), DType::F32),
        store,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let model = Model::from_safetensors_with_lora(
        &dense.to_safetensors().await?,
        Device::Cpu,
        &registry,
        config(),
        initialize,
    )
    .await?;
    let other = VarStore::for_training()?.insert_parameter("model.unused", TensorMut::from_slice(&[3f32], &[1])?)?;
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[4])?;
    let captured = capture::with_capture(model.forward_single(&input)).await?;
    assert!(captured.trace.state.iter().all(|entry| entry.name != "model.unused"));
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config)?;
    assert!(graph.state.iter().all(|entry| entry.name != "model.unused"));
    // A later use of the reserved handle still creates its frozen boundary.
    let unused = model.store().get("model.unused")?;
    let later = capture::with_capture(async {
        capture::input("input", &input)?;
        model.forward_single(&input).await?.remove(0).mul(&unused).await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(later.spec.root.config)?;
    assert!(graph.state.iter().any(|entry| entry.name == "model.unused"));
    assert!(
        backward(
            &model
                .forward_single(&input)
                .await?
                .remove(0)
                .mul(&other)
                .await?
                .sum(.., false)
                .await?,
            None,
            BackwardMode::Detached
        )
        .await?
        .get(&other)
        .unwrap()
        .is_some()
    );
    for before in [false, true] {
        for into in [false, true] {
            let captured = capture::with_capture(async {
                capture::input("input", &input)?;
                let argument = if before {
                    input.mul(&other).await?
                } else {
                    input.clone()
                };
                let output = if into {
                    let mut outputs = Vec::new();
                    model.forward_into(&[argument], &mut outputs, false).await?;
                    outputs.remove(0)
                } else {
                    model.forward_single(&argument).await?.remove(0)
                };
                if before { Ok(output) } else { output.mul(&other).await }
            })
            .await;
            assert!(
                captured.is_err(),
                "different same-name frozen/trainable handles were accepted"
            );
        }
    }
    assert!(
        capture::with_capture(async {
            capture::input("input", &input)?;
            let _ = model.forward(&[]).await;
            input.mul(&other).await
        })
        .await
        .is_err(),
        "caught adapted forward errors must poison capture"
    );
    Ok(())
}
#[module]
impl ModuleImpl for OpaqueNetwork {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        let spec = ModuleSpec::typed::<Network>(())?.scoped("model");
        Ok(capture::opaque(
            &spec,
            &DynModule::new(self.0.clone()),
            std::slice::from_ref(input),
            train,
        )
        .await?
        .remove(0))
    }
}
impl SerializableModule for OpaqueNetwork {
    type Config = ();
    const KEY: &'static str = "test.lora.opaque_pipeline";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        Ok(Self(Network::new(variables).await?))
    }
}
#[clumsy_compute_macros::test]
async fn opaque_capture_cannot_silently_drop_the_automatic_adaptation_plan() -> Result<()> {
    let mut registry = registry()?;
    registry.register::<OpaqueNetwork>()?;
    let dense = Model::build(
        ModelSpec::new(ModuleSpec::typed::<OpaqueNetwork>(())?.scoped("model"), DType::F32),
        dense().await?.store().clone(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let model = Model::from_safetensors_with_lora(
        &dense.to_safetensors().await?,
        Device::Cpu,
        &registry,
        config(),
        initialize,
    )
    .await?;
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[4])?;
    model.forward_single(&input).await?;
    assert!(
        capture::with_capture(async { model.forward_single(&input).await })
            .await
            .is_err()
    );
    assert!(
        capture::with_capture(async {
            let _ = model.forward_single(&input).await;
            Ok(input.clone())
        })
        .await
        .is_err()
    );
    model.forward_single(&input).await?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a real CUDA device"]
async fn cuda_inference_and_merge_load_the_same_persisted_plan() -> Result<()> {
    let model = fresh().await?;
    model
        .store()
        .get_mutable("model.first.lora.b.weight")?
        .fill(0.5f32)
        .await?;
    let device = Device::cuda(0)?;
    let registry = registry()?;
    let cuda = Model::from_safetensors(
        &model.to_safetensors().await?,
        device.clone(),
        LoadMode::Inference,
        &registry,
    )
    .await?;
    let merged = cuda.merge_lora(&registry).await?;
    let (input, _) = data_on(&Device::Cpu).await?;
    let device_input = input.to_device(&device).await?;
    let adapted = cuda.forward_single(&device_input).await?.remove(0);
    close(&adapted, &model.forward_single(&input).await?.remove(0), 2e-6).await?;
    close(&merged.forward_single(&device_input).await?.remove(0), &adapted, 2e-6).await?;
    for wrong_owner in ["model.first.lora.a.weight", "model.first.lora.b.weight"] {
        let mixed = VarStore::new();
        for info in model.store().info() {
            let value = model.store().get(&info.name)?.detach();
            let value = if info.name.as_ref() == wrong_owner {
                value.to_device(&device).await?
            } else {
                value
            };
            match info.role {
                Role::Parameter => {
                    mixed.insert_parameter(&info.name, TensorMut::copy(&value).await?)?;
                }
                Role::Buffer => {
                    mixed.insert_buffer(&info.name, TensorMut::copy(&value).await?)?;
                }
                Role::Constant => {
                    mixed.insert_constant(&info.name, value.copy().await?)?;
                }
            }
            if let Some(policy) = info.policy {
                mixed.declare_parameter_policy(&info.name, policy)?;
            }
        }
        for (key, value) in model.store().metadata().iter() {
            mixed.put_metadata(key, value.as_ref())?;
        }
        let error = failed(
            Model::build(
                model.spec().clone(),
                mixed,
                Device::Cpu,
                &registry,
                clumsy_nn::Rng::new(0),
            )
            .await,
        );
        assert!(error.contains("execution owner mismatch"), "{error}");
    }
    device.synchronize().await?;
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP families on an AMD GPU"]
async fn hip_complete_lora_pipeline() -> Result<()> {
    let device = Device::hip(0)?;
    println!("LoRA execution: {device:?}");
    startup_on(&device).await?;
    first_updates_on(&device).await?;
    pipeline_on(&device).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA families on an NVIDIA GPU"]
async fn cuda_complete_lora_pipeline() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    println!("LoRA execution: {device:?}");
    startup_on(&device).await?;
    first_updates_on(&device).await?;
    pipeline_on(&device).await
}
