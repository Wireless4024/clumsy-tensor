use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use serde_json::Value;

fn config() -> AdamWConfig {
    AdamWConfig {
        nesterov: false,
        learning_rate: 0.1,
        beta1: 0.5,
        beta2: 0.25,
        epsilon: 1.,
        weight_decay: 0.2,
    }
}
fn builder(store: &VarStore, device: &Device) -> VarBuilder {
    VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("optimizer")
}
async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
async fn fixture(device: &Device) -> Result<(VarStore, VarStore, AdamW)> {
    let model = VarStore::new();
    for name in ["p", "q", "frozen"] {
        model.insert_parameter(name, TensorMut::full(2f32, &[1], device).await?)?;
    }
    model.alias("tied", "p")?;
    let mut parameters = model.parameters();
    parameters.exclude_names(&["frozen"])?;
    let state = VarStore::new();
    let optimizer = AdamW::new_with_options(
        parameters,
        config(),
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        builder(&state, device),
    )
    .await?;
    Ok((model, state, optimizer))
}
fn close(actual: f32, expected: f64) {
    assert!((f64::from(actual) - expected).abs() < 3e-7, "{actual} != {expected}");
}
async fn compare(a: &VarStore, b: &VarStore) -> Result<()> {
    assert_eq!(a.info(), b.info());
    assert_eq!(a.aliases(), b.aliases());
    assert_eq!(*a.metadata(), *b.metadata());
    for info in a.info() {
        assert_eq!(
            to_le_bytes(&a.get(&info.name)?).await?,
            to_le_bytes(&b.get(&info.name)?).await?
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn pretrained_linear_can_start_fresh_optimizer_without_reopening_checkpoint() -> Result<()> {
    let source = VarStore::new();
    linear(
        2,
        1,
        VarBuilder::from_store(source.clone(), DType::F32, Device::Cpu).with_rng(Rng::new(42)),
    )
    .await?;
    let loaded = VarStore::from_safetensors(&source.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    let layer = linear(2, 1, VarBuilder::from_store(loaded.clone(), DType::F32, Device::Cpu)).await?;
    let state = VarStore::new();
    let mut adam = AdamW::new(loaded.parameters(), config(), builder(&state, &Device::Cpu)).await?;
    assert_eq!(
        adam.step_with(async |p: &NamedVar| {
            let shape: Vec<_> = p.tensor().layout().dims().collect();
            Ok(Some(TensorMut::full(1f32, &shape, &Device::Cpu).await?.into_tensor()))
        })
        .await?,
        2
    );
    assert_eq!(adam.step_count()?, 1);
    assert_eq!((loaded.len(), state.len()), (2, 8));
    assert!(layer.weight().as_tensor()?.shares_storage(&loaded.get("weight")?));
    assert!(!VarBuilder::from_store(loaded, DType::F32, Device::Cpu).allows_initialization());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn missing_gradients_and_exclusions_skip_all_parameter_local_effects() -> Result<()> {
    let (model, state, mut adam) = fixture(&Device::Cpu).await?;
    assert_eq!(state.len(), 4);
    assert!(state.parameters().is_empty());
    assert!(state.info().iter().all(|info| info.role == Role::Buffer));
    let g = Tensor::from_slice(&[3f32], &[1])?;
    assert_eq!(
        adam.step_with(async |p: &NamedVar| {
            assert_ne!(p.name(), "frozen");
            Ok(Some(g.clone()))
        })
        .await?,
        2
    );
    close(values(&model.get("p")?).await?[0], 377. / 200.);
    assert_eq!(values(adam.moments("tied")?.0).await?, [1.5]);
    assert_eq!(values(adam.moments("p")?.1).await?, [6.75]);
    assert_eq!(adam.parameter_update_count("tied")?, 1);
    let p = to_le_bytes(&model.get("p")?).await?;
    assert_eq!(
        adam.step_with(async |p: &NamedVar| Ok((p.name() == "q").then(|| g.clone())))
            .await?,
        1
    );
    assert_eq!(to_le_bytes(&model.get("p")?).await?, p);
    assert_eq!(adam.parameter_update_count("p")?, 1);
    assert_eq!(
        adam.step_with(async |p: &NamedVar| Ok((p.name() == "p").then(|| Tensor::from_slice(&[-1f32], &[1]).unwrap())))
            .await?,
        1
    );
    close(
        values(&model.get("p")?).await?[0],
        18473. / 10000. - (1. / 30.) / ((13f64 / 5.).sqrt() + 1.),
    );
    assert_eq!(adam.step_count()?, 3);
    assert_eq!(adam.parameter_update_count("p")?, 2);
    assert_eq!(adam.parameter_update_count("q")?, 2);
    let before = state.to_safetensors().await?;
    assert_eq!(adam.step_with(async |_| Ok(None)).await?, 0);
    assert_eq!(adam.step_count()?, 3);
    assert_eq!(state.to_safetensors().await?, before);
    let zero = Tensor::from_slice(&[0f32], &[1])?;
    adam.step_with(async |p: &NamedVar| Ok((p.name() == "p").then(|| zero.clone())))
        .await?;
    assert_eq!(values(adam.moments("p")?.0).await?, [0.125]);
    assert_eq!(values(adam.moments("p")?.1).await?, [39. / 64.]);
    assert_eq!(values(&model.get("frozen")?).await?, [2.]);
    assert_eq!(adam.parameter_update_count("frozen")?, 0);
    assert!(adam.moments("frozen").is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[allow(clippy::await_holding_refcell_ref)] // A held metadata guard must reject the asynchronous update before any mutation.
async fn preflight_rejects_late_bad_gradients_aliases_and_borrows_without_updates() -> Result<()> {
    let (model, state, mut adam) = fixture(&Device::Cpu).await?;
    let gradient = Tensor::from_slice(&[1f32], &[1])?;
    let before = state.to_safetensors().await?;
    assert!(
        adam.step_with(async |p: &NamedVar| Ok(Some(if p.name() == "q" {
            Tensor::from_slice(&[1f32; 2], &[2])?
        } else {
            gradient.clone()
        })))
        .await
        .is_err()
    );
    assert_eq!(values(&model.get("p")?).await?, [2.]);
    assert_eq!(state.to_safetensors().await?, before);
    assert!(
        adam.step_with(async |p: &NamedVar| Ok(Some(if p.name() == "p" {
            model.get("q")?
        } else {
            gradient.clone()
        })))
        .await
        .is_err()
    );
    let moment = adam.moments("q")?.1.clone();
    let held = moment.as_slice::<f32>()?;
    assert!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await.is_err());
    assert_eq!(values(&model.get("p")?).await?, [2.]);
    assert_eq!(state.to_safetensors().await?, before);
    drop(held);
    let metadata = state.metadata();
    assert!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await.is_err());
    drop(metadata);
    assert_eq!(values(&model.get("p")?).await?, [2.]);
    assert_eq!(state.to_safetensors().await?, before);
    adam.step_with(async |_| Ok(Some(gradient.clone()))).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn empty_parameter_with_a_present_gradient_advances_exact_counters() -> Result<()> {
    let model = VarStore::new();
    let state = VarStore::new();
    model.insert_parameter("empty", TensorMut::full(0f32, &[2, 0, 3], &Device::Cpu).await?)?;
    let mut adam = AdamW::new(model.parameters(), config(), builder(&state, &Device::Cpu)).await?;
    assert_eq!(
        adam.step_with(async |_| Ok(Some(Tensor::from_slice(&[] as &[f32], &[2, 0, 3])?)))
            .await?,
        1
    );
    assert_eq!(adam.step_count()?, 1);
    assert_eq!(adam.parameter_update_count("empty")?, 1);
    assert_eq!(adam.encoded_moments("empty")?.first.numel(), 0);
    assert_eq!(adam.encoded_moments("empty")?.second.numel(), 0);
    assert_eq!(adam.step_with(async |_| Ok(None)).await?, 0);
    assert_eq!(adam.step_count()?, 1);
    let loaded = VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    compare(&state, &loaded).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn decay_overrides_and_strided_gradients_use_the_same_validated_update() -> Result<()> {
    let model = VarStore::new();
    for name in ["matrix", "no_decay"] {
        model.insert_parameter(name, TensorMut::full(2f32, &[2, 2], &Device::Cpu).await?)?;
    }
    let mut parameters = model.parameters();
    parameters.options_for("no_decay")?.decay = Some(ParameterDecay::Disabled);
    parameters.options_for("matrix")?.decay = Some(ParameterDecay::exact(2f32)?);
    let mut adam = AdamW::new_with_options(
        parameters,
        config(),
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        builder(&VarStore::new(), &Device::Cpu),
    )
    .await?;
    let gradient = Tensor::from_slice(&[1f32, 3., 2., 4.], &[2, 2])?.permute(&[1, 0])?;
    adam.step_with(async |_| Ok(Some(gradient.clone()))).await?;
    let p = values(&model.get("matrix")?).await?;
    let q = values(&model.get("no_decay")?).await?;
    for (a, b) in p.iter().zip(q) {
        close(b - *a, 0.08);
    }
    assert_eq!(values(adam.moments("matrix")?.0).await?, [0.5, 1., 1.5, 2.]);
    Ok(())
}

async fn advance(adam: &mut AdamW, start: usize, end: usize, device: &Device) -> Result<()> {
    for step in start..end {
        if step == 5 {
            adam.set_learning_rate(0.03)?;
        }
        adam.step_with(async |p: &NamedVar| {
            if p.name() == "q" && step % 3 == 1 {
                Ok(None)
            } else {
                Ok(Some(
                    Tensor::from_slice_on(&[(step as f32 - 3.) * 0.25], &[1], device).await?,
                ))
            }
        })
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn standalone_optimizer_resume_is_exact_with_reordered_parameters_and_live_restore() -> Result<()> {
    let (model, state, mut adam) = fixture(&Device::Cpu).await?;
    advance(&mut adam, 0, 4, &Device::Cpu).await?;
    let model_bytes = model.to_safetensors().await?;
    let state_bytes = state.to_safetensors().await?;
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/adamw-test");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("state-{}.safetensors", std::process::id()));
    state.save(&path).await?;
    let moment = adam.moments("p")?.0.clone();
    let parameter = model.get("p")?;
    advance(&mut adam, 4, 9, &Device::Cpu).await?;
    let expected_model = model.to_safetensors().await?;
    let expected_state = state.to_safetensors().await?;
    let loaded_model = VarStore::from_safetensors(&model_bytes, Device::Cpu, LoadMode::Inference).await?;
    let loaded_state = VarStore::load(&path, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(loaded_state.to_safetensors().await?, state_bytes);
    let mut reversed = loaded_model.parameters().select_names(&["q", "p", "frozen"])?;
    reversed.exclude_names(&["frozen"])?;
    let mut resumed = AdamW::new(reversed, config(), builder(&loaded_state, &Device::Cpu)).await?;
    advance(&mut resumed, 4, 9, &Device::Cpu).await?;
    compare(&model, &loaded_model).await?;
    compare(&state, &loaded_state).await?;
    model.restore_safetensors(&model_bytes).await?;
    state.restore(&path).await?;
    assert_eq!(adam.step_count()?, 4);
    assert_eq!(adam.config()?, config());
    assert!(adam.moments("p")?.0.shares_storage(&moment));
    assert!(model.get("p")?.shares_storage(&parameter));
    advance(&mut adam, 4, 9, &Device::Cpu).await?;
    assert_eq!(model.to_safetensors().await?, expected_model);
    assert_eq!(state.to_safetensors().await?, expected_state);
    std::fs::remove_file(path)?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn strict_resume_rejects_partial_buffers_configuration_and_corrupt_host_state() -> Result<()> {
    let (model, state, adam) = fixture(&Device::Cpu).await?;
    let parameters = adam.parameters().clone();
    let original = state.to_safetensors().await?;
    let missing = VarStore::new();
    for info in state.info() {
        if info.name.as_ref() != "optimizer.parameters.p.second_moment" {
            missing.insert_buffer(&info.name, TensorMut::copy(&state.get(&info.name)?).await?)?;
        }
    }
    for (key, value) in state.metadata().iter() {
        missing.put_metadata(key, value.as_ref())?;
    }
    assert!(
        AdamW::new(parameters.clone(), config(), builder(&missing, &Device::Cpu))
            .await
            .is_err()
    );
    assert!(!missing.contains("optimizer.parameters.p.second_moment")?);
    for invalid in 0..3 {
        let damaged = VarStore::new();
        for info in state.info() {
            let target = info.name.as_ref() == "optimizer.parameters.p.second_moment";
            let value = match (target, invalid) {
                (true, 0) => TensorMut::full(0f64, &[1], &Device::Cpu).await?,
                (true, 1) => TensorMut::full(0f32, &[2], &Device::Cpu).await?,
                _ => TensorMut::copy(&state.get(&info.name)?).await?,
            };
            if target && invalid == 2 {
                damaged.insert_parameter(&info.name, value)?;
            } else {
                damaged.insert_buffer(&info.name, value)?;
            }
        }
        for (key, value) in state.metadata().iter() {
            damaged.put_metadata(key, value.as_ref())?;
        }
        assert!(
            AdamW::new(parameters.clone(), config(), builder(&damaged, &Device::Cpu))
                .await
                .is_err()
        );
    }
    assert!(
        AdamW::new(
            parameters.clone(),
            AdamWConfig { beta1: 0.7, ..config() },
            builder(&state, &Device::Cpu)
        )
        .await
        .is_err()
    );
    let empty = VarStore::new();
    assert!(
        AdamW::new(
            parameters.clone(),
            config(),
            VarBuilder::from_existing(empty.clone(), DType::F32, Device::Cpu).pp("optimizer")
        )
        .await
        .is_err()
    );
    assert!(empty.is_empty());
    let vb = builder(&state, &Device::Cpu);
    let mut record: Value = vb.get_metadata("adamw")?.unwrap();
    assert_eq!(record["algorithm"], "clumsy.optim.adamw");
    assert_eq!(record["version"], 3);
    assert!(record.as_object_mut().unwrap().remove("options").is_some());
    vb.set_metadata("adamw", &record)?;
    assert!(AdamW::new(parameters.clone(), config(), vb.clone()).await.is_err());
    state.restore_safetensors(&original).await?;
    for (field, value) in [
        ("algorithm", Value::String("clumsy.optim.adamw.f32".into())),
        ("working_dtype", serde_json::to_value(DType::F64)?),
    ] {
        let mut record: Value = vb.get_metadata("adamw")?.unwrap();
        record[field] = value;
        vb.set_metadata("adamw", &record)?;
        assert!(AdamW::new(parameters.clone(), config(), vb.clone()).await.is_err());
        state.restore_safetensors(&original).await?;
    }
    let mut record: Value = vb.get_metadata("adamw")?.unwrap();
    record["version"] = 999.into();
    vb.set_metadata("adamw", &record)?;
    assert!(AdamW::new(parameters.clone(), config(), vb.clone()).await.is_err());
    state.restore_safetensors(&original).await?;
    let mut record: Value = vb.get_metadata("adamw")?.unwrap();
    record["in_progress"] = true.into();
    vb.set_metadata("adamw", &record)?;
    assert!(AdamW::new(parameters.clone(), config(), vb.clone()).await.is_err());
    state.restore_safetensors(&original).await?;
    let mut record: Value = vb.get_metadata("adamw")?.unwrap();
    record["parameters"][1]["name"] = "wrong".into();
    vb.set_metadata("adamw", &record)?;
    assert!(AdamW::new(parameters, config(), vb).await.is_err());
    assert_eq!(values(&model.get("p")?).await?, [2.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn exact_u64_counts_roundtrip_and_overflow_precedes_writes() -> Result<()> {
    let (model, state, mut adam) = fixture(&Device::Cpu).await?;
    let vb = builder(&state, &Device::Cpu);
    let big = (1u64 << 53) + 17;
    let mut record: Value = vb.get_metadata("adamw")?.unwrap();
    record["step"] = big.into();
    record["last_controls"] = serde_json::to_value(StepControls {
        learning_rate: config().learning_rate,
        weight_decay: config().weight_decay,
    })?;
    record["updates"][1] = big.into();
    record["updates"][2] = big.into();
    vb.set_metadata("adamw", &record)?;
    let bytes = state.to_safetensors().await?;
    state.restore_safetensors(&bytes).await?;
    assert_eq!(adam.step_count()?, big);
    assert_eq!(adam.parameter_update_count("p")?, big);
    let gradient = Tensor::from_slice(&[0f32], &[1])?;
    adam.step_with(async |_| Ok(Some(gradient.clone()))).await?;
    assert_eq!(adam.step_count()?, big + 1);
    let before = model.to_safetensors().await?;
    let mut record: Value = vb.get_metadata("adamw")?.unwrap();
    record["step"] = u64::MAX.into();
    record["updates"][1] = u64::MAX.into();
    vb.set_metadata("adamw", &record)?;
    assert!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await.is_err());
    assert_eq!(model.to_safetensors().await?, before);
    assert_eq!(adam.step_count()?, u64::MAX);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn caught_optimizer_mutation_rejects_capture_before_host_or_tensor_changes() -> Result<()> {
    let (_, state, mut adam) = fixture(&Device::Cpu).await?;
    let before = state.to_safetensors().await?;
    let input = Tensor::from_slice(&[1f32], &[1])?;
    assert!(
        capture::with_capture(async {
            capture::input("input", &input)?;
            assert!(adam.step_with(async |_| Ok(None)).await.is_err());
            Ok(input.clone())
        })
        .await
        .is_err()
    );
    assert!(
        capture::with_capture(async {
            capture::input("input", &input)?;
            assert!(adam.set_learning_rate(0.7).is_err());
            Ok(input.clone())
        })
        .await
        .is_err()
    );
    assert_eq!(state.to_safetensors().await?, before);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_optimizer_selection_and_resume_use_real_device_moments() -> Result<()> {
    let device = Device::cuda(0)?;
    let (model, state, mut adam) = fixture(&device).await?;
    advance(&mut adam, 0, 4, &device).await?;
    let model_bytes = model.to_safetensors().await?;
    let state_bytes = state.to_safetensors().await?;
    advance(&mut adam, 4, 9, &device).await?;
    let loaded_model = VarStore::from_safetensors(&model_bytes, device.clone(), LoadMode::Inference).await?;
    let loaded_state = VarStore::from_safetensors(&state_bytes, device.clone(), LoadMode::Inference).await?;
    let mut parameters = loaded_model.parameters();
    parameters.exclude_names(&["frozen"])?;
    let mut resumed = AdamW::new(parameters, config(), builder(&loaded_state, &device)).await?;
    advance(&mut resumed, 4, 9, &device).await?;
    compare(&model, &loaded_model).await?;
    compare(&state, &loaded_state).await?;
    assert_eq!(values(&model.get("frozen")?).await?, [2.]);
    device.synchronize().await?;
    Ok(())
}
