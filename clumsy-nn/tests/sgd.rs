use clumsy_nn::*;
use serde_json::Value;
fn config() -> SgdConfig {
    SgdConfig {
        learning_rate: 0.1,
        momentum: 0.5,
        weight_decay: 0.2,
    }
}
fn builder(state: &VarStore) -> VarBuilder {
    VarBuilder::from_store(state.clone(), DType::F32, Device::Cpu).pp("optimizer")
}
async fn fixture() -> Result<(VarStore, VarStore, Sgd)> {
    let model = VarStore::new();
    for name in ["p", "q", "frozen"] {
        model.insert_parameter(name, TensorMut::from_slice(&[2f32], &[1])?)?;
    }
    model.alias("tied", "p")?;
    let mut parameters = model.parameters();
    parameters.exclude_names(&["frozen"])?;
    let state = VarStore::new();
    let optimizer = Sgd::new(parameters, config(), builder(&state)).await?;
    Ok((model, state, optimizer))
}
fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 3e-7, "{a} != {b}");
}
#[clumsy_compute_macros::test]
async fn excluded_dtypes_need_no_state_adapter_and_unit_momentum_accumulates() -> Result<()> {
    let model = VarStore::new();
    model.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
    model.insert_parameter("other", TensorMut::from_slice(&[2f64], &[1])?)?;
    model.declare_parameter_policy(
        "other",
        ParameterPolicy {
            enabled: false,
            decay: ParameterDecay::exact(2f64)?,
            ..Default::default()
        },
    )?;
    let state = VarStore::new();
    let mut sgd = Sgd::new(
        model.parameters(),
        SgdConfig {
            learning_rate: 1.,
            momentum: 1.,
            weight_decay: 0.,
        },
        builder(&state),
    )
    .await?;
    let adam = AdamW::new(model.parameters(), AdamWConfig::default(), builder(&VarStore::new())).await?;
    assert_eq!(adam.step_count()?, 0);
    let g = Tensor::from_slice(&[1f32], &[1])?;
    for _ in 0..2 {
        sgd.step_with(async |_| Ok(Some(g.clone()))).await?;
    }
    assert_eq!(sgd.velocity("p")?.as_slice::<f32>()?, [2.]);
    assert_eq!(model.get("p")?.as_slice::<f32>()?, [-1.]);
    assert_eq!(model.get("other")?.as_slice::<f64>()?, [2.]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn missing_zero_and_excluded_gradients_have_distinct_state_effects() -> Result<()> {
    let (model, state, mut sgd) = fixture().await?;
    assert_eq!(state.len(), 2);
    assert!(sgd.velocity("frozen").is_err());
    let gradient = Tensor::from_slice(&[3f32], &[1])?;
    assert_eq!(
        sgd.step_with(async |p: &NamedVar| Ok((p.name() == "p").then(|| gradient.clone())))
            .await?,
        1
    );
    close(model.get("p")?.as_slice::<f32>()?[0], 1.66);
    close(sgd.velocity("tied")?.as_slice::<f32>()?[0], 3.4);
    assert_eq!(sgd.parameter_update_count("p")?, 1);
    assert_eq!(sgd.parameter_update_count("q")?, 0);
    let before = state.to_safetensors().await?;
    assert_eq!(sgd.step_with(async |_| Ok(None)).await?, 0);
    assert_eq!(state.to_safetensors().await?, before);
    let zero = Tensor::from_slice(&[0f32], &[1])?;
    sgd.step_with(async |p: &NamedVar| Ok((p.name() == "p").then(|| zero.clone())))
        .await?;
    close(model.get("p")?.as_slice::<f32>()?[0], 1.4568);
    close(sgd.velocity("p")?.as_slice::<f32>()?[0], 2.032);
    assert_eq!(model.get("frozen")?.as_slice::<f32>()?, [2.]);
    assert_eq!(sgd.step_count()?, 2);
    Ok(())
}
#[clumsy_compute_macros::test]
#[allow(clippy::await_holding_refcell_ref)]
async fn all_parameter_preflight_rejects_shape_alias_and_borrows_before_writes() -> Result<()> {
    let (model, state, mut sgd) = fixture().await?;
    let before = model.to_safetensors().await?;
    let state_before = state.to_safetensors().await?;
    let g = Tensor::from_slice(&[1f32], &[1])?;
    let bad = Tensor::from_slice(&[1f32, 2.], &[2])?;
    assert!(
        sgd.step_with(async |p: &NamedVar| Ok(Some(if p.name() == "q" { bad.clone() } else { g.clone() })))
            .await
            .is_err()
    );
    let alias = model.get("q")?;
    assert!(sgd.step_with(async |_| Ok(Some(alias.clone()))).await.is_err());
    let velocity = sgd.velocity("q")?.clone();
    let guard = velocity.as_slice::<f32>()?;
    assert!(sgd.step_with(async |_| Ok(Some(g.clone()))).await.is_err());
    drop(guard);
    let metadata = state.metadata();
    assert!(sgd.step_with(async |_| Ok(Some(g.clone()))).await.is_err());
    drop(metadata);
    assert_eq!(model.to_safetensors().await?, before);
    assert_eq!(state.to_safetensors().await?, state_before);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn strict_state_and_exact_u64_counts_reject_corruption_and_overflow() -> Result<()> {
    let (model, state, mut sgd) = fixture().await?;
    let vb = builder(&state);
    let original: Value = vb.get_metadata("sgd")?.unwrap();
    assert_eq!(original["algorithm"], "clumsy.optim.sgd");
    assert_eq!(original["version"], 2);
    assert!(original.get("options").is_none());
    for field in ["version", "in_progress", "working_dtype", "options"] {
        let mut record = original.clone();
        record[field] = match field {
            "version" => 999.into(),
            "in_progress" => true.into(),
            "options" => Value::Null,
            _ => "f64".into(),
        };
        vb.set_metadata("sgd", &record)?;
        assert!(sgd.step_count().is_err());
    }
    vb.set_metadata("sgd", &original)?;
    let mut selection = model.parameters();
    selection.exclude_names(&["frozen"])?;
    let mut changed = config();
    changed.momentum = 0.75;
    assert!(Sgd::new(selection.clone(), changed, vb.clone()).await.is_err());
    assert!(
        Sgd::new(
            selection.clone(),
            config(),
            VarBuilder::from_existing(VarStore::new(), DType::F32, Device::Cpu)
        )
        .await
        .is_err()
    );
    let partial = VarStore::new();
    builder(&partial)
        .get_buffer_mut(&[1], "parameters.p.velocity", Init::Zeros)
        .await?;
    assert!(Sgd::new(selection, config(), builder(&partial)).await.is_err());
    let big = (1u64 << 53) + 9;
    let mut record = original.clone();
    record["step"] = big.into();
    record["updates"][1] = big.into();
    record["last_controls"] = serde_json::to_value(StepControls {
        learning_rate: config().learning_rate,
        weight_decay: config().weight_decay,
    })?;
    vb.set_metadata("sgd", &record)?;
    let loaded = VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(
        builder(&loaded).get_metadata::<Value>("sgd")?.unwrap()["updates"][1].as_u64(),
        Some(big)
    );
    let gradient = Tensor::from_slice(&[1f32], &[1])?;
    sgd.step_with(async |p: &NamedVar| Ok((p.name() == "p").then(|| gradient.clone())))
        .await?;
    assert_eq!(sgd.parameter_update_count("p")?, big + 1);
    let before = model.to_safetensors().await?;
    let mut record: Value = vb.get_metadata("sgd")?.unwrap();
    record["step"] = u64::MAX.into();
    record["updates"][1] = u64::MAX.into();
    vb.set_metadata("sgd", &record)?;
    assert!(sgd.step_with(async |_| Ok(Some(gradient.clone()))).await.is_err());
    assert_eq!(model.to_safetensors().await?, before);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn ordinary_sgd_consumes_autograd_and_reset_prevents_stale_updates() -> Result<()> {
    let model = VarStore::for_training()?;
    model.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
    let p = model.get("p")?;
    let id = p.id();
    let state = VarStore::new();
    let mut sgd = Sgd::new(
        model.parameters(),
        SgdConfig {
            learning_rate: 0.1,
            momentum: 0.,
            weight_decay: 0.,
        },
        builder(&state),
    )
    .await?;
    let mut gradients = clumsy_tensor::GradStore::new();
    gradients
        .accumulate(&p.sqr().await?.sum(.., false).await?, None)
        .await?;
    assert_eq!(sgd.step(&gradients).await?, 1);
    close(p.as_slice::<f32>()?[0], 1.6);
    assert_eq!(model.get("p")?.id(), id);
    gradients.reset();
    let before = state.to_safetensors().await?;
    assert_eq!(sgd.step(&gradients).await?, 0);
    assert_eq!(state.to_safetensors().await?, before);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn capture_rejects_sgd_even_when_every_gradient_is_missing() -> Result<()> {
    let (_, state, mut sgd) = fixture().await?;
    let before = state.to_safetensors().await?;
    let input = Tensor::from_slice(&[1f32], &[1])?;
    assert!(
        capture::with_capture(async {
            capture::input("input", &input)?;
            assert!(sgd.step_with(async |_| Ok(None)).await.is_err());
            Ok(input.clone())
        })
        .await
        .is_err()
    );
    assert_eq!(state.to_safetensors().await?, before);
    Ok(())
}
