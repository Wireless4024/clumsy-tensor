use clumsy_nn::{
    Activation,
    DType,
    Device,
    Linear,
    LinearConfig,
    Module,
    ModuleConfiguration,
    NewtonCg,
    NewtonCgConfig,
    NewtonCgStatus,
    Result,
    Tensor,
    TensorMut,
    VarBuilder,
    VarStore,
};

#[clumsy_compute_macros::test]
async fn trials_use_named_leaves_and_only_acceptance_updates_the_live_layer() -> Result<()> {
    let store = VarStore::for_training()?;
    let gain = store.insert_parameter("gain", TensorMut::from_slice(&[3f64], &[1, 1])?)?;
    store.alias("weight", "gain")?;
    let config = LinearConfig {
        in_features: 1,
        out_features: 1,
        bias: true,
        activation: Activation::Linear,
    };
    let layer = config
        .clone()
        .load(VarBuilder::from_store(store.clone(), DType::F64, Device::Cpu))
        .await?;
    store.set("bias", &Tensor::from_slice(&[1f64], &[1])?).await?;
    let mut parameters = store.parameters();
    parameters.exclude_names(&["bias"])?;
    let x = Tensor::from_slice(&[1f64], &[1, 1])?;
    // Solve 0.5 * (gain + 1 - 2)^2. The full Newton step is exact; deliberately
    // overshoot it so the line search must evaluate multiple distinct points.
    let residual = async |trial: &Linear| {
        assert_eq!(gain.get::<f64>(&[0, 0])?, 3.);
        assert!(!trial.bias().unwrap().as_tensor()?.requires_grad());
        trial.forward_single(&x).await?.add_scalar(-2f64).await
    };
    let loss = async |trial: &Linear| {
        residual(trial)
            .await?
            .sqr()
            .await?
            .mul_scalar(0.5f64)
            .await?
            .reshape(&[])
    };
    let options = NewtonCgConfig {
        damping: 0f64,
        initial_step: 4.,
        max_backtracks: 0,
        ..Default::default()
    };
    let mut optimizer = NewtonCg::new(parameters.clone(), options)?;
    let report = optimizer.step(&config, loss).await?;
    assert_eq!(report.status, NewtonCgStatus::LineSearchFailed);
    assert_eq!(layer.forward_single(&x).await?.get::<f64>(&[0, 0])?, 4.);

    let options = NewtonCgConfig {
        max_backtracks: 2,
        ..options
    };
    let mut optimizer = NewtonCg::new(parameters, options)?;
    let report = optimizer.step(&config, loss).await?;
    assert_eq!(report.status, NewtonCgStatus::Accepted);
    assert_eq!(report.backtracks, 2);
    assert_eq!(gain.get::<f64>(&[0, 0])?, 1.);
    assert_eq!(layer.forward_single(&x).await?.get::<f64>(&[0, 0])?, 2.);
    let report = optimizer
        .step_residuals(&config, async |trial| Ok(vec![trial.forward_single(&x).await?]))
        .await?;
    assert_eq!(report.status, NewtonCgStatus::Accepted);
    assert_eq!(layer.forward_single(&x).await?.get::<f64>(&[0, 0])?, 0.);
    assert_eq!(store.get("bias")?.get::<f64>(&[0])?, 1.);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn functional_builder_rejects_bad_blocks_without_initializing_missing_names() -> Result<()> {
    let store = VarStore::for_training()?;
    store.insert_parameter("weight", TensorMut::from_slice(&[3f64], &[1, 1])?)?;
    let parameters = store.parameters();
    let weight = Tensor::from_slice(&[2f64], &[1, 1])?;
    assert!(VarBuilder::from_parameters(&parameters, &[]).is_err());
    assert!(VarBuilder::from_parameters(&parameters, &[weight.reshape(&[1])?]).is_err());
    assert!(VarBuilder::from_parameters(&parameters, &[weight.clone(), weight.clone()]).is_err());
    let builder = VarBuilder::from_parameters(&parameters, &[weight])?;
    assert!(clumsy_nn::linear(1, 1, builder).await.is_err());
    assert!(!store.contains("bias")?);
    Ok(())
}
