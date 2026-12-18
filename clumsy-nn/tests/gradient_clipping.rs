use clumsy_nn::optim::clip_grad_norm;
use clumsy_nn::*;
use clumsy_tensor::GradStore;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};

async fn sgd(parameters: Parameters, weight_decay: f32) -> Result<Sgd> {
    Sgd::new(
        parameters,
        SgdConfig {
            learning_rate: 1.0,
            momentum: 0.0,
            weight_decay,
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).pp("optimizer"),
    )
    .await
}

#[clumsy_compute_macros::test]
async fn global_norm_counts_selected_canonical_gradients_once() -> Result<()> {
    let store = VarStore::for_training()?;
    for name in ["a", "b", "excluded", "missing"] {
        store.insert_parameter(name, TensorMut::from_slice(&[0f32], &[1])?)?;
    }
    store.alias("tied", "a")?;
    let mut parameters = store.parameters();
    parameters.exclude_names(&["excluded"])?;
    let mut optimizer = sgd(parameters.clone(), 0.0).await?;
    let loss = store
        .get("a")?
        .mul_scalar(3f32)
        .await?
        .add(&store.get("b")?.mul_scalar(4f32).await?)
        .await?
        .add(&store.get("excluded")?.mul_scalar(100f32).await?)
        .await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    let clipped = clip_grad_norm(&parameters, &gradients, 2.5).await?;
    assert_eq!(clipped.norm(), 5.0);
    assert_eq!(
        clipped
            .get(&store.named_parameter("tied")?)?
            .unwrap()
            .as_slice::<f32>()?,
        [1.5]
    );
    assert!(clipped.get(&store.named_parameter("excluded")?)?.is_none());
    assert!(clipped.get(&store.named_parameter("missing")?)?.is_none());
    let unrelated = VarStore::for_training()?;
    unrelated.insert_parameter("a", TensorMut::from_slice(&[0f32], &[1])?)?;
    assert!(clipped.get(&unrelated.named_parameter("a")?)?.is_none());
    assert_eq!(optimizer.step_with(async |parameter| clipped.get(parameter)).await?, 2);
    assert_eq!(store.get("a")?.as_slice::<f32>()?, [-1.5]);
    assert_eq!(store.get("b")?.as_slice::<f32>()?, [-2.0]);
    assert_eq!(store.get("excluded")?.as_slice::<f32>()?, [0.0]);
    assert_eq!(gradients.get(&store.get("a")?)?.unwrap().as_slice::<f32>()?, [3.0]);
    assert_eq!(gradients.get(&store.get("b")?)?.unwrap().as_slice::<f32>()?, [4.0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn strict_norm_threshold_preserves_source_and_storage_sharing() -> Result<()> {
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("p", TensorMut::full(0f32, &[2], &device).await?)?;
    let q = store.insert_parameter("q", TensorMut::full(0f32, &[1], &device).await?)?;
    let mut gradients = GradStore::new();
    gradients
        .accumulate(&p, Some(&Tensor::from_slice_on(&[3f32, 4.], &[2], &device).await?))
        .await?;
    gradients
        .accumulate(&q, Some(&Tensor::from_slice_on(&[12f32], &[1], &device).await?))
        .await?;
    let parameters = store.parameters();
    for bound in [
        f64::from_bits(13f64.to_bits() - 1),
        13.,
        f64::from_bits(13f64.to_bits() + 1),
    ] {
        let clipped = clip_grad_norm(&parameters, &gradients, bound).await?;
        assert_eq!(clipped.norm(), 13.);
        for name in ["p", "q"] {
            let named = store.named_parameter(name)?;
            let original = gradients.get(named.tensor())?.unwrap();
            let prepared = clipped.get(&named)?.unwrap();
            assert_eq!(prepared.shares_storage(original), bound >= 13.);
            assert_eq!(prepared.dtype(), original.dtype());
            assert!(!prepared.requires_grad());
            assert!(prepared.device().same_device(&original.device()));
        }
    }
    assert_eq!(
        gradients
            .get(&p)?
            .unwrap()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [3., 4.]
    );
    assert_eq!(
        gradients
            .get(&q)?
            .unwrap()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [12.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn missing_and_zero_gradients_keep_distinct_optimizer_effects() -> Result<()> {
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
    let parameters = store.parameters();
    let mut optimizer = sgd(parameters.clone(), 0.5).await?;
    let missing = GradStore::new();
    let clipped = clip_grad_norm(&parameters, &missing, 1.0).await?;
    assert_eq!(clipped.norm(), 0.0);
    assert_eq!(optimizer.step_with(async |parameter| clipped.get(parameter)).await?, 0);
    assert_eq!(optimizer.step_count()?, 0);
    assert_eq!(p.as_slice::<f32>()?, [2.0]);
    let gradients = backward(&p.mul_scalar(0f32).await?, None, BackwardMode::Detached).await?;
    let clipped = clip_grad_norm(&parameters, &gradients, 1.0).await?;
    assert_eq!(clipped.norm(), 0.0);
    let prepared = clipped.get(&store.named_parameter("p")?)?.unwrap();
    assert_eq!(prepared.as_slice::<f32>()?, [0.0]);
    assert!(!prepared.requires_grad());
    assert_eq!(optimizer.step_with(async |parameter| clipped.get(parameter)).await?, 1);
    assert_eq!(optimizer.step_count()?, 1);
    assert_eq!(p.as_slice::<f32>()?, [1.0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_bounds_and_nonfinite_gradients_leave_parameters_and_state_intact() -> Result<()> {
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
    let parameters = store.parameters();
    let optimizer = sgd(parameters.clone(), 0.5).await?;
    let gradients = backward(&p, None, BackwardMode::Detached).await?;
    for bound in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(clip_grad_norm(&parameters, &gradients, bound).await.is_err());
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let gradients = backward(&p, Some(&Tensor::from_slice(&[value], &[1])?), BackwardMode::Detached).await?;
        assert!(clip_grad_norm(&parameters, &gradients, 1.0).await.is_err());
    }
    assert_eq!(p.as_slice::<f32>()?, [2.0]);
    assert_eq!(optimizer.step_count()?, 0);
    assert_eq!(optimizer.velocity("p")?.as_slice::<f32>()?, [0.0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn f64_norm_avoids_squaring_overflow_and_underflow() -> Result<()> {
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("p", TensorMut::full(0f64, &[1], &device).await?)?;
    for (value, bound) in [
        (f64::from_bits(4), f64::from_bits(1)),
        (1e-310f64, 1e-311f64),
        (1e200, 1e100),
        (1e-200, 1e-201),
        (1e300, 1e100),
        (1e-300, 1e-301),
    ] {
        let seed = Tensor::from_slice_on(&[value], &[1], &device).await?;
        let gradients = backward(&p, Some(&seed), BackwardMode::Detached).await?;
        let clipped = clip_grad_norm(&store.parameters(), &gradients, bound).await?;
        assert_eq!(clipped.norm(), value);
        let result = clipped.get(&store.named_parameter("p")?)?.unwrap();
        assert_eq!(result.dtype(), DType::F64);
        assert!(result.device().same_device(&p.device()));
        assert!((result.to_device(&Device::Cpu).await?.as_slice::<f64>()?[0] / bound - 1.0).abs() < 1e-15);
        assert_eq!(
            gradients
                .get(&p)?
                .unwrap()
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f64>()?,
            [value]
        );
    }
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("p", TensorMut::full(0f64, &[2], &device).await?)?;
    for values in [
        [f64::MAX, f64::MAX],
        [f64::NAN, 0.0],
        [0.0, f64::NAN],
        [f64::INFINITY, 1.0],
        [1.0, f64::NEG_INFINITY],
    ] {
        let seed = Tensor::from_slice_on(&values, &[2], &device).await?;
        let gradients = backward(&p, Some(&seed), BackwardMode::Detached).await?;
        assert!(clip_grad_norm(&store.parameters(), &gradients, 1.0).await.is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn global_f32_clipping_and_optimizer_update_run_on_selected_device() -> Result<()> {
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("p", TensorMut::full(0f32, &[2], &device).await?)?;
    let q = store.insert_parameter("q", TensorMut::full(0f32, &[1], &device).await?)?;
    let parameters = store.parameters();
    let mut optimizer = Sgd::new(
        parameters.clone(),
        SgdConfig {
            learning_rate: 1.0,
            momentum: 0.0,
            weight_decay: 0.0,
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    let coefficients = Tensor::from_slice_on(&[3f32, 4.0], &[2], &device).await?;
    let loss = p
        .mul(&coefficients)
        .await?
        .sum(.., false)
        .await?
        .add(&q.mul_scalar(12f32).await?.sum(.., false).await?)
        .await?;
    let mut gradients = GradStore::new();
    gradients.accumulate(&loss, None).await?;
    let clipped = clip_grad_norm(&parameters, &gradients, 6.5).await?;
    assert_eq!(clipped.norm(), 13.0);
    let prepared = clipped.get(&store.named_parameter("p")?)?.unwrap();
    assert_eq!(prepared.dtype(), DType::F32);
    assert!(prepared.device().same_device(&p.device()));
    assert!(!prepared.requires_grad());
    assert_eq!(prepared.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [1.5, 2.0]);
    assert_eq!(optimizer.step_with(async |parameter| clipped.get(parameter)).await?, 2);
    assert_eq!(p.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [-1.5, -2.0]);
    assert_eq!(q.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [-6.0]);
    assert_eq!(
        gradients
            .get(&p)?
            .unwrap()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [3.0, 4.0]
    );
    assert_eq!(
        gradients
            .get(&q)?
            .unwrap()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [12.0]
    );
    drop(prepared);
    drop(clipped);

    // Reusing the window must neither retain q's old contribution nor permit a
    // nonfinite p contribution to reach the optimizer's mutable state.
    for values in [
        [f32::NAN, 0.0],
        [0.0, f32::NAN],
        [f32::INFINITY, 0.0],
        [0.0, f32::NEG_INFINITY],
    ] {
        gradients.reset();
        let seed = Tensor::from_slice_on(&values, &[2], &device).await?;
        gradients.accumulate(&p, Some(&seed)).await?;
        assert!(gradients.get(&q)?.is_none());
        assert!(clip_grad_norm(&parameters, &gradients, 6.5).await.is_err());
    }
    assert_eq!(optimizer.step_count()?, 1);
    assert_eq!(p.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [-1.5, -2.0]);
    assert_eq!(q.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [-6.0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_declared_gradients_keep_their_dtype_and_source_values() -> Result<()> {
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let p = store.insert_parameter(
        "p",
        TensorMut::full(0f32, &[2], &device)
            .await?
            .with_grad_dtype(DType::BF16)?,
    )?;
    let seed = Tensor::from_slice_on(&[3f32, 4.0], &[2], &device)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let gradients = backward(&p, Some(&seed), BackwardMode::Detached).await?;
    let clipped = clip_grad_norm(&store.parameters(), &gradients, 2.5).await?;
    assert_eq!(clipped.norm(), 5.0);
    let result = clipped.get(&store.named_parameter("p")?)?.unwrap();
    assert_eq!(result.dtype(), DType::BF16);
    assert!(result.device().same_device(&p.device()));
    assert_eq!(
        result
            .to_dtype(DType::F32)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [1.5, 2.0]
    );
    assert_eq!(
        gradients
            .get(&p)?
            .unwrap()
            .to_dtype(DType::F32)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [3.0, 4.0]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn empty_parameter_and_gradient_extents_have_zero_norm() -> Result<()> {
    let store = VarStore::for_training()?;
    let p = store.insert_parameter("empty", TensorMut::from_slice(&[] as &[f32], &[0])?)?;
    let gradients = backward(&p, None, BackwardMode::Detached).await?;
    let clipped = clip_grad_norm(&store.parameters(), &gradients, 1.0).await?;
    assert_eq!(clipped.norm(), 0.0);
    assert_eq!(clipped.get(&store.named_parameter("empty")?)?.unwrap().numel(), 0);
    let clipped = clip_grad_norm(&Parameters::default(), &gradients, 1.0).await?;
    assert_eq!(clipped.norm(), 0.0);
    assert!(clipped.get(&store.named_parameter("empty")?)?.is_none());
    Ok(())
}
