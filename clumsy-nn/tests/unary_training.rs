use clumsy_compute::ops::*;
use clumsy_nn::*;
use clumsy_tensor::GradStore;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;

async fn scalar(value: &Tensor) -> Result<f32> {
    Ok(value.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0])
}
async fn fit<Op: Copy + std::fmt::Debug + 'static>(op: Op, device: &Device) -> Result<()> {
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, device.clone()).with_rng(Rng::new(42));
    let layer = linear(1, 1, vb.pp("linear")).await?;
    let input = Tensor::from_slice_on(&[-1f32, -0.5, 0., 0.5, 1.], &[5, 1], device).await?;
    let target = Tensor::from_slice_on(&[-0.5f32, -0.125, 0.25, 0.625, 1.], &[5, 1], device)
        .await?
        .apply(op)
        .await?;
    let loss = async || {
        layer
            .forward_single(&input)
            .await?
            .apply(op)
            .await?
            .sub_same_shape(&target)
            .await?
            .sqr()
            .await?
            .sum(.., false)
            .await
    };
    let mut grads = GradStore::new();
    let first = loss().await?;
    grads.accumulate(&first, None).await?;
    drop(first);
    for (name, value) in [
        ("linear.weight", layer.weight().as_tensor()?),
        ("linear.bias", layer.bias().unwrap().as_tensor()?),
    ] {
        assert!(
            grads
                .get(value)
                .unwrap()
                .unwrap()
                .device()
                .same_device(&device.as_ref())
        );
        let old = scalar(value).await?;
        let actual = scalar(grads.get(value).unwrap().unwrap()).await?;
        let h = 1e-3;
        store.get_mutable(name)?.fill(old + h).await?;
        let plus = scalar(&clumsy_tensor::no_grad(async { loss().await }).await?).await?;
        store.get_mutable(name)?.fill(old - h).await?;
        let minus = scalar(&clumsy_tensor::no_grad(async { loss().await }).await?).await?;
        store.get_mutable(name)?.fill(old).await?;
        let numerical = (plus - minus) / (2. * h);
        assert!(
            (actual - numerical).abs() < 2e-3 * numerical.abs().max(1.),
            "{op:?} {name}: {actual} != {numerical}"
        );
        println!("{op:?} {name} initial={old} gradient={actual} finite_difference={numerical}");
    }
    // Keep the random point for the independent gradient check. Convergence
    // from an arbitrary nonlinear start is not a derivative oracle; this fit
    // starts in the monotone region and still requires a 100x loss reduction.
    store.get_mutable("linear.weight")?.fill(0.25f32).await?;
    store.get_mutable("linear.bias")?.fill(0f32).await?;
    let mut optimizer = AdamW::new(
        store.parameters(),
        AdamWConfig {
            learning_rate: 0.03,
            weight_decay: 0.,
            ..Default::default()
        },
        vb.pp("optimizer"),
    )
    .await?;
    let initial = scalar(&loss().await?).await?;
    for _ in 0..180 {
        grads.reset();
        let value = loss().await?;
        grads.accumulate(&value, None).await?;
        drop(value);
        optimizer.step(&grads).await?;
    }
    let final_loss = scalar(&loss().await?).await?;
    assert!(
        final_loss.is_finite() && final_loss < initial * 0.01 + 1e-6,
        "{}: {initial} -> {final_loss}",
        core::any::type_name::<Op>()
    );
    assert_eq!(optimizer.step_count()?, 180);
    device.synchronize().await?;
    println!("UNARY_TRAINING {device:?} {op:?}: {initial} -> {final_loss}, 180 AdamW steps");
    Ok(())
}

async fn variants(device: &Device) -> Result<()> {
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        fit(Gelu::new(variant), device).await?;
    }
    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
        fit(Sigmoid::new(variant), device).await?;
    }
    for variant in [SiluVariant::Native, SiluVariant::Accurate] {
        fit(Silu::new(variant), device).await?;
    }
    for variant in [TanhVariant::Native, TanhVariant::Accurate] {
        fit(Tanh::new(variant), device).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn linear_adamw_training_uses_all_activation_variants() -> Result<()> {
    variants(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn reloaded_configured_activation_graph_keeps_its_gradients() -> Result<()> {
    let source = Tensor::from_slice(&[-2f64, -0.5, 0.5, 2.], &[4])?;
    replay(source, Device::Cpu).await
}
async fn replay(source: Tensor, device: Device) -> Result<()> {
    let forward = async |x: &Tensor| {
        x.apply(Gelu::new(GeluVariant::Quick))
            .await?
            .apply(Sigmoid::new(SigmoidVariant::Accurate))
            .await?
            .silu()
            .await?
            .tanh()
            .await
    };
    let captured = capture::with_capture(async {
        capture::input("input", &source)?;
        forward(&source).await
    })
    .await?;
    let json = captured.spec.to_json()?;
    let model = Model::from_json(
        &json,
        VarStore::new(),
        device.clone(),
        &ModuleRegistry::with_builtins()?,
        Rng::new(0),
    )
    .await?;
    let x = source.with_grad()?;
    let original = backward(&forward(&x).await?, None, BackwardMode::Detached).await?;
    let restored = backward(&model.forward_single(&x).await?[0], None, BackwardMode::Detached).await?;
    assert_eq!(
        to_le_bytes(
            &original
                .get(&x)
                .unwrap()
                .unwrap()
                .detach()
                .to_device(&Device::Cpu)
                .await?
        )
        .await?,
        to_le_bytes(
            &restored
                .get(&x)
                .unwrap()
                .unwrap()
                .detach()
                .to_device(&Device::Cpu)
                .await?
        )
        .await?
    );
    device.synchronize().await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native(device: Device) -> Result<()> {
    variants(&device).await?;
    replay(
        Tensor::from_slice_on(&[-2f32, -0.5, 0.5, 2.], &[4], &device).await?,
        device,
    )
    .await?;
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA unary backward and NN families"]
async fn cuda_unary_training() -> Result<()> {
    native(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP unary backward and NN families"]
async fn hip_unary_training() -> Result<()> {
    native(Device::hip(0)?).await
}
