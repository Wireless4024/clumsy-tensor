use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};

async fn fixture(device: &Device, bias: bool, activation: Activation) -> Result<Model> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    store.insert_parameter(
        "proj.weight",
        TensorMut::from_slice(&[7f32, 9., 11., 8., 10., 12.], &[2, 3])?,
    )?;
    if bias {
        store.insert_parameter("proj.bias", TensorMut::from_slice(&[0.5f32, -1.], &[2])?)?;
    }
    let root = ModuleSpec::typed::<Linear>(LinearConfig {
        in_features: 3,
        out_features: 2,
        bias,
        activation,
    })?
    .scoped("proj");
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
            targets: Box::new(["proj".into()]),
            rank: 2,
            alpha: 3.,
        },
        async |request| TensorMut::from_slice(&[1f32, -2., 0.5, -1., 0.25, 2.], request.shape),
    )
    .await?;
    model
        .store()
        .set(
            "proj.lora.b.weight",
            &Tensor::from_slice(&[0.5f32, -1., 2., 0.75], &[2, 2])?,
        )
        .await?;
    Model::from_safetensors(
        &model.to_safetensors().await?,
        device.clone(),
        LoadMode::Inference,
        &registry,
    )
    .await
}
async fn forward_shapes(device: &Device) -> Result<()> {
    // Independently expanded W + 1.5*B*A is
    // [[9.25,7.125,8.375],[9.875,4.28125,15.75]].
    for bias in [false, true] {
        let model = fixture(device, bias, Activation::Linear).await?;
        let expected = if bias {
            [49.125f32, 64.6875, 123.375, 154.40625]
        } else {
            [48.625, 65.6875, 122.875, 155.40625]
        };
        for (shape, out) in [
            (&[2, 3][..], &[2, 2][..]),
            (&[1, 2, 3], &[1, 2, 2]),
            (&[1, 1, 1, 2, 3], &[1, 1, 1, 2, 2]),
        ] {
            let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], shape, device).await?;
            let output = model.forward_single(&input).await?.remove(0);
            assert!(output.layout().dims().eq(out.iter().copied()));
            assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, expected);
            assert_eq!(
                model
                    .forward_single_t(&input, true)
                    .await?
                    .remove(0)
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<f32>()?,
                expected
            );
        }
        let input = Tensor::from_slice_on(&[1f32, 4., 2., 5., 3., 6.], &[3, 2], device)
            .await?
            .permute(&[1, 0])?;
        assert_eq!(
            model
                .forward_single(&input)
                .await?
                .remove(0)
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            expected
        );
        let input = Tensor::from_slice_on(&[99f32, 1., 99., 2., 99., 3.], &[6], device)
            .await?
            .view(clumsy_tensor::DynLayout::strided(&[3], &[2])?, 1)?;
        let output = model.forward_single(&input).await?.remove(0);
        assert!(output.layout().dims().eq([2]));
        assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, &expected[..2]);
        let empty = model
            .forward_single(&Tensor::from_slice_on::<f32>(&[], &[0, 3], device).await?)
            .await?
            .remove(0);
        assert!(empty.layout().dims().eq([0, 2]));
        assert_eq!(empty.numel(), 0);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn lora_matches_dense_update_for_vectors_batches_and_strides() -> Result<()> {
    forward_shapes(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn linear_activation_follows_the_adapter_residual() -> Result<()> {
    let model = fixture(&Device::Cpu, true, Activation::Relu).await?;
    // The base is [-6, -8]. Only the second column turns positive after LoRA.
    let x = Tensor::from_slice(&[1f32, -1.5, 0.], &[3])?;
    assert_eq!(model.forward_single(&x).await?[0].as_slice::<f32>()?, [0., 2.453125]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_input_rank_features_and_dtype_are_rejected() -> Result<()> {
    let model = fixture(&Device::Cpu, false, Activation::Linear).await?;
    for input in [
        Tensor::from_slice(&[1f32], &[])?,
        Tensor::from_slice(&[1f32; 4], &[2, 2])?,
    ] {
        assert!(model.forward_single(&input).await.is_err());
    }
    assert!(
        model
            .forward_single(&Tensor::from_slice(&[1f64; 3], &[3])?)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn frozen_base_keeps_input_derivatives_and_capture_replays_them() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?)?;
    store.insert_parameter("bias", TensorMut::from_slice(&[5f32, 6.], &[2])?)?;
    let root = ModuleSpec::typed::<Linear>(LinearConfig {
        in_features: 2,
        out_features: 2,
        bias: true,
        activation: Default::default(),
    })?;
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
            alpha: 3.,
        },
        async |request| TensorMut::from_slice(&[2f32, -1.], request.shape),
    )
    .await?;
    model
        .store()
        .set("lora.b.weight", &Tensor::from_slice(&[1f32, 2.], &[2, 1])?)
        .await?;
    let input = Tensor::from_slice(&[99f32, 2., 99., 1.], &[4])?
        .view(clumsy_tensor::DynLayout::strided(&[2], &[2])?, 1)?
        .with_grad()?;
    let check = async |output: Tensor, store: &VarStore| -> Result<()> {
        assert_eq!(output.as_slice::<f32>()?, [18., 34.]);
        let gradients = backward(&output, None, BackwardMode::Detached).await?;
        assert_eq!(gradients.len().unwrap(), 3);
        assert_eq!(gradients.get(&input).unwrap().unwrap().as_slice::<f32>()?, [22., -3.]);
        assert_eq!(
            gradients
                .get(&store.get("lora.a.weight")?)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?,
            [18., 9.]
        );
        assert_eq!(
            gradients
                .get(&store.get("lora.b.weight")?)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?,
            [9., 9.]
        );
        assert!(gradients.get(&store.get("weight")?).unwrap().is_none());
        assert!(gradients.get(&store.get("bias")?).unwrap().is_none());
        Ok(())
    };
    assert!(!model.store().get("weight")?.requires_grad());
    assert!(!model.store().get("bias")?.requires_grad());
    check(model.forward_single(&input).await?.remove(0), model.store()).await?;
    {
        let captured = capture::with_capture(async { model.forward_single(&input).await }).await?;
        assert!(captured.spec.lora.is_none());
        check(captured.output[0].clone(), model.store()).await?;
        let graph = Model::build(
            captured.spec,
            model.store().clone(),
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        let replay = Model::from_safetensors(
            &graph.to_safetensors().await?,
            Device::Cpu,
            LoadMode::Training,
            &registry,
        )
        .await?;
        check(replay.forward_single(&input).await?.remove(0), replay.store()).await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_lora_uses_existing_device_operations_and_capture() -> Result<()> {
    let device = Device::cuda(0)?;
    forward_shapes(&device).await?;
    {
        let model = fixture(&device, true, Activation::Linear).await?;
        let input = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &device).await?;
        let captured = capture::with_capture(async { model.forward_single(&input).await }).await?;
        let registry = ModuleRegistry::with_builtins()?;
        let graph = Model::build(
            captured.spec,
            model.store().clone(),
            device.clone(),
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        let replay = Model::from_safetensors(
            &graph.to_safetensors().await?,
            device.clone(),
            LoadMode::Inference,
            &registry,
        )
        .await?;
        assert_eq!(
            replay
                .forward_single(&input)
                .await?
                .remove(0)
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [49.125, 64.6875]
        );
    }
    device.synchronize().await?;
    println!("CUDA_LORA_PASS rank=2 scale=1.5 vectors=true batches=true strides=true capture=true");
    Ok(())
}
