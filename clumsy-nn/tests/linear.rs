use clumsy_nn::*;

async fn fixture(device: &Device, bias: bool) -> Result<(VarStore, Linear)> {
    let store = VarStore::new();
    store.insert_parameter(
        "proj.weight",
        TensorMut::from_slice_on(&[7f32, 9., 11., 8., 10., 12.], &[2, 3], device).await?,
    )?;
    if bias {
        store.insert_parameter(
            "proj.bias",
            TensorMut::from_slice_on(&[0.5f32, -1.], &[2], device).await?,
        )?;
    }
    let layer = linear_b(
        3,
        2,
        bias,
        VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("proj"),
    )
    .await?;
    Ok((store, layer))
}

async fn forward_shapes(device: &Device) -> Result<()> {
    for bias in [false, true] {
        let (_, layer) = fixture(device, bias).await?;
        let row = if bias {
            [58.5f32, 63., 139.5, 153.]
        } else {
            [58f32, 64., 139., 154.]
        };
        for (input_shape, output_shape) in [
            (&[2, 3][..], &[2, 2][..]),
            (&[1, 2, 3], &[1, 2, 2]),
            (&[1, 1, 1, 2, 3], &[1, 1, 1, 2, 2]),
        ] {
            let x = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], input_shape, device).await?;
            let y = layer.forward(&[x]).await?;
            assert!(y.layout().dims().eq(output_shape.iter().copied()));
            assert_eq!(y.to_device(&Device::Cpu).await?.as_slice::<f32>()?, row);
        }
        let x = Tensor::from_slice_on(&[1f32, 4., 2., 5., 3., 6.], &[3, 2], device)
            .await?
            .permute(&[1, 0])?;
        assert_eq!(
            layer
                .forward(&[x])
                .await?
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            row
        );
        let x = Tensor::from_slice_on(&[99f32, 1., 99., 2., 99., 3., 99.], &[7], device)
            .await?
            .view(clumsy_tensor::DynLayout::strided(&[3], &[2])?, 1)?;
        let y = layer.forward(&[x]).await?;
        assert!(y.layout().dims().eq([2]));
        assert_eq!(y.to_device(&Device::Cpu).await?.as_slice::<f32>()?, &row[..2]);
    }
    let store = VarStore::new();
    let layer = linear(0, 2, VarBuilder::from_store(store.clone(), DType::F32, device.clone())).await?;
    store.get_mutable("bias")?.fill(3f32).await?;
    for shape in [&[0][..], &[3, 0]] {
        let y = layer
            .forward(&[Tensor::from_slice_on::<f32>(&[], shape, device).await?])
            .await?;
        assert_eq!(
            y.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            vec![3.; if shape.len() == 1 { 2 } else { 6 }]
        );
    }
    let empty = linear_b(
        3,
        0,
        false,
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(
        empty
            .forward(&[Tensor::from_slice_on(&[1f32; 6], &[2, 3], device).await?])
            .await?
            .numel(),
        0
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn linear_accepts_vectors_batches_and_strided_features() -> Result<()> {
    forward_shapes(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn constructor_reuses_canonical_parameters_and_native_checkpoints_restore_live_handles() -> Result<()> {
    let (store, layer) = fixture(&Device::Cpu, true).await?;
    let config = LinearConfig {
        in_features: 3,
        out_features: 2,
        bias: true,
    };
    let builder = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).pp("proj");
    let again = linear(3, 2, builder.clone()).await?;
    assert!(again.weight().as_tensor()?.shares_storage(layer.weight().as_tensor()?));
    assert_eq!(store.len(), 2);
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Linear>(config.clone())?.scoped("proj"), DType::F32);
    let model = Model::build(spec, store.clone(), Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
    let bytes = model.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    let inputs = [Tensor::from_slice(&[1f32, 2., 3.], &[3])?];
    assert_eq!(loaded.forward(&inputs).await?[0].as_slice::<f32>()?, [58.5, 63.]);
    store.get_mutable("proj.weight")?.fill(0f32).await?;
    assert_eq!(layer.forward(&inputs).await?.as_slice::<f32>()?, [0.5, -1.]);
    model.restore_safetensors(&bytes).await?;
    assert_eq!(layer.forward(&inputs).await?.as_slice::<f32>()?, [58.5, 63.]);
    assert!(layer.weight().as_tensor()?.shares_storage(&store.get("proj.weight")?));
    let fresh = VarStore::new();
    let initialized = linear(
        3,
        2,
        VarBuilder::from_store(fresh.clone(), DType::F32, Device::Cpu).with_init(Init::Const(2f32.into())),
    )
    .await?;
    assert_eq!(initialized.weight().as_tensor()?.as_slice::<f32>()?, [2.; 6]);
    assert_eq!(initialized.bias().unwrap().as_tensor()?.as_slice::<f32>()?, [2.; 2]);
    assert!(
        linear(
            3,
            2,
            VarBuilder::from_existing(VarStore::new(), DType::F32, Device::Cpu)
        )
        .await
        .is_err()
    );
    // Binding a local parameter preserves canonical storage and adds no entry.
    let bound = registry
        .load(
            &ModuleSpec::typed::<Linear>(LinearConfig { bias: false, ..config })?.bind("weight", "proj.weight"),
            VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu),
        )
        .await?;
    assert_eq!(bound.forward(&inputs, false).await?[0].as_slice::<f32>()?, [58., 64.]);
    assert_eq!(store.len(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn layer_contract_rejects_invalid_features_and_parameter_shapes() -> Result<()> {
    let (_, layer) = fixture(&Device::Cpu, true).await?;
    for x in [
        Tensor::from_slice(&[1f32], &[])?,
        Tensor::from_slice(&[1f32; 4], &[2, 2])?,
    ] {
        assert!(layer.forward(&[x]).await.is_err());
    }
    assert!(layer.forward(&[Tensor::from_slice(&[1f64; 3], &[3])?]).await.is_err());
    for (name, dims) in [("weight", &[3, 2][..]), ("bias", &[1, 2][..])] {
        let store = VarStore::new();
        store.insert_parameter(name, TensorMut::full(1f32, dims, &Device::Cpu).await?)?;
        assert!(
            linear(3, 2, VarBuilder::from_store(store, DType::F32, Device::Cpu))
                .await
                .is_err()
        );
    }
    assert!(
        linear(3, 2, VarBuilder::from_store(VarStore::new(), DType::U32, Device::Cpu))
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn captured_linear_replays_registered_matmul_and_named_live_state() -> Result<()> {
    let (store, layer) = fixture(&Device::Cpu, true).await?;
    let inputs = [Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?];
    let captured = layer.capture(&inputs).await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert!(graph.nodes.iter().any(|n| n.module.kind == "clumsy.nn.matmul"));
    assert_eq!(graph.state.len(), 2);
    let replay = Model::build(
        captured.spec,
        store.clone(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        replay.forward(&inputs).await?[0].as_slice::<f32>()?,
        [58.5, 63., 139.5, 153.]
    );
    store.get_mutable("proj.bias")?.fill(2f32).await?;
    assert_eq!(
        replay.forward(&inputs).await?[0].as_slice::<f32>()?,
        [60., 66., 141., 156.]
    );
    let loaded = Model::from_safetensors(
        &replay.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    assert_eq!(
        loaded.forward(&inputs).await?[0].as_slice::<f32>()?,
        [60., 66., 141., 156.]
    );
    Ok(())
}

mod gradients {
    use super::*;

    async fn loss(layer: &Linear, x: &Tensor, target: &Tensor) -> Result<Tensor> {
        let error = layer
            .forward(std::slice::from_ref(x))
            .await?
            .sub_same_shape(target)
            .await?;
        error.mul_same_shape(&error).await?.sum_all().await
    }
    fn close(analytic: f64, numerical: f64) {
        assert!(
            (analytic - numerical).abs() < 1e-8 * (1. + analytic.abs()),
            "analytic={analytic}, finite difference={numerical}"
        );
    }
    #[clumsy_compute_macros::test]
    async fn input_weight_and_bias_gradients_match_finite_differences_across_batches() -> Result<()> {
        let store = VarStore::for_training()?;
        store.insert_parameter(
            "weight",
            TensorMut::from_slice(&[0.2f64, -0.4, 0.6, -0.3, 0.5, 0.7], &[2, 3])?,
        )?;
        store.insert_parameter("bias", TensorMut::from_slice(&[0.1f64, -0.2], &[2])?)?;
        let layer = linear(3, 2, VarBuilder::from_store(store.clone(), DType::F64, Device::Cpu)).await?;
        let xv = [0.1f64, -0.2, 0.3, 1.2, -0.8, 0.4, -0.3, 0.7, 1.1, 0.6, -0.1, 0.2];
        let x = Tensor::from_slice(&xv, &[2, 2, 3])?.with_grad()?;
        let target = Tensor::from_slice(&[0.4f64, -0.1, 0.9, 0.2, -0.3, 0.5, 0.1, 0.6], &[2, 2, 2])?;
        let gradients = loss(&layer, &x, &target).await?.backward().await?;
        let epsilon = 1e-6;
        for (name, parameter) in [
            ("weight", layer.weight().as_tensor()?),
            ("bias", layer.bias().unwrap().as_tensor()?),
        ] {
            let original = parameter.as_slice::<f64>()?.to_vec();
            let dims: Vec<_> = parameter.layout().dims().collect();
            let analytic = gradients.get(parameter).unwrap().unwrap().as_slice::<f64>()?.to_vec();
            for i in 0..original.len() {
                let mut perturbed = original.clone();
                perturbed[i] += epsilon;
                store.set(name, &Tensor::from_slice(&perturbed, &dims)?).await?;
                let plus = clumsy_tensor::no_grad(async { loss(&layer, &x, &target).await })
                    .await?
                    .as_slice::<f64>()?[0];
                perturbed[i] -= 2. * epsilon;
                store.set(name, &Tensor::from_slice(&perturbed, &dims)?).await?;
                let minus = clumsy_tensor::no_grad(async { loss(&layer, &x, &target).await })
                    .await?
                    .as_slice::<f64>()?[0];
                close(analytic[i], (plus - minus) / (2. * epsilon));
                store.set(name, &Tensor::from_slice(&original, &dims)?).await?;
            }
        }
        let analytic = gradients.get(&x).unwrap().unwrap().as_slice::<f64>()?.to_vec();
        for i in 0..xv.len() {
            let mut values = xv;
            values[i] += epsilon;
            let plus = clumsy_tensor::no_grad(async {
                loss(&layer, &Tensor::from_slice(&values, &[2, 2, 3])?, &target).await
            })
            .await?
            .as_slice::<f64>()?[0];
            values[i] -= 2. * epsilon;
            let minus = clumsy_tensor::no_grad(async {
                loss(&layer, &Tensor::from_slice(&values, &[2, 2, 3])?, &target).await
            })
            .await?
            .as_slice::<f64>()?[0];
            close(analytic[i], (plus - minus) / (2. * epsilon));
        }
        {
            let captured = layer.capture(std::slice::from_ref(&x)).await?;
            let direct = captured.output.backward().await?;
            let replay = Model::build(
                captured.spec,
                store,
                Device::Cpu,
                &ModuleRegistry::with_builtins()?,
                clumsy_nn::Rng::new(0),
            )
            .await?;
            let replayed = replay
                .forward(std::slice::from_ref(&x))
                .await?
                .remove(0)
                .backward()
                .await?;
            for parameter in [&x, layer.weight().as_tensor()?, layer.bias().unwrap().as_tensor()?] {
                assert_eq!(
                    direct.get(parameter).unwrap().unwrap().as_slice::<f64>()?,
                    replayed.get(parameter).unwrap().unwrap().as_slice::<f64>()?
                );
            }
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn frozen_linear_still_differentiates_a_strided_vector_input() -> Result<()> {
        let (_, layer) = fixture(&Device::Cpu, true).await?;
        let x = Tensor::from_slice(&[99f32, 1., 99., 2., 99., 3.], &[6])?
            .view(clumsy_tensor::DynLayout::strided(&[3], &[2])?, 1)?
            .with_grad()?;
        let gradients = layer.forward(std::slice::from_ref(&x)).await?.backward().await?;
        assert_eq!(gradients.len().unwrap(), 1);
        assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?, [15., 19., 23.]);
        Ok(())
    }
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_linear_forward_and_capture_use_real_device_kernels() -> Result<()> {
    let device = Device::cuda(0)?;
    forward_shapes(&device).await?;
    {
        let (store, layer) = fixture(&device, true).await?;
        let inputs = [Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &device).await?];
        let captured = layer.capture(&inputs).await?;
        let replay = Model::build(
            captured.spec,
            store,
            device.clone(),
            &ModuleRegistry::with_builtins()?,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        assert_eq!(
            replay.forward(&inputs).await?[0]
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [58.5, 63.]
        );
    }
    device.synchronize().await?;
    println!("CUDA_LINEAR_PASS vector=true batches=true strided=true bias=true capture=true");
    Ok(())
}
