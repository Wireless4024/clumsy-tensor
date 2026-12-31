use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;

#[clumsy_compute_macros::test]
async fn matmul_order_binds_the_supplied_right_operand() -> Result<()> {
    let weight = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?.with_grad()?;
    let bias = Tensor::from_slice(&[1f64, -1., 0.], &[3])?;
    let layer = Linear::from_matmul(weight.clone(), Some(bias))?;
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?;
    let y = layer.forward_single(&x).await?;
    assert_eq!(y.as_slice::<f64>()?, [15., 18., 24.]);
    let gradients = clumsy_tensor::autograd::grad(&y.sum(.., false).await?, &[&weight]).await?;
    assert_eq!(gradients[0].as_slice::<f64>()?, [2., 2., 2., 3., 3., 3.]);
    assert!(Linear::from_matmul(weight, Some(x)).is_err());
    assert!(layer.spec().is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dense_bf16_bias_rounding_order() -> Result<()> {
    let store = VarStore::new();
    let x = BF16::from_f32(1.0078125);
    store.insert_parameter("weight", TensorMut::from_slice(&[x], &[1, 1])?)?;
    store.insert_parameter("bias", TensorMut::from_slice(&[BF16::from_f32(-1.015625)], &[1])?)?;
    let layer = linear_b(1, 1, true, VarBuilder::from_store(store, DType::BF16, Device::Cpu)).await?;
    let input = Tensor::from_slice(&[x], &[1, 1])?;
    // (1 + 2^-7)^2 loses its 2^-14 term if rounded before cancellation.
    let ordinary = layer.forward_single(&input).await?;
    let biased = layer.with_bf16_bias_before_rounding().forward_single(&input).await?;
    assert_eq!(ordinary.as_slice::<BF16>()?[0].to_f32(), 0.0);
    assert_eq!(biased.as_slice::<BF16>()?[0].to_f32(), 1.0 / 16384.0);
    Ok(())
}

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
async fn linear_activation_matches_explicit_projection_in_sequence_and_recipe() -> Result<()> {
    use clumsy_tensor::tuning::ProfileFamily;
    let config: LinearConfig = serde_json::from_str(r#"{"in_features":3,"out_features":2,"bias":true}"#)?;
    assert_eq!(config.activation, Activation::Linear);
    let x = Tensor::from_slice(&[0.125f32, -0.125, 0., 0., 0., 0.], &[1, 3, 2])?.permute(&[0, 2, 1])?;
    for bias in [false, true] {
        let (store, layer) = fixture(&Device::Cpu, bias).await?;
        let product = x.matmul(&store.get("proj.weight")?.transpose(0, 1)?, None).await?;
        let affine = if bias {
            product.add(&store.get("proj.bias")?).await?
        } else {
            product
        };
        let expected = affine.gelu_erf().await?;
        let layer = layer.with_activation(Activation::Gelu);
        let loaded = ModuleRegistry::with_builtins()?
            .load(
                &layer.spec()?.scoped("proj"),
                VarBuilder::from_existing(store, DType::F32, Device::Cpu),
            )
            .await?;
        let model = seq().add(layer);
        assert_eq!(model.len(), 1);
        let profile = tuning::ModelProfile::new();
        let actual = profile.context().scope(|| no_grad(model.forward_single(&x))).await?;
        // Check execution, not just equivalence: no separate bias or GELU pass.
        let report = profile.report();
        let mut calls = report.groups.iter().flat_map(|group| &group.families);
        let product = calls.next().unwrap();
        assert_eq!(product.family, ProfileFamily::Matmul);
        assert_eq!(product.counts.unenrolled, 1);
        assert!(calls.next().is_none());
        assert!(actual.layout().dims().eq([1, 2, 2]));
        assert_eq!(actual.as_slice::<f32>()?, expected.as_slice::<f32>()?);
        assert_eq!(
            loaded.forward_single(&x).await?[0].as_slice::<f32>()?,
            expected.as_slice::<f32>()?
        );
    }

    let vb = VarBuilder::from_store(VarStore::new(), DType::F64, Device::Cpu);
    let layer = linear(0, 2, vb).await?.with_activation(Activation::Sigmoid);
    let empty = Tensor::from_slice::<f64>(&[], &[0])?;
    assert_eq!(layer.forward_single(&empty).await?.as_slice::<f64>()?, [0.5, 0.5]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn linear_activation_preserves_gradients_capture_and_autocast() -> Result<()> {
    let (store, layer) = fixture(&Device::Cpu, true).await?;
    let activated = layer.clone().with_activation(Activation::Relu);
    let x = Tensor::from_slice(&[0f32; 3], &[3])?.with_grad()?;
    let y = activated.forward_single(&x).await?;
    assert_eq!(y.as_slice::<f32>()?, [0.5, 0.]);
    let gradients = backward(&y.sum(.., false).await?, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f32>()?, [7., 9., 11.]);

    let inputs = [Tensor::from_slice(&[0.113f32, -0.08, 0.], &[1, 3])?];
    let captured = activated.capture(&inputs).await?;
    let replay = Model::build(
        captured.spec,
        store,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        Rng::new(0),
    )
    .await?;
    let expected = layer.forward(&inputs).await?.relu().await?;
    assert_eq!(
        replay.forward(&inputs).await?[0].as_slice::<f32>()?,
        expected.as_slice::<f32>()?
    );
    let actual = amp::autocast_bf16(activated.forward(&inputs)).await?;
    let rounded = amp::autocast_bf16(layer.forward(&inputs)).await?;
    assert_eq!(actual.dtype(), DType::BF16);
    assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&rounded.relu().await?).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn constructor_reuses_canonical_parameters_and_native_checkpoints_restore_live_handles() -> Result<()> {
    let (store, layer) = fixture(&Device::Cpu, true).await?;
    let config = LinearConfig {
        in_features: 3,
        out_features: 2,
        bias: true,
        activation: Default::default(),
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
        error.mul_same_shape(&error).await?.sum(.., false).await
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
        let gradients = backward(&loss(&layer, &x, &target).await?, None, BackwardMode::Detached).await?;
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
            let direct = backward(&captured.output, None, BackwardMode::Detached).await?;
            let replay = Model::build(
                captured.spec,
                store,
                Device::Cpu,
                &ModuleRegistry::with_builtins()?,
                clumsy_nn::Rng::new(0),
            )
            .await?;
            let replayed = backward(
                &replay.forward(std::slice::from_ref(&x)).await?.remove(0),
                None,
                BackwardMode::Detached,
            )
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
        let gradients = backward(
            &layer.forward(std::slice::from_ref(&x)).await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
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
