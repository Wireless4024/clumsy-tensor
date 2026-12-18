use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use std::collections::BTreeMap;

#[clumsy_compute_macros::test]
async fn loaded_store_never_initializes_missing_linear_state_without_a_caller_flag() -> Result<()> {
    let source = VarStore::new();
    source.insert_parameter("weight", TensorMut::from_slice(&[1f32; 6], &[2, 3])?)?;
    let loaded = VarStore::from_safetensors(&source.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    let rng = Rng::new(19);
    let vb = VarBuilder::from_store(loaded.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
    assert!(!vb.allows_initialization());
    let layer = linear_b(
        3,
        2,
        false,
        vb.clone().with_init(Init::Normal {
            mean: f64::NAN,
            std: -1.,
        }),
    )
    .await?;
    assert!(layer.weight().as_tensor()?.shares_storage(&loaded.get("weight")?));
    assert!(
        linear(3, 2, vb.clone()).await.is_err(),
        "loading must not create a missing bias"
    );
    assert!(linear(3, 2, vb.clone().with_init(Init::Zeros)).await.is_err());
    assert!(
        linear_b(3, 2, false, vb.clone().pp("missing").with_init(Init::Zeros))
            .await
            .is_err()
    );
    assert!(vb.get_buffer_mut(&[2], "moment", Init::Zeros).await.is_err());
    let request = Request {
        name: "missing",
        shape: &[2],
        dtype: DType::F32,
        device: &Device::Cpu,
        role: Role::Parameter,
        policy: None,
    };
    assert!(
        loaded
            .get_or_init_with(&request, async || panic!("checkpoint source invoked initializer"))
            .await
            .is_err()
    );
    assert_eq!(loaded.len(), 1);
    assert_eq!(rng.position(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn factories_share_defaults_and_no_bias_uses_only_one_random_stream() -> Result<()> {
    let a = VarStore::new();
    let b = VarStore::new();
    let left_rng = Rng::new(31);
    let right_rng = Rng::new(31);
    let left = linear(
        3,
        2,
        VarBuilder::from_store(a.clone(), DType::F32, Device::Cpu).with_rng(left_rng.clone()),
    )
    .await?;
    let right = linear_b(
        3,
        2,
        true,
        VarBuilder::from_store(b, DType::F32, Device::Cpu).with_rng(right_rng.clone()),
    )
    .await?;
    assert_eq!(
        to_le_bytes(left.weight().as_tensor()?).await?,
        to_le_bytes(right.weight().as_tensor()?).await?
    );
    assert_eq!(
        to_le_bytes(left.bias().unwrap().as_tensor()?).await?,
        to_le_bytes(right.bias().unwrap().as_tensor()?).await?
    );
    assert_eq!((left_rng.position(), right_rng.position()), (2, 2));
    assert_eq!(a.named_parameter("bias")?.policy().decay, ParameterDecay::Disabled);
    let store = VarStore::new();
    let rng = Rng::new(31);
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
    let layer = linear_b(3, 2, false, vb.clone()).await?;
    assert!(layer.bias().is_none());
    assert_eq!(store.len(), 1);
    assert_eq!(rng.position(), 1);
    assert_eq!(
        to_le_bytes(left.weight().as_tensor()?).await?,
        to_le_bytes(layer.weight().as_tensor()?).await?
    );
    // An unused bias is not looked up or validated when the switch is false.
    store.insert_parameter("bias", TensorMut::from_slice(&[1f64], &[1])?)?;
    assert!(
        linear_b(3, 2, false, vb)
            .await?
            .weight()
            .as_tensor()?
            .shares_storage(layer.weight().as_tensor()?)
    );
    assert_eq!(rng.position(), 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn existing_view_does_not_change_the_original_stores_creation_policy() -> Result<()> {
    let store = VarStore::new();
    let rng = Rng::new(7);
    let existing = VarBuilder::from_existing(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
    assert!(linear(3, 2, existing.clone().with_init(Init::Zeros)).await.is_err());
    let layer = linear(
        3,
        2,
        VarBuilder::from_store(store, DType::F32, Device::Cpu).with_rng(rng.clone()),
    )
    .await?;
    let again = linear(3, 2, existing).await?;
    assert!(again.weight().as_tensor()?.shares_storage(layer.weight().as_tensor()?));
    assert_eq!(rng.position(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn direct_store_backend_uses_the_layers_initialization_hints() -> Result<()> {
    let store = VarStore::new();
    let rng = Rng::new(19);
    let vb = VarBuilder::new(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
    let layer = linear(3, 2, vb).await?;
    assert_eq!(store.len(), 2);
    assert_eq!(rng.position(), 2);
    assert!(
        layer
            .weight()
            .as_tensor()?
            .as_slice::<f32>()?
            .iter()
            .any(|&value| value != 0.)
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn lazy_parameter_creation_shares_rng_and_hits_ignore_initializer_hints() -> Result<()> {
    let rng = Rng::new(71);
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
    let init = Init::Normal { mean: 0., std: 1. };
    let a = vb.pp("first").get_with_hints(&[31], "weight", init).await?;
    assert_eq!(rng.position(), 1);
    store.alias("tied", "first.weight")?;
    let invalid = Init::Normal {
        mean: f64::NAN,
        std: -1.,
    };
    assert!(vb.get_with_hints(&[31], "tied", invalid).await?.shares_storage(&a));
    let bindings = BTreeMap::from([("weight".into(), "first.weight".into())]);
    assert!(
        vb.pp("other")
            .with_bindings(&bindings)?
            .get_with_hints(&[31], "weight", invalid)
            .await?
            .shares_storage(&a)
    );
    vb.get_with_hints(&[7], "constant", Init::Const(2f32.into())).await?;
    vb.get_with_hints(&[0, 5], "empty", init).await?;
    let existing = VarBuilder::from_existing(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
    existing.get_with_hints(&[31], "tied", invalid).await?;
    assert!(existing.get_with_hints(&[7], "missing", init).await.is_err());
    assert!(vb.get_with_hints(&[7], "bad", invalid).await.is_err());
    assert_eq!(rng.position(), 1);
    let b = vb
        .pp("next")
        .root()
        .with_device(Device::Cpu)
        .with_dtype(DType::F64)
        .get_with_hints(&[31], "weight64", init)
        .await?;
    let replay = Rng::new(71);
    assert_eq!(
        to_le_bytes(&a).await?,
        to_le_bytes(
            replay
                .normal(&[31], DType::F32, &Device::Cpu, 0., 1.)
                .await?
                .as_tensor()
        )
        .await?
    );
    assert_eq!(
        to_le_bytes(&b).await?,
        to_le_bytes(
            replay
                .normal(&[31], DType::F64, &Device::Cpu, 0., 1.)
                .await?
                .as_tensor()
        )
        .await?
    );
    assert_eq!(rng.position(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn layer_defaults_seed_replay_overrides_bias_policy_and_empty_fans() -> Result<()> {
    let store = VarStore::new();
    let rng = Rng::new(5);
    let layer = linear(
        64,
        128,
        VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone()),
    )
    .await?;
    let replay = linear(
        64,
        128,
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).with_rng(Rng::new(5)),
    )
    .await?;
    assert_eq!(
        to_le_bytes(layer.weight().as_tensor()?).await?,
        to_le_bytes(replay.weight().as_tensor()?).await?
    );
    assert_eq!(
        to_le_bytes(layer.bias().unwrap().as_tensor()?).await?,
        to_le_bytes(replay.bias().unwrap().as_tensor()?).await?
    );
    let values = layer.weight().as_tensor()?.as_slice::<f32>()?;
    assert!(values.iter().all(|x| x.is_finite()));
    assert!(
        layer
            .bias()
            .unwrap()
            .as_tensor()?
            .as_slice::<f32>()?
            .iter()
            .all(|&x| (-0.125..0.125).contains(&x))
    );
    assert!(values.iter().any(|&x| x < 0.) && values.iter().any(|&x| x > 0.));
    let variance = values.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / values.len() as f64;
    assert!((variance / (2. / 64.) - 1.).abs() < 0.05);
    assert_eq!(rng.position(), 2);
    assert_eq!(store.named_parameter("bias")?.policy().decay, ParameterDecay::Disabled);
    let override_store = VarStore::new();
    let override_vb = VarBuilder::from_store(override_store, DType::F32, Device::Cpu)
        .with_rng(rng.clone())
        .with_init(Init::Const(2f32.into()));
    let override_layer = linear(64, 128, override_vb.clone()).await?;
    assert!(
        override_layer
            .weight()
            .as_tensor()?
            .as_slice::<f32>()?
            .iter()
            .all(|&x| x == 2.)
    );
    assert!(
        override_layer
            .bias()
            .unwrap()
            .as_tensor()?
            .as_slice::<f32>()?
            .iter()
            .all(|&x| x == 2.)
    );
    assert_eq!(
        override_vb
            .get_buffer_mut(&[7], "moment", Init::Zeros)
            .await?
            .as_slice::<f32>()?,
        [0.; 7]
    );
    assert_eq!(rng.position(), 2);
    for (input, output) in [(0, 7), (7, 0)] {
        let empty = linear(
            input,
            output,
            VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).with_rng(rng.clone()),
        )
        .await?;
        assert_eq!(empty.weight().as_tensor()?.numel(), 0);
        assert!(
            empty
                .bias()
                .unwrap()
                .as_tensor()?
                .as_slice::<f32>()?
                .iter()
                .all(|&x| x == 0.)
        );
    }
    assert_eq!(rng.position(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn fan_initializers_support_spatial_shapes_bf16_and_serialized_recipes() -> Result<()> {
    let shape = [256, 64, 2, 2];
    for (init, expected_variance) in [
        (
            Init::KaimingUniform {
                fan: Fan::In,
                gain: 2f64.sqrt(),
            },
            2. / 256.,
        ),
        (
            Init::KaimingNormal {
                fan: Fan::Out,
                gain: 1.,
            },
            1. / 1024.,
        ),
        (Init::XavierUniform { gain: 1. }, 2. / 1280.),
        (Init::XavierNormal { gain: 1. }, 2. / 1280.),
    ] {
        assert_eq!(serde_json::from_str::<Init>(&serde_json::to_string(&init)?)?, init);
        let tensor = init.tensor(&shape, DType::F32, &Device::Cpu, &Rng::new(19)).await?;
        let values = tensor.as_slice::<f32>()?;
        let variance = values.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / values.len() as f64;
        assert!((variance / expected_variance - 1.).abs() < 0.03, "{init:?}: {variance}");
    }
    let rng = Rng::new(3);
    let tensor = Init::Normal { mean: 0., std: 1. }
        .tensor(&[97], DType::BF16, &Device::Cpu, &rng)
        .await?;
    assert_eq!(tensor.storage().num_bytes(), 194);
    assert!(!tensor.requires_grad());
    assert!(
        Init::KaimingNormal { fan: Fan::In, gain: 1. }
            .tensor(&[7], DType::F32, &Device::Cpu, &rng)
            .await
            .is_err()
    );
    for init in [
        Init::KaimingNormal {
            fan: Fan::In,
            gain: f64::from_bits(1),
        },
        Init::XavierNormal {
            gain: f64::from_bits(1),
        },
    ] {
        assert!(init.tensor(&[4, 4], DType::F64, &Device::Cpu, &rng).await.is_err());
    }
    assert_eq!(rng.position(), 1);
    Ok(())
}

struct ForcedInit {
    linear: Linear,
}
#[module]
impl ModuleImpl for ForcedInit {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _: bool) -> Result<Tensor> {
        self.linear.forward_single(input).await
    }
}
impl SerializableModule for ForcedInit {
    type Config = ();
    const KEY: &'static str = "test.forced.initialization";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        let linear = linear(3, 2, vb.with_init(Init::Normal { mean: 0., std: 1. })).await?;
        Ok(Self { linear })
    }
}

#[clumsy_compute_macros::test]
async fn model_build_threads_seed_and_checkpoint_load_cannot_be_relaxed_by_a_constructor() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<ForcedInit>()?;
    let spec = ModelSpec::new(ModuleSpec::typed::<ForcedInit>(())?, DType::F32);
    let rng = Rng::new(33);
    let model = Model::build(spec.clone(), VarStore::new(), Device::Cpu, &registry, rng.clone()).await?;
    let replay = Model::from_json(&spec.to_json()?, VarStore::new(), Device::Cpu, &registry, Rng::new(33)).await?;
    assert_eq!(
        to_le_bytes(&model.store().get("weight")?).await?,
        to_le_bytes(&replay.store().get("weight")?).await?
    );
    assert_eq!(rng.position(), 2);
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    assert_eq!(
        to_le_bytes(&model.store().get("weight")?).await?,
        to_le_bytes(&loaded.store().get("weight")?).await?
    );
    let manifest = serde_json::json!({ "model": spec, "state": [] });
    let metadata = std::collections::HashMap::from([(MODEL_METADATA_KEY.to_string(), manifest.to_string())]);
    let missing = safetensors::serialize(
        BTreeMap::<String, safetensors::tensor::TensorView<'_>>::new(),
        Some(metadata),
    )?;
    assert!(
        Model::from_safetensors(&missing, Device::Cpu, LoadMode::Inference, &registry)
            .await
            .is_err()
    );
    assert_eq!(rng.position(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn lora_uses_common_seeded_initializers_and_resume_does_not_call_them() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 4,
            out_features: 3,
            bias: true,
            activation: Default::default(),
        })?,
        DType::F32,
    );
    let dense = Model::build(spec, VarStore::new(), Device::Cpu, &registry, Rng::new(101)).await?;
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[4])?;
    let rng = Rng::new(29);
    // The Linear scope neither replaces checkpoint base weights nor the LoRA A recipe.
    with_linear_init(
        Init::Normal {
            mean: f64::NAN,
            std: -1.,
        },
        async {
            let adapted = Model::from_safetensors_with_lora(
                &dense.to_safetensors().await?,
                Device::Cpu,
                &registry,
                LoraConfig {
                    targets: vec![String::new()],
                    rank: 2,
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
            assert_eq!(
                to_le_bytes(&dense.forward_single(&input).await?[0]).await?,
                to_le_bytes(&adapted.forward_single(&input).await?[0]).await?
            );
            let resumed = Model::from_safetensors(
                &adapted.to_safetensors().await?,
                Device::Cpu,
                LoadMode::Training,
                &registry,
            )
            .await?;
            assert_eq!(rng.position(), 1);
            assert_eq!(
                to_le_bytes(&adapted.forward_single(&input).await?[0]).await?,
                to_le_bytes(&resumed.forward_single(&input).await?[0]).await?
            );
            assert_eq!(adapted.adapter_parameters()?.len(), 2);
            Ok(())
        },
    )
    .await
}
