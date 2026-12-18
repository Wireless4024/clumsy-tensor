//! Construction is identical for fresh and loaded state; mode travels through child calls.
use clumsy_compute::ops::UMul;
use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Config {
    initial_gain: f32,
}
struct Scale {
    gain: Tensor,
}
impl Scale {
    async fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gain: vb
                .get_with_hints(&[], "gain", Init::Const(cfg.initial_gain.into()))
                .await?,
        })
    }
}
#[module]
impl ModuleImpl for Scale {
    async fn forward_impl_t(&self, [xs]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        xs.mul(&self.gain)
            .await?
            .apply(UMul(if train { 2f32 } else { 1f32 }))
            .await
    }
}
struct Network {
    scale: Scale,
    config: Config,
}
impl Network {
    async fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            scale: Scale::new(cfg, vb.pp("model").pp("scale")).await?,
            config: *cfg,
        })
    }
}
#[module(outputs("prediction"))]
impl ModuleImpl for Network {
    async fn forward_impl_t(&self, [features]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        self.scale.forward_single_t(features, train).await
    }
}
impl SerializableModule for Network {
    type Config = Config;
    const KEY: &'static str = "test.builder.network";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(cfg: Config, _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        Self::new(&cfg, vb).await
    }
}

#[clumsy_compute_macros::test]
async fn primary_training_method_reaches_children_and_evaluation_is_only_a_convenience() -> Result<()> {
    let store = VarStore::new();
    let model = Network::new(
        &Config { initial_gain: 3. },
        VarBuilder::from_store(store, DType::F32, Device::Cpu),
    )
    .await?;
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    for train in [false, true, false, true] {
        let expected = if train { 12. } else { 6. };
        assert_eq!(
            model.forward_single_t(&inputs[0], train).await?.as_slice::<f32>()?,
            [expected]
        );
        assert_eq!(
            model.forward_impl_t(&inputs, train).await?.as_slice::<f32>()?,
            [expected]
        );
    }
    assert_eq!(model.forward_single(&inputs[0]).await?.as_slice::<f32>()?, [6.]);
    assert_eq!(model.forward_impl(&inputs).await?.as_slice::<f32>()?, [6.]);
    let erased = DynModule::new(model);
    assert_eq!(
        erased.forward_single_t(&inputs[0], true).await?[0].as_slice::<f32>()?,
        [12.]
    );
    assert_eq!(erased.forward_single(&inputs[0]).await?[0].as_slice::<f32>()?, [6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn handwritten_impl_only_needs_the_training_aware_method() -> Result<()> {
    struct Manual;
    impl ModuleImpl for Manual {
        type Parameters = [Tensor; 1];
        type Output = Tensor;
        fn parameter_names() -> &'static [&'static str] {
            &["xs"]
        }
        async fn forward_impl_t(&self, [xs]: &Self::Parameters, train: bool) -> Result<Tensor> {
            xs.apply(UMul(if train { 3f32 } else { 2f32 })).await
        }
    }
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    assert_eq!(Manual.forward_impl(&inputs).await?.as_slice::<f32>()?, [4.]);
    assert_eq!(Manual.forward_t(&inputs, true).await?.as_slice::<f32>()?, [6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn one_constructor_initializes_reuses_loads_and_restores_without_replacing_handles() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let model = Network::new(&Config { initial_gain: 3. }, vb.clone()).await?;
    let again = Network::new(&Config { initial_gain: 99. }, vb.clone()).await?;
    assert!(again.scale.gain.shares_storage(&model.scale.gain));
    assert_eq!(store.len(), 1);
    assert_eq!(store.get("model.scale.gain")?.as_slice::<f32>()?, [3.]);
    // An invalid initialization hint would fail on a miss. A hit must not run it.
    let gain = vb
        .pp("model.scale")
        .get_with_hints(&[], "gain", Init::Const(0f64.into()))
        .await?;
    assert!(gain.shares_storage(&model.scale.gain));
    assert!(
        vb.get_with_hints(&[], "missing", Init::Const(0f64.into()))
            .await
            .is_err()
    );
    let strict = VarBuilder::from_existing(store.clone(), DType::F32, Device::Cpu);
    assert!(
        Network::new(&Config { initial_gain: 99. }, strict)
            .await?
            .scale
            .gain
            .shares_storage(&gain)
    );
    assert!(
        Network::new(
            &Config { initial_gain: 3. },
            VarBuilder::from_existing(VarStore::new(), DType::F32, Device::Cpu)
        )
        .await
        .is_err()
    );
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Network>()?;
    let root = ModuleSpec::typed::<Network>(Config { initial_gain: 99. })?;
    let saved = Model::build(
        ModelSpec::new(root, DType::F32),
        store.clone(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let bytes = saved.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    assert_eq!(loaded.forward_single(&inputs[0]).await?[0].as_slice::<f32>()?, [6.]);
    assert_eq!(
        loaded.forward_single_t(&inputs[0], true).await?[0].as_slice::<f32>()?,
        [12.]
    );
    // Reconstruct the concrete type with the same constructor, using loaded state.
    let concrete = Network::new(
        &Config { initial_gain: 99. },
        VarBuilder::from_store(loaded.store().clone(), DType::F32, Device::Cpu),
    )
    .await?;
    assert!(
        concrete
            .scale
            .gain
            .shares_storage(&loaded.store().get("model.scale.gain")?)
    );
    store.get_mutable("model.scale.gain")?.fill(4f32).await?;
    assert_eq!(model.forward(&inputs).await?.as_slice::<f32>()?, [8.]);
    saved.restore_safetensors(&bytes).await?;
    assert_eq!(model.forward(&inputs).await?.as_slice::<f32>()?, [6.]);
    assert!(gain.shares_storage(&store.get("model.scale.gain")?));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn builder_names_are_discovered_without_a_store_field_or_store_lifetime() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let model = Network::new(&Config { initial_gain: 3. }, vb.clone()).await?;
    vb.get_with_hints(&[257], "unused", Init::Zeros).await?;
    store.alias("tied", "model.scale.gain")?;
    assert_eq!(
        clumsy_tensor::capture::state_name(&store.get("tied")?),
        Some("model.scale.gain")
    );
    drop(vb);
    drop(store);
    let inputs = [Tensor::from_slice(&[2f32], &[])?];
    let captured = model.capture(&inputs).await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.state.len(), 1);
    assert_eq!(graph.state[0].name, "model.scale.gain");
    assert_eq!(graph.output_names, ["prediction"]);
    assert_eq!(captured.output.as_slice::<f32>()?, [6.]);
    let later = VarStore::new();
    let later_model = Network::new(
        &Config { initial_gain: 4. },
        VarBuilder::from_store(later.clone(), DType::F32, Device::Cpu),
    )
    .await?;
    let replay = Model::build(
        captured.spec,
        later,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(replay.forward(&inputs).await?[0].as_slice::<f32>()?, [8.]);
    assert_eq!(later_model.forward(&inputs).await?.as_slice::<f32>()?, [8.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn readonly_builder_labels_values_but_computed_views_do_not_inherit_parameter_names() -> Result<()> {
    use std::collections::BTreeMap;
    let value = Tensor::from_slice(&[4f32], &[])?;
    let mut state = BTreeMap::new();
    let key = std::rc::Rc::<str>::from("model.scale.gain");
    state.insert(key.clone(), value.clone());
    let model = Network::new(
        &Config { initial_gain: 99. },
        VarBuilder::new(state, DType::F32, Device::Cpu),
    )
    .await?;
    assert!(model.scale.gain.shares_storage(&value));
    assert!(std::ptr::eq(
        clumsy_tensor::capture::state_name(&model.scale.gain).unwrap(),
        key.as_ref()
    ));
    assert!(clumsy_tensor::capture::state_name(&model.scale.gain.copy().await?).is_none());
    assert!(clumsy_tensor::capture::state_name(&model.scale.gain.reshape(&[1])?).is_none());
    assert_eq!(
        model
            .capture(&[Tensor::from_slice(&[2f32], &[])?])
            .await?
            .output
            .as_slice::<f32>()?,
        [8.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn different_stores_with_conflicting_names_are_not_silently_tied() -> Result<()> {
    let a = Network::new(
        &Config { initial_gain: 3. },
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    let b = Network::new(
        &Config { initial_gain: 4. },
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let result = capture::with_capture(async {
        capture::input("x", &x)?;
        let first = a.forward(std::slice::from_ref(&x)).await?;
        b.forward(std::slice::from_ref(&first)).await
    })
    .await;
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("conflicting names were accepted"),
    };
    assert!(format!("{error:#}").contains("same capture state name"));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn opaque_identity_outputs_do_not_replace_a_named_weights_provenance() -> Result<()> {
    struct Weight {
        gain: Tensor,
    }
    #[module]
    impl ModuleImpl for Weight {
        async fn forward_impl_t(&self, [_xs]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
            Ok(self.gain.clone())
        }
    }
    impl SerializableModule for Weight {
        type Config = builtin::Empty;
        const KEY: &'static str = "test.builder.weight";
        fn config(&self) -> &Self::Config {
            &builtin::Empty {}
        }
        async fn load(_: Self::Config, _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
            Ok(Self {
                gain: vb.get(&[], "gain").await?,
            })
        }
    }
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let gain = vb.get_with_hints(&[], "gain", Init::Const(3f32.into())).await?;
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Weight>()?;
    let spec = ModuleSpec::typed::<Weight>(builtin::Empty {})?;
    let module = registry.load(&spec, vb).await?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        let output = capture::opaque(&spec, &module, std::slice::from_ref(&x), false)
            .await?
            .remove(0);
        output.add(&x.mul(&gain).await?).await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.state.len(), 1);
    assert_eq!(graph.state[0].name, "gain");
    assert_eq!(graph.nodes[1].inputs[1], ValueRef::state("gain"));
    let loaded = Model::build(captured.spec, store, Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
    assert_eq!(loaded.forward(&[x]).await?[0].as_slice::<f32>()?, [9.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn builder_capture_keeps_canonical_training_identity() -> Result<()> {
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let model = Network::new(&Config { initial_gain: 3. }, vb).await?;
    let gain = store.get("model.scale.gain")?;
    let id = gain.id();
    let x = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let captured = model.capture(std::slice::from_ref(&x)).await?;
    let gradients = backward(&captured.output, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&gain).unwrap().unwrap().as_slice::<f32>()?, [2.]);
    assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?, [3.]);
    assert_eq!(model.scale.gain.id(), id);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_builder_and_nested_training_use_the_same_constructor_and_named_weights() -> Result<()> {
    let device = Device::cuda(0)?;
    let store = VarStore::new();
    let model = Network::new(
        &Config { initial_gain: 3. },
        VarBuilder::from_store(store.clone(), DType::F32, device.clone()),
    )
    .await?;
    let inputs = [Tensor::from_slice_on(&[2f32; 257], &[257], &device).await?];
    let captured = model.capture(&inputs).await?;
    assert_eq!(
        captured.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [6.; 257]
    );
    let training = model.forward_t(&inputs, true).await?;
    assert_eq!(training.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [12.; 257]);
    store.get_mutable("model.scale.gain")?.fill(4f32).await?;
    let replay = Model::build(
        captured.spec,
        store,
        device.clone(),
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let output = replay.forward(&inputs).await?.remove(0);
    assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [8.; 257]);
    device.synchronize().await?;
    println!("BUILDER_TRAINING_CUDA_PASS comparisons=771 nested_mode=true named_state=true");
    Ok(())
}
