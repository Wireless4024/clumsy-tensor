use clumsy_compute::ops::UAdd;
use clumsy_compute::ops::UPowi;
use clumsy_nn::builtin;
use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use serde::{
    Deserialize,
    Serialize,
};

fn node(name: &str, module: ModuleSpec, inputs: Vec<ValueRef>) -> GraphNode {
    GraphNode {
        name: name.into(),
        module,
        inputs,
    }
}
fn recipe() -> Result<ModelSpec> {
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec {
            dtype: Some(DType::F32),
            ..InputSpec::new("x")
        }],
        // Deliberately not topologically sorted; wiring, not list order, controls execution.
        nodes: vec![
            node(
                "result",
                builtin::Add::default().spec()?,
                vec![ValueRef::node("power"), ValueRef::input(0)],
            ),
            node(
                "scaled",
                builtin::Mul::default().spec()?,
                vec![ValueRef::input(0), ValueRef::state("gain")],
            ),
            node("shifted", builtin::uadd(0.5f32)?, vec![ValueRef::node("scaled")]),
            node("power", builtin::upowi(2)?, vec![ValueRef::node("shifted")]),
        ],
        outputs: vec![ValueRef::node("result")],
    };
    Ok(ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::F32))
}
async fn state(training: bool) -> Result<VarStore> {
    let store = if training {
        VarStore::for_training()?
    } else {
        VarStore::new()
    };
    store.insert_parameter("gain", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    store.alias("shared_gain", "gain")?;
    store.put_metadata("author", "clumsy-test")?;
    Ok(store)
}
#[clumsy_compute_macros::test]
async fn instance_specs_preserve_construction_configs_after_preparation() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let variables = VarBuilder::from_store(state(false).await?, DType::F32, Device::Cpu);
    let expected = recipe()?.root;
    let config: GraphConfig = serde_json::from_value(expected.config.clone())?;
    let graph = Graph::load(config.clone(), &registry, variables.clone()).await?;
    assert_eq!(
        graph.config(),
        &config,
        "topology preparation and output naming must not rewrite the config"
    );
    assert_eq!(graph.spec()?, expected);
    assert_eq!(
        graph.forward_single(&Tensor::from_slice(&[2f32], &[])?).await?[0].as_slice::<f32>()?,
        [44.25]
    );

    let wrapped = builtin::WithoutGrad::load(expected.clone(), &registry, variables.clone()).await?;
    assert_eq!(wrapped.config(), &expected);
    assert_eq!(wrapped.spec()?, ModuleSpec::typed::<builtin::WithoutGrad>(expected)?);

    let config = LinearConfig {
        in_features: 2,
        out_features: 3,
        bias: false,
        activation: Default::default(),
    };
    let linear = Linear::load(config.clone(), &registry, variables.pp("projection")).await?;
    assert_eq!(linear.config(), &config);
    assert_eq!(linear.spec()?, ModuleSpec::typed::<Linear>(config)?);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn json_and_safetensors_reconstruct_residual_graph_and_preserve_live_restore() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let store = state(false).await?;
    let gain = store.get("gain")?;
    let json = recipe()?.to_json()?;
    let model = Model::from_json(&json, store.clone(), Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    assert_eq!(
        model.forward(std::slice::from_ref(&x)).await?[0].as_slice::<f32>()?,
        [44.25]
    );
    let checkpoint = model.to_safetensors().await?;
    let (_, metadata) = safetensors::SafeTensors::read_metadata(&checkpoint)?;
    let embedded = metadata.metadata().as_ref().unwrap().get(MODEL_METADATA_KEY).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(embedded)?["model"],
        serde_json::from_str::<serde_json::Value>(&json)?
    );
    let loaded = Model::from_safetensors(&checkpoint, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert!(
        loaded
            .store()
            .get("gain")?
            .shares_storage(&loaded.store().get("shared_gain")?)
    );
    assert_eq!(loaded.store().parameters().len(), 1);
    assert_eq!(loaded.store().metadata()["author"].as_ref(), "clumsy-test");
    assert_eq!(
        loaded.forward(std::slice::from_ref(&x)).await?[0].as_slice::<f32>()?,
        [44.25]
    );
    store.get_mutable("gain")?.fill(4f32).await?;
    assert_eq!(gain.as_slice::<f32>()?, [4.]);
    assert_eq!(
        model.forward(std::slice::from_ref(&x)).await?[0].as_slice::<f32>()?,
        [74.25]
    );
    model.restore_safetensors(&checkpoint).await?;
    assert!(gain.shares_storage(&model.store().get("gain")?));
    assert_eq!(gain.as_slice::<f32>()?, [3.]);
    let old = model.forward(std::slice::from_ref(&x)).await?.remove(0);
    for n in [3, 17, 2, 0] {
        let input = Tensor::from_vec(vec![2f32; n], &[n])?;
        assert_eq!(
            model.forward(&[input]).await?[0].as_slice::<f32>()?.as_ref(),
            vec![44.25; n]
        );
    }
    assert_eq!(old.as_slice::<f32>()?, [44.25]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn loaded_graph_backward_matches_direct_operations_and_reuses_gradient_identity() -> Result<()> {
    use clumsy_tensor::GradStore;
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::build(
        recipe()?,
        state(true).await?,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let gain = model.store().get("gain")?;
    let id = gain.id();
    let x = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let direct = x
        .mul(&gain)
        .await?
        .apply(UAdd(0.5f32))
        .await?
        .apply(UPowi(2))
        .await?
        .add(&x)
        .await?;
    let direct_grad = backward(&direct, None, BackwardMode::Detached).await?;
    let mut gradients = GradStore::new();
    let mut address = None;
    for _ in 0..4 {
        gradients.reset();
        let y = model.forward_t(std::slice::from_ref(&x), true).await?.remove(0);
        assert_eq!(y.as_slice::<f32>()?, [44.25]);
        gradients.accumulate(&y, None).await?;
        for (input, want) in [(&x, 40.), (&gain, 26.)] {
            assert_eq!(gradients.get(input).unwrap().unwrap().as_slice::<f32>()?, [want]);
            assert_eq!(
                gradients.get(input).unwrap().unwrap().as_slice::<f32>()?.as_ref(),
                direct_grad.get(input).unwrap().unwrap().as_slice::<f32>()?.as_ref()
            );
        }
        let current = gradients.get(&gain).unwrap().unwrap().as_slice::<f32>()?.as_ptr();
        if let Some(previous) = address {
            assert_eq!(previous, current);
        }
        address = Some(current);
    }
    let bytes = model.to_safetensors().await?;
    model.store().get_mutable("gain")?.fill(4f32).await?;
    model.restore_safetensors(&bytes).await?;
    assert_eq!(model.store().get("gain")?.id(), id);
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Training, &registry).await?;
    let y = loaded.forward_t(std::slice::from_ref(&x), true).await?.remove(0);
    let gradients = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(
        gradients
            .get(&loaded.store().get("gain")?)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [26.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn two_parameter_names_accumulate_into_one_canonical_leaf() -> Result<()> {
    let store = state(true).await?;
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x")],
        nodes: vec![
            node(
                "a",
                builtin::Mul::default().spec()?,
                vec![ValueRef::input(0), ValueRef::state("gain")],
            ),
            node(
                "b",
                builtin::Mul::default().spec()?,
                vec![ValueRef::input(0), ValueRef::state("shared_gain")],
            ),
            node(
                "sum",
                builtin::Add::default().spec()?,
                vec![ValueRef::node("a"), ValueRef::node("b")],
            ),
        ],
        outputs: vec![ValueRef::node("sum")],
    };
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::F32),
        store,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Training,
        &registry,
    )
    .await?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let y = loaded.forward(&[x]).await?.remove(0);
    let gradients = backward(&y, None, BackwardMode::Detached).await?;
    let gain = loaded.store().get("gain")?;
    assert_eq!(y.as_slice::<f32>()?, [12.]);
    assert_eq!(gradients.len().unwrap(), 1);
    assert_eq!(gradients.get(&gain).unwrap().unwrap().as_slice::<f32>()?, [4.]);
    assert_eq!(gain.id(), loaded.store().get("shared_gain")?.id());
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PairConfig {
    shift: f32,
}
struct Pair(PairConfig);
impl Module for Pair {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::new(3, 2)
    }
    async fn forward_into(&self, x: &[Tensor], out: &mut Vec<Tensor>, train: bool) -> Result<()> {
        out.push(
            x[0].add(&x[1])
                .await?
                .add(&x[2])
                .await?
                .apply(UAdd(if train { self.0.shift } else { 0. }))
                .await?,
        );
        out.push(x[0].sub(&x[2]).await?);
        Ok(())
    }
}
impl SerializableModule for Pair {
    type Config = PairConfig;
    const KEY: &'static str = "test.pair";
    fn config(&self) -> &Self::Config {
        &self.0
    }
    async fn load(config: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self(config))
    }
}
#[clumsy_compute_macros::test]
async fn custom_three_input_multiple_output_and_nested_modules_roundtrip() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Pair>()?;
    let inner = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("a"), InputSpec::new("b")],
        nodes: vec![node(
            "pair",
            ModuleSpec::typed::<Pair>(PairConfig { shift: 10. })?,
            vec![ValueRef::input(0), ValueRef::input(1), ValueRef::input(0)],
        )],
        outputs: vec![
            ValueRef::Node {
                name: "pair".into(),
                output: 1,
            },
            ValueRef::node("pair"),
        ],
    };
    let outer = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x"), InputSpec::new("y")],
        nodes: vec![node(
            "nested",
            ModuleSpec::typed::<Graph>(inner)?,
            vec![ValueRef::input(0), ValueRef::input(1)],
        )],
        outputs: vec![
            ValueRef::Node {
                name: "nested".into(),
                output: 1,
            },
            ValueRef::node("nested"),
        ],
    };
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(outer)?, DType::F32),
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let y = Tensor::from_slice(&[3f32], &[])?;
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    let out = loaded.forward_t(&[x, y], true).await?;
    assert_eq!(out[0].as_slice::<f32>()?, [17.]);
    assert_eq!(out[1].as_slice::<f32>()?, [0.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sequential_connections_do_not_feed_every_node_the_original_input() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let config = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x")],
        nodes: vec![
            node("mul", builtin::umul(3f64)?, vec![ValueRef::input(0)]),
            node("add", builtin::uadd(1f64)?, vec![ValueRef::node("mul")]),
        ],
        outputs: vec![ValueRef::node("add")],
    };
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(config)?, DType::F64),
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        model.forward(&[Tensor::from_slice(&[2f64], &[])?]).await?[0].as_slice::<f64>()?,
        [7.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn malformed_graphs_keys_versions_and_ports_fail_explicitly() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    assert!(registry.register::<builtin::Add>().is_err());
    let base = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![InputSpec::new("x")],
        nodes: vec![node("a", builtin::Identity.spec()?, vec![ValueRef::input(0)])],
        outputs: vec![ValueRef::node("a")],
    };
    let rejected = async |config: GraphConfig| {
        Model::build(
            ModelSpec::new(ModuleSpec::typed::<Graph>(config).unwrap(), DType::F32),
            VarStore::new(),
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await
        .is_err()
    };
    let mut c = base.clone();
    c.nodes[0].inputs = vec![ValueRef::node("a")];
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes.push(c.nodes[0].clone());
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes[0].inputs = vec![ValueRef::node("missing")];
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes[0].inputs = vec![ValueRef::input(1)];
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes[0].inputs.clear();
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.outputs = vec![ValueRef::Node {
        name: "a".into(),
        output: 1,
    }];
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes[0].module.version = 999;
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes[0].module.kind = "arbitrary.unknown".into();
    assert!(rejected(c).await);
    let mut c = base.clone();
    c.nodes[0].module.config = serde_json::json!({"unrecognized":true});
    assert!(rejected(c).await);
    let mut c = base;
    c.outputs = vec![ValueRef::state("absent")];
    assert!(rejected(c).await);
    let mut spec = recipe()?;
    spec.format_version = 3;
    assert!(ModelSpec::from_json(&spec.to_json()?).is_err());
    spec.format_version = 1;
    assert!(ModelSpec::from_json(&spec.to_json()?).is_err());
    Ok(())
}
