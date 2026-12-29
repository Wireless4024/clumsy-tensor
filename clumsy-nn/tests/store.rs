use clumsy_nn::*;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::Cell,
    collections::BTreeMap,
};

#[clumsy_compute_macros::test]
async fn lookup_initializes_once_and_validates_shape_dtype_role_without_copy() -> Result<()> {
    let store = VarStore::new();
    let calls = Cell::new(0);
    let cpu = Device::Cpu;
    let request = Request {
        name: "layer.weight",
        shape: &[18],
        dtype: DType::F32,
        device: &cpu,
        role: Role::Parameter,
        policy: None,
    };
    let init = async || {
        calls.set(calls.get() + 1);
        TensorMut::full(2f32, &[18], &cpu).await
    };
    let a = store.get_or_init_with(&request, init).await?;
    let b = store.get_or_init_with(&request, init).await?;
    assert_eq!(calls.get(), 1);
    assert!(a.shares_storage(&b));
    store.get_mutable("layer.weight")?.fill(3f32).await?;
    assert_eq!(a.as_slice::<f32>()?, [3.; 18]);
    let rng = Rng::new(0);
    let init = Initialization {
        recipe: Init::Zeros,
        rng: &rng,
    };
    assert!(
        store
            .get_or_init(
                &Request {
                    shape: &[9],
                    policy: request.policy.clone(),
                    ..request
                },
                init
            )
            .await
            .is_err()
    );
    assert!(
        store
            .get_or_init(
                &Request {
                    dtype: DType::F64,
                    policy: request.policy.clone(),
                    ..request
                },
                init
            )
            .await
            .is_err()
    );
    assert!(
        store
            .get_or_init(
                &Request {
                    role: Role::Buffer,
                    ..request
                },
                init
            )
            .await
            .is_err()
    );
    assert_eq!(store.len(), 1);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn initializer_runs_without_registry_borrow_and_conflicts_do_not_replace_state() -> Result<()> {
    let store = VarStore::new();
    let cpu = Device::Cpu;
    let request = Request {
        name: "x",
        shape: &[],
        dtype: DType::F32,
        device: &cpu,
        role: Role::Parameter,
        policy: None,
    };
    let error = store
        .get_or_init_with(&request, async || {
            assert!(!store.contains("x")?);
            store.insert_parameter("x", TensorMut::full(7f32, &[], &cpu).await?)?;
            TensorMut::full(9f32, &[], &cpu).await
        })
        .await;
    assert!(error.is_err());
    assert_eq!(store.get("x")?.as_slice::<f32>()?, [7.]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn external_backend_sees_only_valid_requests_and_no_read_only_recipes() -> Result<()> {
    use std::rc::Rc;

    struct Source(Rc<Cell<usize>>);
    impl BackendInfo for Source {
        fn weight_bindings(&self) -> Rc<StateAliases> {
            Rc::new(StateAliases::from([("w".into(), "saved".into())]))
        }
        fn contains(&self, name: &str) -> Result<bool> {
            self.0.set(self.0.get() + 1);
            Ok(name == "saved")
        }
    }
    impl Backend for Source {
        async fn get(&self, request: &Request<'_>, init: Option<Initialization<'_>>) -> Result<Tensor> {
            assert!(init.is_none());
            self.get_existing(request.name).await
        }
        async fn get_existing(&self, name: &str) -> Result<Tensor> {
            assert_eq!(name, "saved");
            Tensor::from_slice(&[7f32], &[1])
        }
    }

    let queries = Rc::new(Cell::new(0));
    let vb = VarBuilder::new(Source(queries.clone()), DType::F32, Device::Cpu);
    let options = WeightOptions::Parameter {
        init: Init::Zeros,
        policy: Some(ParameterPolicy {
            geometry: ParameterGeometry::DenseMatrix,
            ..Default::default()
        }),
    };
    assert!(vb.get(&[1], "w", options).await.is_err());
    assert_eq!(queries.get(), 0);
    let w = vb.get_weight(&[1], "w", Init::Zeros.into()).await?;
    assert_eq!(queries.get(), 1);
    assert_eq!(w.as_tensor()?.as_slice::<f32>()?, [7.]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn builder_prefixes_bindings_and_readonly_backend_have_one_effective_dtype() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let a = vb.pp("a").get(&[2], "weight", Init::Const(2f32.into()).into()).await?;
    let b = vb.pp("b").get(&[2], "weight", Init::Const(3f32.into()).into()).await?;
    assert!(!a.shares_storage(&b));
    assert!(
        vb.root()
            .get(&[2], "a.weight", Default::default())
            .await?
            .shares_storage(&a)
    );
    let mut bindings = BTreeMap::new();
    bindings.insert("weight".into(), "a.weight".into());
    assert!(
        vb.pp("other")
            .with_bindings(&bindings)?
            .get(&[2], "weight", Default::default())
            .await?
            .shares_storage(&a)
    );
    assert!(
        vb.with_dtype(DType::F64)
            .get(&[2], "a.weight", Default::default())
            .await
            .is_err()
    );
    let mut readonly = BTreeMap::new();
    readonly.insert("weight".into(), a.clone());
    let read = VarBuilder::new(readonly, DType::F32, Device::Cpu);
    assert!(read.get(&[2], "weight", Default::default()).await?.shares_storage(&a));
    assert!(read.get(&[2], "missing", Init::Zeros.into()).await.is_err());
    assert!(
        read.with_dtype(DType::F64)
            .get(&[2], "weight", Default::default())
            .await
            .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn aliases_are_canonical_and_buffers_do_not_become_parameters() -> Result<()> {
    let store = VarStore::new();
    let value = TensorMut::full(1u32, &[3], &Device::Cpu).await?;
    store.insert_parameter("p", value.clone())?;
    assert!(store.insert_parameter("duplicate", value).is_err());
    assert!(store.insert_constant("hidden_alias", store.get("p")?).is_err());
    store.alias("tied", "p")?;
    let nested = std::rc::Rc::<str>::from("nested");
    store.alias(nested.clone(), "tied")?;
    let aliases = store.aliases();
    let (key, target) = aliases.get_key_value("nested").unwrap();
    assert!(std::rc::Rc::ptr_eq(&nested, key));
    assert_eq!(target.as_ref(), "p");
    assert_eq!(store.parameters().len(), 1);
    assert!(store.alias("p", "tied").is_err());
    assert!(store.alias("bad", "unknown").is_err());
    store.insert_buffer("state", TensorMut::full(2u32, &[3], &Device::Cpu).await?)?;
    store.insert_constant("constant", Tensor::from_slice(&[5u32], &[])?)?;
    assert!(store.get_mutable("constant").is_err());
    assert_eq!(store.parameters().len(), 1);
    assert!(store.get("p")?.shares_storage(&store.get("nested")?));
    Ok(())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct GainConfig {
    initial: f32,
}
struct Gain {
    gain: Tensor,
    config: GainConfig,
}
impl Module for Gain {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::new(1, 1)
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, _: bool) -> Result<()> {
        outputs.push(inputs[0].mul(&self.gain).await?);
        Ok(())
    }
}
impl SerializableModule for Gain {
    type Config = GainConfig;
    const KEY: &'static str = "test.gain";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: GainConfig, _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gain: vb.get(&[], "weight", Init::Const(config.initial.into()).into()).await?,
            config,
        })
    }
}
#[clumsy_compute_macros::test]
async fn typed_native_factory_uses_builder_and_checkpoint_load_is_strict() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Gain>()?;
    let store = VarStore::new();
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Gain>(GainConfig { initial: 3. })?.scoped("native"),
        DType::F32,
    );
    let model = Model::build(
        spec.clone(),
        store.clone(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert!(store.contains("native.weight")?);
    let x = Tensor::from_slice(&[2f32], &[])?;
    assert_eq!(
        model.forward(std::slice::from_ref(&x)).await?[0].as_slice::<f32>()?,
        [6.]
    );
    let bytes = model.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.forward(&[x]).await?[0].as_slice::<f32>()?, [6.]);
    let strict = VarBuilder::from_existing(VarStore::new(), DType::F32, Device::Cpu);
    assert!(registry.load(&spec.root, strict).await.is_err());
    let (_, metadata) = safetensors::SafeTensors::read_metadata(&bytes)?;
    let mut manifest: serde_json::Value =
        serde_json::from_str(&metadata.metadata().as_ref().unwrap()[MODEL_METADATA_KEY])?;
    manifest["state"] = serde_json::json!([]);
    let missing = safetensors::serialize(
        Vec::<(&str, safetensors::tensor::TensorView<'_>)>::new(),
        Some(
            [(MODEL_METADATA_KEY.to_string(), serde_json::to_string(&manifest)?)]
                .into_iter()
                .collect(),
        ),
    )?;
    assert!(
        Model::from_safetensors(&missing, Device::Cpu, LoadMode::Inference, &registry)
            .await
            .is_err(),
        "a valid container with an absent native weight must not initialize a replacement"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn module_bindings_reuse_canonical_parameters_across_native_scopes() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Gain>()?;
    let store = VarStore::new();
    store.insert_parameter("shared", TensorMut::full(4f32, &[], &Device::Cpu).await?)?;
    let root = ModuleSpec::typed::<Gain>(GainConfig { initial: 99. })?
        .scoped("native")
        .bind("weight", "shared");
    let model = Model::build(
        ModelSpec::new(root, DType::F32),
        store.clone(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(store.len(), 1);
    assert!(!store.contains("native.weight")?);
    let bytes = model.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(
        loaded.forward(&[Tensor::from_slice(&[2f32], &[])?]).await?[0].as_slice::<f32>()?,
        [8.]
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn training_parameter_identity_is_stable_but_inference_with_autograd_stays_untracked() -> Result<()> {
    let train = VarStore::for_training()?;
    let vb = VarBuilder::from_store(train.clone(), DType::F64, Device::Cpu);
    let a = vb.get(&[3], "weight", Default::default()).await?;
    let b = vb.get(&[3], "weight", Default::default()).await?;
    assert!(a.requires_grad());
    assert_eq!(a.id(), b.id());
    train.alias("tied", "weight")?;
    assert_eq!(a.id(), train.get("tied")?.id());
    let inference = VarStore::new();
    let vb = VarBuilder::from_store(inference, DType::F32, Device::Cpu);
    assert!(!vb.get(&[3], "weight", Default::default()).await?.requires_grad());
    assert!(
        train
            .insert_parameter("integer", TensorMut::full(1u32, &[], &Device::Cpu).await?)
            .is_err()
    );
    Ok(())
}
