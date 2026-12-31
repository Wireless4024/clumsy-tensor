//! Checkpoint bytes describe values; caller configuration selects construction and execution.
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::{
    SafeTensors,
    tensor::TensorView,
};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
};

struct Files(PathBuf);
impl Files {
    fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-portable-{}-{label}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn value(name: &str, metadata: Option<HashMap<String, String>>) -> Result<Vec<u8>> {
    Ok(safetensors::serialize(
        [(
            name,
            TensorView::new(safetensors::Dtype::F32, vec![1], &1f32.to_le_bytes())?,
        )],
        metadata,
    )?)
}

#[test]
fn saved_views_follow_the_inventory_not_the_reader() -> Result<()> {
    use serde_json::json;
    use std::rc::Rc;

    let entry = json!({"name":"w", "role":"parameter", "dtype":DType::F32, "shape":[1]});
    let state = json!({"format_version":1, "state":[entry], "aliases":{}, "metadata":{}});
    let spec = ModelSpec::new(ModuleSpec::new("test", 1, ())?, DType::F32);
    let model = json!({"model":spec, "state":[entry], "aliases":{"shared":"w"}});
    let bytes = value(
        "w",
        Some(HashMap::from([
            (STATE_METADATA_KEY.into(), state.to_string()),
            (MODEL_METADATA_KEY.into(), model.to_string()),
        ])),
    )?;
    let archive = SourceArchive::from_bytes(&bytes)?;
    let mut fork = archive.fork().into_owned();
    let saved = archive.saved_state()?;
    assert!(Rc::ptr_eq(&saved, &fork.saved_state()?));
    assert!(saved.aliases.is_empty());
    assert_eq!(&*fork.inspect_model()?.state_info("shared")?.name, "w");
    let extra = value("b", None)?;
    fork.adopt(SourceArchive::from_bytes(&extra)?.into_owned(), |name| {
        Some(name.clone())
    })?;
    assert!(fork.saved_state()?.state_info("b").is_ok());
    assert!(
        fork.inspect_model().is_err(),
        "the old model no longer covers all tensors"
    );
    assert!(Rc::ptr_eq(&saved, &archive.saved_state()?));
    assert_eq!(archive.stats().requested_bytes, 0);
    let dense = archive.into_dense_parameters()?;
    assert!(dense.saved_state().is_err());
    assert_eq!(dense.inspect_model()?.model, Some(spec));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn forks_share_only_the_ranges_of_common_shards() -> Result<()> {
    let base = value("w", None)?;
    let extra = value("b", None)?;
    let mut original = SourceArchive::from_bytes(&base)?;
    let common = original.range("w")?;
    let mut fork = original.fork();
    fork.adopt(SourceArchive::from_bytes(&extra)?, |name| Some(name.clone()))?;
    let appended = fork.range("b")?;
    let mut bytes = [0; 4];
    assert!(original.read_range(&appended, &mut bytes).await.is_err());
    original.adopt(SourceArchive::from_bytes(&extra)?, |name| Some(name.clone()))?;
    assert!(original.read_range(&appended, &mut bytes).await.is_err());
    assert_eq!(original.stats().requested_bytes, 0);
    fork.into_owned().read_range(&common, &mut bytes).await?;
    assert_eq!(bytes, 1f32.to_le_bytes());
    Ok(())
}

#[test]
fn native_schema_keys_enforce_their_own_wire_contracts() -> Result<()> {
    use serde_json::json;
    let entry = json!({"name":"w", "role":"parameter", "dtype":DType::F32, "shape":[1]});
    let spec = ModelSpec::new(ModuleSpec::new("test", 1, ())?, DType::F32);
    let state = json!({"format_version":1, "state":[entry], "aliases":{}, "metadata":{}});
    let model = json!({"model":spec, "state":[entry]});
    for (state, model) in [
        (model.to_string(), state.to_string()),
        (
            json!({"format_version":1, "state":[entry]}).to_string(),
            json!({"model":spec, "state":[entry], "metadata":null}).to_string(),
        ),
        (
            format!(r#"{{"format_version":1,{}"#, &state.to_string()[1..]),
            format!(r#"{{"state":[],{}"#, &model.to_string()[1..]),
        ),
    ] {
        let bytes = value(
            "w",
            Some(HashMap::from([
                (STATE_METADATA_KEY.into(), state),
                (MODEL_METADATA_KEY.into(), model),
            ])),
        )?;
        let archive = SourceArchive::from_bytes(&bytes)?;
        assert!(archive.saved_state().is_err());
        assert!(archive.inspect_model().is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn raw_inventory_needs_no_model_recipe() -> Result<()> {
    let f = Files::new("raw")?;
    let path = f.0.join("model.safetensors");
    let weight = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &Device::Cpu)
        .await?
        .transpose(0, 1)?;
    save_plain_safetensors(&path, [("weight", weight.clone())]).await?;
    assert!(
        save_plain_safetensors(&path, [("__metadata__", weight.clone())])
            .await
            .is_err()
    );
    assert!(
        save_plain_safetensors(&path, [("w", weight.clone()), ("w", weight)])
            .await
            .is_err()
    );
    let bytes = fs::read(&path)?;
    let file = SafeTensors::deserialize(&bytes)?;
    assert_eq!(
        file.tensor("weight")?.data(),
        [1f32, 3., 2., 4.].map(f32::to_le_bytes).as_flattened()
    );
    assert!(SourceArchive::from_bytes(&bytes)?.shards()[0].metadata.is_empty());
    let inventory = Model::inspect(&path).await?;
    assert_eq!(
        serde_json::to_value(&inventory)?["reads"],
        serde_json::json!({
            "header_bytes": inventory.shards[0].header_bytes, "index_bytes": 0,
            "requested_bytes": 0, "payload_bytes": 0
        })
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn opaque_metadata_is_local_to_each_shard() -> Result<()> {
    let f = Files::new("local-metadata")?;
    for (name, device) in [("a", "hip(99)"), ("b", "cpu")] {
        fs::write(
            f.0.join(format!("{name}.safetensors")),
            value(
                name,
                Some(HashMap::from([
                    ("producer".into(), name.into()),
                    ("clumsy.placement.v1".into(), device.into()),
                ])),
            )?,
        )?;
    }
    assert!(
        SourceArchive::open_files([f.0.join("a.safetensors"), f.0.join("b.safetensors")])
            .await
            .is_ok(),
        "shard-local annotations must not conflict"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn model_and_state_savers_do_not_embed_groups() -> Result<()> {
    let store = VarStore::new();
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 2,
            out_features: 2,
            bias: true,
            activation: Default::default(),
        })?
        .scoped("proj"),
        DType::F32,
    );
    let model = Model::build(spec, store, Device::Cpu, &registry, Rng::new(0)).await?;
    assert_eq!(model.store().residency_groups()?.len(), 1);
    for (bytes, key) in [
        (model.to_safetensors().await?, MODEL_METADATA_KEY),
        (model.store().to_safetensors().await?, STATE_METADATA_KEY),
    ] {
        let (_, header) = SafeTensors::read_metadata(&bytes)?;
        let schema: serde_json::Value = serde_json::from_str(&header.metadata().as_ref().unwrap()[key])?;
        assert!(
            schema.get("groups").is_none(),
            "checkpoint must not carry runtime grouping"
        );
    }
    Ok(())
}

fn plain_fixture(label: &str) -> Result<Files> {
    let f = Files::new(label)?;
    let w: [u8; 16] = [1f32, 2., 3., 4.]
        .map(f32::to_le_bytes)
        .as_flattened()
        .try_into()
        .unwrap();
    let b: [u8; 8] = [5f32, 6.].map(f32::to_le_bytes).as_flattened().try_into().unwrap();
    let metadata = |shard: &str| {
        Some(HashMap::from([
            ("producer".into(), shard.into()),
            ("clumsy.placement.v1".into(), "hip(99)".into()),
            (MODEL_METADATA_KEY.into(), "not a Clumsy recipe".into()),
        ]))
    };
    fs::write(
        f.0.join("weights.safetensors"),
        safetensors::serialize(
            [(
                "shared.weight",
                TensorView::new(safetensors::Dtype::F32, vec![2, 2], &w)?,
            )],
            metadata("weights"),
        )?,
    )?;
    fs::write(
        f.0.join("bias.safetensors"),
        safetensors::serialize(
            [
                ("proj.bias", TensorView::new(safetensors::Dtype::F32, vec![2], &b)?),
                (
                    "unused",
                    TensorView::new(safetensors::Dtype::F32, vec![1], &1f32.to_le_bytes())?,
                ),
            ],
            metadata("bias"),
        )?,
    )?;
    fs::write(
        f.0.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":28,"preferred_device":"hip(99)"},
            "weight_map":{"shared.weight":"weights.safetensors","proj.bias":"bias.safetensors","unused":"bias.safetensors"}
        }))?,
    )?;
    fs::write(
        f.0.join("placement.json"),
        b"invalid, unselected placement must never be parsed",
    )?;
    fs::write(
        f.0.join("config.json"),
        serde_json::to_vec(&LinearConfig {
            in_features: 2,
            out_features: 2,
            bias: true,
            activation: Default::default(),
        })?,
    )?;
    Ok(f)
}
async fn plain_run(f: &Files, device: Device) -> Result<()> {
    let config: LinearConfig = serde_json::from_slice(&fs::read(f.0.join("config.json"))?)?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(config)?
            .scoped("proj")
            .bind("weight", "shared.weight"),
        DType::F32,
    );
    let source = SourceArchive::open(&f.0).await?.into_owned();
    let report = source.inspect()?;
    assert!(report.model.is_none() && report.groups.is_none());
    assert_eq!(report.reads.payload_bytes, 0);
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::from_weights(spec, source, device.clone(), &registry).await?;
    let name = report.tensors.get_key_value("shared.weight").unwrap().0;
    let info = model
        .store()
        .info()
        .into_iter()
        .find(|info| info.name == *name)
        .unwrap();
    assert!(std::rc::Rc::ptr_eq(name, &info.name));
    let weight = model.store().get("shared.weight")?;
    assert!(std::ptr::eq(
        clumsy_tensor::capture::state_name(&weight).unwrap(),
        name.as_ref()
    ));
    assert_eq!(model.store().len(), 2);
    assert!(!model.store().contains("unused")?);
    assert!(weight.device().same_device(&device.as_ref()));
    let input = Tensor::from_slice_on(&[10f32, 20.], &[1, 2], &device).await?;
    assert_eq!(
        model.forward_single(&input).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [55., 116.]
    );
    let bytes = model.to_safetensors().await?;
    let reloaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(
        reloaded.forward_single(&input.to_device(&Device::Cpu).await?).await?[0].as_slice::<f32>()?,
        [55., 116.]
    );
    let report = report.with_groups(model.store().residency_groups()?)?;
    assert_eq!(report.group_bytes["proj"], 24);
    assert_eq!(&*report.ungrouped, &["unused".into()]);
    // Direct custom constructors use the identical strict source backend.
    let vb = VarBuilder::from_archive(SourceArchive::open(&f.0).await?, DType::F32, device.clone());
    let bindings = std::collections::BTreeMap::from([
        ("weight".into(), "shared.weight".into()),
        ("bias".into(), "proj.bias".into()),
    ]);
    let first = linear(2, 2, vb.pp("first").with_bindings(&bindings)?).await?;
    let second = linear(2, 2, vb.pp("second").with_bindings(&bindings)?).await?;
    assert!(first.weight().as_tensor()?.shares_storage(second.weight().as_tensor()?));
    assert_eq!(vb.residency_groups()?.len(), 2);
    assert_eq!(
        first
            .forward_single(&input)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [55., 116.]
    );
    assert!(!vb.allows_initialization());
    assert!(!vb.contains("missing")?);
    assert!(vb.get(&[2], "missing", Init::Zeros.into()).await.is_err());
    assert!(vb.get(&[3, 2], "shared.weight", Default::default()).await.is_err());
    assert!(
        vb.with_dtype(DType::F64)
            .get(&[2, 2], "shared.weight", Default::default())
            .await
            .is_err()
    );
    let store = VarBuilder::from_store(model.store().clone(), DType::F32, device.clone());
    assert!(store.get(&[2], "missing", Default::default()).await.is_err());
    println!(
        "PLAIN_WEIGHTS_PASS {device:?}: unchanged shards + caller config, output [55,116], shared identities, unused state absent, no placement lookup"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn plain_cpu_construction_needs_no_header_recipe_or_placement() -> Result<()> {
    let f = plain_fixture("cpu")?;
    let paths = [
        "weights.safetensors",
        "bias.safetensors",
        "model.safetensors.index.json",
        "placement.json",
    ];
    let before: Vec<_> = paths
        .iter()
        .map(|p| fs::read(f.0.join(p)))
        .collect::<std::io::Result<_>>()?;
    plain_run(&f, Device::Cpu).await?;
    for (p, bytes) in paths.iter().zip(before) {
        assert_eq!(fs::read(f.0.join(p))?, bytes);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn plain_tensor_loading_preserves_dtype_until_explicit_conversion() -> Result<()> {
    let f = Files::new("explicit-f32")?;
    let weight: Vec<u8> = [1f32, 2., 3., 4.]
        .into_iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let bias = [5f32, 6.].map(f32::to_le_bytes);
    let unsupported = [1f64, 2., 3., 4.].map(f64::to_le_bytes);
    fs::write(
        f.0.join("model.safetensors"),
        safetensors::serialize(
            [
                (
                    "shared.weight",
                    TensorView::new(safetensors::Dtype::BF16, vec![2, 2], &weight)?,
                ),
                (
                    "proj.bias",
                    TensorView::new(safetensors::Dtype::F32, vec![2], bias.as_flattened())?,
                ),
                (
                    "unsupported.weight",
                    TensorView::new(safetensors::Dtype::F64, vec![2, 2], unsupported.as_flattened())?,
                ),
            ],
            None,
        )?,
    )?;
    let strict = VarBuilder::from_archive(SourceArchive::open(&f.0).await?, DType::F32, Device::Cpu);
    assert!(strict.get(&[2, 2], "shared.weight", Default::default()).await.is_err());
    let mut source = SourceArchive::open(&f.0).await?;
    let stored = source.load_tensor("shared.weight", &Device::Cpu).await?;
    assert_eq!(stored.dtype(), DType::BF16);
    let weight = stored.to_dtype(DType::F32).await?;
    assert_eq!(weight.dtype(), DType::F32);
    assert_eq!(weight.as_slice::<f32>()?, [1., 2., 3., 4.]);
    assert_eq!(stored.dtype(), DType::BF16);
    let bias = source.load_tensor("proj.bias", &Device::Cpu).await?;
    assert_eq!(bias.dtype(), DType::F32);
    let input = Tensor::from_slice(&[10f32, 20.], &[1, 2])?;
    assert_eq!(
        input
            .matmul(&weight.permute(&[1, 0])?, None)
            .await?
            .add(&bias)
            .await?
            .as_slice::<f32>()?,
        [55., 116.]
    );
    assert!(source.load_tensor("missing", &Device::Cpu).await.is_err());
    let variables = VarBuilder::from_archive_with_cast(source.into_owned(), DType::BF16, DType::F32, Device::Cpu);
    assert!(
        variables
            .get(&[3, 2], "shared.weight", Default::default())
            .await
            .is_err()
    );
    assert!(
        variables
            .get(&[2, 2], "unsupported.weight", Default::default())
            .await
            .is_err()
    );
    assert!(variables.get(&[2], "missing", Init::Zeros.into()).await.is_err());
    let loaded = variables.get_existing("shared.weight").await?;
    assert_eq!(to_le_bytes(&loaded).await?, to_le_bytes(&weight).await?);
    let bindings = std::collections::BTreeMap::from([("weight".into(), "shared.weight".into())]);
    let linear = linear(2, 2, variables.pp("proj").with_bindings(&bindings)?).await?;
    assert!(linear.weight().as_tensor()?.shares_storage(&loaded));
    assert_eq!(linear.forward_single(&input).await?.as_slice::<f32>()?, [55., 116.]);
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and HIP with qualified NN images"]
async fn same_plain_checkpoint_runs_on_all_three_owners() -> Result<()> {
    let f = plain_fixture("native")?;
    let paths = [
        "weights.safetensors",
        "bias.safetensors",
        "model.safetensors.index.json",
        "placement.json",
    ];
    let before: Vec<_> = paths
        .iter()
        .map(|p| fs::read(f.0.join(p)))
        .collect::<std::io::Result<_>>()?;
    for device in [Device::Cpu, Device::cuda(0)?, Device::hip(0)?] {
        plain_run(&f, device).await?;
    }
    for (p, bytes) in paths.iter().zip(before) {
        assert_eq!(fs::read(f.0.join(p))?, bytes);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn state_checkpoints_reject_old_groups_and_ordinary_buffer_loading_stays_strict() -> Result<()> {
    let f = plain_fixture("state-legacy")?;
    let vb = VarBuilder::from_archive(SourceArchive::open(&f.0).await?, DType::F32, Device::Cpu);
    vb.clone()
        .with_group("runtime", async |group| {
            group.get_buffer(&[2], "proj.bias", Init::Zeros).await?;
            let mut buffer = group.get_buffer_mut(&[2], "proj.bias", Init::Zeros).await?;
            buffer.fill(7f32).await?;
            assert_eq!(group.get_existing("proj.bias").await?.as_slice::<f32>()?, [7., 7.]);
            group.get_existing("shared.weight").await?;
            Ok(())
        })
        .await?;
    assert_eq!(
        vb.residency_groups()?[0].members.as_ref(),
        ["shared.weight"].map(std::rc::Rc::from)
    );
    let store = VarStore::new();
    store.insert_parameter("p", TensorMut::from_slice(&[3f32], &[1])?)?;
    let bytes = store.to_safetensors().await?;
    let (_, header) = SafeTensors::read_metadata(&bytes)?;
    let mut metadata = header.metadata().clone().unwrap();
    let mut schema: serde_json::Value = serde_json::from_str(&metadata[STATE_METADATA_KEY])?;
    schema["groups"] = serde_json::json!({"compute":"hip(99)","members":["absent"]});
    metadata.insert(STATE_METADATA_KEY.into(), serde_json::to_string(&schema)?);
    let legacy = safetensors::serialize(SafeTensors::deserialize(&bytes)?.tensors(), Some(metadata))?;
    assert!(SourceArchive::from_bytes(&legacy)?.inspect_state().is_err());
    assert!(
        VarStore::from_safetensors(&legacy, Device::Cpu, LoadMode::Inference)
            .await
            .is_err()
    );
    let archive = SourceArchive::from_bytes(&bytes)?;
    let inventory = archive.inspect_state()?;
    assert_eq!(inventory.state.len(), 1);
    assert_eq!(inventory.state[0].name.as_ref(), "p");
    assert_eq!(inventory.state[0].dtype, DType::F32);
    assert!(inventory.groups.is_none() && inventory.model.is_none());
    assert_eq!(inventory.reads.payload_bytes, 0);
    let loaded = VarStore::from_archive(archive, Device::Cpu, LoadMode::Inference).await?;
    assert!(loaded.residency_groups()?.is_empty());
    assert_eq!(loaded.to_safetensors().await?, bytes);
    let grouped = VarBuilder::from_store(loaded.clone(), DType::F32, Device::Cpu);
    grouped
        .with_group("new-runtime-group", async |v| {
            v.get(&[1], "p", Default::default()).await?;
            Ok(())
        })
        .await?;
    loaded.get_mutable("p")?.fill(9f32).await?;
    assert!(loaded.restore_safetensors(&legacy).await.is_err());
    assert_eq!(loaded.get("p")?.as_slice::<f32>()?, [9.]);
    loaded.restore_safetensors(&bytes).await?;
    assert_eq!(loaded.get("p")?.as_slice::<f32>()?, [3.]);
    assert_eq!(loaded.residency_groups()?.len(), 1);
    Ok(())
}

struct PresenceChoice(bool);
impl ModuleImpl for PresenceChoice {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _: bool) -> Result<Tensor> {
        if self.0 {
            input.add_same_shape(input).await
        } else {
            Ok(input.clone())
        }
    }
}
impl SerializableModule for PresenceChoice {
    type Config = ();
    const KEY: &'static str = "test.plain-presence";
    fn config(&self) -> &Self::Config {
        &()
    }
    async fn load(_: (), _: &ModuleRegistry, vb: VarBuilder) -> Result<Self> {
        Ok(Self(vb.contains("unused")?))
    }
}
#[clumsy_compute_macros::test]
async fn presence_only_constructor_choices_survive_plain_model_export() -> Result<()> {
    let f = plain_fixture("presence")?;
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<PresenceChoice>()?;
    let spec = ModelSpec::new(ModuleSpec::typed::<PresenceChoice>(())?, DType::F32);
    let model = Model::from_weights(spec, SourceArchive::open(&f.0).await?, Device::Cpu, &registry).await?;
    assert_eq!(model.store().len(), 1);
    assert!(model.store().contains("unused")?);
    let input = Tensor::from_slice(&[3f32], &[1])?;
    assert_eq!(model.forward_single(&input).await?[0].as_slice::<f32>()?, [6.]);
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    assert_eq!(
        loaded.forward_single(&input).await?[0].as_slice::<f32>()?,
        [6.],
        "save/reload must retain presence-based constructor behavior"
    );
    Ok(())
}
