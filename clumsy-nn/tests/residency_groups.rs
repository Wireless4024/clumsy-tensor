//! Ordinary downstream constructors, not catalogue-specific group registration.
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use std::collections::BTreeMap;

struct Mlp {
    first: Linear,
    second: Linear,
    width: usize,
}
impl Mlp {
    async fn new(width: usize, variables: VarBuilder) -> Result<Self> {
        variables
            .with_group("mlp", async |vb| {
                Ok(Self {
                    first: linear(width, width, vb.pp("in")).await?,
                    second: linear(width, width, vb.pp("out")).await?,
                    width,
                })
            })
            .await
    }
}
impl ModuleImpl for Mlp {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _: bool) -> Result<Tensor> {
        self.second
            .forward_single(&self.first.forward_single(input).await?)
            .await
    }
}
impl SerializableModule for Mlp {
    type Config = usize;
    const KEY: &'static str = "test.grouped-mlp";
    fn config(&self) -> &Self::Config {
        &self.width
    }
    async fn load(width: usize, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        Self::new(width, variables).await
    }
}
fn registry() -> Result<ModuleRegistry> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Mlp>()?;
    Ok(registry)
}

#[clumsy_compute_macros::test]
async fn linear_parent_mlp_and_independent_experts_share_canonical_dependencies() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).pp("model");
    let _projection = linear(2, 2, vb.pp("projection")).await?;
    let _mlp = Mlp::new(2, vb.pp("mlp")).await?;
    let first = Mlp::new(2, vb.pp("experts.0")).await?;
    store.alias("shared.weight", "model.experts.0.in.weight")?;
    let bindings = BTreeMap::from([("in.weight".into(), "shared.weight".into())]);
    let second = Mlp::new(2, vb.pp("experts.1").with_bindings(&bindings)?).await?;
    let _router = linear(2, 2, vb.pp("router")).await?;
    store.insert_buffer(
        "model.experts.0.cache",
        TensorMut::full(0f32, &[3], &Device::Cpu).await?,
    )?;
    assert!(
        first
            .first
            .weight()
            .as_tensor()?
            .shares_storage(second.first.weight().as_tensor()?)
    );
    let groups = store.residency_groups()?;
    assert_eq!(
        groups.iter().map(|g| g.id.as_ref()).collect::<Vec<_>>(),
        [
            "model.experts.0",
            "model.experts.1",
            "model.mlp",
            "model.projection",
            "model.router"
        ]
    );
    assert_eq!(groups[0].members.len(), 4);
    assert_eq!(groups[1].members.len(), 4);
    assert!(groups[1].members.contains(&"model.experts.0.in.weight".into()));
    assert!(
        !groups
            .iter()
            .any(|g| g.id.as_ref() == "model" || g.id.as_ref() == "model.experts" || g.id.ends_with(".in"))
    );
    assert_eq!(
        groups[3].members.as_ref(),
        ["model.projection.bias", "model.projection.weight"].map(std::rc::Rc::from)
    );
    let model = Model::build(
        ModelSpec::new(builtin::IDENTITY.spec()?, DType::F32),
        store,
        Device::Cpu,
        &registry()?,
        Rng::new(0),
    )
    .await?;
    let bytes = model.to_safetensors().await?;
    let source = SourceArchive::from_bytes(&bytes)?;
    let report = source.inspect_model()?.with_groups(groups.clone())?;
    assert_eq!(report.groups.as_ref().unwrap(), &groups);
    assert_eq!(report.group_bytes.values().sum::<u64>() - report.unique_group_bytes, 16);
    assert_eq!(report.physical_bytes - report.unique_group_bytes, 12);
    assert_eq!(&*report.ungrouped, &["model.experts.0.cache".into()]);
    assert_eq!(report.reads.payload_bytes, 0);
    assert_eq!(report.reads.requested_bytes, 0);
    assert_eq!(
        report.state_info("shared.weight")?.name.as_ref(),
        "model.experts.0.in.weight"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn prefixes_bindings_and_root_keep_the_outer_group_but_buffers_stay_separate() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    store.insert_constant("constant", Tensor::from_slice(&[2f32], &[])?)?;
    vb.pp("box")
        .with_group("outer", async |parent| {
            let child = parent
                .root()
                .pp("outside")
                .with_dtype(DType::F32)
                .with_device(Device::Cpu);
            let _layer = linear(2, 2, child).await?;
            parent.get_buffer(&[1], "cache", Init::Zeros).await?;
            parent.get_buffer_mut(&[1], "cache", Init::Zeros).await?;
            parent.get_existing("cache").await?;
            parent.root().get_existing("constant").await?;
            Ok(())
        })
        .await?;
    let groups = store.residency_groups()?;
    assert_eq!(
        groups,
        [ResidencyGroup {
            id: "box".into(),
            kind: "outer".into(),
            members: Box::new(["constant".into(), "outside.bias".into(), "outside.weight".into()])
        }]
    );
    let readonly = BTreeMap::from([
        ("weight".into(), Tensor::from_slice(&[1f32], &[1])?),
        ("cache".into(), Tensor::from_slice(&[0f32], &[1])?),
    ]);
    let vb = VarBuilder::new(readonly, DType::F32, Device::Cpu);
    vb.clone()
        .with_group("readonly", async |group| {
            group.get(&[1], "weight", Default::default()).await?;
            group.get_buffer(&[1], "cache", Init::Zeros).await?;
            Ok(())
        })
        .await?;
    assert_eq!(
        vb.residency_groups()?[0].members.as_ref(),
        ["weight"].map(std::rc::Rc::from)
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn failed_or_escaped_declarations_cannot_publish_incomplete_membership() -> Result<()> {
    for weight in [false, true] {
        let store = VarStore::new();
        let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
        let result = vb
            .with_group("policy", async |group| {
                group.get(&[2], "a", Default::default()).await?;
                let policy = ParameterPolicy {
                    geometry: ParameterGeometry::DenseMatrix,
                    ..Default::default()
                };
                let options = WeightOptions::Parameter {
                    init: Init::Zeros,
                    policy: Some(policy),
                };
                if weight {
                    assert!(group.get_weight(&[2], "b", options).await.is_err());
                } else {
                    assert!(group.get(&[2], "b", options).await.is_err());
                }
                Ok(())
            })
            .await;
        assert!(result.is_err(), "ignored invalid policy must fail group finalization");
        assert_eq!(store.len(), 1);
        assert!(store.residency_groups().is_err());
        assert!(store.to_safetensors().await.is_ok());
    }
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).pp("retry");
    let failed: Result<()> = vb
        .clone()
        .with_group("custom", async |group| {
            group.get(&[2], "a", Default::default()).await?;
            assert!(store.to_safetensors().await.is_ok());
            anyhow::bail!("expected constructor failure")
        })
        .await;
    assert!(failed.is_err());
    assert_eq!(store.len(), 1);
    assert!(store.residency_groups().is_err());
    assert!(store.to_safetensors().await.is_ok());
    vb.clone()
        .with_group("custom", async |group| {
            group.get(&[2], "a", Default::default()).await?;
            group.get(&[2], "b", Default::default()).await?;
            Ok(())
        })
        .await?;
    assert_eq!(
        store.residency_groups()?[0].members.as_ref(),
        ["retry.a", "retry.b"].map(std::rc::Rc::from)
    );
    let escaped = vb
        .pp("escaped")
        .with_group("custom", async |group| {
            group.get(&[2], "x", Default::default()).await?;
            Ok(group)
        })
        .await?;
    let count = store.len();
    assert!(escaped.root().get(&[2], "late", Default::default()).await.is_err());
    assert_eq!(store.len(), count);
    // Ignoring a failed request does not turn a partially declared group valid.
    assert!(
        vb.with_group("custom", async |group| {
            let _ = group.get(&[3], "a", Default::default()).await;
            Ok(())
        })
        .await
        .is_err()
    );
    assert!(store.to_safetensors().await.is_ok());
    Ok(())
}

fn rewrite(bytes: &[u8], edit: impl FnOnce(&mut serde_json::Value)) -> Result<Vec<u8>> {
    let (_, metadata) = safetensors::SafeTensors::read_metadata(bytes)?;
    let mut metadata = metadata.metadata().clone().unwrap();
    let mut manifest: serde_json::Value = serde_json::from_str(&metadata[MODEL_METADATA_KEY])?;
    edit(&mut manifest);
    metadata.insert(MODEL_METADATA_KEY.into(), serde_json::to_string(&manifest)?);
    Ok(safetensors::serialize(
        safetensors::SafeTensors::deserialize(bytes)?.tensors(),
        Some(metadata),
    )?)
}
#[clumsy_compute_macros::test]
async fn model_and_state_archives_do_not_control_runtime_groups() -> Result<()> {
    let registry = registry()?;
    let store = VarStore::new();
    store.insert_buffer("runtime", TensorMut::full(0f32, &[1], &Device::Cpu).await?)?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Mlp>(2)?.scoped("net"), DType::F32);
    let model = Model::build(spec, store, Device::Cpu, &registry, Rng::new(0)).await?;
    model.store().alias("tied", "net.in.weight")?;
    let bytes = model.to_safetensors().await?;
    let expected = model.store().residency_groups()?;
    let loaded = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.store().residency_groups()?, expected);
    assert_eq!(loaded.to_safetensors().await?, bytes);
    let x = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
    assert_eq!(
        to_le_bytes(&loaded.forward_single(&x).await?[0]).await?,
        to_le_bytes(&model.forward_single(&x).await?[0]).await?
    );
    let state = model.store().to_safetensors().await?;
    assert!(
        VarStore::from_safetensors(&state, Device::Cpu, LoadMode::Inference)
            .await?
            .residency_groups()?
            .is_empty()
    );
    let report = SourceArchive::from_bytes(&bytes)?.inspect_model()?;
    assert!(report.groups.is_none());
    assert_eq!(report.unique_group_bytes, 0);
    assert_eq!(
        report.clone().with_groups(expected.clone())?.groups,
        Some(expected.clone())
    );
    for member in ["missing", "tied", "runtime"] {
        let mut bad = expected.clone();
        bad[0].members = bad[0].members.iter().cloned().chain([member.into()]).collect();
        assert!(report.clone().with_groups(bad).is_err());
    }
    let mut duplicate = expected.clone();
    duplicate.push(expected[0].clone());
    assert!(report.with_groups(duplicate).is_err());
    let old = rewrite(&bytes, |m| m["groups"] = serde_json::json!([]))?;
    assert!(SourceArchive::from_bytes(&old)?.inspect_model().is_err());
    assert!(
        Model::from_safetensors(&old, Device::Cpu, LoadMode::Inference, &registry)
            .await
            .is_err()
    );
    model.store().get_mutable("net.in.weight")?.fill(9f32).await?;
    assert!(model.restore_safetensors(&old).await.is_err());
    model.restore_safetensors(&bytes).await?;
    assert_eq!(model.store().residency_groups()?, expected);
    assert_eq!(model.to_safetensors().await?, bytes);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn group_members_can_span_shards_and_report_export_is_explicit() -> Result<()> {
    let registry = registry()?;
    let model = Model::build(
        ModelSpec::new(ModuleSpec::typed::<Mlp>(2)?.scoped("net"), DType::F32),
        VarStore::new(),
        Device::Cpu,
        &registry,
        Rng::new(0),
    )
    .await?;
    let bytes = model.to_safetensors().await?;
    let (header, metadata) = safetensors::SafeTensors::read_metadata(&bytes)?;
    let root = std::env::temp_dir().join(format!("clumsy-group-shards-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _remove = Remove(root.clone());
    let values = safetensors::SafeTensors::deserialize(&bytes)?;
    let mut names = values.names();
    names.sort();
    let mut index = BTreeMap::new();
    for (i, partition) in names.chunks(2).enumerate() {
        let shard = format!("part-{i}.safetensors");
        let views: Vec<_> = partition
            .iter()
            .map(|name| Ok((*name, values.tensor(name)?)))
            .collect::<Result<_>>()?;
        std::fs::write(
            root.join(&shard),
            safetensors::serialize(views, metadata.metadata().clone())?,
        )?;
        for name in partition {
            index.insert(*name, shard.clone());
        }
    }
    std::fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map":index}))?,
    )?;
    let report = Model::inspect(&root)
        .await?
        .with_groups(model.store().residency_groups()?)?;
    assert_eq!(report.groups.as_ref().unwrap()[0].members.len(), 4);
    assert_eq!(report.group_bytes["net"], 48);
    assert_eq!(report.unique_group_bytes, 48);
    assert_eq!(report.reads.payload_bytes, 0);
    assert_eq!(report.shards.len(), 2);
    assert!(report.reads.header_bytes > header as u64);
    assert_eq!(
        Model::load(&root, Device::Cpu, LoadMode::Inference, &registry)
            .await?
            .to_safetensors()
            .await?,
        bytes
    );
    let output = root.join("placement.json");
    report.write_json(&output).await?;
    assert!(report.write_json(&output).await.is_err());
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(output)?)?;
    assert_eq!(json["format"], "clumsy.placement-inventory.v1");
    assert_eq!(json["unique_group_bytes"], 48);
    Ok(())
}
