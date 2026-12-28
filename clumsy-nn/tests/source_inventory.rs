//! Small real files: header-only inventory, resident adapters, and checked ranges.
use clumsy_nn::*;
use clumsy_tensor::bytes::from_le_bytes;
use safetensors::{
    SafeTensors,
    tensor::TensorView,
};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
};

struct Files {
    root: PathBuf,
    bytes: Vec<u8>,
    state: Vec<StateInfo>,
}
impl Files {
    async fn new(label: &str) -> Result<Self> {
        let root = std::env::temp_dir().join(format!("clumsy-source-{}-{label}", std::process::id()));
        fs::create_dir_all(&root)?;
        let store = VarStore::new();
        store.insert_parameter(
            "dense",
            TensorMut::from_slice(&(0..24).map(|i| i as f32).collect::<Vec<_>>(), &[3, 2, 4])?,
        )?;
        let q = clumsy_tensor::quantized::from_blocks(
            &[clumsy_compute::encoding::Q8_0 {
                scale: clumsy_tensor::F16::from_f32(0.5),
                codes: [3; 32],
            }; 6],
            &Device::Cpu,
        )
        .await?
        .reshape(&[3, 2, 32])?;
        store.insert_quantized_parameter("encoded", q)?;
        store.alias("tied", "encoded")?;
        store.insert_constant("empty", Tensor::from_slice::<f32>(&[], &[0, 2])?)?;
        let state = store.info();
        let model = Model::build(
            ModelSpec::new(builtin::Identity.spec()?, DType::F32),
            store,
            Device::Cpu,
            &ModuleRegistry::with_builtins()?,
            Rng::new(0),
        )
        .await?;
        let bytes = model.to_safetensors().await?;
        fs::write(root.join("all.safetensors"), &bytes)?;
        let files = Self { root, bytes, state };
        files.shards()?;
        Ok(files)
    }
    fn shards(&self) -> Result<()> {
        let (_, metadata) = SafeTensors::read_metadata(&self.bytes)?;
        let values = SafeTensors::deserialize(&self.bytes)?;
        let mut weight_map = BTreeMap::new();
        for (file, names) in [
            ("a.safetensors", vec!["dense", "empty"]),
            ("b.safetensors", vec!["encoded"]),
        ] {
            let views: Vec<_> = names
                .iter()
                .map(|name| Ok((*name, values.tensor(name)?)))
                .collect::<Result<_>>()?;
            fs::write(
                self.root.join(file),
                safetensors::serialize(views, metadata.metadata().clone())?,
            )?;
            for name in names {
                weight_map.insert(name, file);
            }
        }
        fs::write(
            self.root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"metadata":{"total_size":300},"weight_map":weight_map}))?,
        )?;
        Ok(())
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[clumsy_compute_macros::test]
async fn one_file_shards_and_index_preserve_canonical_model_state() -> Result<()> {
    let f = Files::new("parity").await?;
    let registry = ModuleRegistry::with_builtins()?;
    let one = SourceArchive::open(f.root.join("all.safetensors")).await?;
    let shards = SourceArchive::open_files([f.root.join("a.safetensors"), f.root.join("b.safetensors")]).await?;
    let index = SourceArchive::open(&f.root).await?;
    for source in [&one, &shards, &index] {
        assert_eq!(source.stats().requested_bytes, 0);
        assert_eq!(source.stats().payload_bytes, 0);
        assert_eq!(source.tensors().len(), 3);
        for (name, tensor) in source.tensors() {
            let expected = one.tensor(name)?;
            assert_eq!(
                (tensor.dtype, &tensor.shape, tensor.length),
                (expected.dtype, &expected.shape, expected.length)
            );
            let shard = &source.shards()[tensor.shard];
            assert!(tensor.offset >= shard.header_bytes && tensor.offset + tensor.length as u64 <= shard.length);
        }
    }
    assert_eq!(index.shards().len(), 2);
    assert!(index.stats().index_bytes > 0);
    for source in [one, shards, index] {
        let loaded = Model::from_archive(source, Device::Cpu, LoadMode::Inference, &registry).await?;
        assert_eq!(loaded.to_safetensors().await?, f.bytes);
        assert!(
            loaded
                .store()
                .get("tied")?
                .shares_storage(&loaded.store().get("encoded")?)
        );
    }
    assert_eq!(
        Model::load(&f.root, Device::Cpu, LoadMode::Inference, &registry)
            .await?
            .to_safetensors()
            .await?,
        f.bytes
    );
    Ok(())
}

#[test]
fn index_metadata_lists_unique_shards_without_file_access() -> Result<()> {
    let names = SourceArchive::shard_filenames(
        br#"{"metadata":{"total_size":300},"weight_map":{"c":"part/b.safetensors","a":"a.safetensors","b":"part/b.safetensors"}}"#,
    )?;
    assert_eq!(
        names.iter().map(AsRef::as_ref).collect::<Vec<&str>>(),
        ["a.safetensors", "part/b.safetensors"]
    );
    for bytes in [
        br#"{"weight_map":{"a":"a.safetensors","a":"b.safetensors"}}"#.as_slice(),
        br#"{"metadata":{"total_size":1,"total_size":2},"weight_map":{}}"#,
        br#"{"weight_map":{"a":"../outside.safetensors"}}"#,
        br#"{"weight_map":{"a":"/absolute.safetensors"}}"#,
        br#"{"weight_map":{"a":"part\\shard.safetensors"}}"#,
        br#"{"weight_map":{"a":"part/./shard.safetensors"}}"#,
        br#"{"weight_map":{"a":"part//shard.safetensors"}}"#,
        br#"{"weight_map":{"a":"part/shard.safetensors/"}}"#,
        br#"{"weight_map":{"a":"part/\nshard.safetensors"}}"#,
        br#"{"weight_map":{"a":""}}"#,
        br#"{"weight_map":{},"unexpected":1}"#,
    ] {
        assert!(
            SourceArchive::shard_filenames(bytes).is_err(),
            "{}",
            String::from_utf8_lossy(bytes)
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn index_resolver_preserves_inventory_checks_and_validates_before_fetch() -> Result<()> {
    let f = Files::new("resolver").await?;
    let snapshot = f.root.join("snapshot");
    fs::create_dir(&snapshot)?;
    let index = snapshot.join("model.safetensors.index.json");
    let valid: serde_json::Value = serde_json::from_slice(&fs::read(f.root.join("model.safetensors.index.json"))?)?;
    fs::write(&index, serde_json::to_vec(&valid)?)?;
    let calls = std::cell::Cell::new(0);
    let resolve = |name: String| {
        calls.set(calls.get() + 1);
        let path = f.root.join(name);
        async move { Ok(path) }
    };
    let archive = SourceArchive::open_index_with_resolver(&index, resolve).await?;
    assert_eq!(calls.get(), 2);
    assert_eq!(archive.shards().len(), 2);
    assert_eq!(archive.stats().payload_bytes, 0);
    assert!(archive.stats().index_bytes > 0);
    for change in ["wrong-shard", "size", "traversal"] {
        let mut bad = valid.clone();
        match change {
            "wrong-shard" => bad["weight_map"]["dense"] = "b.safetensors".into(),
            "size" => bad["metadata"]["total_size"] = 299.into(),
            _ => bad["weight_map"]["encoded"] = "../outside.safetensors".into(),
        }
        fs::write(&index, serde_json::to_vec(&bad)?)?;
        calls.set(0);
        assert!(
            SourceArchive::open_index_with_resolver(&index, resolve).await.is_err(),
            "{change}"
        );
        if change == "traversal" {
            assert_eq!(calls.get(), 0);
        }
    }
    fs::write(
        &index,
        br#"{"weight_map":{"dense":"a.safetensors","dense":"b.safetensors"}}"#,
    )?;
    calls.set(0);
    assert!(SourceArchive::open_index_with_resolver(&index, resolve).await.is_err());
    assert_eq!(calls.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn leading_expert_ranges_fetch_only_the_requested_representation() -> Result<()> {
    let f = Files::new("ranges").await?;
    let mut source = SourceArchive::open(&f.root).await?;
    let q = f.state.iter().find(|s| s.name.as_ref() == "encoded").unwrap();
    let dense = f.state.iter().find(|s| s.name.as_ref() == "dense").unwrap();
    let range = source.leading_range(q, 1..2)?;
    assert_eq!(range.len(), 68);
    assert_eq!(range.offset(), source.tensor("encoded")?.offset + 68);
    let mut bytes = vec![0; 68];
    drop(source.read_range(&range, &mut bytes));
    assert_eq!(source.stats().requested_bytes, 0);
    assert_eq!(bytes, [0; 68]);
    let report = f.root.join("unpolled-report.json");
    drop(source.inspect()?.write_json(&report));
    assert!(!report.exists());
    source.read_range(&range, &mut bytes).await?;
    let tensor = clumsy_tensor::quantized::from_encoded::<clumsy_compute::encoding::Q8_0>(&bytes, &Device::Cpu).await?;
    let mut expected = [3u8; 34];
    expected[..2].copy_from_slice(&clumsy_tensor::F16::from_f32(0.5).to_bits().to_le_bytes());
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&tensor).await?,
        expected.repeat(2)
    );
    #[cfg(feature = "ggml")]
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<f32>(&tensor)
            .await?
            .as_slice::<f32>()?,
        [1.5; 64]
    );
    assert_eq!(source.stats().requested_bytes, 68);
    assert_eq!(source.stats().payload_bytes, 68);
    let range = source.leading_range(dense, 2..3)?;
    assert_eq!(range.len(), 32);
    let mut bytes = vec![0; 32];
    source.read_range(&range, &mut bytes).await?;
    assert_eq!(
        from_le_bytes(&bytes, DType::F32, &[2, 4], &Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [16., 17., 18., 19., 20., 21., 22., 23.]
    );
    assert_eq!(source.stats().payload_bytes, 100);
    assert!(source.leading_range(q, 2..4).is_err());
    assert!(source.byte_range("encoded", 0..usize::MAX).is_err());
    assert!(
        source
            .byte_range("encoded", std::ops::Range { start: 5, end: 4 })
            .is_err()
    );
    let mut wrong = q.clone();
    wrong.shape = vec![3, 2, 64];
    assert!(source.leading_range(&wrong, 0..1).is_err());
    let mut other = SourceArchive::open(&f.root).await?;
    assert!(other.read_range(&range, &mut bytes).await.is_err());
    assert!(source.read_range(&range, &mut []).await.is_err());
    let empty = source.leading_range(f.state.iter().find(|s| s.name.as_ref() == "empty").unwrap(), 0..0)?;
    source.read_range(&empty, &mut []).await?;
    // A flat Q8 tensor's leading-axis scalar slices must still respect blocks.
    let model = Model::load(
        &f.root,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    let packed = clumsy_tensor::quantized::encoded_bytes(&model.store().get("encoded")?).await?;
    let payload = safetensors::serialize(
        [(
            "q",
            TensorView::new(safetensors::Dtype::U8, vec![packed.len()], &packed)?,
        )],
        None,
    )?;
    let source = SourceArchive::from_bytes(&payload)?;
    let mut flat = q.clone();
    flat.name = "q".into();
    flat.shape = vec![192];
    assert!(source.leading_range(&flat, 1..33).is_err());
    assert_eq!(source.leading_range(&flat, 32..64)?.len(), 34);
    let range = source.range("q")?;
    let reads = source.stats();
    let mut source = source.into_owned();
    drop(payload);
    assert_eq!(source.stats(), reads);
    let mut bytes = vec![0; range.len()];
    source.read_range(&range, &mut bytes).await?;
    assert_eq!(bytes, packed);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_inventory_and_index_fail_before_payload_loading() -> Result<()> {
    let f = Files::new("bad").await?;
    assert!(
        SourceArchive::open_files([f.root.join("a.safetensors"), f.root.join("all.safetensors")])
            .await
            .is_err()
    );
    assert!(SourceArchive::open_files(Vec::<PathBuf>::new()).await.is_err());
    let path = f.root.join("model.safetensors.index.json");
    let valid: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    for change in [
        "missing-shard",
        "wrong-shard",
        "missing-name",
        "unexpected-name",
        "size",
        "traversal",
        "absolute",
    ] {
        let mut index = valid.clone();
        match change {
            "missing-shard" => index["weight_map"]["dense"] = "missing.safetensors".into(),
            "wrong-shard" => index["weight_map"]["dense"] = "b.safetensors".into(),
            "missing-name" => {
                index["weight_map"].as_object_mut().unwrap().remove("dense");
            }
            "unexpected-name" => index["weight_map"]["extra"] = "a.safetensors".into(),
            "size" => index["metadata"]["total_size"] = 299.into(),
            "traversal" => index["weight_map"]["dense"] = "../outside.safetensors".into(),
            _ => index["weight_map"]["dense"] = f.root.join("a.safetensors").to_str().unwrap().into(),
        }
        fs::write(&path, serde_json::to_vec(&index)?)?;
        assert!(SourceArchive::open(&f.root).await.is_err(), "{change}");
    }
    fs::write(
        &path,
        br#"{"weight_map":{"dense":"a.safetensors","dense":"b.safetensors"}}"#,
    )?;
    assert!(SourceArchive::open(&f.root).await.is_err());
    f.shards()?;
    // Structurally valid shard with inconsistent full Clumsy metadata.
    let shard = fs::read(f.root.join("b.safetensors"))?;
    let (_, metadata) = SafeTensors::read_metadata(&shard)?;
    let values = SafeTensors::deserialize(&shard)?;
    let mut metadata = metadata.metadata().clone().unwrap();
    let mut manifest: serde_json::Value = serde_json::from_str(&metadata[MODEL_METADATA_KEY])?;
    manifest["model"]["dtype"] = "F64".into();
    metadata.insert(MODEL_METADATA_KEY.into(), serde_json::to_string(&manifest)?);
    fs::write(
        f.root.join("b.safetensors"),
        safetensors::serialize(values.tensors(), Some(metadata))?,
    )?;
    let source = SourceArchive::open(&f.root).await?;
    assert!(source.inspect().is_ok());
    assert!(source.inspect_model().is_err());
    assert!(
        Model::from_archive(
            source,
            Device::Cpu,
            LoadMode::Inference,
            &ModuleRegistry::with_builtins()?
        )
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn headers_reject_duplicate_names_and_changed_sources_do_not_publish_bytes() -> Result<()> {
    let f = Files::new("changes").await?;
    for header in [
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"__metadata__":{"key":"one","key":"two"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
    ] {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend([0u8; 4]);
        std::fs::write(f.root.join("duplicate.safetensors"), &bytes)?;
        assert!(
            SourceArchive::from_bytes(&bytes).is_err(),
            "duplicate header accepted: {header}"
        );
        assert!(SourceArchive::open(f.root.join("duplicate.safetensors")).await.is_err());
    }
    let mut source = SourceArchive::open(&f.root).await?;
    let range = source.range("encoded")?;
    fs::OpenOptions::new()
        .write(true)
        .open(f.root.join("b.safetensors"))?
        .set_len(8)?;
    let mut destination = vec![0u8; range.len()];
    assert!(source.read_range(&range, &mut destination).await.is_err());
    assert_eq!(source.stats().payload_bytes, 0);
    assert!(SourceArchive::open(&f.root).await.is_err());
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_sharded_linear(device: Device) -> Result<()> {
    let label = match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => "cuda",
        #[cfg(feature = "hip")]
        Device::Hip(_) => "hip",
        _ => "cpu",
    };
    let files = Files::new(label).await?;
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    store.insert_quantized_parameter(
        "proj.weight",
        clumsy_tensor::quantized::with_fp8_scale(
            &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 64], &[2, 32])?,
            1.,
        )
        .await?,
    )?;
    store.insert_parameter("proj.bias", TensorMut::from_slice(&[1f32, 2.], &[2])?)?;
    store.alias("tied", "proj.weight")?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 32,
            out_features: 2,
            bias: true,
            activation: Default::default(),
        })?
        .scoped("proj"),
        DType::F32,
    );
    let model = Model::build(spec, store, Device::Cpu, &registry, Rng::new(0)).await?;
    let bytes = model.to_safetensors().await?;
    let (_, metadata) = SafeTensors::read_metadata(&bytes)?;
    let values = SafeTensors::deserialize(&bytes)?;
    let mut paths = Vec::new();
    for (i, name) in ["proj.weight", "proj.bias"].iter().enumerate() {
        let path = files.root.join(format!("native-{i}.safetensors"));
        fs::write(
            &path,
            safetensors::serialize([(*name, values.tensor(name)?)], metadata.metadata().clone())?,
        )?;
        paths.push(path);
    }
    let source = SourceArchive::open_files(&paths).await?;
    let report = source.inspect_model()?.with_groups(model.store().residency_groups()?)?;
    assert_eq!(report.group_bytes["proj"], 88);
    assert_eq!(report.reads.payload_bytes, 0);
    let loaded = Model::from_archive(source, device.clone(), LoadMode::Inference, &registry).await?;
    let input = Tensor::from_slice_on(&[0.25f32; 32], &[1, 32], &device).await?;
    assert_eq!(
        loaded.forward_single(&input).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [9., 10.]
    );
    assert!(
        loaded
            .store()
            .get("proj.weight")?
            .device()
            .same_device(&device.as_ref())
    );
    assert!(
        loaded
            .store()
            .get("tied")?
            .shares_storage(&loaded.store().get("proj.weight")?)
    );
    assert_eq!(loaded.to_safetensors().await?, bytes);
    println!(
        "SHARDED_LINEAR_PASS {device:?}: scaled FP8 weight/dense bias on separate files, 88 physical bytes, one canonical group, exact forward/archive"
    );
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current NN image"]
async fn cuda_sharded_linear() -> Result<()> {
    native_sharded_linear(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and current NN image"]
async fn hip_sharded_linear() -> Result<()> {
    native_sharded_linear(Device::hip(0)?).await
}

#[clumsy_compute_macros::test]
async fn index_carried_model_schema_and_explicit_state_shards_share_validation() -> Result<()> {
    let f = Files::new("index-schema").await?;
    let registry = ModuleRegistry::with_builtins()?;
    let (_, metadata) = SafeTensors::read_metadata(&f.bytes)?;
    let values = SafeTensors::deserialize(&f.bytes)?;
    let mut weight_map = BTreeMap::new();
    for (file, names) in [
        ("a.safetensors", vec!["dense", "empty"]),
        ("b.safetensors", vec!["encoded"]),
    ] {
        let views: Vec<_> = names
            .iter()
            .map(|name| Ok((*name, values.tensor(name)?)))
            .collect::<Result<_>>()?;
        fs::write(f.root.join(file), safetensors::serialize(views, None)?)?;
        for name in names {
            weight_map.insert(name, file);
        }
    }
    let index = serde_json::json!({"weight_map":weight_map,"metadata":metadata.metadata()});
    fs::write(f.root.join("model.safetensors.index.json"), serde_json::to_vec(&index)?)?;
    assert_eq!(Model::inspect(&f.root).await?.reads.payload_bytes, 0);
    let loaded = Model::load(&f.root, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.to_safetensors().await?, f.bytes);
    let state = loaded.store().to_safetensors().await?;
    let (_, metadata) = SafeTensors::read_metadata(&state)?;
    let values = SafeTensors::deserialize(&state)?;
    let mut paths = Vec::new();
    for (i, (name, value)) in values.tensors().into_iter().enumerate() {
        let path = f.root.join(format!("state-{i}.safetensors"));
        fs::write(
            &path,
            safetensors::serialize([(name, value)], metadata.metadata().clone())?,
        )?;
        paths.push(path);
    }
    let loaded = VarStore::from_archive(
        SourceArchive::open_files(paths).await?,
        Device::Cpu,
        LoadMode::Inference,
    )
    .await?;
    assert_eq!(loaded.to_safetensors().await?, state);
    assert!(loaded.get("tied")?.shares_storage(&loaded.get("encoded")?));
    #[cfg(unix)]
    {
        let snapshot = f.root.join("snapshots/revision");
        fs::create_dir_all(&snapshot)?;
        for name in ["a.safetensors", "b.safetensors", "model.safetensors.index.json"] {
            std::os::unix::fs::symlink(PathBuf::from("../..").join(name), snapshot.join(name))?;
        }
        let loaded = Model::load(&snapshot, Device::Cpu, LoadMode::Inference, &registry).await?;
        assert_eq!(loaded.to_safetensors().await?, f.bytes);
    }
    Ok(())
}
