use clumsy_nn::*;
use std::{
    fs,
    path::PathBuf,
};
struct File(PathBuf);
impl File {
    fn new(label: &str, bytes: &[u8]) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-file-{}-{label}.safetensors", std::process::id()));
        fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}
impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
async fn model() -> Result<Model> {
    let store = VarStore::new();
    store.insert_parameter("a", TensorMut::full(3f64, &[9], &Device::Cpu).await?)?;
    store.insert_buffer("b", TensorMut::full(u64::MAX, &[17], &Device::Cpu).await?)?;
    store.insert_constant("c", Tensor::from_slice(&[f32::from_bits(0x7fc00042)], &[])?)?;
    store.alias("tied", "a")?;
    let graph = GraphConfig {
        output_names: vec![],
        state: vec![],
        evaluation_only: false,
        inputs: vec![],
        nodes: vec![],
        outputs: vec![ValueRef::state("a")],
    };
    Model::build(
        ModelSpec::new(ModuleSpec::typed::<Graph>(graph)?, DType::F64),
        store,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await
}
#[clumsy_compute_macros::test]
async fn streaming_loader_checks_container_extents_before_materialization() -> Result<()> {
    let bytes = model().await?.to_safetensors().await?;
    let registry = ModuleRegistry::with_builtins()?;
    let mut cases = vec![
        vec![],
        vec![0; 7],
        bytes[..bytes.len() - 1].to_vec(),
        100_000_001u64.to_le_bytes().to_vec(),
    ];
    let mut tail = bytes.clone();
    tail.push(0);
    cases.push(tail);
    let size = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + size])?;
    for change in ["overlap", "overflow", "length"] {
        let mut header = header.clone();
        match change {
            "overlap" => header["a"]["data_offsets"] = serde_json::json!([1, 73]),
            "overflow" => header["a"]["shape"] = serde_json::json!([usize::MAX, usize::MAX]),
            _ => header["a"]["shape"] = serde_json::json!([8]),
        }
        let encoded = serde_json::to_vec(&header)?;
        let mut altered = (encoded.len() as u64).to_le_bytes().to_vec();
        altered.extend(encoded);
        altered.extend_from_slice(&bytes[8 + size..]);
        cases.push(altered);
    }
    for (i, bytes) in cases.iter().enumerate() {
        let file = File::new(&format!("bad-{i}"), bytes)?;
        assert!(
            Model::load(&file.0, Device::Cpu, LoadMode::Inference, &registry)
                .await
                .is_err()
        );
        assert!(
            Model::from_safetensors(bytes, Device::Cpu, LoadMode::Inference, &registry)
                .await
                .is_err()
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn file_and_byte_loads_share_schema_bits_and_restore_semantics() -> Result<()> {
    let original = model().await?;
    let bytes = original.to_safetensors().await?;
    let file = File::new("stream", &bytes)?;
    let registry = ModuleRegistry::with_builtins()?;
    let from_file = Model::load(&file.0, Device::Cpu, LoadMode::Inference, &registry).await?;
    let from_bytes = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(from_file.to_safetensors().await?, from_bytes.to_safetensors().await?);
    let held = from_file.store().get("a")?;
    from_file.store().get_mutable("a")?.fill(7f64).await?;
    from_file
        .store()
        .attach_typed_metadata("ratio", MetadataValue::F64(0.1))?;
    let typed_file = File::new("typed", &[])?;
    from_file.save(&typed_file.0).await?;
    let typed = Model::load(&typed_file.0, Device::Cpu, LoadMode::Inference, &registry).await?;
    let snapshot = typed.to_safetensors().await?;
    let archive = SourceArchive::from_bytes(&snapshot)?;
    assert_eq!(archive.metadata().document("ratio"), Some(&MetadataValue::F64(0.1)));
    from_file.restore(&file.0).await?;
    assert!(from_file.store().archive_metadata().document("ratio").is_none());
    assert_eq!(held.as_slice::<f64>()?, [3.; 9]);
    assert!(held.shares_storage(&from_file.store().get("tied")?));
    Ok(())
}
