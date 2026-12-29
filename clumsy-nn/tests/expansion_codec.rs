use clumsy_nn::*;
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use core::num::NonZeroU32;
use std::{
    fs,
    path::PathBuf,
};
const TYPES: [DType; 7] = [
    DType::FloatExpansion32 {
        limbs: NonZeroU32::new(2).unwrap(),
    },
    DType::FloatExpansion32 {
        limbs: NonZeroU32::new(4).unwrap(),
    },
    DType::FloatExpansion64 {
        limbs: NonZeroU32::new(2).unwrap(),
    },
    DType::FloatExpansion64 {
        limbs: NonZeroU32::new(4).unwrap(),
    },
    DType::DECIMAL128,
    DType::DECIMAL512,
    DType::BigDecimal {
        limbs: NonZeroU32::new(2).unwrap(),
    },
];
fn physical(dtype: DType) -> (safetensors::Dtype, usize) {
    match dtype {
        DType::FloatExpansion32 { limbs } => (safetensors::Dtype::F32, limbs.get() as usize),
        DType::FloatExpansion64 { limbs } => (safetensors::Dtype::F64, limbs.get() as usize),
        DType::BigDecimal { limbs } => (safetensors::Dtype::U32, limbs.get() as usize + 1),
        _ => unreachable!(),
    }
}
struct Files(PathBuf);
impl Files {
    fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-expansion-codec-{}-{label}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn payload(dtype: DType, count: usize) -> Vec<u8> {
    (0..dtype.size_in_bytes() * count)
        .map(|i| [0, 0x80, 0xff, 0x7f, 0x42, 0x55, 0xaa, 0][i % 8])
        .collect()
}
#[clumsy_compute_macros::test]
async fn expansion_checkpoint_preserves_logical_schema_and_all_component_bits() -> Result<()> {
    let store = VarStore::new();
    for (i, dtype) in TYPES.into_iter().enumerate() {
        store.insert_parameter(
            &format!("v{i}"),
            TensorMut::from_le_bytes(&payload(dtype, 6), dtype, &[2, 3], &Device::Cpu).await?,
        )?;
        store.insert_constant(
            &format!("s{i}"),
            from_le_bytes(&payload(dtype, 1), dtype, &[], &Device::Cpu).await?,
        )?;
        store.insert_buffer(
            &format!("e{i}"),
            TensorMut::from_le_bytes(&[], dtype, &[0, 3], &Device::Cpu).await?,
        )?;
    }
    store.alias("tied", "v0")?;
    let bytes = store.to_safetensors().await?;
    let file = safetensors::SafeTensors::deserialize(&bytes)?;
    for (i, dtype) in TYPES.into_iter().enumerate() {
        let (base, limbs) = physical(dtype);
        let value = file.tensor(&format!("v{i}"))?;
        assert_eq!(value.dtype(), base);
        assert_eq!(value.shape(), [2, 3, limbs]);
        assert_eq!(value.data(), payload(dtype, 6));
        assert_eq!(file.tensor(&format!("s{i}"))?.shape(), [limbs]);
        assert_eq!(file.tensor(&format!("e{i}"))?.shape(), [0, 3, limbs]);
    }
    let loaded = VarStore::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(loaded.info(), store.info());
    assert!(loaded.get("tied")?.shares_storage(&loaded.get("v0")?));
    for (i, dtype) in TYPES.into_iter().enumerate() {
        assert_eq!(to_le_bytes(&loaded.get(&format!("v{i}"))?).await?, payload(dtype, 6));
        assert_eq!(to_le_bytes(&loaded.get(&format!("s{i}"))?).await?, payload(dtype, 1));
        let owner = loaded.get(&format!("v{i}"))?;
        loaded
            .set(
                &format!("v{i}"),
                &from_le_bytes(&vec![0; dtype.size_in_bytes() * 6], dtype, &[2, 3], &Device::Cpu).await?,
            )
            .await?;
        loaded.restore_safetensors(&bytes).await?;
        assert!(owner.shares_storage(&loaded.get(&format!("v{i}"))?));
        assert_eq!(to_le_bytes(&owner).await?, payload(dtype, 6));
    }
    let mut archive = SourceArchive::from_bytes(&bytes)?;
    let raw = archive.load_tensor("v0", &Device::Cpu).await?;
    assert_eq!(raw.dtype(), DType::F32);
    assert!(raw.layout().dims().eq([2, 3, 2]));
    let info = store.info().into_iter().find(|s| s.name.as_ref() == "v0").unwrap();
    assert_eq!(archive.leading_range(&info, 1..2)?.len(), 3 * TYPES[0].size_in_bytes());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn expansion_checkpoint_rejects_wrong_component_axis_base_or_descriptor() -> Result<()> {
    let store = VarStore::new();
    let dtype = TYPES[0];
    store.insert_parameter(
        "value",
        TensorMut::from_le_bytes(&payload(dtype, 1), dtype, &[1], &Device::Cpu).await?,
    )?;
    let original = store.to_safetensors().await?;
    let (_, header) = safetensors::SafeTensors::read_metadata(&original)?;
    let metadata = header.metadata().as_ref().unwrap();
    let tensor = safetensors::SafeTensors::deserialize(&original)?.tensor("value")?;
    for (base, shape) in [
        (safetensors::Dtype::F32, vec![2, 1]),
        (safetensors::Dtype::U32, vec![1, 2]),
    ] {
        let malformed = safetensors::serialize(
            [(
                "value",
                safetensors::tensor::TensorView::new(base, shape, tensor.data())?,
            )],
            Some(metadata.clone()),
        )?;
        assert!(
            VarStore::from_safetensors(&malformed, Device::Cpu, LoadMode::Inference)
                .await
                .is_err()
        );
    }
    let mut manifest: serde_json::Value = serde_json::from_str(&metadata[STATE_METADATA_KEY])?;
    manifest["state"][0]["dtype"] = serde_json::json!({"kind":"float_expansion32","meta":{"limbs":0}});
    let bad_metadata = [(STATE_METADATA_KEY.to_string(), serde_json::to_string(&manifest)?)]
        .into_iter()
        .collect();
    let malformed = safetensors::serialize([("value", tensor)], Some(bad_metadata))?;
    assert!(
        VarStore::from_safetensors(&malformed, Device::Cpu, LoadMode::Inference)
            .await
            .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn expansion_checkpoint_and_streamed_export_keep_component_alignment() -> Result<()> {
    for (label, dtype) in [
        (
            "expansion",
            DType::FloatExpansion32 {
                limbs: NonZeroU32::new(3).unwrap(),
            },
        ),
        (
            "decimal",
            DType::BigDecimal {
                limbs: NonZeroU32::new(2).unwrap(),
            },
        ),
    ] {
        let files = Files::new(label)?;
        let path = files.0.join("source.safetensors");
        let bytes = payload(dtype, 1);
        let store = VarStore::new();
        store.insert_parameter(
            "exp.weight",
            TensorMut::from_le_bytes(&bytes, dtype, &[1], &Device::Cpu).await?,
        )?;
        store.insert_parameter("double.weight", TensorMut::from_slice(&[7f64], &[1])?)?;
        store.save(&path).await?;
        let loaded =
            VarStore::from_archive(SourceArchive::open(&path).await?, Device::Cpu, LoadMode::Inference).await?;
        let retained = loaded.get("exp.weight")?;
        drop(loaded);
        assert_eq!(to_le_bytes(&retained).await?, bytes);
        let placement = Placement::new(
            SourceArchive::open(&path).await?,
            vec![PlacementOwner::new("cpu", Device::Cpu, 64)],
        )?;
        let expansion = placement
            .builder(dtype)?
            .pp("exp")
            .with_group("test", async |vb| {
                vb.get_weight(&[1], "weight", Default::default()).await
            })
            .await?;
        let double = placement
            .builder(DType::F64)?
            .pp("double")
            .with_group("test", async |vb| {
                vb.get_weight(&[1], "weight", Default::default()).await
            })
            .await?;
        placement.resolve(None)?;
        placement.materialize_resident().await?;
        let value = expansion.acquire().await?;
        assert_eq!(to_le_bytes(&value).await?, bytes);
        value.finish().await?;
        let value = double.acquire().await?;
        assert_eq!(value.as_slice::<f64>()?, [7.]);
        value.finish().await?;
        let report = placement
            .export(
                files.0.join("export"),
                ExportRequest::Shards {
                    options: ExportOptions {
                        shard_bytes: 1024,
                        buffer_bytes: 7,
                    },
                    metadata: &Default::default(),
                },
            )
            .await?;
        assert_eq!(report.shards, 1);
        let exported = SourceArchive::open(&report.index).await?;
        // The exporter orders payloads by physical component width, so the F64
        // payload lands ahead of the narrower components and stays eight-byte
        // aligned; the expansion keeps its own component alignment behind it.
        assert_eq!(exported.tensor("double.weight")?.offset % 8, 0);
        let component = clumsy_tensor::StorageFormat::Dense(dtype).storage_alignment() as u64;
        assert_eq!(exported.tensor("exp.weight")?.offset % component, 0);
        let loaded = VarStore::from_archive(exported, Device::Cpu, LoadMode::Inference).await?;
        assert_eq!(to_le_bytes(&loaded.get("exp.weight")?).await?, bytes);
        assert_eq!(loaded.get("double.weight")?.as_slice::<f64>()?, [7.]);
    }
    Ok(())
}
