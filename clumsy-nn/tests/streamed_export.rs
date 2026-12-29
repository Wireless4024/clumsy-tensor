//! Canonical expert ranges and bounded, generation-published immutable export.
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
};
struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[clumsy_compute_macros::test]
async fn bounded_bf16_preparation_preserves_shapes_aliases_and_source() -> Result<()> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("bf16-preparation-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let values = [
        1f32,
        1. + 1. / 256.,
        1. + 3. / 256.,
        -(1. + 1. / 256.),
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
    ];
    let store = VarStore::new();
    store.insert_parameter("conv", TensorMut::from_slice(&values, &[1, 1, 1, 9])?)?;
    store.insert_parameter("scalar", TensorMut::from_slice(&[values[1]], &[1])?)?;
    store.insert_parameter(
        "already",
        TensorMut::from_slice(&[BF16::ONE, BF16::from_f32(-2.)], &[2])?,
    )?;
    store.insert_parameter("empty", TensorMut::from_slice(&[] as &[f32], &[0])?)?;
    store.alias("tied", "conv")?;
    let path = f.0.join("source.safetensors");
    store.save(&path).await?;
    let original = fs::read(&path)?;
    let p = Placement::from_archive(
        SourceArchive::open(&path).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
    )?;
    let v = p.builder(DType::F32)?;
    for name in ["tied", "scalar", "already", "empty"] {
        assert!(v.contains(name)?);
    }
    p.resolve(None)?;
    let metadata = BTreeMap::from([("example.v1".into(), std::rc::Rc::from("dense BF16"))]);
    let bf16 = |buffer_bytes| ExportRequest::Bf16 {
        buffer_bytes,
        metadata: &metadata,
    };
    let expected = to_le_bytes(
        &Tensor::from_slice(&values, &[1, 1, 1, 9])?
            .to_dtype(DType::BF16)
            .await?,
    )
    .await?;
    for bytes in [4, 7, 17] {
        let output = f.0.join(format!("bf16-{bytes}.safetensors"));
        let report = p.export(&output, bf16(bytes)).await?;
        assert_eq!(report.tensors, 4);
        assert_eq!(report.quantized_tensors, 0);
        assert_eq!(report.payload_bytes, 24);
        assert!(report.buffer_bytes <= bytes);
        assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
        let archive = SourceArchive::open(&output).await?;
        assert_eq!(archive.state_metadata()?, metadata);
        assert_eq!(archive.inspect_state()?.aliases, store.aliases());
        let loaded = VarStore::from_archive(archive, Device::Cpu, LoadMode::Inference).await?;
        assert_eq!(loaded.get("conv")?.shape(), [1, 1, 1, 9]);
        assert_eq!(to_le_bytes(&loaded.get("conv")?).await?, expected);
        assert!(loaded.get("tied")?.shares_storage(&loaded.get("conv")?));
        assert_eq!(
            to_le_bytes(&loaded.get("already")?).await?,
            to_le_bytes(&store.get("already")?).await?
        );
        assert!(loaded.get("empty")?.numel() == 0);
        assert_eq!(loaded.get("scalar")?.as_slice::<BF16>()?, [BF16::ONE]);
        assert!(p.export(&output, bf16(bytes)).await.is_err());
    }
    let scalar = Placement::from_archive(
        SourceArchive::open(&path).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
    )?;
    assert!(scalar.builder(DType::F32)?.contains("scalar")?);
    scalar.resolve(None)?;
    let report = scalar.export(f.0.join("one.safetensors"), bf16(4)).await?;
    assert_eq!((report.payload_bytes, report.buffer_bytes), (2, 4));
    assert_eq!(fs::read(&path)?, original);
    let invalid = f.0.join("small-buffer.safetensors");
    assert!(p.export(&invalid, bf16(3)).await.is_err());
    assert!(!invalid.exists());
    fs::OpenOptions::new().write(true).open(&path)?.set_len(8)?;
    let changed = f.0.join("changed.safetensors");
    assert!(p.export(&changed, bf16(7)).await.is_err());
    assert!(!changed.exists());
    assert!(!f.0.join("generation-1").exists());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_preparation_rejects_non_dense_or_non_float_state_before_publication() -> Result<()> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("bf16-preparation-reject-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    for (name, store) in [
        ("integer", {
            let s = VarStore::new();
            s.insert_parameter("weight", TensorMut::from_slice(&[1u32], &[1])?)?;
            s
        }),
        ("encoded", {
            let s = VarStore::new();
            s.insert_quantized_parameter(
                "weight",
                clumsy_tensor::quantized::with_fp8_scale(
                    &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 16], &[16])?,
                    1.,
                )
                .await?,
            )?;
            s
        }),
        ("gradient", {
            let s = VarStore::for_training()?;
            s.insert_parameter("weight", TensorMut::from_slice(&[1f32], &[1])?.with_grad()?)?;
            s
        }),
    ] {
        let source = f.0.join(format!("{name}.safetensors"));
        store.save(&source).await?;
        let p = Placement::from_archive(
            SourceArchive::open(&source).await?,
            vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
        )?;
        assert!(p.builder(DType::F32)?.contains("weight")?);
        p.resolve(None)?;
        let output = f.0.join(format!("rejected-{name}")).join("model.safetensors");
        assert!(
            p.export(
                &output,
                ExportRequest::Bf16 {
                    buffer_bytes: 7,
                    metadata: &BTreeMap::new()
                }
            )
            .await
            .is_err()
        );
        assert!(!output.parent().unwrap().exists());
        assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    }
    Ok(())
}
async fn regions_and_export(device: Device, label: &str, described: bool) -> Result<()> {
    let dir = std::env::temp_dir().join(format!("clumsy-streamed-export-{}-{label}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let blocks = (0..6)
        .map(|i| clumsy_compute::encoding::Q8_0 {
            scale: clumsy_tensor::F16::from_f32(0.5),
            codes: [(i / 2 + 1) as i8; 32],
        })
        .collect::<Vec<_>>();
    let store = VarStore::new();
    store.insert_quantized_parameter(
        "packed",
        clumsy_tensor::quantized::from_blocks(&blocks, &Device::Cpu)
            .await?
            .reshape(&[3, 2, 32])?
            .with_dequant_dtype(DType::BF16)?,
    )?;
    let parent_bytes = clumsy_tensor::quantized::encoded_bytes(&store.get("packed")?).await?;
    if described {
        store.declare_held("packed", Held::entire(&[3, 2, 32]))?;
    }
    let source = f.0.join("packed.safetensors");
    store.save(&source).await?;
    let full = store.info()[0].clone();
    let p = Placement::with_state(
        SourceArchive::open(&source).await?,
        store.info(),
        BTreeMap::new(),
        vec![PlacementOwner::new("compute", device.clone(), 68)],
    )?;
    for i in 0..3 {
        p.declare_leading_region(&format!("experts.{i}.weight"), &full, i..i + 1, &[2, 32])?;
    }
    assert!(p.declare_leading_region("overlap", &full, 0..1, &[2, 32]).is_err());
    assert!(p.declare_leading_region("wrong", &full, 2..3, &[2, 31]).is_err());
    // A tensor that holds a part of a larger value has no regions to give.
    let part = StateInfo {
        held: Some(Held::new(&[6, 2, 32], [(0, 0..3)])?),
        ..full.clone()
    };
    let told = p.declare_leading_region("part", &part, 0..1, &[2, 32]).unwrap_err();
    assert!(told.to_string().contains("a part of a larger value"), "{told:#}");
    let vb = p.builder(DType::BF16)?;
    let mut layers = Vec::with_capacity(3);
    for i in 0..3 {
        layers.push(linear_b(32, 2, false, vb.pp(format!("experts.{i}"))).await?);
    }
    p.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    #[cfg(feature = "ggml")]
    let input = Tensor::from_slice(&[BF16::ONE; 32], &[1, 32])?;
    for i in [0, 1, 2, 0] {
        #[cfg(feature = "ggml")]
        {
            let result = layers[i].forward_single(&input).await?.to_device(&Device::Cpu).await?;
            assert_eq!(result.as_slice::<BF16>()?, [BF16::from_f32(16. * (i as f32 + 1.)); 2]);
        }
        #[cfg(not(feature = "ggml"))]
        {
            let weight = layers[i].weight().acquire().await?;
            assert_eq!(
                clumsy_tensor::quantized::encoded_bytes(&weight).await?,
                parent_bytes[i * 68..(i + 1) * 68]
            );
            weight.finish().await?;
        }
        assert!(p.stats()?.cache.allocated_bytes[0] <= 68);
    }
    assert_eq!(
        p.stats()?.source.payload_bytes,
        4 * 68,
        "each miss reads one expert, not the 204-byte parent"
    );
    assert!(p.stats()?.cache.reused_allocations >= 3);
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 32,
            out_features: 2,
            bias: false,
            activation: Default::default(),
        })?
        .scoped("experts.0"),
        DType::BF16,
    );
    let output = f.0.join("checkpoint");
    let report = p
        .export(
            &output,
            ExportRequest::Model {
                options: ExportOptions {
                    shard_bytes: 80,
                    buffer_bytes: 17,
                },
                model: &spec,
            },
        )
        .await?;
    assert_eq!(report.tensors, 3);
    assert_eq!(report.shards, 3);
    assert_eq!(report.payload_bytes, 204);
    assert_eq!(report.buffer_bytes, 17);
    assert!(report.directory_sync_error.is_none());
    assert_eq!(p.stats()?.source.payload_bytes, 7 * 68);
    let loaded = VarStore::load(&output, Device::Cpu, LoadMode::Inference).await?;
    // A region is a value of its own, and says it is whole where its source said so.
    for info in loaded.info() {
        assert_eq!(info.held, described.then(|| Held::entire(&[2, 32])), "{}", info.name);
    }
    for i in 0..3 {
        let value = loaded.get(&format!("experts.{i}.weight"))?;
        assert_eq!(value.dtype(), DType::BF16);
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&value).await?,
            parent_bytes[i * 68..(i + 1) * 68]
        );
    }
    let model = Model::load(
        &output,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&model.store().get("experts.0.weight")?).await?,
        parent_bytes[..68]
    );
    #[cfg(feature = "ggml")]
    assert_eq!(
        model.forward_single(&input).await?[0].as_slice::<BF16>()?,
        [BF16::from_f32(16.); 2]
    );
    // A second generation can export entirely absent state without reacquiring it.
    p.trim_evictable().await?;
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    let previous = fs::read(&report.index)?;
    p.export(
        &output,
        ExportRequest::Model {
            options: ExportOptions {
                shard_bytes: 10,
                buffer_bytes: 11,
            },
            model: &spec,
        },
    )
    .await?;
    assert_ne!(fs::read(&report.index)?, previous);
    assert!(output.join("generation-1").is_dir());
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    let accepted = fs::read(&report.index)?;
    let index: serde_json::Value = serde_json::from_slice(&accepted)?;
    for key in [MODEL_METADATA_KEY, STATE_METADATA_KEY] {
        let schema: serde_json::Value = serde_json::from_str(index["metadata"][key].as_str().unwrap())?;
        assert!(schema.get("groups").is_none() && schema.get("placement").is_none());
    }
    // Source failure cannot replace the published index or previous generations.
    fs::OpenOptions::new().write(true).open(&source)?.set_len(8)?;
    assert!(
        p.export(
            &output,
            ExportRequest::Model {
                options: ExportOptions::default(),
                model: &spec
            }
        )
        .await
        .is_err()
    );
    assert_eq!(fs::read(&report.index)?, accepted);
    let preserved = Model::load(
        &output,
        Device::Cpu,
        LoadMode::Inference,
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&preserved.store().get("experts.0.weight")?).await?,
        parent_bytes[..68]
    );
    #[cfg(feature = "ggml")]
    assert_eq!(
        preserved.forward_single(&input).await?[0].as_slice::<BF16>()?,
        [BF16::from_f32(16.); 2]
    );
    println!(
        "STREAMED_EXPORT_PASS {label}: 68-byte expert misses, 17-byte export buffer, absent-state export, prior index preserved"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_regions_and_bounded_export() -> Result<()> {
    regions_and_export(Device::Cpu, "cpu", false).await?;
    regions_and_export(Device::Cpu, "cpu-described", true).await
}
#[clumsy_compute_macros::test]
async fn mixed_native_block_alignments_survive_streamed_export() -> Result<()> {
    use clumsy_compute::encoding::Q8_0;
    let dir = std::env::temp_dir().join(format!("clumsy-streamed-alignment-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let store = VarStore::new();
    store.insert_quantized_parameter(
        "a",
        clumsy_tensor::quantized::from_blocks(
            &[Q8_0 {
                codes: [3; 32],
                scale: clumsy_tensor::F16::ONE,
            }; 2],
            &Device::Cpu,
        )
        .await?,
    )?;
    store.insert_quantized_parameter(
        "b",
        clumsy_tensor::quantized::from_blocks(
            &[Q8_0 {
                codes: [5; 32],
                scale: clumsy_tensor::F16::ONE,
            }],
            &Device::Cpu,
        )
        .await?,
    )?;
    store.insert_constant("c", Tensor::from_slice(&[7u8], &[1])?)?;
    for name in ["fp8a", "fp8b"] {
        let fp8 = clumsy_tensor::quantized::with_fp8_scale(
            &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 15], &[3, 5])?,
            0.5,
        )
        .await?;
        store.insert_quantized_parameter(name, fp8)?;
    }
    let input = f.0.join("source.safetensors");
    store.save(&input).await?;
    let p = Placement::with_state(
        SourceArchive::open(input).await?,
        store.info(),
        BTreeMap::new(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 128)],
    )?;
    let vb = p.builder(DType::F32)?;
    for name in ["a", "b", "c", "fp8a", "fp8b"] {
        assert!(vb.contains(name)?);
    }
    p.resolve(None)?;
    let output = f.0.join("export");
    let report = p
        .export(
            &output,
            ExportRequest::Shards {
                options: ExportOptions {
                    shard_bytes: 128,
                    buffer_bytes: 7,
                },
                metadata: &Default::default(),
            },
        )
        .await?;
    assert_eq!(report.shards, 3);
    assert_eq!(report.payload_bytes, 165);
    let archive = SourceArchive::open(&output).await?;
    assert_eq!(archive.tensor("a")?.offset % 2, 0);
    assert_eq!(archive.tensor("b")?.offset % 2, 0);
    for name in ["fp8a", "fp8b"] {
        assert_eq!(archive.tensor(name)?.offset % 16, 0);
    }
    let loaded = VarStore::from_archive(archive, Device::Cpu, LoadMode::Inference).await?;
    for (name, code, blocks) in [("a", 3u8, 2), ("b", 5, 1)] {
        let value = loaded.get(name)?;
        let mut expected = [code; 34];
        expected[..2].copy_from_slice(&clumsy_tensor::F16::ONE.to_bits().to_le_bytes());
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&value).await?,
            expected.repeat(blocks)
        );
        #[cfg(feature = "ggml")]
        assert_eq!(
            clumsy_tensor::quantized::dequantize::<f32>(&value)
                .await?
                .as_slice::<f32>()?,
            vec![f32::from(code); blocks * 32]
        );
    }
    for name in ["fp8a", "fp8b"] {
        let tensor = loaded.get(name)?;
        // Owned loading satisfies the scaled-FP8 base alignment; the exact value is the allocator's.
        assert!(tensor.storage().alignment() >= 16);
        assert_eq!(tensor.storage().num_bytes(), 31);
        assert_eq!(
            clumsy_tensor::quantized::dequantize::<f32>(&tensor)
                .await?
                .as_slice::<f32>()?,
            [0.5; 15]
        );
    }
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP Q8 images"]
async fn native_regions_and_bounded_export() -> Result<()> {
    regions_and_export(Device::cuda(0)?, "cuda", false).await?;
    regions_and_export(Device::hip(0)?, "hip", false).await
}

#[clumsy_compute_macros::test]
async fn aliases_and_presence_only_dependencies_survive_export() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("clumsy-streamed-alias-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::from_slice(&[2f32], &[1, 1])?)?;
    store.insert_parameter("present", TensorMut::from_slice(&[3f32], &[1])?)?;
    store.alias("tied", "weight")?;
    let path = f.0.join("source.safetensors");
    store.save(&path).await?;
    let p = Placement::with_state(
        SourceArchive::open(&path).await?,
        store.info(),
        store.aliases(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 4)],
    )?;
    let vb = p.builder(DType::F32)?;
    assert!(vb.contains("present")?);
    let bindings = BTreeMap::from([("weight".into(), "tied".into())]);
    let _layer = linear_b(1, 1, false, vb.with_bindings(&bindings)?).await?;
    p.resolve(None)?;
    let output = f.0.join("export");
    p.export(
        &output,
        ExportRequest::Shards {
            options: ExportOptions {
                shard_bytes: 4,
                buffer_bytes: 1,
            },
            metadata: &Default::default(),
        },
    )
    .await?;
    let loaded = VarStore::load(&output, Device::Cpu, LoadMode::Inference).await?;
    assert!(loaded.contains("present")?);
    assert!(loaded.get("tied")?.shares_storage(&loaded.get("weight")?));
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn publication_failure_removes_only_its_unpublished_generation() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("clumsy-streamed-publication-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let store = VarStore::new();
    store.insert_parameter("weight", TensorMut::from_slice(&[2f32], &[1, 1])?)?;
    let source = f.0.join("source.safetensors");
    store.save(&source).await?;
    let p = Placement::new(
        SourceArchive::open(source).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 4)],
    )?;
    let _layer = linear_b(1, 1, false, p.builder(DType::F32)?).await?;
    p.resolve(None)?;
    let output = f.0.join("export");
    fs::create_dir(&output)?;
    let destination = output.join("model.safetensors.index.json");
    fs::create_dir(&destination)?;
    fs::write(destination.join("existing"), b"preserve")?;
    assert!(
        p.export(
            &output,
            ExportRequest::Shards {
                options: ExportOptions {
                    shard_bytes: 4,
                    buffer_bytes: 1
                },
                metadata: &Default::default()
            }
        )
        .await
        .is_err()
    );
    assert_eq!(
        p.stats()?.source.payload_bytes,
        4,
        "failure occurs after writing the shard"
    );
    assert_eq!(fs::read(destination.join("existing"))?, b"preserve");
    assert!(!output.join("generation-1").exists());
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn single_file_export_keeps_metadata_aliases_and_odd_encoded_values_without_acquiring_weights() -> Result<()> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("single-file-export-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let store = VarStore::new();
    store.insert_parameter("dense", TensorMut::from_slice(&[2f32], &[1])?)?;
    store.alias("tied", "dense")?;
    for name in ["fp8a", "fp8b"] {
        store.insert_quantized_parameter(
            name,
            clumsy_tensor::quantized::with_fp8_scale(
                &Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 15], &[3, 5])?,
                0.5,
            )
            .await?,
        )?;
    }
    let source = f.0.join("source.safetensors");
    store.save(&source).await?;
    let p = Placement::from_archive(
        SourceArchive::open(&source).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
    )?;
    let vb = p.builder(DType::F32)?;
    for name in ["tied", "fp8a", "fp8b"] {
        assert!(vb.contains(name)?);
    }
    p.resolve(None)?;
    let output = f.0.join("output").join("model.safetensors");
    let metadata = BTreeMap::from([("example.v1".into(), std::rc::Rc::from("{\"asset\":\"exact\\ntext\"}"))]);
    let copy = |buffer_bytes| ExportRequest::File {
        buffer_bytes,
        metadata: &metadata,
        encoding: EncodingPolicy::Copy,
        observer: None,
    };
    assert!(p.export(&output, copy(0)).await.is_err());
    assert!(!output.exists());
    for suffix in ["json", "gguf"] {
        let invalid = output.with_extension(suffix);
        assert!(p.export(&invalid, copy(7)).await.is_err());
        assert!(!invalid.exists());
    }
    let report = p.export(&output, copy(7)).await?;
    assert_eq!(report.index, output);
    assert_eq!(report.shards, 1);
    assert_eq!(report.tensors, 3);
    assert_eq!(report.payload_bytes, 66);
    assert_eq!(report.buffer_bytes, 7);
    assert!(report.directory_sync_error.is_none());
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    assert_eq!(p.stats()?.source.payload_bytes, 66);
    assert_eq!(fs::read_dir(output.parent().unwrap())?.count(), 1);
    let archive = SourceArchive::open(&output).await?;
    assert_eq!(archive.state_metadata()?, metadata);
    assert_eq!(archive.inspect_state()?.aliases, store.aliases());
    let loaded = VarStore::from_archive(archive, Device::Cpu, LoadMode::Inference).await?;
    assert!(loaded.get("tied")?.shares_storage(&loaded.get("dense")?));
    assert_eq!(loaded.get("dense")?.as_slice::<f32>()?, [2.]);
    for name in ["fp8a", "fp8b"] {
        assert_eq!(
            clumsy_tensor::quantized::dequantize::<f32>(&loaded.get(name)?)
                .await?
                .as_slice::<f32>()?,
            [0.5; 15]
        );
    }
    let accepted = fs::read(&output)?;
    assert!(p.export(&output, copy(7)).await.is_err());
    assert!(p.export(&source, copy(7)).await.is_err());
    assert_eq!(p.stats()?.source.payload_bytes, 66);
    assert_eq!(fs::read(&output)?, accepted);
    fs::OpenOptions::new().write(true).open(&source)?.set_len(8)?;
    let failed = output.with_file_name("failed.safetensors");
    assert!(p.export(&failed, copy(7)).await.is_err());
    assert!(!failed.exists());
    assert_eq!(fs::read_dir(output.parent().unwrap())?.count(), 1);
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn single_file_quantization_encodes_canonical_weights_and_preserves_protected_aliases() -> Result<()> {
    check_quantized_export::<clumsy_compute::encoding::Q8_0>(clumsy_nn::Direct::from_name("q8_0")?).await?;
    check_quantized_export::<clumsy_compute::encoding::Q4_K>(clumsy_nn::Direct::from_name("q4_k")?).await
}

#[test]
fn retired_export_formats_are_rejected() {
    assert!(clumsy_nn::Direct::from_name("q8s8g16").is_err());
    assert!(serde_json::from_str::<clumsy_tensor::QuantizedFormat>(r#""cq.q8s8.g16.v1""#).is_err());
}

#[cfg(feature = "ggml")]
async fn check_quantized_export<B: clumsy_tensor::EncodedBlock>(quantization: QuantizedFormat) -> Result<()> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("quantized-export-{}-{}", B::FORMAT.name(), std::process::id()));
    fs::create_dir(&dir)?;
    let f = Fixture(dir);
    let store = VarStore::for_training()?;
    let width = B::FORMAT.block_values().max(64);
    let shape = [2, width];
    let data = (0..2 * width)
        .map(|i| BF16::from_f32((i as f32 - 31.) / 19.))
        .collect::<Vec<_>>();
    let declarations = [("projection", DType::F32), ("projection_shared", DType::F64)];
    for (name, dtype) in declarations {
        store.insert_parameter(name, TensorMut::from_slice(&data, &shape)?.with_grad_dtype(dtype)?)?;
    }
    store.alias("projection_tied", "projection")?;
    store.alias("embedding", "projection_shared")?;
    store.insert_parameter("norm", TensorMut::from_slice(&[1f32; 32], &[32])?)?;
    let source = f.0.join("source.safetensors");
    store.save(&source).await?;
    let original = fs::read(&source)?;
    let p = Placement::from_archive(
        SourceArchive::open(&source).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
    )?;
    let vb = p.builder(DType::BF16)?;
    for name in ["projection_tied", "embedding", "norm"] {
        assert!(vb.contains(name)?);
    }
    p.resolve(None)?;
    let select: fn(&str) -> bool = |name| name.starts_with("projection");
    let metadata = BTreeMap::from([("example.v1".into(), std::rc::Rc::from("retained"))]);
    let encode = |select| ExportRequest::File {
        buffer_bytes: 7,
        metadata: &metadata,
        encoding: EncodingPolicy::Selected {
            format: quantization,
            select,
        },
        observer: None,
    };
    let output = f.0.join("bundle.safetensors");
    let report = p.export(&output, encode(select)).await?;
    assert_eq!(
        (report.tensors, report.quantized_tensors, report.payload_bytes),
        (3, 1, (B::FORMAT.bytes_for_shape(&shape)? + 2 * data.len() + 128) as u64)
    );
    assert_eq!(report.buffer_bytes, 7);
    assert_eq!(p.stats()?.cache.allocated_bytes, [0]);
    let archive = SourceArchive::open(&output).await?;
    assert_eq!(archive.state_metadata()?, metadata);
    let loaded = VarStore::from_archive(archive, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(loaded.aliases(), store.aliases());
    let state = loaded.info();
    for (name, dtype) in declarations {
        assert_eq!(
            state
                .iter()
                .find(|v| v.name.as_ref() == name)
                .and_then(|v| v.gradient_dtype),
            Some(dtype)
        );
    }
    let value = loaded.get("projection")?;
    assert_eq!(value.quantization(), Some(B::FORMAT));
    assert_eq!(value.dtype(), DType::BF16);
    let reference = clumsy_tensor::quantized::quantize::<B>(&store.get("projection")?.detach()).await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&value).await?,
        clumsy_tensor::quantized::encoded_bytes(&reference).await?
    );
    assert_eq!(
        clumsy_tensor::quantized::dequantize::<f32>(&value)
            .await?
            .as_slice::<f32>()?,
        clumsy_tensor::quantized::dequantize::<f32>(&reference)
            .await?
            .as_slice::<f32>()?
    );
    // Consume the exported [N, K] weight in its usual transposed orientation.
    let mut activation = vec![BF16::from_f32(0.); width];
    activation[7] = BF16::from_f32(1.);
    activation[40] = BF16::from_f32(-0.5);
    let input = Tensor::from_slice(&activation, &[1, width])?;
    let expected = clumsy_tensor::quantized::dequantize::<BF16>(&reference).await?;
    let expected = expected
        .as_slice::<BF16>()?
        .chunks_exact(width)
        .map(|row| BF16::from_f32(row[7].to_f32() - 0.5 * row[40].to_f32()))
        .collect::<Vec<_>>();
    assert_eq!(
        input.matmul(&value.transpose(0, 1)?, None).await?.as_slice::<BF16>()?,
        expected
    );
    assert!(value.shares_storage(&loaded.get("projection_tied")?));
    assert!(
        loaded
            .get("embedding")?
            .shares_storage(&loaded.get("projection_shared")?)
    );
    for name in ["embedding", "norm"] {
        assert!(!loaded.get(name)?.quantization().is_some());
        assert_eq!(
            to_le_bytes(&loaded.get(name)?).await?,
            to_le_bytes(&store.get(name)?).await?
        );
    }
    let accepted = fs::read(&output)?;
    assert!(p.export(&output, encode(select)).await.is_err());
    assert_eq!(fs::read(&output)?, accepted);
    let failed = f.0.join("wide-gradient.safetensors");
    let error = p
        .export(
            &failed,
            encode(|name| matches!(name, "projection_shared" | "embedding")),
        )
        .await
        .expect_err("packed weights cannot retain a declared F64 gradient");
    assert!(
        error.to_string().contains("unsupported gradient declaration"),
        "{error:#}"
    );
    assert!(!failed.exists());
    for (index, tensor) in [
        Tensor::from_slice(&data[..31], &[1, 31])?,
        Tensor::from_slice(&[1f32; 32], &[1, 32])?,
        reference,
    ]
    .into_iter()
    .enumerate()
    {
        let invalid = VarStore::new();
        if tensor.quantization().is_some() {
            invalid.insert_quantized_parameter("projection", tensor)?;
        } else {
            invalid.insert_parameter("projection", TensorMut::copy(&tensor).await?)?;
        }
        let path = f.0.join(format!("invalid-{index}.safetensors"));
        invalid.save(&path).await?;
        let p = Placement::from_archive(
            SourceArchive::open(&path).await?,
            vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
        )?;
        assert!(p.builder(DType::BF16)?.contains("projection")?);
        p.resolve(None)?;
        let failed = f.0.join("failed.safetensors");
        assert!(p.export(&failed, encode(select)).await.is_err());
        assert!(!failed.exists());
    }
    let empty = f.0.join("empty.safetensors");
    assert!(p.export(&empty, encode(|_| false)).await.is_err());
    assert!(!empty.exists());
    assert_eq!(fs::read(&source)?, original);
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn encoding_policy_mixes_codecs_and_reconciles_canonical_aliases() -> Result<()> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("mixed-export-{}", std::process::id()));
    fs::create_dir(&directory)?;
    let fixture = Fixture(directory);
    let store = VarStore::new();
    let data = (0..512)
        .map(|index| BF16::from_f32((index as f32 - 231.) / 97.))
        .collect::<Vec<_>>();
    for name in ["early", "late", "shared"] {
        store.insert_parameter(name, TensorMut::from_slice(&data, &[2, 256])?)?;
    }
    store.alias("late_alias", "late")?;
    store.alias("embedding", "shared")?;
    let source = fixture.0.join("source.safetensors");
    store.save(&source).await?;
    let original = fs::read(&source)?;
    let placement = Placement::from_archive(
        SourceArchive::open(&source).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
    )?;
    let builder = placement.builder(DType::BF16)?;
    for name in ["early", "late_alias", "embedding"] {
        assert!(builder.contains(name)?);
    }
    placement.resolve(None)?;
    let policy = |info: &StateInfo| {
        let mut decision = match info.name.as_ref() {
            "early" | "shared" => ExportDecision::encode(QuantizedFormat::Q4_K, "early layer"),
            "late" | "late_alias" => ExportDecision::encode(QuantizedFormat::Q6_K, "late layer"),
            _ => ExportDecision::retain("protected weight"),
        };
        decision.role = Some("projection".into());
        decision.layer = Some(if info.name.starts_with("late") { 2 } else { 0 });
        Ok(decision)
    };
    let control = ExportControl::new();
    let output = fixture.0.join("mixed.safetensors");
    let report = placement
        .export(
            &output,
            ExportRequest::File {
                buffer_bytes: 7,
                metadata: &BTreeMap::new(),
                encoding: EncodingPolicy::Custom(&policy),
                observer: Some(&control),
            },
        )
        .await?;
    assert_eq!(report.quantized_tensors, 2);
    let status = control.snapshot();
    assert_eq!(status.stage, ExportStage::Published);
    assert_eq!(status.completed_tensors, report.tensors);
    assert_eq!(status.completed_bytes, report.payload_bytes);
    let plan = status.plan.unwrap();
    assert_eq!(plan.payload_bytes, report.payload_bytes);
    assert_eq!(plan.quantized_tensors, 2);
    let protected = plan
        .tensors
        .iter()
        .find(|tensor| tensor.name.as_ref() == "shared")
        .unwrap();
    assert!(!protected.newly_quantized);
    assert_eq!(protected.aliases.as_ref(), &[Box::<str>::from("embedding")]);
    assert!(protected.reason.contains("embedding"));
    let loaded = VarStore::from_archive(SourceArchive::open(&output).await?, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(loaded.get("early")?.quantization(), Some(QuantizedFormat::Q4_K));
    assert_eq!(loaded.get("late")?.quantization(), Some(QuantizedFormat::Q6_K));
    assert!(loaded.get("late")?.shares_storage(&loaded.get("late_alias")?));
    assert!(loaded.get("shared")?.shares_storage(&loaded.get("embedding")?));
    assert_eq!(
        to_le_bytes(&loaded.get("embedding")?).await?,
        to_le_bytes(&store.get("shared")?).await?
    );
    assert_eq!(fs::read(&source)?, original);

    let conflicting = |info: &StateInfo| {
        Ok(ExportDecision::encode(
            if info.name.as_ref() == "late_alias" {
                QuantizedFormat::Q5_K
            } else {
                QuantizedFormat::Q4_K
            },
            "explicit selection",
        ))
    };
    let rejected = fixture.0.join("conflicting.safetensors");
    let error = placement
        .export(
            &rejected,
            ExportRequest::File {
                buffer_bytes: 7,
                metadata: &BTreeMap::new(),
                encoding: EncodingPolicy::Custom(&conflicting),
                observer: None,
            },
        )
        .await
        .expect_err("one canonical storage cannot receive contradictory encodings");
    assert!(error.to_string().contains("conflicting export encodings"));
    assert!(!rejected.exists());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn observed_export_cancels_before_publication_and_preserves_a_published_result() -> Result<()> {
    struct CancelAt {
        control: ExportControl,
        stage: ExportStage,
    }
    impl ExportObserver for CancelAt {
        fn observe(&self, status: &ExportStatus) {
            self.control.observe(status);
            if status.stage == self.stage
                && status.plan.is_some()
                && (self.stage != ExportStage::Writing || status.completed_tensors > 0)
            {
                self.control.cancel();
            }
        }
        fn is_cancelled(&self) -> bool {
            self.control.is_cancelled()
        }
    }
    fn assert_thread_safe<T: Send + Sync>() {}
    assert_thread_safe::<ExportControl>();
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!("observed-export-{}", std::process::id()));
    fs::create_dir(&directory)?;
    let fixture = Fixture(directory);
    let store = VarStore::new();
    store.insert_parameter("first", TensorMut::from_slice(&[1f32; 32], &[2, 16])?)?;
    store.insert_parameter("second", TensorMut::from_slice(&[2f32; 32], &[2, 16])?)?;
    let source = fixture.0.join("source.safetensors");
    store.save(&source).await?;
    let original = fs::read(&source)?;
    let placement = Placement::from_archive(
        SourceArchive::open(&source).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 0)],
    )?;
    for name in ["first", "second"] {
        assert!(placement.builder(DType::F32)?.contains(name)?);
    }
    placement.resolve(None)?;
    for (index, stage) in [
        ExportStage::Planning,
        ExportStage::Writing,
        ExportStage::Publishing,
        ExportStage::Published,
    ]
    .into_iter()
    .enumerate()
    {
        let observer = CancelAt {
            control: ExportControl::new(),
            stage,
        };
        let output = fixture.0.join(format!("cancel-{index}.safetensors"));
        let result = placement
            .export(
                &output,
                ExportRequest::File {
                    buffer_bytes: 7,
                    metadata: &BTreeMap::new(),
                    encoding: EncodingPolicy::Copy,
                    observer: Some(&observer),
                },
            )
            .await;
        assert!(observer.control.is_cancelled());
        if stage == ExportStage::Published {
            let report = result?;
            assert_eq!(observer.control.snapshot().stage, ExportStage::Published);
            assert_eq!(observer.control.snapshot().completed_tensors, 2);
            assert_eq!(report.payload_bytes, 256);
            let loaded =
                VarStore::from_archive(SourceArchive::open(&output).await?, Device::Cpu, LoadMode::Inference).await?;
            assert_eq!(loaded.get("second")?.as_slice::<f32>()?, &[2f32; 32]);
        } else {
            assert!(result.unwrap_err().is::<ExportCancelled>());
            assert!(!output.exists());
        }
        assert!(
            !fs::read_dir(&fixture.0)?.any(|entry| entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("generation-"))
        );
    }
    assert_eq!(fs::read(source)?, original);
    Ok(())
}
