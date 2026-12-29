//! Exact HF pairing, native persistence and bounded external inventory export.
use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
};
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::{
    Dtype,
    tensor::TensorView,
};
use serde_json::{
    Value,
    json,
};
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-fp8-checkpoint-{}-{label}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn config() -> Value {
    json!({"model_type": "fixture", "tie_word_embeddings": true,
        "vision_config": {"retained": 17}, "quantization_config": {
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
            "dequantize": false, "modules_to_not_convert": ["vision", "unserialized.module"]}})
}
fn tensorwide_config() -> Value {
    let mut json = config();
    json["quantization_config"]["weight_block_size"] = Value::Null;
    json
}

#[test]
fn hf_tensorwide_configuration_distinguishes_null_from_default() -> Result<()> {
    let mut omitted = config();
    omitted["quantization_config"]
        .as_object_mut()
        .unwrap()
        .remove("weight_block_size");
    let defaulted = HfFp8Config::from_model_json(&omitted)?.unwrap();
    assert_eq!(serde_json::to_value(defaulted)?["weight_block_size"], json!([128, 128]));
    let tensorwide = HfFp8Config::from_model_json(&tensorwide_config())?.unwrap();
    assert!(serde_json::to_value(tensorwide)?["weight_block_size"].is_null());
    let mut unsupported = tensorwide_config();
    unsupported["quantization_config"]["scale_fmt"] = json!("ue8m0");
    assert!(HfFp8Config::from_model_json(&unsupported).is_err());
    let legacy = Fp8BlockLayout::new(3, 129, Fp8Grid::Row128)?;
    let old_json = json!({"rows": 3, "columns": 129, "row_group": 1});
    assert_eq!(serde_json::from_value::<Fp8BlockLayout>(old_json.clone())?, legacy);
    assert_eq!(serde_json::to_value(legacy)?, old_json);
    let rows = Fp8BlockLayout::new(3, 129, Fp8Grid::FullRow)?;
    assert_eq!(serde_json::to_value(rows)?["column_group"], 0);
    assert_eq!(
        serde_json::from_value::<Fp8BlockLayout>(serde_json::to_value(rows)?)?,
        rows
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_fp8_rejects_equal_size_physical_shape_mismatch() -> Result<()> {
    let fixture = Fixture::new("physical-shape")?;
    let mut accepted = Vec::new();
    for (label, json, physical, requested, scale_shape, scale_count) in [
        ("tensorwide", tensorwide_config(), [3, 130], [5, 78], vec![1, 1], 1),
        ("block", config(), [128, 256], [256, 128], vec![1, 2], 2),
    ] {
        assert_eq!(physical.iter().product::<usize>(), requested.iter().product::<usize>());
        let path = fixture.0.join(format!("{label}.safetensors"));
        checkpoint(
            &path,
            Dtype::F32,
            scale_shape,
            &0.5f32.to_le_bytes().repeat(scale_count),
            true,
            true,
            physical.to_vec(),
            Dtype::F8_E4M3,
        )?;
        let config = HfFp8Config::from_model_json(&json)?.unwrap();
        let source = SourceArchive::open(&path).await?.with_hf_fp8(&config)?;
        let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 20)])?;
        let result = linear_b(
            requested[1],
            requested[0],
            false,
            placement.builder(DType::F32)?.pp("proj"),
        )
        .await;
        match result {
            Ok(_) => accepted.push(label),
            Err(error) => assert!(
                format!("{error:#}").contains("HF FP8 weight shape mismatch"),
                "unexpected declaration error: {error:#}"
            ),
        }
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
    }
    assert!(
        accepted.is_empty(),
        "HF FP8 physical shapes were reinterpreted for {accepted:?}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn paired_fp8_target_preserves_weight_and_scale_when_adopting_a_dense_head() -> Result<()> {
    let fixture = Fixture::new("paired-head")?;
    let path = fixture.0.join("target.safetensors");
    let scale = 0.5f32.to_le_bytes();
    checkpoint(
        &path,
        Dtype::F32,
        vec![1],
        &scale,
        true,
        true,
        vec![2, 3],
        Dtype::F8_E4M3,
    )?;
    let config = HfFp8Config::from_model_json(&tensorwide_config())?.unwrap();
    let mut target = SourceArchive::open(path).await?.with_hf_fp8(&config)?;
    let dense = [0x80, 0x3f, 0x00, 0xc0]; // BF16 [1, -2]
    let head = fixture.0.join("head.safetensors");
    fs::write(
        &head,
        safetensors::serialize([("fc.weight", TensorView::new(Dtype::BF16, vec![1, 2], &dense)?)], None)?,
    )?;
    // A rename cannot replace a paired scale or introduce an orphan one.
    for name in ["proj.weight_scale_inv", "head.weight_scale_inv"] {
        assert!(
            target
                .adopt(SourceArchive::open(&head).await?, |_| Some(name.into()))
                .is_err()
        );
    }
    assert_eq!(
        target.adopt(SourceArchive::open(&head).await?, |name| Some(
            format!("head.{name}").into()
        ))?,
        1
    );
    let target = target.with_hf_fp8(&config)?;
    assert_eq!(target.stats().requested_bytes, 0);
    let head_name = target.tensors().get_key_value("head.fc.weight").unwrap().0.clone();
    let placement = Placement::new(target, vec![PlacementOwner::new("cpu", Device::Cpu, 1024)])?;
    let builder = placement.builder(DType::BF16)?;
    let proj = linear_b(3, 2, false, builder.pp("proj")).await?;
    let head = linear_b(2, 1, false, builder.pp("head.fc")).await?;
    placement.resolve(None)?;
    assert!(
        placement
            .report()?
            .groups
            .iter()
            .flat_map(|g| &g.members)
            .any(|n| std::rc::Rc::ptr_eq(n, &head_name))
    );
    placement.materialize_resident().await?;
    let weight = proj.weight().acquire().await?;
    assert_eq!(
        weight.quantization(),
        Some(clumsy_tensor::QuantizedFormat::ScaledF8E4M3FN)
    );
    let bytes = clumsy_tensor::quantized::encoded_bytes(&weight).await?;
    assert_eq!(&bytes[..4], &scale);
    assert_eq!(&bytes[16..], &[0x38; 6]);
    weight.finish().await?;
    let weight = head.weight().acquire().await?;
    assert_eq!(weight.quantization(), None);
    assert_eq!(to_le_bytes(&weight).await?, dense);
    weight.finish().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_tensorwide_pairing_policy_and_external_roundtrip() -> Result<()> {
    let fixture = Fixture::new("tensorwide")?;
    let json = tensorwide_config();
    let config = HfFp8Config::from_model_json(&json)?.unwrap();
    for (index, scale_shape) in [vec![], vec![1], vec![1, 1]].into_iter().enumerate() {
        let path = fixture.0.join(format!("scalar-{index}.safetensors"));
        checkpoint(
            &path,
            Dtype::F32,
            scale_shape,
            &0.5f32.to_le_bytes(),
            true,
            true,
            vec![3, 130],
            Dtype::F8_E4M3,
        )?;
        let source = SourceArchive::open(&path).await?.with_hf_fp8(&config)?;
        assert_eq!(source.stats().payload_bytes, 0, "pairing is metadata-only");
        let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1024)])?;
        let builder = placement.builder(DType::F32)?.pp("proj");
        let layer = linear_b(130, 3, false, builder.clone()).await?;
        let weight = layer.weight().clone();
        let legacy = linear_b(
            130,
            3,
            false,
            builder.with_fp8_compute(clumsy_tensor::Fp8Scale::AbsMax)?,
        )
        .await?;
        placement.resolve(None)?;
        // Native export and training guards run before source reads or output creation.
        let native = fixture.0.join(format!("native-{index}"));
        assert!(
            placement
                .export(
                    &native,
                    ExportRequest::Shards {
                        options: ExportOptions::default(),
                        metadata: &Default::default()
                    }
                )
                .await
                .is_err()
        );
        assert!(!native.exists());
        let metadata =
            std::collections::BTreeMap::from([("test.owner".to_owned(), std::rc::Rc::<str>::from("preserved"))]);
        let with_metadata = fixture.0.join(format!("native-metadata-{index}"));
        let error = placement
            .export(
                &with_metadata,
                ExportRequest::Shards {
                    options: ExportOptions::default(),
                    metadata: &metadata,
                },
            )
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("cannot preserve the HF tensorwide FP8 activation policy"));
        assert!(!with_metadata.exists());
        assert!(
            placement
                .export(
                    &with_metadata,
                    ExportRequest::File {
                        buffer_bytes: 17,
                        metadata: &metadata,
                        encoding: EncodingPolicy::Copy,
                        observer: None
                    }
                )
                .await
                .is_err()
        );
        assert!(!with_metadata.exists());
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
        assert!(placement.materialize_training().await.is_err());
        assert_eq!(placement.stats()?.source.payload_bytes, 0);
        placement.materialize_resident().await?;
        let lease = weight.acquire().await?;
        assert_eq!(
            lease.quantization(),
            Some(clumsy_tensor::QuantizedFormat::ScaledF8E4M3FN)
        );
        let bytes = clumsy_tensor::quantized::encoded_bytes(&lease).await?;
        assert_eq!(&bytes[..4], &0.5f32.to_le_bytes());
        assert_eq!(&bytes[4..16], &[0; 12]);
        assert_eq!(&bytes[16..], &[0x38; 390]);
        lease.finish().await?;
        let mut values = vec![1f32 / 1024.; 130];
        values.extend([448.; 130]);
        let input = Tensor::from_slice(&values, &[2, 130])?;
        let output = layer.forward_single(&input).await?;
        assert_eq!(
            output.as_slice::<f32>()?,
            &[65. / 1024., 65. / 1024., 65. / 1024., 29120., 29120., 29120.]
        );
        assert_eq!(
            &legacy.forward_single(&input).await?.as_slice::<f32>()?[..3],
            &[0.; 3],
            "the fixture distinguishes imported per-row execution from legacy whole-tensor AbsMax"
        );
        let external = fixture.0.join(format!("hf-{index}"));
        let report = placement
            .export(
                &external,
                ExportRequest::HfFp8 {
                    options: ExportOptions {
                        shard_bytes: 512,
                        buffer_bytes: 4,
                    },
                    config: &json,
                },
            )
            .await?;
        assert_eq!(report.tensors, 3);
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(external.join("config.json"))?)?,
            json
        );
        let mut original = SourceArchive::open(&path).await?;
        let mut exported = SourceArchive::open(&external).await?;
        for name in ["proj.weight", "proj.weight_scale_inv", "vision.unused"] {
            assert_eq!(original.tensor(name)?.dtype, exported.tensor(name)?.dtype);
            assert_eq!(original.tensor(name)?.shape, exported.tensor(name)?.shape);
            assert_eq!(
                to_le_bytes(&original.load_tensor(name, &Device::Cpu).await?).await?,
                to_le_bytes(&exported.load_tensor(name, &Device::Cpu).await?).await?
            );
        }
        let reloaded = Placement::new(
            exported.with_hf_fp8(&config)?,
            vec![PlacementOwner::new("cpu", Device::Cpu, 1024)],
        )?;
        let reloaded_layer = linear_b(130, 3, false, reloaded.builder(DType::F32)?.pp("proj")).await?;
        reloaded.resolve(None)?;
        reloaded.materialize_resident().await?;
        assert_eq!(
            to_le_bytes(&reloaded_layer.forward_single(&input).await?).await?,
            to_le_bytes(&output).await?
        );
    }
    println!(
        "HF_TENSORWIDE_ROUNDTRIP_PASS: scalar shapes, non128 geometry, automatic row policy, exact codes/scales, native persistence rejected, HF reload"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_tensorwide_rejects_malformed_and_invalid_scales() -> Result<()> {
    let fixture = Fixture::new("tensorwide-invalid")?;
    let json = tensorwide_config();
    let config = HfFp8Config::from_model_json(&json)?.unwrap();
    for (index, dtype, shape, data, dims) in [
        (0, Dtype::F32, vec![1, 2], vec![0; 8], vec![3, 130]),
        (1, Dtype::F32, vec![1, 1, 1], vec![0; 4], vec![3, 130]),
        (2, Dtype::BF16, vec![1], vec![0; 2], vec![3, 130]),
        (3, Dtype::F32, vec![1], vec![0; 4], vec![0, 130]),
    ] {
        let path = fixture.0.join(format!("malformed-{index}.safetensors"));
        checkpoint(&path, dtype, shape, &data, true, true, dims, Dtype::F8_E4M3)?;
        assert!(SourceArchive::open(&path).await?.with_hf_fp8(&config).is_err());
    }
    for (index, scale) in [0., -0., -1., f32::INFINITY, f32::NAN].into_iter().enumerate() {
        let path = fixture.0.join(format!("invalid-{index}.safetensors"));
        checkpoint(
            &path,
            Dtype::F32,
            vec![1, 1],
            &scale.to_le_bytes(),
            true,
            true,
            vec![3, 130],
            Dtype::F8_E4M3,
        )?;
        let source = SourceArchive::open(&path).await?.with_hf_fp8(&config)?;
        let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1024)])?;
        let _layer = linear_b(130, 3, false, placement.builder(DType::F32)?.pp("proj")).await?;
        placement.resolve(None)?;
        let output = fixture.0.join(format!("rejected-{index}"));
        assert!(
            placement
                .export(
                    &output,
                    ExportRequest::HfFp8 {
                        options: ExportOptions::default(),
                        config: &json
                    }
                )
                .await
                .is_err()
        );
        assert!(!output.exists());
        assert!(placement.materialize_resident().await.is_err());
    }
    Ok(())
}
fn checkpoint(
    path: &Path,
    scale_dtype: Dtype,
    scale_shape: Vec<usize>,
    scales: &[u8],
    include_weight: bool,
    include_scale: bool,
    weight_shape: Vec<usize>,
    weight_dtype: Dtype,
) -> Result<()> {
    let payload = vec![0x38u8; weight_shape.iter().product::<usize>()];
    let vision = [0x80u8, 0x3f, 0x00, 0xc0];
    let mut values = vec![("vision.unused", TensorView::new(Dtype::BF16, vec![2], &vision)?)];
    if include_weight {
        values.push(("proj.weight", TensorView::new(weight_dtype, weight_shape, &payload)?));
    }
    if include_scale {
        values.push((
            "proj.weight_scale_inv",
            TensorView::new(scale_dtype, scale_shape, scales)?,
        ));
    }
    fs::write(path, safetensors::serialize(values, None)?)?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_block_pairing_native_and_external_roundtrip() -> Result<()> {
    let fixture = Fixture::new("roundtrip")?;
    let path = fixture.0.join("model.safetensors");
    checkpoint(
        &path,
        Dtype::F32,
        vec![1, 1],
        &0.5f32.to_le_bytes(),
        true,
        true,
        vec![128, 128],
        Dtype::F8_E4M3,
    )?;
    let json = config();
    let config = HfFp8Config::from_model_json(&json)?.unwrap();
    let source = SourceArchive::open(&path).await?;
    assert_eq!(source.hf_fp8_encoding("proj.weight"), None);
    let source = source.with_hf_fp8(&config)?;
    assert_eq!(source.stats().payload_bytes, 0, "pairing reads only metadata");
    assert_eq!(
        source.tensors().len(),
        3,
        "physical scale/unused dense inventory retained"
    );
    let layout = Fp8BlockLayout::new(128, 128, Fp8Grid::Cell128)?;
    assert_eq!(
        source.hf_fp8_encoding("proj.weight"),
        Some(clumsy_tensor::QuantizedFormat::BlockScaledF8E4M3FN(layout))
    );
    let placement = Placement::new(
        source,
        vec![PlacementOwner::new("cpu", Device::Cpu, layout.byte_len()?.try_into()?)],
    )?;
    let layer = linear_b(128, 128, false, placement.builder(DType::BF16)?.pp("proj")).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let input = Tensor::from_slice(&vec![448f32; 128], &[1, 128])?
        .to_dtype(DType::BF16)
        .await?;
    let output = layer.forward_single(&input).await?.to_dtype(DType::F32).await?;
    assert_eq!(output.as_slice::<f32>()?, &[28672.; 128]);
    let entries = placement.cache_entries()?;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].bytes, layout.byte_len()? as u64);
    let native = fixture.0.join("native");
    let native_report = placement
        .export(
            &native,
            ExportRequest::Shards {
                options: ExportOptions {
                    shard_bytes: 1 << 16,
                    buffer_bytes: 17,
                },
                metadata: &Default::default(),
            },
        )
        .await?;
    assert_eq!(native_report.tensors, 1);
    let loaded = VarStore::load(&native, Device::Cpu, LoadMode::Inference).await?;
    let value = loaded.get("proj.weight")?;
    assert_eq!(
        value.quantization(),
        Some(clumsy_tensor::QuantizedFormat::BlockScaledF8E4M3FN(layout))
    );
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&value).await?;
    assert_eq!(codes, vec![0x38; 128 * 128]);
    assert_eq!(scales, [0.5]);
    let single = fixture.0.join("native.safetensors");
    placement
        .export(
            &single,
            ExportRequest::File {
                buffer_bytes: 17,
                metadata: &Default::default(),
                encoding: EncodingPolicy::Copy,
                observer: None,
            },
        )
        .await?;
    let bundled = VarStore::load(&single, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(
        clumsy_tensor::quantized::fp8_block_parts(&bundled.get("proj.weight")?).await?,
        (codes, scales)
    );
    let reloaded = Placement::from_archive(
        SourceArchive::open(&native).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 16)],
    )?;
    let native_layer = linear_b(128, 128, false, reloaded.builder(DType::BF16)?.pp("proj")).await?;
    reloaded.resolve(None)?;
    reloaded.materialize_resident().await?;
    assert_eq!(
        to_le_bytes(&native_layer.forward_single(&input).await?).await?,
        to_le_bytes(&layer.forward_single(&input).await?).await?
    );
    let external = fixture.0.join("hf");
    let too_small = fixture.0.join("too-small");
    assert!(
        placement
            .export(
                &too_small,
                ExportRequest::HfFp8 {
                    options: ExportOptions {
                        shard_bytes: 1 << 16,
                        buffer_bytes: 3
                    },
                    config: &json
                }
            )
            .await
            .is_err()
    );
    assert!(!too_small.exists());
    let report = placement
        .export(
            &external,
            ExportRequest::HfFp8 {
                options: ExportOptions {
                    shard_bytes: 1 << 16,
                    buffer_bytes: 17,
                },
                config: &json,
            },
        )
        .await?;
    assert_eq!(report.tensors, 3);
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(external.join("config.json"))?)?,
        json
    );
    let mut original = SourceArchive::open(&path).await?;
    let mut exported = SourceArchive::open(&external).await?;
    for name in ["proj.weight", "proj.weight_scale_inv", "vision.unused"] {
        assert_eq!(original.tensor(name)?.dtype, exported.tensor(name)?.dtype);
        assert_eq!(original.tensor(name)?.shape, exported.tensor(name)?.shape);
        assert_eq!(
            to_le_bytes(&original.load_tensor(name, &Device::Cpu).await?).await?,
            to_le_bytes(&exported.load_tensor(name, &Device::Cpu).await?).await?,
            "{name}: byte preservation"
        );
    }
    assert!(exported.with_hf_fp8(&config).is_ok());
    let index_before = fs::read(&report.index)?;
    let mut wrong_config = json.clone();
    wrong_config["vision_config"]["retained"] = json!(99);
    assert!(
        placement
            .export(
                &external,
                ExportRequest::HfFp8 {
                    options: ExportOptions::default(),
                    config: &wrong_config
                }
            )
            .await
            .is_err()
    );
    assert_eq!(fs::read(&report.index)?, index_before);
    println!(
        "HF_FP8_ROUNDTRIP_PASS: exact code/scale bytes, native identity, unused BF16 tensor, complete config, bounded17-byte export"
    );
    Ok(())
}

#[test]
fn hf_block_accepts_neutral_transformers_export_fields() -> Result<()> {
    for modules in [Value::Null, json!([])] {
        let mut json = config();
        json["quantization_config"]["scale_fmt"] = json!("float");
        json["quantization_config"]["modules_to_convert"] = modules.clone();
        let parsed = HfFp8Config::from_model_json(&json)?.unwrap();
        let serialized = serde_json::to_value(parsed)?;
        assert_eq!(serialized["scale_fmt"], "float");
        assert_eq!(serialized["modules_to_convert"], modules);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_block_rejects_malformed_pairs_and_configuration() -> Result<()> {
    let fixture = Fixture::new("invalid")?;
    let json = config();
    let config = HfFp8Config::from_model_json(&json)?.unwrap();
    for (index, weight, scale, shape, scale_dtype, scale_shape, scale_bytes, dtype) in [
        (
            0,
            true,
            false,
            vec![128, 128],
            Dtype::F32,
            vec![1, 1],
            vec![0; 4],
            Dtype::F8_E4M3,
        ),
        (
            1,
            false,
            true,
            vec![128, 128],
            Dtype::F32,
            vec![1, 1],
            vec![0; 4],
            Dtype::F8_E4M3,
        ),
        (
            2,
            true,
            true,
            vec![127, 128],
            Dtype::F32,
            vec![1, 1],
            vec![0; 4],
            Dtype::F8_E4M3,
        ),
        (
            3,
            true,
            true,
            vec![128, 128],
            Dtype::BF16,
            vec![1, 1],
            vec![0; 2],
            Dtype::F8_E4M3,
        ),
        (
            4,
            true,
            true,
            vec![128, 128],
            Dtype::F32,
            vec![1, 2],
            vec![0; 8],
            Dtype::F8_E4M3,
        ),
        (
            5,
            true,
            true,
            vec![128, 128],
            Dtype::F32,
            vec![1, 1],
            vec![0; 4],
            Dtype::F8_E5M2,
        ),
    ] {
        let path = fixture.0.join(format!("invalid-{index}.safetensors"));
        checkpoint(
            &path,
            scale_dtype,
            scale_shape,
            &scale_bytes,
            weight,
            scale,
            shape,
            dtype,
        )?;
        assert!(
            SourceArchive::open(&path).await?.with_hf_fp8(&config).is_err(),
            "malformed case {index}"
        );
    }
    for (field, value) in [
        ("quant_method", json!("fbgemm_fp8")),
        ("activation_scheme", json!("static")),
        ("weight_block_size", json!([1, 128])),
        ("dequantize", json!(true)),
        ("unknown", json!(1)),
        ("scale_fmt", json!("unsupported")),
        ("scale_fmt", Value::Null),
        ("modules_to_convert", json!(["model.embed_tokens"])),
    ] {
        let mut invalid = json.clone();
        invalid["quantization_config"][field] = value;
        assert!(HfFp8Config::from_model_json(&invalid).is_err(), "configuration {field}");
    }
    let path = fixture.0.join("excluded.safetensors");
    checkpoint(
        &path,
        Dtype::F32,
        vec![1, 1],
        &0.5f32.to_le_bytes(),
        true,
        true,
        vec![128, 128],
        Dtype::F8_E4M3,
    )?;
    let mut excluded = json;
    excluded["quantization_config"]["modules_to_not_convert"] = json!(["proj"]);
    assert!(
        SourceArchive::open(&path)
            .await?
            .with_hf_fp8(&HfFp8Config::from_model_json(&excluded)?.unwrap())
            .is_err()
    );
    println!(
        "HF_FP8_REJECTION_PASS: missing/orphan grids, dtype/shape/alignment, unsupported policies, excluded modules"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cold_native_export_rejects_invalid_scales_without_publication() -> Result<()> {
    async fn placement(path: &Path, config: &HfFp8Config) -> Result<Placement> {
        let source = SourceArchive::open(path).await?.with_hf_fp8(config)?;
        assert_eq!(source.stats().payload_bytes, 0);
        let result = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 16)])?;
        let _layer = linear_b(256, 128, false, result.builder(DType::F32)?.pp("proj")).await?;
        result.resolve(None)?;
        Ok(result)
    }
    let fixture = Fixture::new("cold-export")?;
    let config = HfFp8Config::from_model_json(&config())?.unwrap();
    let source = fixture.0.join("valid.safetensors");
    let scales = [0.5f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
    checkpoint(
        &source,
        Dtype::F32,
        vec![1, 2],
        &scales,
        true,
        true,
        vec![128, 256],
        Dtype::F8_E4M3,
    )?;
    let output = fixture.0.join("native");
    let options = ExportOptions {
        shard_bytes: 1 << 16,
        buffer_bytes: 5,
    };
    let request = ExportRequest::Shards {
        options,
        metadata: &Default::default(),
    };
    let report = placement(&source, &config).await?.export(&output, request).await?;
    let index = fs::read(&report.index)?;
    for (number, bad) in [0f32, -1., f32::INFINITY, f32::NAN].into_iter().enumerate() {
        let source = fixture.0.join(format!("invalid-{number}.safetensors"));
        let scales = [0.5f32, bad].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        checkpoint(
            &source,
            Dtype::F32,
            vec![1, 2],
            &scales,
            true,
            true,
            vec![128, 256],
            Dtype::F8_E4M3,
        )?;
        assert!(
            placement(&source, &config)
                .await?
                .export(&output, request)
                .await
                .is_err(),
            "invalid final scale {bad}"
        );
        assert_eq!(
            fs::read(&report.index)?,
            index,
            "failed export preserves the published generation"
        );
    }
    let loaded = VarStore::load(&output, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(
        clumsy_tensor::quantized::fp8_block_parts(&loaded.get("proj.weight")?)
            .await?
            .1,
        [0.5, 2.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn native_hf_export_rejects_unrepresentable_aliases() -> Result<()> {
    let fixture = Fixture::new("native-alias")?;
    let store = VarStore::new();
    let weight =
        clumsy_tensor::quantized::quantize_fp8_blockwise(&Tensor::from_slice(&vec![1f32; 128 * 128], &[128, 128])?)
            .await?;
    store.insert_quantized_parameter("shared.weight", weight)?;
    let path = fixture.0.join("native.safetensors");
    store.save(&path).await?;
    let aliases = [("proj.weight".into(), "shared.weight".into())].into_iter().collect();
    let placement = Placement::with_state(
        SourceArchive::open(&path).await?,
        store.info(),
        aliases,
        vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 16)],
    )?;
    let _layer = linear_b(128, 128, false, placement.builder(DType::F32)?.pp("proj")).await?;
    placement.resolve(None)?;
    assert_eq!(placement.cache_entries()?.len(), 1);
    let native_output = fixture.0.join("native-export");
    placement
        .export(
            &native_output,
            ExportRequest::Shards {
                options: ExportOptions::default(),
                metadata: &Default::default(),
            },
        )
        .await?;
    let reloaded = Placement::from_archive(
        SourceArchive::open(&native_output).await?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 16)],
    )?;
    let _layer = linear_b(128, 128, false, reloaded.builder(DType::F32)?.pp("proj")).await?;
    reloaded.resolve(None)?;
    reloaded.materialize_resident().await?;
    assert_eq!(reloaded.cache_entries()?.len(), 1);
    let output = fixture.0.join("hf");
    assert!(
        placement
            .export(
                &output,
                ExportRequest::HfFp8 {
                    options: ExportOptions::default(),
                    config: &config()
                }
            )
            .await
            .is_err()
    );
    assert!(!output.exists());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_adapter_rejects_native_index_metadata() -> Result<()> {
    let fixture = Fixture::new("index-conflict")?;
    let path = fixture.0.join("source.safetensors");
    checkpoint(
        &path,
        Dtype::F32,
        vec![1, 1],
        &0.5f32.to_le_bytes(),
        true,
        true,
        vec![128, 128],
        Dtype::F8_E4M3,
    )?;
    let config = HfFp8Config::from_model_json(&config())?.unwrap();
    for key in [STATE_METADATA_KEY, MODEL_METADATA_KEY] {
        let mut metadata = serde_json::Map::new();
        metadata.insert(key.to_owned(), json!("{}"));
        let index = fixture.0.join("model.safetensors.index.json");
        fs::write(
            &index,
            serde_json::to_vec(&json!({"metadata": metadata, "weight_map": {
            "proj.weight": "source.safetensors", "proj.weight_scale_inv": "source.safetensors", "vision.unused": "source.safetensors"}}))?,
        )?;
        let source = SourceArchive::open(&index).await?;
        assert!(source.with_hf_fp8(&config).is_err(), "native index metadata {key}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn native_encoder_exports_hf_without_requantization() -> Result<()> {
    let fixture = Fixture::new("native-encoder")?;
    let source = Tensor::from_slice(
        &(0..128 * 256)
            .map(|i| ((i % 17) as f32 - 8.) * if i % 256 < 128 { 0.17 } else { 0.53 })
            .collect::<Vec<_>>(),
        &[128, 256],
    )?;
    let encoded = clumsy_tensor::quantized::quantize_fp8_blockwise(&source).await?;
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    let store = VarStore::new();
    store.insert_quantized_parameter("proj.weight", encoded)?;
    store.insert_constant(
        "vision.unused",
        Tensor::from_slice(&[1f32, -2.], &[2])?.to_dtype(DType::BF16).await?,
    )?;
    let path = fixture.0.join("native.safetensors");
    store.save(&path).await?;
    let placement = Placement::with_state(
        SourceArchive::open(&path).await?,
        store.info(),
        Default::default(),
        vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 16)],
    )?;
    let _layer = linear_b(256, 128, false, placement.builder(DType::F32)?.pp("proj")).await?;
    placement.resolve(None)?;
    let output = fixture.0.join("hf");
    let json = config();
    let mut ue8m0 = json.clone();
    ue8m0["quantization_config"]["scale_fmt"] = json!("ue8m0");
    let unsupported = fixture.0.join("native-ue8m0");
    let error = placement
        .export(
            &unsupported,
            ExportRequest::HfFp8 {
                options: ExportOptions::default(),
                config: &ue8m0,
            },
        )
        .await
        .unwrap_err();
    assert!(format!("{error:#}").contains("native HF FP8 export requires"));
    assert!(!unsupported.exists());
    let unsupported_tensorwide = fixture.0.join("native-tensorwide");
    assert!(
        placement
            .export(
                &unsupported_tensorwide,
                ExportRequest::HfFp8 {
                    options: ExportOptions::default(),
                    config: &tensorwide_config()
                }
            )
            .await
            .is_err()
    );
    assert!(!unsupported_tensorwide.exists());
    let report = placement
        .export(
            &output,
            ExportRequest::HfFp8 {
                options: ExportOptions {
                    shard_bytes: 1 << 16,
                    buffer_bytes: 17,
                },
                config: &json,
            },
        )
        .await?;
    assert_eq!(report.tensors, 3);
    let mut exported = SourceArchive::open(&output).await?;
    assert_eq!(exported.tensor("proj.weight")?.dtype, Dtype::F8_E4M3);
    assert_eq!(exported.tensor("proj.weight")?.shape.as_ref(), [128, 256]);
    assert_eq!(
        to_le_bytes(&exported.load_tensor("proj.weight", &Device::Cpu).await?).await?,
        codes
    );
    assert_eq!(exported.tensor("proj.weight_scale_inv")?.shape.as_ref(), [1, 2]);
    assert_eq!(
        to_le_bytes(&exported.load_tensor("proj.weight_scale_inv", &Device::Cpu).await?).await?,
        scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
    );
    assert_eq!(
        to_le_bytes(&exported.load_tensor("vision.unused", &Device::Cpu).await?).await?,
        to_le_bytes(&store.get("vision.unused")?).await?
    );
    assert!(
        exported
            .with_hf_fp8(&HfFp8Config::from_model_json(&json)?.unwrap())
            .is_ok()
    );
    if let Some(path) = std::env::var_os("CLUMSY_FP8_NATIVE_EXPORT") {
        placement
            .export(
                Path::new(&path),
                ExportRequest::HfFp8 {
                    options: ExportOptions::default(),
                    config: &json,
                },
            )
            .await?;
    }
    println!(
        "NATIVE_FP8_HF_EXPORT_PASS: native encoder bytes and F32 scales serialized directly; dense tensor retained"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_export_rejects_monolithic_weights_and_oversized_destination_config() -> Result<()> {
    let fixture = Fixture::new("monolithic")?;
    let path = fixture.0.join("source.safetensors");
    checkpoint(
        &path,
        Dtype::F32,
        vec![1, 1],
        &0.5f32.to_le_bytes(),
        true,
        true,
        vec![128, 128],
        Dtype::F8_E4M3,
    )?;
    let json = config();
    let source = SourceArchive::open(&path)
        .await?
        .with_hf_fp8(&HfFp8Config::from_model_json(&json)?.unwrap())?;
    let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 1 << 16)])?;
    let _layer = linear_b(128, 128, false, placement.builder(DType::F32)?.pp("proj")).await?;
    placement.resolve(None)?;
    let output = fixture.0.join("destination");
    fs::create_dir(&output)?;
    let old = output.join("model.safetensors");
    checkpoint(
        &old,
        Dtype::F32,
        vec![1, 1],
        &0.25f32.to_le_bytes(),
        true,
        true,
        vec![128, 128],
        Dtype::F8_E4M3,
    )?;
    let before = fs::read(&old)?;
    let old_config = serde_json::to_vec(&json)?;
    fs::write(output.join("config.json"), &old_config)?;
    let request = ExportRequest::HfFp8 {
        options: ExportOptions::default(),
        config: &json,
    };
    assert!(
        placement.export(&output, request).await.is_err(),
        "HF prefers a monolithic file over the new index; export must reject that destination"
    );
    assert_eq!(fs::read(&old)?, before);
    assert_eq!(fs::read(output.join("config.json"))?, old_config);
    assert!(!output.join("model.safetensors.index.json").exists());
    assert_eq!(fs::read_dir(&output)?.count(), 2);

    fs::remove_file(old)?;
    let mut padded = old_config;
    padded.resize(1024 * 1024 + 1, b' ');
    fs::write(output.join("config.json"), &padded)?;
    let error = placement
        .export(&output, request)
        .await
        .expect_err("matching JSON still has to fit the sidecar limit");
    assert!(
        format!("{error:#}").contains("config.json exceeds 1048576 bytes"),
        "{error:#}"
    );
    assert_eq!(fs::read(output.join("config.json"))?, padded);
    assert_eq!(fs::read_dir(&output)?.count(), 1);
    Ok(())
}

#[test]
fn hf_fp8_pairs_use_async_loader_with_one_tiny_slot() -> Result<()> {
    clumsy_runtime::run(async {
        let fixture = Fixture::new("async-loader")?;
        for scheme in ["block-f32", "block-ue8m0", "tensor-f32"] {
            let ue8m0 = scheme == "block-ue8m0";
            let tensorwide = scheme == "tensor-f32";
            let (rows, columns) = if tensorwide { (3, 130) } else { (128, 128) };
            let dtype = if tensorwide { DType::F32 } else { DType::BF16 };
            let path = fixture.0.join("model.safetensors");
            let scale_dtype = if ue8m0 { Dtype::F8_E8M0 } else { Dtype::F32 };
            let scale_bytes = if ue8m0 {
                vec![126]
            } else {
                0.5f32.to_le_bytes().to_vec()
            };
            checkpoint(
                &path,
                scale_dtype,
                vec![1, 1],
                &scale_bytes,
                true,
                true,
                vec![rows, columns],
                Dtype::F8_E4M3,
            )?;
            let json = if tensorwide {
                tensorwide_config()
            } else if ue8m0 {
                ue8m0_config()
            } else {
                config()
            };
            let hf = HfFp8Config::from_model_json(&json)?.unwrap();
            let native_bytes = if tensorwide {
                16 + rows * columns
            } else {
                Fp8BlockLayout::new(rows, columns, Fp8Grid::Cell128)?.byte_len()?
            } as u64;
            let physical_bytes = (rows * columns + scale_bytes.len()) as u64;
            let overhead = if tensorwide { 12 } else { 32 + if ue8m0 { 3 } else { 0 } };
            assert_eq!(native_bytes, physical_bytes + overhead);
            for packed in [false, true] {
                let source = SourceArchive::open(&path).await?.with_hf_fp8(&hf)?;
                assert_eq!(source.stats().payload_bytes, 0);
                let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, native_bytes)])?;
                let layer = placement
                    .builder(dtype)?
                    .pp("proj")
                    .with_group("projection", async |vb| linear_b(columns, rows, false, vb).await)
                    .await?;
                let loader = WeightLoader::new(
                    placement.clone(),
                    LoadOptions {
                        slot_bytes: 32,
                        slots_per_owner: 1,
                    },
                )
                .await?;
                placement.resolve(Some(&PlacementProfile {
                    default_residency: Residency::Streamed,
                    staging_bytes: Some(32),
                    weight_blocks: packed.then_some(clumsy_nn::WeightBlocks::compact(native_bytes)?),
                    ..Default::default()
                }))?;
                assert_eq!(placement.stats()?.source.payload_bytes, 0);
                let input = Tensor::from_slice(&vec![448f32; columns], &[1, columns])?
                    .to_dtype(dtype)
                    .await?;
                let output = loader
                    .forward_single(&layer, &input)
                    .await?
                    .to_dtype(DType::F32)
                    .await?;
                assert_eq!(
                    output.as_slice::<f32>()?,
                    vec![224. * columns as f32; rows],
                    "{scheme} packed={packed}"
                );
                let loading = loader.stats()?;
                assert_eq!(loading.staging_bytes, [32]);
                assert_eq!(loading.peak_staging_in_use, [1]);
                assert_eq!(loading.staging_in_use, [0]);
                assert_eq!(loading.pending_replicas, 0);
                assert_eq!(loading.peak_pending_replicas, 1);
                assert!(loading.prepared_groups >= 1);
                let stats = placement.stats()?;
                assert_eq!(
                    stats.source.payload_bytes, physical_bytes,
                    "only payload/grid file reads"
                );
                assert_eq!(stats.cache.reserved_bytes, [0]);
                assert_eq!(stats.cache.peak_allocated_bytes, [native_bytes]);
                assert!(stats.failure.is_none());
                let entries = placement.cache_entries()?;
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].bytes, native_bytes);
            }
        }
        println!(
            "HF_FP8_ASYNC_PLACEMENT_PASS: block F32/UE8M0 and tensorwide F32, packed/unpacked, 32-byte staging, exact admission and source accounting"
        );
        Ok(())
    })
}

fn ue8m0_config() -> Value {
    let mut json = config();
    json["quantization_config"]["scale_fmt"] = json!("ue8m0");
    json
}

async fn ue8m0_placement(path: &Path, shape: &[usize]) -> Result<(Placement, Weight)> {
    let config = HfFp8Config::from_model_json(&ue8m0_config())?.unwrap();
    let source = SourceArchive::open(path).await?.with_hf_fp8(&config)?;
    assert_eq!(source.stats().payload_bytes, 0, "pairing remains metadata-only");
    let layout = Fp8BlockLayout::new(shape[0], shape[1], Fp8Grid::Cell128)?;
    let placement = Placement::new(
        source,
        vec![PlacementOwner::new("cpu", Device::Cpu, layout.byte_len()? as u64)],
    )?;
    let weight = placement
        .builder(DType::BF16)?
        .with_group("projection", async |vb| {
            vb.get_weight(shape, "proj.weight", Default::default()).await
        })
        .await?;
    placement.resolve(None)?;
    Ok((placement, weight))
}

#[clumsy_compute_macros::test]
async fn hf_ue8m0_preserves_codes_and_external_bytes_with_native_f32_scales() -> Result<()> {
    let fixture = Fixture::new("ue8m0-roundtrip")?;
    let path = fixture.0.join("model.safetensors");
    let shape = [128, 512];
    let codes = (0..shape.iter().product::<usize>())
        .map(|i| i as u8)
        .collect::<Vec<_>>();
    let scale_codes = [0u8, 1, 126, 254];
    let expected = [0x0040_0000u32, 0x0080_0000, 0x3f00_0000, 0x7f00_0000].map(f32::from_bits);
    let dense = [0x80u8, 0x3f, 0, 0xc0];
    fs::write(
        &path,
        safetensors::serialize(
            [
                ("proj.weight", TensorView::new(Dtype::F8_E4M3, shape.to_vec(), &codes)?),
                (
                    "proj.weight_scale_inv",
                    TensorView::new(Dtype::F8_E8M0, vec![1, 4], &scale_codes)?,
                ),
                ("vision.unused", TensorView::new(Dtype::BF16, vec![2], &dense)?),
            ],
            None,
        )?,
    )?;
    let (placement, weight) = ue8m0_placement(&path, &shape).await?;
    let options = ExportOptions {
        shard_bytes: 1 << 15,
        buffer_bytes: 5,
    };
    let native = fixture.0.join("native");
    placement
        .export(
            &native,
            ExportRequest::Shards {
                options,
                metadata: &Default::default(),
            },
        )
        .await?;
    let loaded = VarStore::load(&native, Device::Cpu, LoadMode::Inference).await?;
    let (native_codes, native_scales) = clumsy_tensor::quantized::fp8_block_parts(&loaded.get("proj.weight")?).await?;
    assert_eq!(native_codes, codes);
    assert_eq!(native_scales, expected);
    placement.materialize_resident().await?;
    let value = weight.acquire().await?;
    let (resident_codes, resident_scales) = clumsy_tensor::quantized::fp8_block_parts(&value).await?;
    assert_eq!(resident_codes, codes, "including NaN and signed-zero weight codes");
    assert_eq!(resident_scales, expected, "UE8M0 zero code is 2^-127, not zero");
    value.finish().await?;
    let external = fixture.0.join("hf");
    let report = placement
        .export(
            &external,
            ExportRequest::HfFp8 {
                options,
                config: &ue8m0_config(),
            },
        )
        .await?;
    assert!(report.shards >= 2, "weight and scale cross shards");
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(external.join("config.json"))?)?,
        ue8m0_config()
    );
    let mut original = SourceArchive::open(&path).await?;
    let mut exported = SourceArchive::open(&external).await?;
    for (name, tensor) in original.tensors().clone() {
        assert_eq!(exported.tensor(&name)?.dtype, tensor.dtype);
        assert_eq!(exported.tensor(&name)?.shape, tensor.shape);
        assert_eq!(
            to_le_bytes(&original.load_tensor(&name, &Device::Cpu).await?).await?,
            to_le_bytes(&exported.load_tensor(&name, &Device::Cpu).await?).await?,
            "{name}"
        );
    }
    let (reloaded, weight) = ue8m0_placement(&external, &shape).await?;
    reloaded.materialize_resident().await?;
    let value = weight.acquire().await?;
    assert_eq!(
        clumsy_tensor::quantized::fp8_block_parts(&value).await?,
        (codes, expected.to_vec())
    );
    value.finish().await?;
    println!(
        "HF_UE8M0_ROUNDTRIP_PASS: exact codes and HF bytes, F32 native grids, endpoint scales, sharded reload, five-byte export buffer"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn hf_ue8m0_rejects_mismatched_containers_and_nan_before_publication() -> Result<()> {
    let fixture = Fixture::new("ue8m0-invalid")?;
    let hf = HfFp8Config::from_model_json(&ue8m0_config())?.unwrap();
    for (i, dtype, shape, bytes) in [
        (0, Dtype::F32, vec![1, 2], vec![0u8; 8]),
        (1, Dtype::U8, vec![1, 2], vec![127u8; 2]),
        (2, Dtype::F8_E8M0, vec![2, 1], vec![127u8; 2]),
    ] {
        let path = fixture.0.join(format!("container-{i}.safetensors"));
        checkpoint(&path, dtype, shape, &bytes, true, true, vec![128, 256], Dtype::F8_E4M3)?;
        assert!(SourceArchive::open(&path).await?.with_hf_fp8(&hf).is_err());
    }
    let path = fixture.0.join("nan.safetensors");
    checkpoint(
        &path,
        Dtype::F8_E8M0,
        vec![1, 2],
        &[126, 255],
        true,
        true,
        vec![128, 256],
        Dtype::F8_E4M3,
    )?;
    let float = HfFp8Config::from_model_json(&config())?.unwrap();
    assert!(
        SourceArchive::open(&path).await?.with_hf_fp8(&float).is_err(),
        "float config cannot reinterpret UE8M0"
    );
    let (placement, _) = ue8m0_placement(&path, &[128, 256]).await?;
    assert!(placement.materialize_resident().await.is_err());
    for external in [false, true] {
        let (placement, _) = ue8m0_placement(&path, &[128, 256]).await?;
        let output = fixture.0.join(if external { "bad-hf" } else { "bad-native" });
        let options = ExportOptions {
            shard_bytes: 1 << 16,
            buffer_bytes: 5,
        };
        let request = if external {
            ExportRequest::HfFp8 {
                options,
                config: &ue8m0_config(),
            }
        } else {
            ExportRequest::Shards {
                options,
                metadata: &Default::default(),
            }
        };
        let result = placement.export(&output, request).await;
        assert!(format!("{:#}", result.unwrap_err()).contains("UE8M0 scale must be finite"));
        assert!(!output.exists(), "invalid source must not publish an export");
    }
    Ok(())
}
