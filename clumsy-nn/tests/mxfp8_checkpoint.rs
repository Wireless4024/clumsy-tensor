//! Compressed-tensors MXFP8 storage and unquantized-activation execution.
use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
    QuantizedFormat,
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
    collections::BTreeMap,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("clumsy-mxfp8-{}-{label}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;
fn tensors() -> Tensors {
    BTreeMap::from([
        (
            "proj.weight".into(),
            (
                Dtype::F8_E4M3,
                vec![3, 96],
                [0x38u8, 0x40, 0xb8]
                    .into_iter()
                    .flat_map(|code| vec![code; 96])
                    .collect(),
            ),
        ),
        (
            "proj.weight_scale".into(),
            (Dtype::U8, vec![3, 3], vec![125, 128, 131, 126, 129, 132, 127, 130, 133]),
        ),
        (
            "dense.unused".into(),
            (Dtype::F32, vec![1], 7f32.to_le_bytes().to_vec()),
        ),
    ])
}
fn checkpoint(path: &Path, values: &Tensors) -> Result<()> {
    let tensors = values
        .iter()
        .map(|(name, (dtype, shape, bytes))| Ok((name.clone(), TensorView::new(*dtype, shape.clone(), bytes)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    safetensors::tensor::serialize_to_file(&tensors, None, path)?;
    Ok(())
}

fn config() -> Value {
    json!({"model_type": "fixture", "quantization_config": {
        "quant_method": "compressed-tensors", "format": "mxfp8-quantized",
        "quantization_status": "compressed", "kv_cache_scheme": null,
        "global_compression_ratio": null, "ignore": ["lm_head"],
        "config_groups": {"group_0": {
            "targets": ["Linear"], "format": "mxfp8-quantized",
            "input_activations": null, "output_activations": null,
            "weights": {"num_bits": 8, "type": "float", "symmetric": true,
                "group_size": 32, "strategy": "group", "dynamic": false,
                "scale_dtype": "torch.uint8", "zp_dtype": null,
                "actorder": null, "block_structure": null,
                "observer": "mse", "observer_kwargs": {"algorithm": "reference"}}
        }}
    }})
}

#[test]
fn compressed_mxfp8_configuration_is_supported() -> Result<()> {
    let parsed = HfFp8Config::from_model_json(&config())?;
    assert!(parsed.is_some());
    Ok(())
}

#[test]
fn compressed_mxfp8_rejects_incompatible_policies() -> Result<()> {
    let base = config();
    for (pointer, value) in [
        ("/quantization_config/format", json!("mixed-precision")),
        ("/quantization_config/quantization_status", json!("frozen")),
        ("/quantization_config/kv_cache_scheme", json!({"num_bits": 8})),
        (
            "/quantization_config/config_groups/group_0/input_activations",
            json!({"dynamic": true}),
        ),
        (
            "/quantization_config/config_groups/group_0/output_activations",
            json!({"num_bits": 8}),
        ),
        (
            "/quantization_config/config_groups/group_0/format",
            json!("nvfp4-pack-quantized"),
        ),
        (
            "/quantization_config/config_groups/group_0/targets",
            json!(["re:.*proj"]),
        ),
        ("/quantization_config/config_groups/group_0/weights/num_bits", json!(4)),
        ("/quantization_config/config_groups/group_0/weights/type", json!("int")),
        (
            "/quantization_config/config_groups/group_0/weights/group_size",
            json!(64),
        ),
        (
            "/quantization_config/config_groups/group_0/weights/strategy",
            json!("tensor"),
        ),
        (
            "/quantization_config/config_groups/group_0/weights/symmetric",
            json!(false),
        ),
        (
            "/quantization_config/config_groups/group_0/weights/dynamic",
            json!(true),
        ),
        (
            "/quantization_config/config_groups/group_0/weights/scale_dtype",
            json!("torch.float32"),
        ),
        (
            "/quantization_config/config_groups/group_0/weights/actorder",
            json!("group"),
        ),
        (
            "/quantization_config/config_groups/group_0/weights/block_structure",
            json!([1, 32]),
        ),
    ] {
        let mut changed = base.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        assert!(HfFp8Config::from_model_json(&changed).is_err(), "accepted {pointer}");
    }
    let mut upstream = base;
    let weights = upstream["quantization_config"]["config_groups"]["group_0"]["weights"]
        .as_object_mut()
        .unwrap();
    weights.remove("observer");
    weights.remove("observer_kwargs");
    weights.insert("zp_dtype".into(), json!("torch.uint8"));
    assert!(HfFp8Config::from_model_json(&upstream)?.is_some());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn compressed_mxfp8_pairing_policy_and_roundtrips() -> Result<()> {
    let fixture = Fixture::new("roundtrip")?;
    let path = fixture.0.join("model.safetensors");
    let values = tensors();
    checkpoint(&path, &values)?;
    let json = config();
    let parsed = HfFp8Config::from_model_json(&json)?.unwrap();
    let source = SourceArchive::open(&path).await?.with_hf_fp8(&parsed)?;
    assert_eq!(source.stats().payload_bytes, 0);
    let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 4096)])?;
    let builder = placement.builder(DType::F32)?.pp("proj");
    assert!(
        linear_b(
            96,
            3,
            false,
            builder
                .clone()
                .with_fp8_compute(clumsy_tensor::Fp8Scale::DynamicGroups)?
        )
        .await
        .is_err()
    );
    let layer = linear_b(96, 3, false, builder).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let lease = layer.weight().acquire().await?;
    let layout = Fp8BlockLayout::new(3, 96, Fp8Grid::Row32)?;
    assert_eq!(lease.quantization(), Some(QuantizedFormat::BlockScaledF8E4M3FN(layout)));
    let parts = clumsy_tensor::quantized::fp8_block_parts(&lease).await?;
    assert_eq!(parts.0, values["proj.weight"].2);
    assert_eq!(parts.1, [0.25, 2., 16., 0.5, 4., 32., 1., 8., 64.]);
    lease.finish().await?;
    let mut input = vec![0f32; 96];
    input[31] = 0.53125;
    input[32] = 1.0625;
    input[64] = -0.3125;
    let input = Tensor::from_slice(&input, &[1, 96])?;
    let output = layer.forward_single(&input).await?;
    assert_eq!(output.as_slice::<f32>()?, [-2.7421875, -10.96875, 10.96875]);

    let external = fixture.0.join("external");
    placement
        .export(
            &external,
            ExportRequest::HfFp8 {
                options: ExportOptions {
                    shard_bytes: 160,
                    buffer_bytes: 4,
                },
                config: &json,
            },
        )
        .await?;
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(external.join("config.json"))?)?,
        json
    );
    let mut exported = SourceArchive::open(&external).await?;
    assert_eq!(exported.tensors().len(), values.len());
    for (name, (dtype, shape, bytes)) in &values {
        assert_eq!(exported.tensor(name)?.dtype, *dtype);
        assert_eq!(exported.tensor(name)?.shape.as_ref(), shape.as_slice());
        assert_eq!(
            &to_le_bytes(&exported.load_tensor(name, &Device::Cpu).await?).await?,
            bytes
        );
    }
    let reloaded = Placement::new(
        exported.with_hf_fp8(&parsed)?,
        vec![PlacementOwner::new("cpu", Device::Cpu, 4096)],
    )?;
    let replay = linear_b(96, 3, false, reloaded.builder(DType::F32)?.pp("proj")).await?;
    reloaded.resolve(None)?;
    reloaded.materialize_resident().await?;
    assert_eq!(
        to_le_bytes(&replay.forward_single(&input).await?).await?,
        to_le_bytes(&output).await?
    );

    let native = fixture.0.join("native");
    placement
        .export(
            &native,
            ExportRequest::Shards {
                options: ExportOptions {
                    shard_bytes: 160,
                    buffer_bytes: 4,
                },
                metadata: &Default::default(),
            },
        )
        .await?;
    let source = SourceArchive::open(&native).await?;
    let single = fixture.0.join("native.safetensors");
    placement
        .export(
            &single,
            ExportRequest::File {
                buffer_bytes: 4,
                metadata: &Default::default(),
                encoding: EncodingPolicy::Copy,
                observer: None,
            },
        )
        .await?;
    let bundled = VarStore::load(&single, Device::Cpu, LoadMode::Inference).await?;
    let sharded = VarStore::load(&native, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(
        clumsy_tensor::quantized::fp8_block_parts(&bundled.get("proj.weight")?).await?,
        clumsy_tensor::quantized::fp8_block_parts(&sharded.get("proj.weight")?).await?
    );
    let native = Placement::from_archive(source, vec![PlacementOwner::new("cpu", Device::Cpu, 4096)])?;
    let replay = linear_b(96, 3, false, native.builder(DType::F32)?.pp("proj")).await?;
    native.resolve(None)?;
    native.materialize_resident().await?;
    assert_eq!(
        to_le_bytes(&replay.forward_single(&input).await?).await?,
        to_le_bytes(&output).await?
    );
    assert!(
        native
            .export(
                fixture.0.join("unsupported-native-hf"),
                ExportRequest::HfFp8 {
                    options: ExportOptions::default(),
                    config: &json
                }
            )
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn compressed_mxfp8_rejects_malformed_storage() -> Result<()> {
    let fixture = Fixture::new("malformed")?;
    let parsed = HfFp8Config::from_model_json(&config())?.unwrap();
    for case in 0..11 {
        let mut values = tensors();
        match case {
            0 => {
                values.remove("proj.weight_scale");
            }
            1 => {
                values.get_mut("proj.weight_scale").unwrap().1 = vec![1, 9];
            }
            2 => {
                values.get_mut("proj.weight_scale").unwrap().0 = Dtype::F8_E8M0;
            }
            3 => {
                values.get_mut("proj.weight").unwrap().0 = Dtype::U8;
            }
            4 => {
                values.get_mut("proj.weight").unwrap().0 = Dtype::F8_E5M2;
            }
            5 => {
                values.get_mut("proj.weight").unwrap().1 = vec![3, 1, 96];
            }
            6 => {
                values.get_mut("proj.weight").unwrap().1 = vec![32, 9];
            }
            7 => {
                values.insert("proj.weight_zero_point".into(), (Dtype::U8, vec![1], vec![0]));
            }
            8 => {
                values.insert("other.weight_scale".into(), (Dtype::U8, vec![1], vec![127]));
            }
            9 => {
                let value = values.remove("proj.weight_scale").unwrap();
                values.insert("proj.weight_scale_inv".into(), value);
            }
            10 => {
                values.insert(
                    "proj.input_scale".into(),
                    (Dtype::F32, vec![1], 1f32.to_le_bytes().to_vec()),
                );
            }
            _ => unreachable!(),
        }
        let path = fixture.0.join(format!("{case}.safetensors"));
        checkpoint(&path, &values)?;
        assert!(
            SourceArchive::open(&path).await?.with_hf_fp8(&parsed).is_err(),
            "accepted malformed case {case}"
        );
    }
    let path = fixture.0.join("shape.safetensors");
    checkpoint(&path, &tensors())?;
    let source = SourceArchive::open(&path).await?.with_hf_fp8(&parsed)?;
    let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 4096)])?;
    assert!(
        linear_b(32, 9, false, placement.builder(DType::F32)?.pp("proj"))
            .await
            .is_err()
    );
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    for (targets, ignore) in [(json!(["other"]), json!([])), (json!(["Linear"]), json!(["proj"]))] {
        let mut json = config();
        json["quantization_config"]["config_groups"]["group_0"]["targets"] = targets;
        json["quantization_config"]["ignore"] = ignore;
        let parsed = HfFp8Config::from_model_json(&json)?.unwrap();
        assert!(SourceArchive::open(&path).await?.with_hf_fp8(&parsed).is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn compressed_mxfp8_scale_exponents_are_exact_and_finite() -> Result<()> {
    let fixture = Fixture::new("exponents")?;
    let parsed = HfFp8Config::from_model_json(&config())?.unwrap();
    for code in [0u8, 127, 254, 255] {
        let mut values = tensors();
        values.get_mut("proj.weight_scale").unwrap().2.fill(code);
        let path = fixture.0.join(format!("{code}.safetensors"));
        checkpoint(&path, &values)?;
        let source = SourceArchive::open(&path).await?.with_hf_fp8(&parsed)?;
        let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, 4096)])?;
        let layer = linear_b(96, 3, false, placement.builder(DType::F32)?.pp("proj")).await?;
        placement.resolve(None)?;
        let loaded = placement.materialize_resident().await;
        if code == 255 {
            assert!(loaded.is_err());
        } else {
            loaded?;
            let lease = layer.weight().acquire().await?;
            let expected = match code {
                0 => f32::from_bits(0x00400000),
                127 => 1.,
                254 => f32::from_bits(0x7f000000),
                _ => unreachable!(),
            };
            assert_eq!(
                clumsy_tensor::quantized::fp8_block_parts(&lease).await?.1,
                vec![expected; 9]
            );
            lease.finish().await?;
        }
    }
    Ok(())
}
