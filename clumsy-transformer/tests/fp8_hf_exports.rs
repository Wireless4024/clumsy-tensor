//! Load-only qualification of genuine Transformers exports; no logits or PPL.
//! Generate fixtures with tools/fp8-hf-export-fixtures.py and set CLUMSY_FP8_HF_EXPORTS.
#![allow(dead_code)] // Manual external-fixture checks retain their helpers.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
    QuantizedFormat,
};
use clumsy_nn::{
    DType,
    Device,
    HfFp8Config,
    Placement,
    PlacementOwner,
    ResidencyState,
    SourceArchive,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::{
    AutoTransformerModel,
    decoder::DecoderConfig,
};
use serde_json::{
    Value,
    json,
};
use std::{
    fs,
    path::Path,
};

async fn load(directory: &Path) -> Result<Value> {
    let json: Value = serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
    let mxfp8 = json["quantization_config"]["format"] == "mxfp8-quantized";
    let tensorwide = json["quantization_config"]
        .get("weight_block_size")
        .is_some_and(Value::is_null);
    let encoding = |shape: &[usize]| -> Result<(QuantizedFormat, usize)> {
        if tensorwide {
            Ok((QuantizedFormat::ScaledF8E4M3FN, 16 + shape.iter().product::<usize>()))
        } else {
            let layout = if mxfp8 {
                Fp8BlockLayout::new(shape[0], shape[1], Fp8Grid::Row32)?
            } else {
                Fp8BlockLayout::new(shape[0], shape[1], Fp8Grid::Cell128)?
            };
            Ok((QuantizedFormat::BlockScaledF8E4M3FN(layout), layout.byte_len()?))
        }
    };
    let model = AutoTransformerModel::from_pretrained(
        directory.to_str().context("fixture path UTF8")?,
        Device::Cpu,
        DecoderConfig {
            max_seq_len: 8,
            ..Default::default()
        },
    )
    .await?;
    ensure!(model.model_type() == "qwen3_5_text", "incorrect model registration");
    ensure!(model.info(0)?.seq_len == 0, "load-only probe must leave sequence empty");
    let source = SourceArchive::open(directory).await?;
    let physical_tensors = source.tensors().len();
    let fp8 = source
        .tensors()
        .iter()
        .filter(|(_, tensor)| tensor.dtype == safetensors::Dtype::F8_E4M3)
        .map(|(name, tensor)| (name.clone(), tensor.shape.clone()))
        .collect::<Vec<_>>();
    let dense = ["model.embed_tokens.weight", "lm_head.weight"]
        .into_iter()
        .map(|name| {
            let tensor = source.tensor(name)?;
            ensure!(tensor.dtype == safetensors::Dtype::BF16, "dense control dtype: {name}");
            Ok((name, tensor.shape.iter().product::<usize>() as u64 * 2))
        })
        .collect::<Result<Vec<_>>>()?;
    drop(source);
    let stats = model.placement().stats()?;
    ensure!(
        stats.failure.is_none() && stats.active_leases == 0,
        "loading did not complete cleanly"
    );
    let entries = model.placement().cache_entries()?;
    ensure!(
        entries.iter().all(|entry| entry.state == ResidencyState::Ready),
        "nonready resident weights"
    );
    ensure!(
        !entries
            .iter()
            .any(|entry| entry.name.ends_with(".weight_scale_inv") || entry.name.ends_with(".weight_scale")),
        "scale grid became a model parameter"
    );
    for (name, shape) in &fp8 {
        ensure!(shape.len() == 2, "FP8 matrix rank");
        let (_, bytes) = encoding(shape)?;
        let matches = entries.iter().filter(|entry| &entry.name == name).collect::<Vec<_>>();
        ensure!(
            matches.len() == 1 && matches[0].bytes == bytes as u64,
            "FP8 packed resident extent differs: {name}"
        );
    }
    for (name, bytes) in dense {
        let matches = entries
            .iter()
            .filter(|entry| entry.name.as_ref() == name)
            .collect::<Vec<_>>();
        ensure!(
            matches.len() == 1 && matches[0].bytes == bytes,
            "dense resident extent differs: {name}"
        );
    }
    let mut representative = Value::Null;
    if let Some((name, shape)) = fp8.first() {
        let config = HfFp8Config::from_model_json(&json)?.context("missing FP8 config")?;
        let mut source = SourceArchive::open(directory).await?.with_hf_fp8(&config)?;
        let suffix = if mxfp8 { "weight_scale" } else { "weight_scale_inv" };
        let scale_name = format!("{}.{suffix}", name.strip_suffix(".weight").unwrap());
        let scales = source.load_tensor(&scale_name, &Device::Cpu).await?;
        let expected_scales = if mxfp8 {
            to_le_bytes(&scales)
                .await?
                .into_iter()
                .map(|code| clumsy_compute::F8E8M0FNU::from_bits(code).to_f32())
                .collect::<Vec<_>>()
        } else {
            scales.to_dtype(DType::F32).await?.as_slice::<f32>()?.to_vec()
        };
        let expected_codes = to_le_bytes(&source.load_tensor(name, &Device::Cpu).await?).await?;
        let (format, bytes) = encoding(shape)?;
        let placement = Placement::new(source, vec![PlacementOwner::new("cpu", Device::Cpu, bytes as u64)])?;
        let weight = placement
            .builder(DType::BF16)?
            .with_group("probe", async |builder| {
                builder.get_weight(shape, name, Default::default()).await
            })
            .await?;
        placement.resolve(None)?;
        placement.materialize_resident().await?;
        let lease = weight.acquire().await?;
        ensure!(lease.quantization() == Some(format), "resident encoding changed");
        let (codes, scales) = if tensorwide {
            let bytes = clumsy_tensor::quantized::encoded_bytes(&lease).await?;
            ensure!(bytes[4..16].iter().all(|&byte| byte == 0), "scalar reserved header");
            (bytes[16..].to_vec(), vec![f32::from_le_bytes(bytes[..4].try_into()?)])
        } else {
            clumsy_tensor::quantized::fp8_block_parts(&lease).await?
        };
        ensure!(codes == expected_codes, "resident FP8 codes changed");
        ensure!(
            scales == expected_scales && scales.iter().all(|x| x.is_finite() && *x > 0.),
            "resident scale grid changed"
        );
        representative = json!({"name": name, "code_bytes": codes.len(), "scales": scales});
        lease.finish().await?;
    }
    Ok(json!({"physical_tensors": physical_tensors, "fp8_matrices": fp8.len(),
        "resident_entries": entries.len(), "stats": stats, "representative": representative}))
}

#[clumsy_compute_macros::test]
#[ignore = "optional HF exports: python clumsy-transformer/tests/fixture.py fp8"]
async fn external_hf_random_qwen_exports_load_without_forward() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/fp8/exports");
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    ensure!(
        manifest["schema"] == "clumsy.fp8.hf-export-fixtures.v1",
        "fixture schema"
    );
    let cases = manifest["cases"].as_array().context("fixture cases")?;
    // Current importer expectations belong to the consumer, so retained genuine
    // fixtures remain usable when their producer recorded an older support set.
    let supported = [
        "dense-bf16",
        "block128",
        "block128-sharded",
        "block128-empty-extra",
        "block128-skip-gate",
        "tensorwide",
        "ue8m0",
    ];
    for required in supported {
        ensure!(
            cases.iter().filter(|case| case["name"] == required).count() == 1,
            "missing/duplicate supported fixture: {required}"
        );
    }
    let mut results = Vec::new();
    let mut failures = Vec::new();
    let mut loaded = 0;
    for case in cases {
        let name = case["name"].as_str().context("case name")?;
        let expected = supported.contains(&name);
        if case["status"] != "exported" {
            if expected {
                failures.push(format!("{name}: supported fixture did not export"));
            }
            results.push(json!({"name": name, "status": "producer_failed", "producer_error": case["error"]}));
            continue;
        }
        match load(&root.join(name)).await {
            Ok(details) => {
                loaded += 1;
                if expected && (details["fp8_matrices"] == 0) != (name == "dense-bf16") {
                    failures.push(format!("{name}: FP8/dense inventory differs from the case"));
                }
                if !expected {
                    failures.push(format!("{name}: unsupported format unexpectedly loaded"));
                }
                results.push(json!({"name": name, "status": "loaded", "details": details}));
            }
            Err(error) => {
                let error = format!("{error:#}");
                if expected {
                    failures.push(format!("{name}: {error}"));
                } else if let Some(required) = case["expected_error"].as_str()
                    && !error.contains(required)
                {
                    failures.push(format!("{name}: wrong rejection: {error}"));
                }
                results.push(json!({"name": name, "status": "rejected", "error": error}));
            }
        }
    }
    ensure!(loaded > 0, "no fixture loaded");
    let report = json!({"schema": "clumsy.fp8.hf-load.v1", "device": "cpu", "forward_executed": false,
        "producer_versions": manifest["versions"], "producer_training_steps": manifest["training"]["completed_steps"],
        "cases": results, "failures": failures});
    if let Ok(path) = std::env::var("CLUMSY_FP8_HF_LOAD_REPORT") {
        fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    println!("HF_FP8_LOAD_REPORT {report}");
    ensure!(failures.is_empty(), "HF export load qualification failed: {failures:?}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "optional HF exports: python clumsy-transformer/tests/fixture.py fp8"]
async fn external_compressed_mxfp8_qwen_exports_load_without_forward() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/fp8/mxfp8");
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    ensure!(manifest["schema"] == "clumsy.fp8.mxfp8-reference.v1", "fixture schema");
    ensure!(
        manifest["model_export"]["model_forward_executed"] == false,
        "load-only producer contract"
    );
    let exports = manifest["model_export"]["exports"]
        .as_array()
        .context("model exports missing")?;
    ensure!(exports.len() == 2, "expected ordinary and sharded exports");
    let mut results = Vec::new();
    for case in exports {
        let name = case["name"].as_str().context("model export name")?;
        let path = root.join(case["path"].as_str().context("model export path")?);
        let details = load(&path).await?;
        ensure!(
            details["fp8_matrices"].as_u64().is_some_and(|n| n > 0),
            "no MXFP8 matrices loaded"
        );
        results.push(json!({"name": name, "status": "loaded", "details": details}));
    }
    let report = json!({"schema": "clumsy.fp8.mxfp8-model-load.v1", "forward_executed": false, "cases": results});
    if let Some(path) = std::env::var_os("CLUMSY_MXFP8_LOAD_REPORT") {
        fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    println!("MXFP8_MODEL_LOAD {report}");
    Ok(())
}
