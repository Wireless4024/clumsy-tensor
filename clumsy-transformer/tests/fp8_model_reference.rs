//! Compare FP8 model forward math with HF and report its distinct BF16 gradient boundary.
#![allow(dead_code)] // Manual external-fixture checks retain their helpers.

use clumsy_compute::encoding::QuantizedFormat;
use clumsy_nn::{
    DType,
    Device,
    Fp8Scale,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_transformer::Logits;
use clumsy_transformer::TransformerModel;
use clumsy_transformer::decoder::{
    DecoderConfig,
    DecoderStep,
    KvFormat,
    LaneStep,
    TokenModel,
};
use clumsy_transformer::smollm::smollm3::{
    Config,
    ForwardPoint,
    Model,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::BTreeMap,
    path::Path,
};
mod support;

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    #[serde(deserialize_with = "support::tokens")]
    labels: Vec<U24>,
    parameters: Vec<String>,
}

#[derive(Default, Serialize)]
struct Comparison {
    elements: usize,
    maximum_absolute_error: f32,
    maximum_error_over_dense_budget: f32,
    outside_dense_budget: usize,
    worst_element: Option<(usize, f32, f32)>,
}

async fn compare(actual: &Tensor, expected: &Tensor) -> Result<Comparison> {
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    assert_eq!(actual.dtype(), expected.dtype());
    let actual = actual
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let expected = expected
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let mut result = Comparison::default();
    for (index, (&actual, &expected)) in actual
        .as_slice::<f32>()?
        .iter()
        .zip(expected.as_slice::<f32>()?.iter())
        .enumerate()
    {
        anyhow::ensure!(
            actual.is_finite() && expected.is_finite(),
            "nonfinite reference comparison"
        );
        let error = (actual - expected).abs();
        // The existing Smol BF16 HF comparison budget is retained as a reported
        // ruler. Unlike forward math, the FP8 intermediate cotangents differ.
        let budget = 3e-5 + 3e-5 * expected.abs();
        result.elements += 1;
        if error > result.maximum_absolute_error {
            result.maximum_absolute_error = error;
            result.worst_element = Some((index, actual, expected));
        }
        result.maximum_error_over_dense_budget = result.maximum_error_over_dense_budget.max(error / budget);
        result.outside_dense_budget += usize::from(error > budget);
    }
    Ok(result)
}

async fn trace(model: &Model, tokens: &[U24], logits: &Tensor, name: &str, directory: &Path) -> Result<()> {
    let mut points = Vec::new();
    let traced = clumsy_nn::no_grad(async {
        let count = u32::try_from(tokens.len())?;
        let lanes = [LaneStep {
            lane: 0,
            position: 0,
            tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }];
        let step = DecoderStep {
            block_size: count,
            max_seq_len: count,
            lanes: &lanes,
        };
        let mut cache = model
            .allocate_cache(
                DecoderConfig {
                    lane_count: 1,
                    max_seq_len: count,
                    block_size: count,
                    ..Default::default()
                }
                .cache_layout()?,
            )
            .await?;
        model
            .forward_batch(
                &mut cache,
                &step,
                Logits::All,
                Some(|point: ForwardPoint, value: &Tensor| {
                    points.push((point.name(), value.clone()));
                }),
            )
            .await
    })
    .await?;
    assert_eq!(
        compare(&traced, logits).await?.maximum_absolute_error,
        0.,
        "observing changed forward arithmetic"
    );
    let mut values = Vec::new();
    for (point, value) in points {
        let dims = value.layout().dims().collect::<Vec<_>>();
        let value = value
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?
            .contiguous()
            .await?;
        let data = value.as_slice::<f32>()?.to_vec();
        values.push(serde_json::json!({ "point": point, "shape": dims, "values": data }));
    }
    std::fs::create_dir_all(directory)?;
    std::fs::write(
        directory.join(format!("{name}.json")),
        serde_json::to_string_pretty(&values)?,
    )?;
    Ok(())
}

mod fixtures;

#[clumsy_compute_macros::test]
#[ignore = "optional FP8 training references: python clumsy-transformer/tests/fixture.py fp8"]
async fn external_fp8_model_hf_reference() -> Result<()> {
    let device = Device::from_env()?;
    let dense = "smollm3/training.json";
    let pinned: serde_json::Value = fixtures::json(dense)?;
    let mut reports = Vec::new();
    let mut failures = Vec::new();
    for (name, metadata_path, format) in [
        ("dense", dense, None),
        ("e4", "fp8/e4-training.json", Some(QuantizedFormat::ScaledF8E4M3FN)),
        ("e5", "fp8/e5-training.json", Some(QuantizedFormat::ScaledF8E5M2)),
    ] {
        let path = fixtures::fixture(metadata_path);
        let json = std::fs::read(&path)?;
        let metadata: serde_json::Value = serde_json::from_slice(&json)?;
        let reference: Reference = serde_json::from_slice(&json)?;
        for key in ["torch", "revision", "transformers", "dtype", "attention"] {
            assert_eq!(metadata[key], pinned[key], "{name}: reference {key}");
        }
        if let Some(format) = format {
            assert_eq!(
                metadata["fp8_format"],
                if format == QuantizedFormat::ScaledF8E4M3FN {
                    "e4m3fn"
                } else {
                    "e5m2"
                }
            );
            for key in ["activation_scale", "weight_scale"] {
                assert_eq!(metadata[key], "absmax");
            }
            assert_eq!(metadata["kv_format"], "bf16");
            assert_eq!(metadata["fp8_dot"], "raw-fp8-codepoints-f32-matmul");
            assert_eq!(
                metadata["fp8_epilogue"],
                "(raw_dot * activation_decode_scale) * weight_decode_scale"
            );
            assert_eq!(metadata["fp8_backward"], "logical-ste-saved-rounded-operands-f32");
            assert_eq!(metadata["grad_output_dtype"], "bfloat16");
            assert_eq!(metadata["parameter_gradient_dtype"], "bfloat16");
            assert_eq!(metadata["fp32_precision"], "ieee");
            assert_eq!(metadata["tf32"], false);
            assert_eq!(metadata["fp8_linear_modules"].as_array().unwrap().len(), 29);
        }
        let source = fixtures::archive("smollm3/model.safetensors")?;
        let (variables, store) = VarBuilder::from_archive_for_training(source, DType::BF16, device.clone())?;
        let variables = if let Some(format) = format {
            variables.with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::AbsMax)?
        } else {
            variables
        };
        let config = Config::from_json(fixtures::json("smollm3/config.json")?)?;
        let model = Model::from_variables(config, variables)
            .await?
            .with_kv_format(KvFormat::Bf16);
        let tensor_bytes = std::fs::read(path.with_extension("safetensors"))?;
        let mut expected = SourceArchive::from_bytes(&tensor_bytes)?;
        let logits = clumsy_nn::no_grad(model.forward(&reference.tokens, Logits::All)).await?;
        if let Some(directory) = std::env::var_os("CLUMSY_FP8_MODEL_TRACE") {
            trace(&model, &reference.tokens, &logits, name, Path::new(&directory)).await?;
        }
        let logits = compare(&logits, &expected.load_tensor("logits", &Device::Cpu).await?).await?;
        let loss = model.sft_loss(&reference.tokens, &reference.labels).await?;
        let loss_comparison = compare(&loss, &expected.load_tensor("loss", &Device::Cpu).await?).await?;
        let loss_value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        assert_eq!(store.parameters().len(), reference.parameters.len());
        let mut gradient_comparisons = BTreeMap::new();
        for parameter_name in &reference.parameters {
            let parameter = store.get(parameter_name)?;
            assert_eq!(parameter.dtype(), DType::BF16);
            assert!(parameter.quantization().is_none());
            let actual = gradients.get(&parameter)?.expect("original parameter gradient");
            let comparison = compare(
                actual,
                &expected
                    .load_tensor(&format!("grad.{parameter_name}"), &Device::Cpu)
                    .await?,
            )
            .await?;
            if format.is_none() && comparison.outside_dense_budget != 0 {
                failures.push(format!(
                    "dense {parameter_name}: {} values outside unchanged budget",
                    comparison.outside_dense_budget
                ));
            }
            gradient_comparisons.insert(parameter_name.clone(), comparison);
        }
        if logits.outside_dense_budget != 0 || loss_comparison.outside_dense_budget != 0 {
            failures.push(format!(
                "{name} forward: {} logits and {} loss values outside unchanged budget",
                logits.outside_dense_budget, loss_comparison.outside_dense_budget
            ));
        }
        reports.push(serde_json::json!({
            "case": name, "device": format!("{device:?}"), "loss": loss_value,
            "logits": logits, "loss_comparison": loss_comparison,
            "gradients": gradient_comparisons,
            "gradient_gate": if format.is_none() { "existing BF16 HF budget" } else { "diagnostic only: different intermediate cotangent dtypes" },
            "reference": metadata,
        }));
    }
    let report = serde_json::to_string_pretty(&reports)?;
    println!("FP8_MODEL_HF_REFERENCE\n{report}");
    if let Some(path) = std::env::var_os("CLUMSY_FP8_MODEL_REPORT") {
        std::fs::write(path, format!("{report}\n"))?;
    }
    anyhow::ensure!(failures.is_empty(), "HF reference failures:\n{}", failures.join("\n"));
    Ok(())
}
