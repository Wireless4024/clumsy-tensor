//! Optional same-input diagnostics separating local operations from propagated error.
use super::super::{
    Codes,
    Decoder,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
    SourceArchive,
    Tensor,
};
use std::path::PathBuf;

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

async fn compare(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape(), "{name}");
    let actual = actual.to_device(&Device::Cpu).await?.contiguous().await?;
    let expected = expected.to_device(&Device::Cpu).await?.contiguous().await?;
    let mut mismatches = 0;
    let mut maximum = 0f32;
    for (&a, &b) in actual.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
        let error = (a - b).abs();
        maximum = maximum.max(error);
        mismatches += usize::from(!a.is_finite() || !b.is_finite() || error > 3e-5 + 3e-5 * b.abs());
    }
    println!(
        "TTS_CODEC_ISOLATED {name}: mismatch={mismatches}/{} max_abs={maximum:.9}",
        actual.layout().numel()
    );
    ensure!(mismatches == 0, "{name}: strict same-input operation comparison failed");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires explicit stock codec/checkpoint references and selected device"]
async fn stock_operations_from_reference_inputs() -> Result<()> {
    let device = Device::from_env()?;
    let backend = if matches!(device, Device::Cpu) { "cpu" } else { "cuda" };
    let root = PathBuf::from(std::env::var("CLUMSY_TTS_CODEC_REFERENCE").context("set CLUMSY_TTS_CODEC_REFERENCE")?);
    let checkpoint = std::env::var("CLUMSY_TTS_CODEC_CHECKPOINT").context("set CLUMSY_TTS_CODEC_CHECKPOINT")?;
    let model = Decoder::load_with_options(checkpoint, device.clone(), Default::default()).await?;
    let mut reference = SourceArchive::open(root.join(format!("reference-f32-{backend}.safetensors"))).await?;
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join(format!("reference-f32-{backend}.json")))?)?;
    let codes = Codes::new(1, 16, 1, serde_json::from_value(metadata["cases"][0]["codes"].clone())?)?;
    let mut propagated = std::collections::BTreeMap::new();
    model
        .decode_observed(&codes, |name, tensor| {
            if matches!(name, "decoder.3.block.3" | "decoder.3.block.4.act1") {
                propagated.insert(name.to_owned(), tensor.clone());
            }
        })
        .await?;
    let execution = model.placement().prepare_execution(&device).await?;
    let result = async {
        for case in ["one", "three"] {
            let input = reference
                .load_tensor(&format!("{case}.quantizer.rvq_first.vq.layers.0"), &device)
                .await?;
            let expected = reference
                .load_tensor(&format!("{case}.quantizer.rvq_first.output_proj"), &device)
                .await?;
            let direct = model.quantizer.first.forward(&input.transpose(1, 2)?).await?;
            compare(&direct, &expected, &format!("{case}.semantic_projection_direct")).await?;
            let weight = model.quantizer.first.layer.weight().acquire().await?;
            let matrix = weight.reshape(&[weight.layout().dim(0), weight.layout().dim(1)])?;
            let gemm = input.matmul(&matrix.transpose(0, 1)?, None).await?.transpose(1, 2)?;
            weight.finish().await?;
            compare(&gemm, &expected, &format!("{case}.semantic_projection_gemm")).await?;
            let input = reference
                .load_tensor(&format!("{case}.decoder.3.block.3"), &device)
                .await?;
            let expected = reference
                .load_tensor(&format!("{case}.decoder.3.block.4.act1"), &device)
                .await?;
            let actual = model.blocks[2].residuals[2].act1.forward(&input).await?;
            compare(&actual, &expected, &format!("{case}.snake_from_exact_donor_input")).await?;
            if case == "one" {
                let native_input = values(&propagated["decoder.3.block.3"]).await?;
                let native_output = values(&propagated["decoder.3.block.4.act1"]).await?;
                let donor_input = values(&input).await?;
                let donor_output = values(&expected).await?;
                let isolated_output = values(&actual).await?;
                let mut failures = 0;
                for (i, (&native, &donor)) in native_output.iter().zip(&donor_output).enumerate() {
                    if (native-donor).abs() > 3e-5 + 3e-5*donor.abs() {
                        if failures < 8 {
                            println!("TTS_CODEC_ERROR_SPLIT channel={} time={} input_delta={:.9} total={:.9} propagated={:.9} local={:.9}",
                                i / 640, i % 640, native_input[i]-donor_input[i], native-donor,
                                native-isolated_output[i], isolated_output[i]-donor);
                        }
                        failures += 1;
                    }
                }
                println!("TTS_CODEC_ERROR_SPLIT failing_coordinates={failures}");
            }
            let input = reference
                .load_tensor(&format!("{case}.pre_transformer.output_proj"), &device)
                .await?;
            let expected = reference.load_tensor(&format!("{case}.upsample.0.0"), &device).await?;
            let actual = model.upsample[0].0.forward(&input.transpose(1, 2)?).await?;
            compare(
                &actual,
                &expected,
                &format!("{case}.first_transpose_conv_from_exact_donor_input"),
            )
            .await?;
            let input = reference.load_tensor(&format!("{case}.upsample.0.1"), &device).await?;
            let expected = reference.load_tensor(&format!("{case}.upsample.1.0"), &device).await?;
            let actual = model.upsample[1].0.forward(&input).await?;
            compare(
                &actual,
                &expected,
                &format!("{case}.second_transpose_conv_from_exact_donor_input"),
            )
            .await?;
            let input = reference
                .load_tensor(&format!("{case}.decoder.3.block.3.act2"), &device)
                .await?;
            let expected = reference
                .load_tensor(&format!("{case}.decoder.3.block.3.conv2"), &device)
                .await?;
            let actual = model.blocks[2].residuals[1].conv2.forward(&input).await?;
            compare(
                &actual,
                &expected,
                &format!("{case}.residual_conv_from_exact_donor_input"),
            )
            .await?;
        }
        Ok(())
    }
    .await;
    execution.finish().await?;
    result
}
