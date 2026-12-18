//! Independent compressed-tensors MXFP8A16 decode and PyTorch CUDA linear reference.
//! Generate fixtures with `clumsy-nn/tests/fixture.py fp8`; native checks require current images.
#![allow(dead_code)] // Manual external-fixture checks retain their helpers.
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    HfFp8Config,
    Module,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    linear_b,
};
use clumsy_tensor::{
    BF16,
    DeviceSelector,
    F16,
};
use safetensors::{
    Dtype,
    SafeTensors,
};
use serde_json::{
    Value,
    json,
};
use std::{
    collections::BTreeSet,
    fs,
    path::Path,
};

const TOLERANCE: f64 = 3e-5;

fn reference_device() -> Result<Device> {
    let selector = match std::env::var("CLUMSY_DEVICE") {
        Ok(value) => value.parse::<DeviceSelector>()?,
        Err(std::env::VarError::NotPresent) => DeviceSelector::Cpu,
        Err(error) => return Err(error.into()),
    };
    ensure!(
        matches!(
            selector,
            DeviceSelector::Cpu | DeviceSelector::Cuda(_) | DeviceSelector::Hip(_)
        ),
        "MXFP8 reference requires CPU, CUDA or HIP"
    );
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if matches!(selector, DeviceSelector::Cuda(_) | DeviceSelector::Hip(_))
        && let Some(directory) = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
    {
        let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
        return selector.open_with_images(images);
    }
    Device::from_env()
}

fn shape(case: &Value, key: &str) -> Result<Vec<usize>> {
    case[key]
        .as_array()
        .context(format!("missing {key}"))?
        .iter()
        .map(|dim| {
            usize::try_from(dim.as_u64().context("shape dimension is not an unsigned integer")?)
                .context("shape dimension exceeds usize")
        })
        .collect()
}

fn dtype(value: Dtype) -> Result<DType> {
    match value {
        Dtype::F32 => Ok(DType::F32),
        Dtype::F16 => Ok(DType::F16),
        Dtype::BF16 => Ok(DType::BF16),
        _ => bail!("expected F32, F16 or BF16, got {value:?}"),
    }
}

fn scalar_bytes(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(4),
        DType::F16 | DType::BF16 => Ok(2),
        _ => bail!("unsupported reference dtype {dtype:?}"),
    }
}

fn raw_bits(bytes: &[u8], dtype: DType) -> Result<Vec<u32>> {
    let width = scalar_bytes(dtype)?;
    ensure!(bytes.len().is_multiple_of(width), "incomplete reference scalar");
    Ok(bytes
        .chunks_exact(width)
        .map(|chunk| {
            if width == 4 {
                u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
            } else {
                u16::from_le_bytes([chunk[0], chunk[1]]) as u32
            }
        })
        .collect())
}

fn decoded(bits: u32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => f32::from_bits(bits),
        DType::F16 => F16::from_bits(bits as u16).to_f32(),
        DType::BF16 => BF16::from_bits(bits as u16).to_f32(),
        _ => unreachable!("validated reference dtype"),
    }
}

fn dense_saved(tensors: &SafeTensors<'_>, key: &str, dims: &[usize]) -> Result<(Vec<u8>, DType)> {
    let value = tensors.tensor(key)?;
    ensure!(value.shape() == dims, "{key}: reference shape mismatch");
    let dtype = dtype(value.dtype())?;
    let bits = raw_bits(value.data(), dtype)?;
    ensure!(bits.len() == dims.iter().product::<usize>(), "{key}: scalar extent");
    ensure!(
        bits.iter().all(|&bits| decoded(bits, dtype).is_finite()),
        "{key}: nonfinite reference"
    );
    Ok((value.data().to_vec(), dtype))
}

// Count representable steps in the output dtype, with the two signed zeros
// merged. Finiteness is checked before this monotone mapping is used.
fn ordered_bits(bits: u32, dtype: DType) -> u64 {
    let sign = if dtype == DType::F32 { 1u64 << 31 } else { 1u64 << 15 };
    let magnitude = u64::from(bits) & (sign - 1);
    if u64::from(bits) & sign == 0 {
        sign + magnitude
    } else {
        sign - magnitude
    }
}

fn compare_output(actual: &[u8], expected: &[u8], dtype: DType, label: &str) -> Result<bool> {
    let actual = raw_bits(actual, dtype)?;
    let expected = raw_bits(expected, dtype)?;
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "{label}: output extent"
    );
    let mut max_abs = 0f64;
    let mut max_normalized = 0f64;
    let mut sum_abs = 0f64;
    let mut sum_square = 0f64;
    let mut bitwise_equal = 0usize;
    let mut ulps = Vec::with_capacity(actual.len());
    let mut max_ulp = 0;
    let mut max_ulp_index = 0;
    let mut outside = Vec::new();
    for (index, (&got_bits, &want_bits)) in actual.iter().zip(&expected).enumerate() {
        let got = decoded(got_bits, dtype) as f64;
        let want = decoded(want_bits, dtype) as f64;
        ensure!(
            got.is_finite() && want.is_finite(),
            "{label}[{index}]: nonfinite output"
        );
        let error = (got - want).abs();
        max_abs = max_abs.max(error);
        max_normalized = max_normalized.max(error / (1. + want.abs()));
        sum_abs += error;
        sum_square += error * error;
        bitwise_equal += usize::from(got_bits == want_bits);
        let steps = ordered_bits(got_bits, dtype).abs_diff(ordered_bits(want_bits, dtype));
        if steps > max_ulp {
            max_ulp = steps;
            max_ulp_index = index;
        }
        ulps.push(steps);
        if error > TOLERANCE * (1. + want.abs()) {
            outside.push(json!({"index": index, "actual": got, "expected": want, "absolute_error": error}));
        }
    }
    ulps.sort_unstable();
    let quantile = |percent: usize| ulps[(ulps.len() - 1) * percent / 100];
    let buckets = [(0u64, 0u64), (1, 1), (2, 3), (4, 15), (16, 255), (256, u64::MAX)]
        .iter()
        .map(|&(lo, hi)| {
            json!({
                "minimum": lo, "maximum": hi,
                "count": ulps.iter().filter(|&&value| lo <= value && value <= hi).count(),
            })
        })
        .collect::<Vec<_>>();
    let passed = outside.is_empty();
    println!(
        "MXFP8_OUTPUT {}",
        json!({
            "case": label, "dtype": format!("{dtype:?}"), "elements": actual.len(),
            "atol": TOLERANCE, "rtol": TOLERANCE, "gate_pass": passed,
            "outside_tolerance": outside.len(), "bitwise_equal": bitwise_equal,
            "max_absolute_error": max_abs, "max_error_over_one_plus_abs_reference": max_normalized,
            "mean_absolute_error": sum_abs / actual.len() as f64,
            "rmse": (sum_square / actual.len() as f64).sqrt(),
            "ulp": {"p50": quantile(50), "p90": quantile(90), "p99": quantile(99),
                    "maximum": max_ulp, "buckets": buckets, "signed_zeros_merged": true,
                    "maximum_witness": {"index": max_ulp_index,
                        "actual": decoded(actual[max_ulp_index], dtype),
                        "expected": decoded(expected[max_ulp_index], dtype)}},
            "first_outside_tolerance": outside.iter().take(8).collect::<Vec<_>>(),
        })
    );
    Ok(passed)
}

async fn check_case(root: &Path, reference: &SafeTensors<'_>, case: &Value, device: &Device) -> Result<bool> {
    let id = case["id"].as_str().context("case id")?;
    let fixture = root.join(case["fixture"].as_str().context("fixture path")?);
    let a_shape = shape(case, "a_shape")?;
    let w_shape = shape(case, "w_shape")?;
    let output_shape = shape(case, "output_shape")?;
    ensure!(
        w_shape.len() == 2 && a_shape.len() == 2 && a_shape[1] == w_shape[1],
        "{id}: matrix shape"
    );
    let key = |name: &str| -> Result<&str> { case["tensor_names"][name].as_str().context("reference tensor key") };
    let (input_bytes, dtype) = dense_saved(reference, key("input")?, &a_shape)?;
    ensure!(case["source_dtype"] == format!("{dtype:?}"), "{id}: source dtype");
    let (expected_output, output_dtype) = dense_saved(reference, key("output")?, &output_shape)?;
    ensure!(dtype == output_dtype, "{id}: output dtype");
    let json: Value = serde_json::from_slice(&fs::read(fixture.join("config.json"))?)?;
    let config = HfFp8Config::from_model_json(&json)?.context("missing MXFP8 config")?;
    let physical_bytes = fs::read(fixture.join("model.safetensors"))?;
    let physical = SafeTensors::deserialize(&physical_bytes)?;
    let codes = physical.tensor("proj.weight")?;
    ensure!(
        codes.dtype() == Dtype::F8_E4M3 && codes.shape() == w_shape,
        "{id}: source codes"
    );
    let source = SourceArchive::open(&fixture).await?.with_hf_fp8(&config)?;
    let placement = Placement::new(source, vec![PlacementOwner::new("reference", device.clone(), 1 << 24)])?;
    let layer = linear_b(w_shape[1], w_shape[0], false, placement.builder(dtype)?.pp("proj")).await?;
    placement.resolve(None)?;
    placement.materialize_resident().await?;
    let lease = layer.weight().acquire().await?;
    let (actual_codes, actual_scales) = clumsy_tensor::quantized::fp8_block_parts(&lease).await?;
    ensure!(actual_codes == codes.data(), "{id}: imported FP8 codes changed");
    let (scale_bytes, scale_dtype) = dense_saved(reference, key("scale_f32")?, &[w_shape[0], w_shape[1] / 32])?;
    ensure!(
        scale_dtype == DType::F32 && actual_scales.len() * 4 == scale_bytes.len(),
        "{id}: scales shape"
    );
    let actual_scale_bytes = actual_scales
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    ensure!(
        actual_scale_bytes == scale_bytes,
        "{id}: E8M0 scale decoding differs from upstream"
    );
    let (expected_decoded, decoded_dtype) = dense_saved(reference, key("decoded_weight_f32")?, &w_shape)?;
    ensure!(decoded_dtype == DType::F32, "{id}: decoded weight dtype");
    ensure!(
        clumsy_tensor::quantized::dequantize::<f32>(&lease)
            .await?
            .to_le_bytes()
            .await?
            == expected_decoded,
        "{id}: full F32 weight reconstruction differs from upstream"
    );
    let (working_bytes, working_dtype) = dense_saved(reference, key("working_weight")?, &w_shape)?;
    ensure!(working_dtype == dtype, "{id}: working weight dtype");
    let decoded = match dtype {
        DType::F32 => clumsy_tensor::quantized::dequantize::<f32>(&lease).await?,
        DType::F16 => clumsy_tensor::quantized::dequantize::<F16>(&lease).await?,
        DType::BF16 => clumsy_tensor::quantized::dequantize::<BF16>(&lease).await?,
        _ => unreachable!("validated dtype"),
    };
    ensure!(
        decoded.to_le_bytes().await? == working_bytes,
        "{id}: working weight differs from CT decompress"
    );
    lease.finish().await?;
    let input = Tensor::from_le_bytes(&input_bytes, dtype, &a_shape, device).await?;
    let mut passed = true;
    for (label, activation) in [
        ("contiguous", input.clone()),
        ("strided", input.permute(&[1, 0])?.contiguous().await?.permute(&[1, 0])?),
    ] {
        ensure!(
            activation.to_le_bytes().await? == input_bytes,
            "{id}: activation values changed"
        );
        let output = layer.forward_single(&activation).await?;
        ensure!(
            output.dtype() == dtype && output.layout().dims().eq(output_shape.iter().copied()),
            "{id}: output shape/type"
        );
        passed &= compare_output(
            &output.to_le_bytes().await?,
            &expected_output,
            dtype,
            &format!("{id}.{label}"),
        )?;
    }
    println!(
        "MXFP8_IMPORT {}",
        json!({"case":id,"code_bytes":actual_codes.len(),"scale_count":actual_scales.len(),
        "exact_codes":true,"exact_scales":true,"exact_f32_decode":true,"exact_working_decode":true,"activation_quantized":false})
    );
    Ok(passed)
}

#[clumsy_compute_macros::test]
#[ignore = "optional compressed-tensors fixture: python clumsy-nn/tests/fixture.py fp8"]
async fn external_compressed_mxfp8_upstream_reference() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/mxfp8");
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    ensure!(
        manifest["schema"] == "clumsy.fp8.mxfp8-reference.v1",
        "reference schema"
    );
    let cases = manifest["cases"].as_array().context("reference cases")?;
    ensure!(
        cases.len() == 36,
        "reference must include all 36 dtype/shape/input cases"
    );
    let ids = cases
        .iter()
        .map(|case| case["id"].as_str().context("case id"))
        .collect::<Result<BTreeSet<_>>>()?;
    ensure!(ids.len() == cases.len(), "duplicate case id");
    let bytes = fs::read(root.join("reference.safetensors"))?;
    let reference = SafeTensors::deserialize(&bytes)?;
    let device = reference_device()?;
    let mut passed = true;
    for case in cases {
        passed &= check_case(&root, &reference, case, &device).await?;
    }
    ensure!(
        passed,
        "MXFP8 outputs differ from the PyTorch CUDA reference; see ULP reports"
    );
    Ok(())
}
