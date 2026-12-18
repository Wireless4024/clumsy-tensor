//! Opt-in comparison with the actual HF CUDA tensorwide FP8 helper and linear.
//! Prepare inputs with `python clumsy-tensor/tests/fixture.py fp8`.
//! CLUMSY_DEVICE selects cpu, cuda(N), or hip(N); native images come from
//! CLUMSY_KERNEL_IMAGES or the explicit CLUMSY_TEST_KERNEL_IMAGES directory.
#![allow(dead_code)] // Manual external-fixture checks retain their helpers.
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DeviceSelector,
    F16,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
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
    path::PathBuf,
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
        "tensorwide FP8 reference requires CPU, CUDA or HIP"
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

fn f32_scales(tensors: &SafeTensors<'_>, key: &str) -> Result<Vec<f32>> {
    let value = tensors.tensor(key)?;
    ensure!(value.dtype() == Dtype::F32, "{key}: expected F32 scales");
    let values = raw_bits(value.data(), DType::F32)?
        .into_iter()
        .map(f32::from_bits)
        .collect::<Vec<_>>();
    ensure!(
        values.iter().all(|value| value.is_finite() && *value >= 0.),
        "{key}: negative or nonfinite scale"
    );
    Ok(values)
}

fn compare_quantization(
    actual_codes: &[u8],
    actual_scales: &[f32],
    expected_codes: &[u8],
    expected_scales: &[f32],
    label: &str,
) -> Result<bool> {
    ensure!(actual_codes.len() == expected_codes.len(), "{label}: code extent");
    ensure!(actual_scales.len() == expected_scales.len(), "{label}: scale extent");
    let code_mismatches = actual_codes
        .iter()
        .zip(expected_codes)
        .enumerate()
        .filter_map(|(index, (&got, &want))| {
            (got != want).then_some(json!({"index": index, "actual": got, "expected": want}))
        })
        .collect::<Vec<_>>();
    let scale_mismatches = actual_scales
        .iter()
        .zip(expected_scales)
        .enumerate()
        .filter_map(|(index, (&got, &want))| {
            (got.to_bits() != want.to_bits()).then_some(json!({
                "index": index, "actual_bits": got.to_bits(), "expected_bits": want.to_bits(),
            }))
        })
        .collect::<Vec<_>>();
    // Equivalent F32 scale formulas can round by one relative epsilon. The
    // discrete conversion policy remains exact; GEMM retains its separate gate.
    let scales_close = actual_scales
        .iter()
        .zip(expected_scales)
        .all(|(&got, &want)| got.is_finite() && got >= 0. && (got - want).abs() <= f32::EPSILON * want.abs());
    let passed = code_mismatches.is_empty() && scales_close;
    println!(
        "FP8_TENSORWIDE_QUANTIZATION {}",
        json!({
            "case": label, "exact": code_mismatches.is_empty() && scale_mismatches.is_empty(), "passed": passed,
            "code_mismatches": code_mismatches.len(), "scale_bit_mismatches": scale_mismatches.len(),
            "first_code_mismatches": code_mismatches.iter().take(8).collect::<Vec<_>>(),
            "first_scale_mismatches": scale_mismatches.iter().take(8).collect::<Vec<_>>(),
        })
    );
    Ok(passed)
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
        ulps.push(ordered_bits(got_bits, dtype).abs_diff(ordered_bits(want_bits, dtype)));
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
        "FP8_TENSORWIDE_OUTPUT {}",
        json!({
            "case": label, "dtype": format!("{dtype:?}"), "elements": actual.len(),
            "atol": TOLERANCE, "rtol": TOLERANCE, "gate_pass": passed,
            "outside_tolerance": outside.len(), "bitwise_equal": bitwise_equal,
            "max_absolute_error": max_abs, "max_error_over_one_plus_abs_reference": max_normalized,
            "mean_absolute_error": sum_abs / actual.len() as f64,
            "rmse": (sum_square / actual.len() as f64).sqrt(),
            "ulp": {"p50": quantile(50), "p90": quantile(90), "p99": quantile(99),
                    "maximum": ulps[ulps.len() - 1], "buckets": buckets, "signed_zeros_merged": true},
            "first_outside_tolerance": outside.iter().take(8).collect::<Vec<_>>(),
        })
    );
    Ok(passed)
}

async fn check_layout(
    tensors: &SafeTensors<'_>,
    id: &str,
    label: &str,
    activation: &Tensor,
    rhs: &Tensor,
    batch: bool,
    output_shape: &[usize],
) -> Result<bool> {
    let prefix = if batch { "a_batch" } else { "a" };
    let code_key = format!("{id}.{prefix}_codes");
    let scale_key = format!("{id}.{prefix}_scale");
    let codes = tensors.tensor(&code_key)?;
    let dims = activation.layout().dims().collect::<Vec<_>>();
    ensure!(
        codes.dtype() == Dtype::U8 && codes.shape() == dims,
        "{code_key}: dtype/shape"
    );
    let k = *dims.last().context("activation has no K dimension")?;
    let rows = activation.numel() / k;
    let mut scale_shape = dims.clone();
    *scale_shape.last_mut().context("activation has no K dimension")? = 1;
    ensure!(tensors.tensor(&scale_key)?.shape() == scale_shape, "{scale_key}: shape");
    let expected_scales = f32_scales(tensors, &scale_key)?;
    let prepared = clumsy_tensor::quantized::quantize_fp8_rowwise(activation).await?;
    let (actual_codes, actual_scales) =
        clumsy_tensor::quantized::fp8_block_parts(&prepared.reshape(&[rows, k])?).await?;
    // Check conversion codes and working-precision scales, then the independent
    // output tolerance. Reference scale-bit agreement is diagnostic.
    let quantization_pass = compare_quantization(&actual_codes, &actual_scales, codes.data(), &expected_scales, label)?;
    let output = clumsy_tensor::operation::linalg::scaled_mm(activation, rhs, Fp8Scale::DynamicRows).await?;
    ensure!(output.dtype() == activation.dtype(), "{label}: output dtype");
    ensure!(
        output.layout().dims().eq(output_shape.iter().copied()),
        "{label}: output shape"
    );
    let output_key = format!("{id}.{}", if batch { "output_batch" } else { "output" });
    let (expected, expected_dtype) = dense_saved(tensors, &output_key, output_shape)?;
    ensure!(expected_dtype == output.dtype(), "{label}: reference output dtype");
    let output_pass = compare_output(&to_le_bytes(&output).await?, &expected, output.dtype(), label)?;
    Ok(quantization_pass && output_pass)
}

async fn check_case(tensors: &SafeTensors<'_>, case: &Value, device: &Device) -> Result<bool> {
    let id = case["id"].as_str().context("missing case id")?;
    let a_shape = shape(case, "a_shape")?;
    let w_shape = shape(case, "w_shape")?;
    let output_shape = shape(case, "output_shape")?;
    let batch_shape = shape(case, "batch_shape")?;
    let batch_output_shape = shape(case, "batch_output_shape")?;
    let k = *a_shape.last().context("missing K")?;
    ensure!(
        matches!(k, 128 | 257)
            && a_shape == [7, k]
            && w_shape == [129, k]
            && output_shape == [7, 129]
            && batch_shape == [2, 7, k]
            && batch_output_shape == [2, 7, 129],
        "{id}: unexpected reference geometry"
    );
    let (a_bytes, dtype) = dense_saved(tensors, &format!("{id}.a"), &a_shape)?;
    ensure!(
        case["source_dtype"] == format!("{dtype:?}"),
        "{id}: source dtype metadata"
    );
    let activation = from_le_bytes(&a_bytes, dtype, &a_shape, device).await?;
    let (batch_bytes, batch_dtype) = dense_saved(tensors, &format!("{id}.a_batch"), &batch_shape)?;
    ensure!(batch_dtype == dtype, "{id}: batch dtype");
    let batch = from_le_bytes(&batch_bytes, dtype, &batch_shape, device).await?;
    let weight_codes = tensors.tensor(&format!("{id}.w_codes"))?;
    ensure!(
        weight_codes.dtype() == Dtype::U8 && weight_codes.shape() == w_shape,
        "{id}: weight codes"
    );
    let scale_key = format!("{id}.w_scale");
    ensure!(
        tensors.tensor(&scale_key)?.shape() == [1, 1],
        "{id}: scalar weight scale shape"
    );
    let weight_scales = f32_scales(tensors, &scale_key)?;
    ensure!(weight_scales.len() == 1 && weight_scales[0] > 0., "{id}: weight scale");
    let mut packed_weight = weight_scales[0].to_le_bytes().to_vec();
    packed_weight.resize(16, 0);
    packed_weight.extend_from_slice(weight_codes.data());
    let weight = clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::ScaledF8E4M3FN, &packed_weight, device)
        .await?
        .reshape(&w_shape)?
        .with_dequant_dtype(dtype)?;
    let rhs = weight.permute(&[1, 0])?;
    let mut passed = check_layout(
        tensors,
        id,
        &format!("{id}.contiguous"),
        &activation,
        &rhs,
        false,
        &output_shape,
    )
    .await?;
    passed &= check_layout(
        tensors,
        id,
        &format!("{id}.batch"),
        &batch,
        &rhs,
        true,
        &batch_output_shape,
    )
    .await?;
    let strided = activation.permute(&[1, 0])?.contiguous().await?.permute(&[1, 0])?;
    ensure!(
        !strided.layout().is_contiguous(),
        "{id}: view fixture is unexpectedly contiguous"
    );
    ensure!(
        to_le_bytes(&strided).await? == a_bytes,
        "{id}: strided fixture changed logical values"
    );
    passed &= check_layout(
        tensors,
        id,
        &format!("{id}.strided"),
        &strided,
        &rhs,
        false,
        &output_shape,
    )
    .await?;
    ensure!(
        to_le_bytes(&activation).await? == a_bytes,
        "{id}: activation input changed"
    );
    ensure!(to_le_bytes(&batch).await? == batch_bytes, "{id}: batch input changed");
    ensure!(
        clumsy_tensor::quantized::encoded_bytes(&weight).await? == packed_weight,
        "{id}: imported weight changed"
    );
    Ok(passed)
}

#[clumsy_compute_macros::test]
#[ignore = "optional HF kernel fixture: python clumsy-tensor/tests/fixture.py fp8"]
async fn external_huggingface_tensorwide_fp8_reference() -> Result<()> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/fp8_tensorwide");
    let metadata: Value = serde_json::from_slice(&std::fs::read(directory.join("metadata.json"))?)?;
    ensure!(
        metadata["schema"] == "clumsy.fp8.tensorwide-reference.v1"
            && metadata["versions"]["torch"] == "2.13.0+cu130"
            && metadata["versions"]["transformers"] == "5.20.1"
            && metadata["versions"]["safetensors"] == "0.8.0"
            && metadata["versions"]["triton"] == "3.7.1"
            && metadata["versions"]["kernels"] == "0.17.3"
            && metadata["cuda"] == "13.0"
            && metadata["kernel_revision"] == "03ae31933313f38fae2b050dbe2731024386c369"
            && metadata["fp32_precision"] == "ieee",
        "HF tensorwide reference version/precision contract mismatch"
    );
    ensure!(
        metadata["contract"]["output_atol"].as_f64() == Some(TOLERANCE)
            && metadata["contract"]["output_rtol"].as_f64() == Some(TOLERANCE),
        "reference changed the output tolerance"
    );
    let cases = metadata["cases"].as_array().context("missing reference cases")?;
    let ids = cases
        .iter()
        .map(|case| case["id"].as_str().context("missing case id"))
        .collect::<Result<BTreeSet<_>>>()?;
    ensure!(
        cases.len() == 6
            && ids == BTreeSet::from(["bf16_k128", "bf16_k257", "f16_k128", "f16_k257", "f32_k128", "f32_k257",]),
        "expected BF16/F16/F32 cases for K128 and K257"
    );
    let bytes = std::fs::read(directory.join("fp8-tensorwide.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let device = reference_device()?;
    println!(
        "FP8_TENSORWIDE_REFERENCE {}",
        json!({
            "versions": metadata["versions"], "reference_device": metadata["device"],
            "loaded_source_files": metadata["loaded_source_files"], "clumsy_device": format!("{device:?}"),
        })
    );
    let mut failed = Vec::new();
    for case in cases {
        if !check_case(&tensors, case, &device).await? {
            failed.push(case["id"].as_str().context("missing case id")?);
        }
    }
    ensure!(
        failed.is_empty(),
        "HF tensorwide comparison failed for {failed:?}; see quantization/output diagnostics"
    );
    Ok(())
}
