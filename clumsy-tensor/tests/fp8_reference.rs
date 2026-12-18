//! Opt-in numerical comparison with tests/fixture.py, using F32 primals,
//! outputs and original-parent cotangents. CLUMSY_DEVICE selects cpu, cuda(N) or hip(N).
//! Native images use CLUMSY_KERNEL_IMAGES or explicit CLUMSY_TEST_KERNEL_IMAGES.
#![allow(dead_code)] // Manual external-fixture checks retain their helpers.
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_compute::encoding::{
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_tensor::{
    DType,
    Device,
    DeviceSelector,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
};
use safetensors::{
    Dtype,
    SafeTensors,
};
use serde_json::Value;
use std::path::PathBuf;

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
        "FP8 tensor reference requires CPU, CUDA or HIP"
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

fn f32_values(tensors: &SafeTensors<'_>, key: &str) -> Result<Vec<f32>> {
    let value = tensors.tensor(key)?;
    ensure!(value.dtype() == Dtype::F32, "{key}: expected F32");
    let values = value
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    ensure!(values.iter().all(|v| v.is_finite()), "{key}: nonfinite reference");
    Ok(values)
}

fn f64_values(tensors: &SafeTensors<'_>, key: &str) -> Result<Vec<f64>> {
    let value = tensors.tensor(key)?;
    ensure!(value.dtype() == Dtype::F64, "{key}: expected F64");
    let values = value
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    ensure!(values.iter().all(|v| v.is_finite()), "{key}: nonfinite reference");
    Ok(values)
}

fn saved_scale(tensors: &SafeTensors<'_>, key: &str) -> Result<f32> {
    ensure!(tensors.tensor(key)?.shape().is_empty(), "{key}: expected scalar");
    let values = f32_values(tensors, key)?;
    ensure!(
        values.len() == 1 && values[0] > 0.,
        "{key}: expected positive finite scalar"
    );
    Ok(values[0])
}

fn scale_policy(value: &Value, scale: f32) -> Result<Fp8Scale> {
    match value["kind"].as_str() {
        Some("absmax") => Ok(Fp8Scale::AbsMax),
        Some("fixed") => {
            let fixed = value["value"].as_f64().context("missing fixed scale")? as f32;
            ensure!(
                fixed.to_bits() == scale.to_bits(),
                "fixed scale differs from saved F32 scalar"
            );
            Ok(Fp8Scale::Value(fixed))
        }
        _ => bail!("unrecognized scale policy {value}"),
    }
}

async fn load_f32(tensors: &SafeTensors<'_>, key: &str, dims: &[usize], device: &Device) -> Result<Tensor> {
    let value = tensors.tensor(key)?;
    ensure!(
        value.dtype() == Dtype::F32 && value.shape() == dims,
        "{key}: dtype/shape mismatch"
    );
    let _ = f32_values(tensors, key)?;
    from_le_bytes(value.data(), DType::F32, dims, device).await
}

async fn host(value: &Tensor) -> Result<Vec<f32>> {
    ensure!(
        value.dtype() == DType::F32 && value.quantization().is_none(),
        "expected dense F32 tensor"
    );
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

async fn encode(value: &Tensor, format: QuantizedFormat, scale: Fp8Scale) -> Result<Tensor> {
    match format {
        QuantizedFormat::ScaledF8E4M3FN => {
            clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(value, scale).await
        }
        QuantizedFormat::ScaledF8E5M2 => clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(value, scale).await,
        _ => unreachable!(),
    }
}

fn expected_encoding(tensors: &SafeTensors<'_>, key: &str, dims: &[usize], scale: f32) -> Result<Vec<u8>> {
    let codes = tensors.tensor(key)?;
    ensure!(
        codes.dtype() == Dtype::U8 && codes.shape() == dims,
        "{key}: expected U8 codepoints"
    );
    let mut bytes = scale.to_le_bytes().to_vec();
    bytes.resize(16, 0);
    bytes.extend_from_slice(codes.data());
    Ok(bytes)
}

fn gradients_close(actual: &[f32], expected: &[f32], label: &str) -> f32 {
    assert_eq!(actual.len(), expected.len(), "{label}: extent");
    let mut maximum = 0f32;
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let error = (got - want).abs();
        assert!(
            got.is_finite() && error <= 3e-5 * (1. + want.abs()),
            "{label}[{index}]: {got} != {want}, absolute error {error:e}"
        );
        maximum = maximum.max(error / (1. + want.abs()));
    }
    maximum
}

async fn check_case(tensors: &SafeTensors<'_>, case: &Value, device: &Device) -> Result<()> {
    let id = case["id"].as_str().context("missing case id")?;
    let key = |suffix: &str| format!("{id}.{suffix}");
    let format = match case["format"].as_str() {
        Some("e4m3fn") => QuantizedFormat::ScaledF8E4M3FN,
        Some("e5m2") => QuantizedFormat::ScaledF8E5M2,
        _ => bail!("{id}: unknown FP8 format"),
    };
    let a_shape = shape(case, "a_shape")?;
    let w_shape = shape(case, "w_shape")?;
    let output_shape = shape(case, "output_shape")?;
    let a_scale = saved_scale(tensors, &key("a_scale"))?;
    let w_scale = saved_scale(tensors, &key("w_scale"))?;
    let activation_policy = scale_policy(&case["activation_scale"], a_scale)?;
    let weight_policy = scale_policy(&case["weight_scale"], w_scale)?;
    let a = load_f32(tensors, &key("a"), &a_shape, device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let w = load_f32(tensors, &key("w"), &w_shape, device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let g = load_f32(tensors, &key("g"), &output_shape, device).await?;
    let a_encoding = expected_encoding(tensors, &key("a_codes"), &a_shape, a_scale)?;
    let w_encoding = expected_encoding(tensors, &key("w_codes"), &w_shape, w_scale)?;
    let prepared_a = clumsy_tensor::no_grad(encode(&a, format, activation_policy)).await?;
    let encoded_w = encode(&w, format, weight_policy).await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&prepared_a).await?,
        a_encoding,
        "{id}: activation header/codepoints"
    );
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&encoded_w).await?,
        w_encoding,
        "{id}: weight header/codepoints"
    );
    let output = clumsy_tensor::operation::linalg::scaled_mm(&a, &encoded_w, activation_policy).await?;
    ensure!(
        output.layout().dims().eq(output_shape.iter().copied()),
        "{id}: output shape"
    );
    ensure!(
        output.gradient_spec().context("missing output gradient spec")?.dtype() == DType::F32,
        "{id}: output cotangent is not F32"
    );
    let actual = host(&output).await?;
    let reference = f32_values(tensors, &key("output"))?;
    let raw_sum_f32 = f32_values(tensors, &key("raw_sum_f32"))?;
    let raw_sum = f64_values(tensors, &key("raw_sum"))?;
    let raw_sum_abs = f64_values(tensors, &key("raw_sum_abs"))?;
    for suffix in ["output", "raw_sum_f32", "raw_sum", "raw_sum_abs"] {
        ensure!(
            tensors.tensor(&key(suffix))?.shape() == output_shape,
            "{id}.{suffix}: output shape mismatch"
        );
    }
    assert_eq!(actual.len(), reference.len());
    let exact = case["exact"].as_bool().context("missing exact-case flag")?;
    if exact {
        assert_eq!(a_shape, [2, 2]);
        assert_eq!(w_shape, [2, 2]);
        assert_eq!(host(&a).await?, [1., 2., 3., 4.]);
        assert_eq!(host(&w).await?, [1., 2., -1., 1.]);
        assert_eq!(host(&g).await?, [1., -1., 2., 1.]);
        assert_eq!((a_scale, w_scale), (1., 1.));
        assert_eq!(reference, [-1., 4., -1., 10.]);
        assert_eq!(actual, reference, "{id}: exact integer forward");
    }
    let use_native_budget = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => true,
        _ => false,
    };
    let mut maximum_forward = 0f32;
    for (index, &got) in actual.iter().enumerate() {
        let sum = raw_sum[index];
        let sum_abs = raw_sum_abs[index];
        ensure!(sum_abs >= sum.abs(), "{id}[{index}]: invalid raw condition");
        let expected = ((sum as f32) * a_scale) * w_scale;
        let torch_expected = (raw_sum_f32[index] * a_scale) * w_scale;
        assert_eq!(
            reference[index].to_bits(),
            torch_expected.to_bits(),
            "{id}[{index}]: reference scale order"
        );
        let reference_error = (reference[index] - expected).abs() / expected.abs().max(1.);
        assert!(
            reference_error <= 2e-5,
            "{id}[{index}]: torch F32 dot disagrees with raw F64 reference"
        );
        assert!(
            got.is_finite() && expected.is_finite(),
            "{id}[{index}]: nonfinite forward"
        );
        let error = (got - expected).abs() / expected.abs().max(1.);
        maximum_forward = maximum_forward.max(error);
        if use_native_budget {
            // Same empirical qualification interval as fp8_matmul.rs. Scale
            // its endpoints in order; it is not a universal hardware bound.
            let budget = sum_abs / 4096.;
            let lower = (((sum - budget) as f32) * a_scale) * w_scale;
            let upper = (((sum + budget) as f32) * a_scale) * w_scale;
            assert!(lower.is_finite() && upper.is_finite());
            assert!(
                lower <= got && got <= upper,
                "{id}[{index}]: {got} vs {expected}, interval [{lower}, {upper}], torch {}",
                reference[index]
            );
        } else {
            assert!(
                error <= 2e-5,
                "{id}[{index}]: {got} vs {expected}, torch {}, error {error:e}",
                reference[index]
            );
            assert!(
                (got - reference[index]).abs() / reference[index].abs().max(1.) <= 2e-5,
                "{id}[{index}]: {got} differs from PyTorch {}",
                reference[index]
            );
        }
    }
    let gradients = backward(&output, Some(&g), BackwardMode::Detached).await?;
    let mut maximum_gradient = 0f32;
    for (suffix, original, dims) in [("da", &a, &a_shape), ("dw", &w, &w_shape)] {
        let gradient = gradients
            .get(original)?
            .context(format!("{id}: missing original {suffix}"))?;
        ensure!(
            gradient.layout().dims().eq(dims.iter().copied()),
            "{id}.{suffix}: original gradient shape"
        );
        ensure!(
            gradient.device().same_device(&original.device()),
            "{id}.{suffix}: gradient owner"
        );
        ensure!(
            tensors.tensor(&key(suffix))?.shape() == dims.as_slice(),
            "{id}.{suffix}: reference shape"
        );
        let expected = f32_values(tensors, &key(suffix))?;
        let got = host(gradient).await?;
        if exact {
            assert_eq!(
                expected,
                if suffix == "da" {
                    vec![-1., -2., 4., -1.]
                } else {
                    vec![7., 2., 10., 2.]
                }
            );
            assert_eq!(got, expected, "{id}: exact integer {suffix}");
        }
        maximum_gradient = maximum_gradient.max(gradients_close(&got, &expected, &key(suffix)));
    }
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&encoded_w).await?,
        w_encoding,
        "{id}: changed encoded weight"
    );
    assert_eq!(
        to_le_bytes(&a).await?,
        tensors.tensor(&key("a"))?.data(),
        "{id}: changed activation primal"
    );
    assert_eq!(
        to_le_bytes(&w).await?,
        tensors.tensor(&key("w"))?.data(),
        "{id}: changed weight primal"
    );
    println!(
        "FP8_TENSOR_REFERENCE_CASE {id}: native_budget={use_native_budget}, forward normalized error {maximum_forward:e}, gradient normalized error {maximum_gradient:e}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "saved CUDA reference: run cargo xtask fixture"]
async fn pytorch_cuda_fp8_reference() -> Result<()> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/fp8");
    let metadata: Value = serde_json::from_slice(&std::fs::read(directory.join("metadata.json"))?)?;
    ensure!(
        metadata["schema"] == "clumsy.fp8.tensor-reference.v1",
        "unknown FP8 reference schema"
    );
    ensure!(
        metadata["torch"] == "2.13.0+cu130" && metadata["safetensors"] == "0.8.0" && metadata["cuda"] == "13.0",
        "reference versions do not match pinned generator"
    );
    ensure!(
        metadata["fp32_precision"] == "ieee",
        "reference permits reduced-precision F32 matmul"
    );
    for field in ["primals", "output", "cotangents"] {
        ensure!(
            metadata["contract"][field] == "F32",
            "reference {field} contract is not F32"
        );
    }
    let bytes = std::fs::read(directory.join("fp8.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let cases = metadata["cases"].as_array().context("missing reference cases")?;
    ensure!(
        cases.len() == 14,
        "expected both formats, three geometries, two policies and two exact cases"
    );
    let device = reference_device()?;
    println!(
        "FP8_TENSOR_REFERENCE torch={} revision={} CUDA={} reference_device={} Clumsy={device:?}",
        metadata["torch"], metadata["torch_git_revision"], metadata["cuda"], metadata["device"]
    );
    for case in cases {
        check_case(&tensors, case, &device).await?;
    }
    Ok(())
}

async fn check_block_case(tensors: &SafeTensors<'_>, case: &Value, device: &Device) -> Result<()> {
    let id = case["id"].as_str().context("missing block case id")?;
    let key = |suffix: &str| format!("{id}.{suffix}");
    let a_shape = shape(case, "a_shape")?;
    let w_shape = shape(case, "w_shape")?;
    let output_shape = shape(case, "output_shape")?;
    let load = |suffix: &str, dims: &[usize]| -> Result<(Vec<u8>, DType)> {
        let value = tensors.tensor(&key(suffix))?;
        ensure!(value.shape() == dims, "{id}.{suffix}: shape");
        let dtype = match value.dtype() {
            Dtype::F32 => DType::F32,
            Dtype::BF16 => DType::BF16,
            _ => bail!("{id}.{suffix}: expected F32 or BF16"),
        };
        Ok((value.data().to_vec(), dtype))
    };
    let (a_bytes, a_dtype) = load("a", &a_shape)?;
    let (w_bytes, w_dtype) = load("w", &w_shape)?;
    let a = from_le_bytes(&a_bytes, a_dtype, &a_shape, device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let w = from_le_bytes(&w_bytes, w_dtype, &w_shape, device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let g = load_f32(tensors, &key("g"), &output_shape, device).await?;
    let a_f32 = a.to_dtype(DType::F32).await?;
    let encoded_a = clumsy_tensor::no_grad(clumsy_tensor::quantized::quantize_fp8_groupwise(&a_f32)).await?;
    let encoded_w = clumsy_tensor::quantized::quantize_fp8_blockwise(&w).await?;
    let k = *a_shape.last().context("missing K")?;
    let n = w_shape[0];
    let rows = a_shape.iter().product::<usize>() / k;
    let groups = k / 128;
    let (ac, sa) = clumsy_tensor::quantized::fp8_block_parts(&encoded_a.reshape(&[rows, k])?).await?;
    let (wc, sw) = clumsy_tensor::quantized::fp8_block_parts(&encoded_w).await?;
    assert_eq!(ac, tensors.tensor(&key("a_codes"))?.data(), "{id}: activation codes");
    assert_eq!(wc, tensors.tensor(&key("w_codes"))?.data(), "{id}: weight codes");
    for (label, actual) in [("a_scale", &sa), ("w_scale", &sw)] {
        let expected = f32_values(tensors, &key(label))?;
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{id}: exact {label}"
        );
    }
    let output =
        clumsy_tensor::operation::linalg::scaled_mm(&a_f32, &encoded_w.permute(&[1, 0])?, Fp8Scale::DynamicGroups)
            .await?;
    ensure!(
        output.layout().dims().eq(output_shape.iter().copied()),
        "{id}: output shape"
    );
    let actual = host(&output).await?;
    let reference = f32_values(tensors, &key("output"))?;
    let raw32 = f32_values(tensors, &key("raw_sum_f32"))?;
    let raw = f64_values(tensors, &key("raw_sum"))?;
    let condition = f64_values(tensors, &key("raw_sum_abs"))?;
    let count = rows * n;
    ensure!(
        actual.len() == count
            && reference.len() == count
            && raw32.len() == groups * count
            && raw.len() == groups * count
            && condition.len() == groups * count,
        "{id}: reference extents"
    );
    let native_budget = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => true,
        _ => false,
    };
    let mut forward_error = 0f32;
    for index in 0..count {
        let mut expected = 0f32;
        let mut torch_expected = 0f32;
        let mut lower = 0f32;
        let mut upper = 0f32;
        for group in 0..groups {
            let a_scale = sa[index / n * groups + group];
            let w_scale = sw[(index % n / 128) * groups + group];
            let position = group * count + index;
            let sum = raw[position];
            let sum_abs = condition[position];
            ensure!(sum_abs >= sum.abs(), "{id}: invalid raw condition");
            expected += ((sum as f32) * a_scale) * w_scale;
            torch_expected += (raw32[position] * a_scale) * w_scale;
            // Existing empirical CUDA interval, applied to each raw K128
            // group before its ordered scale multiplications and F32 join.
            let budget = sum_abs / 4096.;
            lower += (((sum - budget) as f32) * a_scale) * w_scale;
            upper += (((sum + budget) as f32) * a_scale) * w_scale;
        }
        assert_eq!(
            reference[index].to_bits(),
            torch_expected.to_bits(),
            "{id}[{index}]: scale order"
        );
        assert!(
            (reference[index] - expected).abs() / expected.abs().max(1.) <= 2e-5,
            "{id}[{index}]: Torch raw F32 dot versus F64 oracle"
        );
        let got = actual[index];
        assert!(got.is_finite());
        let error = (got - expected).abs() / expected.abs().max(1.);
        forward_error = forward_error.max(error);
        if native_budget {
            assert!(
                lower <= got && got <= upper,
                "{id}[{index}]: {got} vs {expected}, interval [{lower}, {upper}]"
            );
        } else {
            assert!(error <= 2e-5, "{id}[{index}]: {got} vs {expected}, error {error:e}");
            assert!(
                (got - reference[index]).abs() / reference[index].abs().max(1.) <= 2e-5,
                "{id}[{index}]: {got} vs Torch {}",
                reference[index]
            );
        }
    }
    let gradients = backward(&output, Some(&g), BackwardMode::Detached).await?;
    let mut gradient_error = 0f32;
    for (suffix, original, dims) in [("da", &a, &a_shape), ("dw", &w, &w_shape)] {
        let got = gradients
            .get(original)?
            .context(format!("{id}: missing original {suffix}"))?;
        ensure!(
            got.layout().dims().eq(dims.iter().copied()) && got.dtype() == DType::F32,
            "{id}.{suffix}: gradient shape/dtype"
        );
        ensure!(
            got.device().same_device(&original.device()),
            "{id}.{suffix}: gradient owner"
        );
        gradient_error = gradient_error.max(gradients_close(
            &host(got).await?,
            &f32_values(tensors, &key(suffix))?,
            &key(suffix),
        ));
    }
    assert_eq!(to_le_bytes(&a).await?, a_bytes, "{id}: activation primal changed");
    assert_eq!(to_le_bytes(&w).await?, w_bytes, "{id}: weight primal changed");
    let (after_codes, after_scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded_w).await?;
    assert_eq!(after_codes, wc);
    assert_eq!(after_scales, sw);
    println!(
        "FP8_BLOCK_REFERENCE_CASE {id}: native_budget={native_budget}, forward normalized error {forward_error:e}, gradient normalized error {gradient_error:e}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "saved CUDA reference: run cargo xtask fixture"]
async fn pytorch_cuda_fp8_block_reference() -> Result<()> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/fp8_block");
    let metadata: Value = serde_json::from_slice(&std::fs::read(directory.join("metadata.json"))?)?;
    ensure!(
        metadata["schema"] == "clumsy.fp8.block-reference.v1"
            && metadata["torch"] == "2.13.0+cu130"
            && metadata["safetensors"] == "0.8.0"
            && metadata["cuda"] == "13.0"
            && metadata["fp32_precision"] == "ieee",
        "block reference version/precision contract mismatch"
    );
    let bytes = std::fs::read(directory.join("fp8-block.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let cases = metadata["cases"].as_array().context("missing block reference cases")?;
    ensure!(
        cases.len() == 3,
        "expected F32 witnesses, BF16 sources and broadcast cases"
    );
    let device = reference_device()?;
    println!(
        "FP8_BLOCK_REFERENCE torch={} CUDA={} reference_device={} Clumsy={device:?}",
        metadata["torch"], metadata["cuda"], metadata["device"]
    );
    for case in cases {
        check_block_case(&tensors, case, &device).await?;
    }
    Ok(())
}
