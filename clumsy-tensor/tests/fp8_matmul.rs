//! Independent scalar FP8 fixtures for the explicit dense-output matrix path.
use clumsy_compute::encoding::{
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    F16,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
};

#[derive(Clone, Copy, Debug)]
enum Format {
    E4,
    E5,
}
impl Format {
    fn kind(self) -> QuantizedFormat {
        match self {
            Self::E4 => QuantizedFormat::ScaledF8E4M3FN,
            Self::E5 => QuantizedFormat::ScaledF8E5M2,
        }
    }
    fn maximum(self) -> f32 {
        match self {
            Self::E4 => 448.,
            Self::E5 => 57344.,
        }
    }
    // Independent exponent/mantissa interpretation, not a production FP8 cast.
    fn decode(self, code: u8) -> f32 {
        let (mantissa_bits, bias) = match self {
            Self::E4 => (3, 7),
            Self::E5 => (2, 15),
        };
        let magnitude = code & 127;
        let exponent = magnitude >> mantissa_bits;
        let mantissa = magnitude & ((1 << mantissa_bits) - 1);
        let value = if exponent == 0 {
            mantissa as f32 * 2f32.powi(1 - bias - mantissa_bits)
        } else {
            (1. + mantissa as f32 / (1 << mantissa_bits) as f32) * 2f32.powi(exponent as i32 - bias)
        };
        if code & 128 == 0 { value } else { -value }
    }
    // Enumerate finite positive levels and resolve exact midpoints by code parity.
    fn encode(self, value: f32) -> u8 {
        assert!(value.is_finite());
        let last = match self {
            Self::E4 => 126,
            Self::E5 => 123,
        };
        let magnitude = value.abs() as f64;
        let mut best = 0;
        let mut distance = f64::INFINITY;
        for code in 0..=last {
            let error = (self.decode(code) as f64 - magnitude).abs();
            if error < distance || (error == distance && code & 1 == 0) {
                best = code;
                distance = error;
            }
        }
        best | if value.is_sign_negative() { 128 } else { 0 }
    }
}

fn round(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => value,
        DType::F16 => F16::from_f32(value).to_f32(),
        DType::BF16 => BF16::from_f32(value).to_f32(),
        _ => unreachable!(),
    }
}
fn header(scale: f32) -> Vec<u8> {
    let mut bytes = scale.to_le_bytes().to_vec();
    bytes.resize(16, 0);
    bytes
}
async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

#[test]
fn independent_scalar_rounding() {
    assert_eq!(Format::E4.decode(0x38), 1.);
    assert_eq!(Format::E4.decode(0x01), 2f32.powi(-9));
    assert_eq!(Format::E4.decode(0x7e), 448.);
    assert_eq!(Format::E5.decode(0x3c), 1.);
    assert_eq!(Format::E5.decode(0x01), 2f32.powi(-16));
    assert_eq!(Format::E5.decode(0x7b), 57344.);
    assert_eq!(Format::E4.encode(1.0625), 0x38);
    assert_eq!(Format::E4.encode(1.1875), 0x3a);
    assert_eq!(Format::E5.encode(1.125), 0x3c);
    assert_eq!(Format::E5.encode(1.375), 0x3e);
    assert_eq!(Format::E4.encode(-0.), 0x80);
    assert_eq!(Format::E5.encode(-0.), 0x80);
    assert_eq!(Format::E4.encode(100000.), 0x7e);
    assert_eq!(Format::E5.encode(100000.), 0x7b);
}

#[derive(Clone, Copy, Debug)]
struct Case {
    m: usize,
    n: usize,
    k: usize,
    left_batches: usize,
    right_batches: usize,
    strided: bool,
    row_major_rhs: bool,
    cancellation: bool,
}
async fn product(device: &Device, format: Format, dtype: DType, case: Case, policy: Fp8Scale) -> Result<f32> {
    let Case {
        m,
        n,
        k,
        left_batches,
        right_batches,
        strided,
        row_major_rhs,
        cancellation,
    } = case;
    let batches = left_batches.max(right_batches);
    let logical = (0..left_batches * m * k)
        .map(|i| {
            let value = if cancellation {
                let inner = i % k;
                let magnitude = 4.125 + (i / k % m) as f32 * 0.25 + (inner % 32) as f32 / 32.;
                if inner % 64 < 32 { magnitude } else { -magnitude }
            } else {
                ((i * 37 + i / 7 * 11) % 97) as f32 / 29. - 1.65
            };
            round(value, dtype)
        })
        .collect::<Vec<_>>();
    let input = if strided {
        // Padding has a larger peak than the logical view; AbsMax must ignore it.
        let mut physical = vec![99f32; left_batches * (k + 3) * (m + 2)];
        for b in 0..left_batches {
            for r in 0..m {
                for j in 0..k {
                    physical[(b * (k + 3) + j + 1) * (m + 2) + r + 1] = logical[(b * m + r) * k + j];
                }
            }
        }
        Tensor::from_slice_on(&physical, &[left_batches, k + 3, m + 2], device)
            .await?
            .to_dtype(dtype)
            .await?
            .narrow(1, 1, k)?
            .narrow(2, 1, m)?
            .permute(&[0, 2, 1])?
    } else {
        Tensor::from_slice_on(&logical, &[left_batches, m, k], device)
            .await?
            .to_dtype(dtype)
            .await?
    };
    let weight_scale = 0.7f32;
    let (physical_shape, row_width) = if row_major_rhs {
        ([right_batches, k + 3, n + 2], n + 2)
    } else {
        ([right_batches, n + 2, k + 5], k + 5)
    };
    let mut raw = header(weight_scale);
    raw.resize(16 + physical_shape.iter().product::<usize>(), format.encode(64.));
    let mut weights = vec![0f32; right_batches * k * n];
    for b in 0..right_batches {
        for j in 0..k {
            for c in 0..n {
                let source = if cancellation {
                    (((j % 32) * 5 + c * 3) % 17) as f32 / 8. - 1.
                } else {
                    ((b * 71 + j * 13 + c * 19) % 47) as f32 / 8. - 2.875
                };
                let code = format.encode(source);
                weights[(b * k + j) * n + c] = format.decode(code);
                let at = if row_major_rhs {
                    (b * (k + 3) + j + 1) * row_width + c + 1
                } else {
                    (b * (n + 2) + c + 1) * row_width + j + 3
                };
                raw[16 + at] = code;
            }
        }
    }
    let allocation = clumsy_tensor::quantized::from_encoded_format(format.kind(), &raw, device)
        .await?
        .reshape(&physical_shape)?;
    let rhs = if row_major_rhs {
        allocation.narrow(1, 1, k)?.narrow(2, 1, n)?
    } else {
        allocation.narrow(1, 1, n)?.narrow(2, 3, k)?.permute(&[0, 2, 1])?
    }
    .with_dequant_dtype(dtype)?;
    let peak = logical.iter().fold(0f32, |a, b| a.max(b.abs()));
    let scale = match policy {
        Fp8Scale::Value(scale) => scale,
        Fp8Scale::AbsMax if peak == 0. => 1.,
        Fp8Scale::AbsMax => (peak / format.maximum()).max(f32::from_bits(1)),
        Fp8Scale::DynamicGroups | Fp8Scale::DynamicRows => {
            unreachable!("tensorwide fixture uses scalar scale policies")
        }
    };
    let expected_codes = logical.iter().map(|&x| format.encode(x / scale)).collect::<Vec<_>>();
    let prepared = match format {
        Format::E4 => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&input, policy).await?,
        Format::E5 => clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&input, policy).await?,
    };
    let prepared_bytes = clumsy_tensor::quantized::encoded_bytes(&prepared).await?;
    assert_eq!(prepared_bytes.len(), 16 + logical.len(), "activation encoded extent");
    assert_eq!(
        &prepared_bytes[..16],
        header(scale).as_slice(),
        "{format:?} {dtype:?} {case:?} {policy:?}: activation scale/header differs"
    );
    for (index, (&actual_code, &expected_code)) in prepared_bytes[16..].iter().zip(&expected_codes).enumerate() {
        assert_eq!(
            actual_code,
            expected_code,
            "{format:?} {dtype:?} {case:?} {policy:?}: activation byte {index}, source {}, scale {scale}, scaled {}, got {actual_code:#04x}, expected {expected_code:#04x}",
            logical[index],
            logical[index] / scale
        );
    }
    let quantized = expected_codes
        .iter()
        .map(|&code| format.decode(code))
        .collect::<Vec<_>>();
    let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, policy).await?;
    assert_eq!(output.dtype(), dtype);
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [batches, m, n]);
    let actual = values(&output).await?;
    let use_native_budget = !cancellation
        && match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => true,
            _ => false,
        };
    #[cfg(feature = "hip")]
    let hip_f16 = matches!(device, Device::Hip(_)) && dtype == DType::F16;
    #[cfg(not(feature = "hip"))]
    let hip_f16 = false;
    let (mut separate, mut combined) = (true, true);
    let mut maximum = 0f32;
    let mut maximum_condition_ratio = 0f64;
    for b in 0..batches {
        for r in 0..m {
            for c in 0..n {
                // F64 dot is independent of the production matrix lane/reduction schedule.
                let mut sum = 0f64;
                let mut sum_abs = 0f64;
                for j in 0..k {
                    let term = quantized[((b % left_batches) * m + r) * k + j] as f64
                        * weights[((b % right_batches) * k + j) * n + c] as f64;
                    sum += term;
                    sum_abs += term.abs();
                }
                let scaled = (sum as f32) * scale;
                let expected = round(scaled * weight_scale, dtype);
                let got = actual[(b * m + r) * n + c];
                assert!(
                    got.is_finite() && expected.is_finite(),
                    "nonfinite FP8 result {format:?} {dtype:?} {case:?} [{b},{r},{c}]: {got} vs {expected}"
                );
                let error = (got - expected).abs() / expected.abs().max(1.);
                let absolute_error = (got as f64 - expected as f64).abs();
                let condition = (sum_abs * scale as f64) * weight_scale as f64;
                let condition_ratio = if condition != 0. {
                    absolute_error / condition
                } else if absolute_error == 0. {
                    0.
                } else {
                    f64::INFINITY
                };
                maximum = maximum.max(error);
                maximum_condition_ratio = maximum_condition_ratio.max(condition_ratio);
                if use_native_budget {
                    // Empirical native qualification budget, not a hardware error guarantee.
                    // CUDA FP8 can reduce intermediate precision within one K32 operation:
                    // https://arxiv.org/html/2411.10958v7#S3.SS4
                    // Apply the ordered scales and output rounding to the entire interval;
                    // a small accumulator error may cross one F16/BF16 rounding boundary.
                    let budget = sum_abs / 4096.;
                    let lower = round((((sum - budget) as f32) * scale) * weight_scale, dtype);
                    let upper = round((((sum + budget) as f32) * scale) * weight_scale, dtype);
                    assert!(lower.is_finite() && upper.is_finite());
                    assert!(
                        lower <= got && got <= upper,
                        "native {format:?} {dtype:?} {case:?} {policy:?} [{b},{r},{c}]: {got} vs {expected}, interval [{lower},{upper}], normalized error {error}, abs/condition {condition_ratio:e}, raw budget {budget:e}"
                    );
                } else if hip_f16 {
                    // AMDGPU may combine the last multiply and F16 conversion
                    // (see F16::from_f32). F64 holds the exact product of two
                    // F32 values. Require one exact rounding path for the
                    // entire product, not a per-element one-ULP allowance.
                    let direct = F16::from_f64(f64::from(scaled) * f64::from(weight_scale)).to_f32();
                    separate &= got == expected;
                    combined &= got == direct;
                    assert!(
                        separate || combined,
                        "{format:?} {dtype:?} {case:?} {policy:?} [{b},{r},{c}]: {got} vs separate {expected}, combined {direct}"
                    );
                } else {
                    assert!(
                        error <= 2e-5,
                        "{format:?} {dtype:?} {case:?} {policy:?} [{b},{r},{c}]: {got} vs {expected}, normalized error {error}"
                    );
                }
            }
        }
    }
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&allocation).await?,
        raw,
        "FP8 matmul mutated weight bytes"
    );
    println!(
        "FP8_MATMUL_CASE {format:?} {dtype:?} {case:?} {policy:?}: native_budget={use_native_budget}, maximum normalized error {maximum:e}, maximum abs/condition {maximum_condition_ratio:e}"
    );
    Ok(maximum)
}

async fn guards(device: &Device, format: Format) -> Result<()> {
    let mut raw = header(0.7);
    raw.push(format.encode(1.));
    let rhs = clumsy_tensor::quantized::from_encoded_format(format.kind(), &raw, device)
        .await?
        .reshape(&[1, 1])?;
    let input = Tensor::from_slice_on(&[1.0625f32], &[1, 1], device).await?;
    let explicit =
        values(&clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::Value(1.)).await?).await?;
    let ordinary = values(&input.matmul(&rhs, None).await?).await?;
    assert_eq!(explicit, [0.7]);
    assert_eq!(ordinary, [1.0625 * 0.7]);
    assert_ne!(
        explicit, ordinary,
        "the explicit FP8 path must not replace weight-only arithmetic"
    );
    for dtype in [DType::F16, DType::BF16] {
        assert_eq!(
            values(
                &clumsy_tensor::operation::linalg::scaled_mm(
                    &input,
                    &rhs.with_dequant_dtype(dtype)?,
                    Fp8Scale::Value(1.)
                )
                .await?
            )
            .await?,
            explicit,
            "raw FP8 computation must ignore the ordinary weight decode dtype"
        );
    }
    for scale in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::Value(scale))
                .await
                .is_err()
        );
    }
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&input, &input, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&rhs, &rhs, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&input.to_dtype(DType::F64).await?, &rhs, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&input.reshape(&[1])?, &rhs, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    let bad_shape = Tensor::from_slice_on(&[1f32; 2], &[1, 2], device).await?;
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&bad_shape, &rhs, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    let lhs_batch = Tensor::from_slice_on(&[1f32; 2], &[2, 1, 1], device).await?;
    let mut batch_raw = header(1.);
    batch_raw.extend([format.encode(1.); 3]);
    let rhs_batch = clumsy_tensor::quantized::from_encoded_format(format.kind(), &batch_raw, device)
        .await?
        .reshape(&[3, 1, 1])?;
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&lhs_batch, &rhs_batch, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    for value in [f32::NAN, f32::INFINITY] {
        let invalid = Tensor::from_slice_on(&[value], &[1, 1], device).await?;
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(&invalid, &rhs, Fp8Scale::Value(1.))
                .await
                .is_err()
        );
    }
    if !matches!(device, Device::Cpu) {
        let other = clumsy_tensor::quantized::from_encoded_format(format.kind(), &raw, &Device::Cpu)
            .await?
            .reshape(&[1, 1])?;
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(&input, &other, Fp8Scale::AbsMax)
                .await
                .is_err()
        );
    }
    {
        let tracked = input.with_grad()?;
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(&tracked, &rhs, Fp8Scale::AbsMax)
                .await?
                .requires_grad()
        );
        let tracked_rhs = rhs.with_grad()?;
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(&input, &tracked_rhs, Fp8Scale::AbsMax)
                .await?
                .requires_grad()
        );
        let output = clumsy_tensor::no_grad(clumsy_tensor::operation::linalg::scaled_mm(
            &tracked,
            &tracked_rhs,
            Fp8Scale::Value(1.),
        ))
        .await?;
        assert!(!output.requires_grad());
        assert_eq!(values(&output).await?, explicit);
    }
    assert!(
        clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::Value(1.)).await
        })
        .await
        .is_err()
    );
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&rhs).await?, raw);
    // Exercise custom F32 multiplication order without FP8 subnormal inputs.
    // Both RHS strides exceed one, excluding either vendor descriptor layout.
    for (code_value, left_scale, right_scale) in [
        (0.015625f32, 1e20f32, 1e20f32),
        (format.maximum(), 1e-24, 1e-24),
        (2., 1e38, 1e-38),
    ] {
        let mut bytes = header(right_scale);
        bytes.resize(16 + 8, 0);
        bytes[16] = format.encode(code_value);
        let right = clumsy_tensor::quantized::from_encoded_format(format.kind(), &bytes, device)
            .await?
            .view(clumsy_tensor::DynLayout::strided(&[2, 2], &[4, 2])?, 0)?;
        let left = Tensor::from_slice_on(&[code_value * left_scale, 0.], &[1, 2], device).await?;
        let actual =
            values(&clumsy_tensor::operation::linalg::scaled_mm(&left, &right, Fp8Scale::Value(left_scale)).await?)
                .await?;
        let expected = ((code_value * code_value) * left_scale) * right_scale;
        assert_eq!(
            actual[0].to_bits(),
            expected.to_bits(),
            "FP8 scale epilogue order {format:?}"
        );
        assert_eq!(actual[1].to_bits(), 0f32.to_bits());
    }
    // One isolated product distinguishes FP8 subnormal decoding from reduction precision.
    let subnormal = format.decode(match format {
        Format::E4 => 7,
        Format::E5 => 1,
    });
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let mut source = [0f32; 32];
        source[24] = subnormal * 0.5;
        let left = Tensor::from_slice_on(&source, &[1, 32], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let mut bytes = header(0.75);
        bytes.resize(16 + 32, 0);
        bytes[16 + 24] = format.encode(0.875);
        let right = clumsy_tensor::quantized::from_encoded_format(format.kind(), &bytes, device)
            .await?
            .reshape(&[32, 1])?;
        let actual =
            values(&clumsy_tensor::operation::linalg::scaled_mm(&left, &right, Fp8Scale::Value(0.5)).await?).await?;
        let expected = round(((subnormal * 0.875) * 0.5) * 0.75, dtype);
        assert_eq!(
            actual,
            [expected],
            "isolated FP8 subnormal product {format:?} {dtype:?}"
        );
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&right).await?, bytes);
    }
    // Exact K32 partials must reach the F32 outer accumulator before the next
    // panel: 32768 + sixty-four unit partials - 32768 = 64. Nonunit RHS
    // strides isolate this custom-kernel contract from vendor accumulation.
    let k = 66 * 32;
    let mut source = vec![0f32; k];
    let mut bytes = header(1.);
    bytes.resize(16 + 4 * k, 0);
    for j in 0..32 {
        source[j] = 32.;
        source[k - 32 + j] = -32.;
        bytes[16 + 4 * j] = format.encode(32.);
        bytes[16 + 4 * (k - 32 + j)] = format.encode(32.);
    }
    for panel in 1..=64 {
        source[panel * 32] = 1.;
        bytes[16 + 4 * panel * 32] = format.encode(1.);
    }
    let left = Tensor::from_slice_on(&source, &[1, k], device).await?;
    let right = clumsy_tensor::quantized::from_encoded_format(format.kind(), &bytes, device)
        .await?
        .view(clumsy_tensor::DynLayout::strided(&[k, 2], &[4, 2])?, 0)?;
    let output = clumsy_tensor::operation::linalg::scaled_mm(&left, &right, Fp8Scale::Value(1.)).await?;
    assert_eq!(output.dtype(), DType::F32);
    assert_eq!(
        values(&output).await?,
        [64., 0.],
        "FP8 K32 partial promotion {format:?}"
    );
    Ok(())
}

async fn subnormal_routing(device: &Device, format: Format) -> Result<()> {
    // A solitary minimum FP8 subnormal times one is exactly representable in
    // F32. Cover every native K8 boundary and both K16 halves without a
    // reduction-order tolerance; nonunit RHS strides force the shared kernel.
    let (m, n, k) = (17, 17, 32);
    let minimum = format.decode(1);
    for inner in [0, 7, 8, 15, 16, 23, 24, 31] {
        let mut source = vec![0f32; m * k];
        let mut bytes = header(1.);
        bytes.resize(16 + k * (2 * n), 0);
        let mut expected = vec![0f32; m * n];
        for row in 0..m {
            let value = minimum * (1 + row % 3) as f32 * if row % 2 == 0 { 1. } else { -1. };
            source[row * k + inner] = value;
            for column in 0..n {
                let weight = if column % 2 == 0 { 1. } else { -1. };
                bytes[16 + 1 + inner * (2 * n) + 2 * column] = format.encode(weight);
                expected[row * n + column] = value * weight;
            }
        }
        let left = Tensor::from_slice_on(&source, &[m, k], device).await?;
        let allocation = clumsy_tensor::quantized::from_encoded_format(format.kind(), &bytes, device).await?;
        let right = allocation.view(clumsy_tensor::DynLayout::strided(&[k, n], &[2 * n, 2])?, 1)?;
        let output = clumsy_tensor::operation::linalg::scaled_mm(&left, &right, Fp8Scale::Value(1.)).await?;
        assert_eq!(
            values(&output).await?,
            expected,
            "minimum FP8 subnormal routing {format:?} K={inner}"
        );
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&allocation).await?, bytes);
    }
    Ok(())
}

async fn empty(device: &Device, format: Format, dtype: DType) -> Result<()> {
    for (m, n, k) in [(0, 3, 5), (2, 0, 5), (2, 3, 0), (0, 0, 0)] {
        let input = Tensor::from_slice_on(&vec![1f32; m * k], &[m, k], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let mut raw = header(0.7);
        raw.extend(vec![format.encode(1.); k * n]);
        let rhs = clumsy_tensor::quantized::from_encoded_format(format.kind(), &raw, device)
            .await?
            .reshape(&[k, n])?;
        let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::AbsMax).await?;
        assert_eq!(output.dtype(), dtype);
        assert_eq!(output.layout().dims().collect::<Vec<_>>(), [m, n]);
        assert_eq!(values(&output).await?, vec![0f32; m * n]);
    }
    let zero = Tensor::from_slice_on(&[0f32; 35], &[1, 35], device)
        .await?
        .to_dtype(dtype)
        .await?;
    let mut raw = header(0.7);
    raw.extend(vec![format.encode(1.); 35 * 3]);
    let rhs = clumsy_tensor::quantized::from_encoded_format(format.kind(), &raw, device)
        .await?
        .reshape(&[35, 3])?;
    assert_eq!(
        values(&clumsy_tensor::operation::linalg::scaled_mm(&zero, &rhs, Fp8Scale::AbsMax).await?).await?,
        [0.; 3]
    );
    Ok(())
}

async fn run(device: &Device) -> Result<()> {
    let cases = [
        Case {
            m: 32,
            n: 64,
            k: 64,
            left_batches: 1,
            right_batches: 1,
            strided: false,
            row_major_rhs: false,
            cancellation: false,
        },
        Case {
            m: 35,
            n: 67,
            k: 37,
            left_batches: 1,
            right_batches: 2,
            strided: true,
            row_major_rhs: false,
            cancellation: false,
        },
        Case {
            m: 3,
            n: 9,
            k: 35,
            left_batches: 2,
            right_batches: 1,
            strided: false,
            row_major_rhs: true,
            cancellation: false,
        },
        Case {
            m: 2,
            n: 3,
            k: 1025,
            left_batches: 1,
            right_batches: 1,
            strided: false,
            row_major_rhs: false,
            cancellation: true,
        },
    ];
    let mut maximum = 0f32;
    let mut products = 0;
    for format in [Format::E4, Format::E5] {
        guards(device, format).await?;
        subnormal_routing(device, format).await?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            empty(device, format, dtype).await?;
            for (index, case) in cases.into_iter().enumerate() {
                let policy = if index == 1 {
                    Fp8Scale::AbsMax
                } else {
                    Fp8Scale::Value(0.37)
                };
                maximum = maximum.max(product(device, format, dtype, case, policy).await?);
                products += 1;
            }
        }
    }
    println!(
        "FP8_MATMUL_PASS {device:?}: {products} products, both formats, three output dtypes, view/broadcast/tail/long-K guards; maximum normalized error {maximum:e}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_matmul() -> Result<()> {
    run(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
fn cuda_device() -> Result<Device> {
    if let Some(path) = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES") {
        let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
        Device::cuda_with_images(0, images)
    } else {
        Device::cuda(0)
    }
}
#[cfg(feature = "hip")]
fn hip_device() -> Result<Device> {
    if let Some(path) = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES") {
        let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
        Device::hip_with_images(0, images)
    } else {
        Device::hip(0)
    }
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA NN/DATA/UNARY/REDUCE built-ins or CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_fp8_matmul() -> Result<()> {
    run(&cuda_device()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP NN/DATA/UNARY/REDUCE built-ins or CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_fp8_matmul() -> Result<()> {
    run(&hip_device()?).await
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
fn vendor_stats(device: &Device) -> clumsy_gpu_driver::blaslt::Stats {
    match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(device) => device.vendor_gemm_stats(),
        #[cfg(feature = "hipblaslt")]
        Device::Hip(device) => device.vendor_gemm_stats(),
        _ => panic!("vendor acceptance requires its native execution owner"),
    }
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
async fn vendor_contiguous(
    device: &Device,
    format: Format,
    dtype: DType,
    shape: [usize; 3],
    required: bool,
    payload_offset: usize,
) -> Result<()> {
    let [m, n, k] = shape;
    let levels = [0.125f32, 0.25, 0.5, 1., 1.5, 2., -0.125, -0.5, -1.5, -2.];
    let before = vendor_stats(device);
    let mut retained = Vec::<(Tensor, Tensor, Tensor, Tensor, Vec<u8>)>::new();
    let mut cached_plans = None;
    let mut maximum = 0f32;
    for (revision, (left_scale, right_scale)) in [(0.25f32, 0.75f32), (0.5, 0.625), (0.125, 1.25)]
        .into_iter()
        .enumerate()
    {
        let codes_a = (0..m * k)
            .map(|i| levels[(i * 7 + i / k + revision) % levels.len()])
            .collect::<Vec<_>>();
        let codes_b = (0..n * k)
            .map(|i| levels[(i * 3 + i / k * 5 + revision * 2) % levels.len()])
            .collect::<Vec<_>>();
        let input = Tensor::from_slice_on(
            &codes_a.iter().map(|&x| x * left_scale).collect::<Vec<_>>(),
            &[m, k],
            device,
        )
        .await?
        .to_dtype(dtype)
        .await?;
        let mut raw = header(right_scale);
        // The header stays at the allocation base while an aligned prefix holds
        // deliberately different values from the selected matrix payload.
        raw.resize(16 + payload_offset, format.encode(-64. - revision as f32 * 32.));
        raw.extend(codes_b.iter().map(|&x| format.encode(x)));
        let allocation = clumsy_tensor::quantized::from_encoded_format(format.kind(), &raw, device).await?;
        assert!(retained.iter().all(|previous| !allocation.shares_storage(&previous.1)));
        let rhs = allocation
            .view(clumsy_tensor::DynLayout::contiguous(&[n, k])?, payload_offset)?
            .permute(&[1, 0])?;
        let entry = vendor_stats(device);
        let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::Value(left_scale)).await?;
        let actual = values(&output).await?;
        assert_eq!(output.dtype(), dtype);
        assert_eq!(output.layout().dims().collect::<Vec<_>>(), [m, n]);
        for row in 0..m {
            for column in 0..n {
                let dot = (0..k)
                    .map(|j| codes_a[row * k + j] as f64 * codes_b[column * k + j] as f64)
                    .sum::<f64>();
                let expected = round(((dot as f32) * left_scale) * right_scale, dtype);
                let error = (actual[row * n + column] - expected).abs() / expected.abs().max(1.);
                maximum = maximum.max(error);
                if payload_offset != 0 {
                    assert_eq!(
                        actual[row * n + column],
                        expected,
                        "aligned payload offset {payload_offset}: {format:?} {dtype:?} revision {revision} [{row},{column}]"
                    );
                }
                assert!(
                    error <= 2e-5,
                    "vendor {format:?} {dtype:?} {shape:?} revision {revision} [{row},{column}]: {} vs {expected}",
                    actual[row * n + column]
                );
            }
        }
        let after = vendor_stats(device);
        assert_eq!(
            after.executions - entry.executions,
            u64::from(required),
            "{format:?} {dtype:?} {shape:?}: unexpected vendor enqueue count"
        );
        if required {
            if let Some(count) = cached_plans {
                assert_eq!(
                    after.cached_plans, count,
                    "changing tensor/scale addresses must reuse the same plan"
                );
                assert!(
                    after.cache_hits > entry.cache_hits,
                    "new allocations did not reuse the vendor plan"
                );
            } else {
                cached_plans = Some(after.cached_plans);
            }
        }
        let warm = clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::Value(left_scale)).await?;
        assert_eq!(values(&warm).await?, actual, "warm cache changed FP8 values");
        let warm_stats = vendor_stats(device);
        assert_eq!(warm_stats.executions - after.executions, u64::from(required));
        if required {
            assert!(
                warm_stats.cache_hits > after.cache_hits,
                "same operands did not reuse the vendor plan"
            );
            assert_eq!(warm_stats.cached_plans, after.cached_plans);
        }
        // Retain weight/output owners so stale descriptors cannot pass by allocation reuse.
        retained.push((input, allocation, output, warm, raw));
    }
    for (_, allocation, _, _, raw) in &retained {
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&allocation).await?, *raw);
    }
    let after = vendor_stats(device);
    assert_eq!(after.executions - before.executions, if required { 6 } else { 0 });
    println!(
        "FP8_VENDOR_CASE {device:?} {format:?} {dtype:?} {shape:?} offset={payload_offset}: executions={} cache_hits={} maximum normalized error {maximum:e}",
        after.executions - before.executions,
        after.cache_hits - before.cache_hits
    );
    Ok(())
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
async fn vendor_fallbacks(device: &Device) -> Result<()> {
    let before = vendor_stats(device);
    let cuda_layout_rules = match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(_) => true,
        _ => false,
    };
    product(
        device,
        Format::E4,
        DType::F32,
        Case {
            m: 35,
            n: 67,
            k: 37,
            left_batches: 1,
            right_batches: 2,
            strided: true,
            row_major_rhs: false,
            cancellation: false,
        },
        Fp8Scale::Value(0.37),
    )
    .await?;
    // CUDA's FP8 layout admission requires aligned multiples of 16; HIP may support these tails.
    if cuda_layout_rules {
        assert_eq!(
            vendor_stats(device).executions,
            before.executions,
            "partial FP8 geometry entered the CUDA vendor path"
        );
    }
    for stride in [1usize, 2] {
        if stride == 1 && !cuda_layout_rules {
            continue;
        }
        let before = vendor_stats(device);
        // Stride 1 isolates CUDA payload alignment. Stride 2 has neither matrix
        // axis contiguous, which is outside both vendor descriptor contracts.
        let mut raw = header(0.7);
        raw.resize(16 + 1 + stride * 64 * 64, Format::E4.encode(64.));
        for index in 0..64 * 64 {
            raw[16 + 1 + index * stride] = Format::E4.encode(1.);
        }
        let allocation = clumsy_tensor::quantized::from_encoded_format(Format::E4.kind(), &raw, device).await?;
        let rhs = allocation.view(clumsy_tensor::DynLayout::strided(&[64, 64], &[stride, stride * 64])?, 1)?;
        let input = Tensor::from_slice_on(&[0.25f32; 32 * 64], &[32, 64], device).await?;
        let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::Value(0.5)).await?;
        assert_eq!(values(&output).await?, vec![(32f32 * 0.5) * 0.7; 32 * 64]);
        assert_eq!(
            vendor_stats(device).executions,
            before.executions,
            "unsupported FP8 layout entered the vendor path"
        );
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&allocation).await?, raw);
    }
    Ok(())
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
async fn vendor_run(device: &Device, cuda_e5_fallback: bool) -> Result<()> {
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for shape in [[32, 64, 64], [64, 64, 128]] {
            vendor_contiguous(device, Format::E4, dtype, shape, true, 0).await?;
        }
        vendor_contiguous(device, Format::E4, dtype, [32, 64, 64], true, 16).await?;
        vendor_contiguous(device, Format::E5, dtype, [32, 64, 64], !cuda_e5_fallback, 0).await?;
        if !cuda_e5_fallback {
            vendor_contiguous(device, Format::E5, dtype, [32, 64, 64], true, 16).await?;
        }
    }
    vendor_fallbacks(device).await?;
    println!(
        "FP8_VENDOR_PASS {device:?}: native enqueues, scale/address rebinding, warm-cache reuse and custom fallbacks"
    );
    Ok(())
}

#[cfg(feature = "cublaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires supported CUDA FP8 vendor library and current selected built-ins or CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_vendor_fp8_matmul() -> Result<()> {
    vendor_run(&cuda_device()?, true).await
}
#[cfg(feature = "hipblaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires supported HIP FP8 vendor library/device and current selected built-ins or CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_vendor_fp8_matmul() -> Result<()> {
    vendor_run(&hip_device()?, false).await
}
