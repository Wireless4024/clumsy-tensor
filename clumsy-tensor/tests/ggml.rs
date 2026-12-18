#![cfg(feature = "ggml")]
use clumsy_compute::encoding::{
    IQ4_XS,
    Q2_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    F16,
    QuantizePlan,
    QuantizedFormat,
    Result,
    Tensor,
    TensorMut,
};
#[path = "../../clumsy-compute/tests/common/ggml_reference.rs"]
mod reference;

async fn run(device: &Device) -> Result<()> {
    let cases = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"));
    let mut last = None;
    let mut formats = 0;
    let count = cases.len();
    for (case_index, case) in cases.into_iter().enumerate() {
        let first = last != Some(case.format);
        last = Some(case.format);
        if first {
            formats += 1;
        }
        let k = case.values.len();
        let mut raw = case.bytes.to_vec();
        raw.extend_from_slice(case.bytes);
        let weights = clumsy_tensor::quantized::from_encoded_format(case.format, &raw, device)
            .await?
            .reshape(&[2, k])?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let q = weights.with_dequant_dtype(dtype)?;
            assert!(q.shares_storage(&weights));
            let decoded = match dtype {
                DType::F32 => clumsy_tensor::quantized::dequantize::<f32>(&q).await?,
                DType::F16 => clumsy_tensor::quantized::dequantize::<F16>(&q).await?,
                DType::BF16 => clumsy_tensor::quantized::dequantize::<BF16>(&q).await?,
                _ => unreachable!(),
            };
            let host = decoded.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
            let want = case
                .values
                .iter()
                .map(|&x| match dtype {
                    DType::F32 => x,
                    DType::F16 => F16::from_f32(x).to_f32(),
                    DType::BF16 => BF16::from_f32(x).to_f32(),
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>();
            // AMDGPU may fuse the F16 conversion with the F32 arithmetic before it, which
            // can change the sign of a zero result (see `F16::from_f32`). `strict-math`
            // prevents that, but this crate cannot see the feature, so a zero's sign is
            // left out of the HIP comparison in both modes. Every other bit is compared.
            #[cfg(feature = "hip")]
            let fused = matches!(device, Device::Hip(_)) && dtype == DType::F16;
            #[cfg(not(feature = "hip"))]
            let fused = false;
            for (index, (got, want)) in host.as_slice::<f32>()?.iter().zip(want.iter().cycle()).enumerate() {
                let zero_sign = fused && *got == 0. && *want == 0.;
                assert!(
                    got.to_bits() == want.to_bits() || zero_sign,
                    "{} decode {dtype:?}, case {case_index}, element {index}, F32 {:08x}",
                    case.format.name(),
                    case.values[index % k].to_bits()
                );
            }
            // Matmul uses the finite unit-scale case; decode also covers signed
            // zero, subnormal and maximum finite scales in every golden case.
            if !first {
                continue;
            }
            let values = (0..3 * k).map(|i| ((i % 7) as f32 - 3.) / 16.).collect::<Vec<_>>();
            // Interleave the three rows so K has stride three. This exercises
            // decoded multiplication, whose oracle uses the original activations.
            let interleaved: Vec<_> = (0..k)
                .flat_map(|i| [values[i], values[k + i], values[2 * k + i]])
                .collect();
            for activation in [DType::F32, DType::F16, DType::BF16] {
                let x = Tensor::from_slice_on(&interleaved, &[k, 3], device)
                    .await?
                    .to_dtype(activation)
                    .await?
                    .permute(&[1, 0])?;
                let output = x
                    .matmul(&q.permute(&[1, 0])?, None)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?
                    .to_dtype(DType::F32)
                    .await?;
                let got = output.as_slice::<f32>()?;
                for row in 0..3 {
                    let mut sum = 0f32;
                    for inner in 0..k {
                        sum += values[row * k + inner] * want[inner];
                    }
                    let expected = match activation {
                        DType::F32 => sum,
                        DType::F16 => F16::from_f32(sum).to_f32(),
                        DType::BF16 => BF16::from_f32(sum).to_f32(),
                        _ => unreachable!(),
                    };
                    for col in 0..2 {
                        assert_eq!(
                            got[2 * row + col].to_bits(),
                            expected.to_bits(),
                            "{} {activation:?}/{dtype:?}",
                            case.format.name()
                        );
                    }
                }
            }
        }
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weights).await?, raw);
    }
    let source = Tensor::from_slice_on(&[1f32; 256], &[1, 256], device).await?;
    assert!(
        clumsy_tensor::quantized::quantize::<Q2_K>(&source)
            .await
            .unwrap_err()
            .to_string()
            .contains("read-only")
    );
    assert!(
        QuantizePlan::new::<Q2_K>(&source, 0)
            .unwrap_err()
            .to_string()
            .contains("read-only")
    );
    println!(
        "GGML_TENSOR_PASS {device:?}: {formats} formats, {count} decode cases, 9 activation/reconstruction combinations per format, compressed weights unchanged"
    );
    Ok(())
}
async fn quantize(source: &Tensor, format: QuantizedFormat) -> Result<Tensor> {
    match format {
        QuantizedFormat::Q8_0 => clumsy_tensor::quantized::quantize::<Q8_0>(source).await,
        QuantizedFormat::Q4_K => clumsy_tensor::quantized::quantize::<Q4_K>(source).await,
        QuantizedFormat::Q5_K => clumsy_tensor::quantized::quantize::<Q5_K>(source).await,
        QuantizedFormat::Q6_K => clumsy_tensor::quantized::quantize::<Q6_K>(source).await,
        QuantizedFormat::IQ4_XS => clumsy_tensor::quantized::quantize::<IQ4_XS>(source).await,
        _ => unreachable!(),
    }
}
async fn encode(device: &Device) -> Result<()> {
    let cases = reference::cases(include_bytes!(
        "../../clumsy-compute/tests/fixtures/ggml-encode-reference.bin"
    ));
    for case in &cases {
        let source = Tensor::from_slice_on(&case.values, &[1, case.values.len()], device).await?;
        let packed = quantize(&source, case.format).await?;
        assert_eq!(packed.quantization(), Some(case.format));
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&packed).await?,
            case.bytes,
            "{} {device:?}",
            case.format.name()
        );
        for dtype in [DType::F16, DType::BF16] {
            let narrow = source.to_dtype(dtype).await?;
            let expected = quantize(&narrow.to_device(&Device::Cpu).await?, case.format).await?;
            let actual = quantize(&narrow, case.format).await?;
            assert_eq!(actual.dtype(), dtype);
            assert_eq!(
                clumsy_tensor::quantized::encoded_bytes(&actual).await?,
                clumsy_tensor::quantized::encoded_bytes(&expected).await?,
                "{} {dtype:?} {device:?}",
                case.format.name()
            );
        }
    }
    // A noncontiguous matrix goes through the existing local copy, not a
    // separate encoder. Exercise multiple physical blocks and source offsets.
    let values = (0..1024).map(|i| (i % 31) as f32 / 16. - 1.).collect::<Vec<_>>();
    let matrix = Tensor::from_slice_on(&values, &[256, 4], device)
        .await?
        .permute(&[1, 0])?;
    let contiguous = matrix.contiguous().await?;
    for format in [
        QuantizedFormat::Q8_0,
        QuantizedFormat::Q4_K,
        QuantizedFormat::Q5_K,
        QuantizedFormat::Q6_K,
        QuantizedFormat::IQ4_XS,
    ] {
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&quantize(&matrix, format).await?).await?,
            clumsy_tensor::quantized::encoded_bytes(&quantize(&contiguous, format).await?).await?
        );
        let invalid = Tensor::from_slice_on(&[f32::NAN; 256], &[1, 256], device).await?;
        assert!(quantize(&invalid, format).await.is_err());
    }
    // Distinct BF16 blocks exercise cooperative packing, including a partial affine workgroup.
    let values = (0..129 * 256)
        .map(|i| BF16::from_f32(((i * 17 % 193) as f32 - 96.) / 32.))
        .collect::<Vec<_>>();
    let weights = Tensor::from_slice_on(&values, &[129, 256], device).await?;
    let host = weights.to_device(&Device::Cpu).await?;
    for format in [QuantizedFormat::Q4_K, QuantizedFormat::Q5_K, QuantizedFormat::Q6_K] {
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&quantize(&weights, format).await?).await?,
            clumsy_tensor::quantized::encoded_bytes(&quantize(&host, format).await?).await?,
            "{format:?} {device:?}"
        );
    }
    // A failing lane in a later group must reject the cooperative block.
    for bad in [f32::NAN, 1e20] {
        let mut values = [BF16::from_f32(1.); 512];
        values[511] = BF16::from_f32(bad);
        let matrix = Tensor::from_slice_on(&values, &[2, 256], device).await?;
        assert!(clumsy_tensor::quantized::quantize::<Q4_K>(&matrix).await.is_err());
        assert!(clumsy_tensor::quantized::quantize::<Q5_K>(&matrix).await.is_err());
        assert!(clumsy_tensor::quantized::quantize::<Q6_K>(&matrix).await.is_err());
        assert!(clumsy_tensor::quantized::quantize::<IQ4_XS>(&matrix).await.is_err());
    }
    println!(
        "GGML_TENSOR_ENCODE_PASS {device:?}: {} C-reference cases, F16/BF16 inputs, noncontiguous rows, failure status",
        cases.len()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_ggml_encode() -> Result<()> {
    encode(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA ggml images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_ggml_encode() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    encode(&Device::cuda_with_images(0, images)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP ggml images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_ggml_encode() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    encode(&Device::hip_with_images(0, images)?).await
}
#[clumsy_compute_macros::test]
async fn cpu_ggml_decode_and_matmul() -> Result<()> {
    run(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn cpu_iq1_s_packed_matmul() -> Result<()> {
    let case = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"))
        .into_iter()
        .find(|c| c.format == QuantizedFormat::IQ1_S)
        .unwrap();
    let k = case.values.len();
    let mut x = vec![0f32; k];
    // Unit Q8_1 step: only the first activation survives packing. The golden
    // second weight is nonzero, so using the original 1/4 would change the dot.
    x[..2].copy_from_slice(&[127., 0.25]);
    assert_ne!(case.values[1], 0.);
    let weight = clumsy_tensor::quantized::from_encoded_format(case.format, case.bytes, &Device::Cpu)
        .await?
        .reshape(&[1, k])?;
    let y = Tensor::from_slice(&x, &[1, k])?
        .matmul(&weight.permute(&[1, 0])?, None)
        .await?;
    assert_eq!(&*y.as_slice::<f32>()?, &[127. * case.values[0]]);
    Ok(())
}

async fn q8_0_vector_rounding(device: &Device) -> Result<()> {
    const K: usize = 5120;
    const D: f32 = 1.0 + 1.0 / 1024.0;
    let mut blocks = vec![Q8_0::default(); 2 * (K / 32)];
    // These blocks reach the same lane accumulator. Cancellation exposes
    // rounding the last product before adding it to -127.
    blocks[0].scale = F16::from_f32(1.0);
    blocks[0].codes[0] = -1;
    blocks[128].scale = F16::from_f32(D);
    blocks[128].codes[0] = 1;
    // The other output isolates one activation whose exact scaled value is
    // 63.5. GGML's reciprocal-multiply sequence gives a code of 63.
    blocks[K / 32 + 1].scale = F16::from_f32(1.0);
    blocks[K / 32 + 1].codes[1] = 1;
    let mut x = vec![0.0f32; K];
    x[0] = 127.0;
    x[128 * 32] = 127.0 * D;
    x[32] = 0.94140625;
    x[33] = x[32] / 2.0;
    let packed_value = 63.0 * F16::from_f32(x[32] / 127.0).to_f32();
    let x = Tensor::from_slice_on(&x, &[1, K], device).await?;
    let w = clumsy_tensor::quantized::from_blocks(&blocks, device)
        .await?
        .reshape(&[2, K])?
        .permute(&[1, 0])?;
    let y = x.matmul(&w, None).await?.to_device(&Device::Cpu).await?;
    assert_eq!(&*y.as_slice::<f32>()?, &[127.0 * (D - 1.0) * (D + 1.0), packed_value]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_q8_0_vector_rounding() -> Result<()> {
    q8_0_vector_rounding(&Device::Cpu).await
}

async fn shared_activation(device: &Device) -> Result<()> {
    const K: usize = 256;
    let cases = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"));
    let block = |format| cases.iter().find(|c| c.format == format).unwrap().bytes;
    let first =
        clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::IQ3_S, block(QuantizedFormat::IQ3_S), device)
            .await?
            .reshape(&[1, K])?
            .permute(&[1, 0])?;
    let rows = clumsy_tensor::quantized::from_encoded_format(
        QuantizedFormat::Q4_K,
        &block(QuantizedFormat::Q4_K).repeat(2),
        device,
    )
    .await?;
    let second = rows.reshape(&[2, K])?.permute(&[1, 0])?;
    let batched = rows.reshape(&[2, 1, K])?.permute(&[0, 2, 1])?;
    let data: [_; K] = std::array::from_fn(|i| BF16::from_f32((i % 17) as f32 - 8.));
    let mut storage = TensorMut::from_slice_on(&data, &[1, K], device).await?;
    let x = storage.to_tensor();
    let zeros = [BF16::from_f32(0.); K];
    let other = Tensor::from_slice_on(&zeros, &[1, K], device).await?;
    let expected = x.matmul(&second, None).await?.to_device(&Device::Cpu).await?;
    let expected = expected.as_slice::<BF16>()?;
    assert_ne!(expected[0], zeros[0]);

    let (broadcast, unrelated, shared) = clumsy_tensor::ProjectionInput::from(x.clone())
        .project(async |x| {
            x.matmul(&first, None).await?;
            assert!(storage.set_slice(&zeros).await.is_err());
            // A batched RHS needs its own larger pack, even for this same x.
            let broadcast = x.matmul(&batched, None).await?;
            let unrelated = other.matmul(&second, None).await?;
            Ok((broadcast, unrelated, x.matmul(&second, None).await?))
        })
        .await?;
    for result in [broadcast, shared] {
        assert_eq!(&*result.to_device(&Device::Cpu).await?.as_slice::<BF16>()?, &*expected);
    }
    assert_eq!(
        &*unrelated.to_device(&Device::Cpu).await?.as_slice::<BF16>()?,
        &zeros[..2]
    );

    // The same handle can hold a different token on the next forward.
    storage.set_slice(&zeros).await?;
    let next = clumsy_tensor::without_tuning(|| {
        clumsy_tensor::ProjectionInput::from(x.clone()).project(async |x| {
            x.matmul(&first, None).await?;
            x.matmul(&second, None).await
        })
    })
    .await?;
    assert_eq!(&*next.to_device(&Device::Cpu).await?.as_slice::<BF16>()?, &zeros[..2]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_shared_activation() -> Result<()> {
    shared_activation(&Device::Cpu).await
}

async fn rms_projection(device: &Device) -> Result<()> {
    use clumsy_tensor::operation::normalization::rms_norm;
    let cases = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"));
    for k in [256, 768, 5120] {
        let data: Vec<_> = (0..=k)
            .map(|i| BF16::from_f32(((i * 17) % 131) as f32 / 37. - 1.5))
            .collect();
        let scales: Vec<_> = (0..=k).map(|i| 0.902 + (i % 23) as f32 / 97.).collect();
        let x = Tensor::from_slice_on(&data, &[1, k + 1], device)
            .await?
            .narrow(1, 1, k)?;
        let w = Tensor::from_slice_on(&scales, &[k + 1], device)
            .await?
            .narrow(0, 1, k)?;
        let eps = 1e-6f32;
        let expected = rms_norm(&x.to_dtype(DType::F32).await?, &w, f64::from(eps))
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let prepared = clumsy_tensor::ProjectionInput::rms_norm(&x, &w, eps).await?;
        prepared
            .project(async |row| {
                assert_eq!(
                    to_le_bytes(row).await?,
                    to_le_bytes(&expected).await?,
                    "dense width {k}"
                );
                for format in [QuantizedFormat::IQ3_S, QuantizedFormat::Q4_K] {
                    let block = cases.iter().find(|case| case.format == format).unwrap().bytes;
                    let weight = clumsy_tensor::quantized::from_encoded_format(format, &block.repeat(k / 256), device)
                        .await?
                        .reshape(&[1, k])?
                        .permute(&[1, 0])?;
                    let reference = expected.matmul(&weight, None).await?;
                    assert_eq!(
                        to_le_bytes(&row.matmul(&weight, None).await?).await?,
                        to_le_bytes(&reference).await?,
                        "{format:?} width {k}"
                    );
                }
                Ok(())
            })
            .await?;
        clumsy_tensor::ProjectionInput::rms_norm(&x.with_grad()?, &w, eps)
            .await?
            .project(async |row| {
                assert!(row.requires_grad());
                assert_eq!(to_le_bytes(row).await?, to_le_bytes(&expected).await?);
                Ok(())
            })
            .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_rms_projection() -> Result<()> {
    rms_projection(&Device::Cpu).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE and current reduction and GGML kernels"]
async fn native_rms_projection() -> Result<()> {
    rms_projection(&Device::from_env()?).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE and current GGML kernels"]
async fn native_shared_activation() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    shared_activation(&device).await
}

async fn iq1_m_packed_rows(device: &Device) -> Result<()> {
    const K: usize = 256;
    const N: usize = 3;
    let block = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"))
        .into_iter()
        .find(|c| c.format == QuantizedFormat::IQ1_M)
        .unwrap();
    // Distinguish both the weight batches and columns without changing their finite scale.
    let mut bytes = block.bytes.repeat(2 * (N + 1));
    for (i, w) in bytes.chunks_exact_mut(block.bytes.len()).enumerate() {
        w[0] ^= i as u8;
        w[19] ^= (17 * i) as u8;
    }
    let storage = clumsy_tensor::quantized::from_encoded_format(block.format, &bytes, &Device::Cpu).await?;
    let weights = storage
        .reshape(&[1, 2, N + 1, K])?
        .narrow(2, 1, N)?
        .permute(&[0, 1, 3, 2])?;
    let _transfer = clumsy_tensor::transfer::auto_transfer_scope(true);
    // Every vector tail after an eight-row tile, and tails after multiple tiles.
    for m in (9..=16).chain([19, 31]) {
        let data: Vec<_> = (0..2 * (m + 1) * (K + 1))
            .map(|i| BF16::from_f32((((i * 43) % 257) as f32 - 80.) / 127.))
            .collect();
        let x = Tensor::from_slice_on(&data, &[2, 1, m + 1, K + 1], device)
            .await?
            .narrow(2, 1, m)?
            .narrow(3, 1, K)?;
        let y = x.matmul(&weights, None).await?.to_device(&Device::Cpu).await?;
        assert_eq!(y.layout().dims().collect::<Vec<_>>(), [2, 2, m, N]);
        let got = y.as_slice::<BF16>()?;
        for b in 0..2 {
            for w in 0..2 {
                let start = (w * (N + 1) + 1) * block.bytes.len();
                let rhs = clumsy_tensor::quantized::from_encoded_format(
                    block.format,
                    &bytes[start..start + N * block.bytes.len()],
                    device,
                )
                .await?
                .reshape(&[N, K])?
                .permute(&[1, 0])?;
                for row in (0..m).step_by(8) {
                    let count = (m - row).min(8);
                    let mut values = Vec::with_capacity(count * K);
                    for r in row..row + count {
                        let start = (b * (m + 1) + 1 + r) * (K + 1) + 1;
                        values.extend_from_slice(&data[start..start + K]);
                    }
                    let part = Tensor::from_slice_on(&values, &[count, K], device)
                        .await?
                        .matmul(&rhs, None)
                        .await?;
                    let part = part.to_device(&Device::Cpu).await?;
                    let offset = ((2 * b + w) * m + row) * N;
                    assert_eq!(&got[offset..offset + count * N], &*part.as_slice::<BF16>()?);
                }
            }
        }
    }
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&storage).await?, bytes);

    // Forward is packed even when tracked; dX still uses the original seed and decoded weight.
    let w = clumsy_tensor::quantized::from_encoded_format(block.format, block.bytes, device)
        .await?
        .reshape(&[1, K])?;
    let x = Tensor::from_slice_on(&vec![0.25f32; 19 * K], &[19, K], device)
        .await?
        .with_grad()?;
    let y = x.matmul(&w.permute(&[1, 0])?, None).await?;
    let seeds: Vec<_> = (0..19).map(|r| (r as f32 - 7.) / 16.).collect();
    let seed = Tensor::from_slice_on(&seeds, &[19, 1], device).await?;
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    let dx = grads.get(&x)?.unwrap().to_device(&Device::Cpu).await?;
    for (&s, row) in seeds.iter().zip(dx.as_slice::<f32>()?.as_chunks::<K>().0) {
        for (&v, &weight) in row.iter().zip(&block.values) {
            assert_eq!(v, s * weight);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_iq1_m_packed_rows() -> Result<()> {
    iq1_m_packed_rows(&Device::Cpu).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE and current GGML kernels"]
async fn native_iq1_m_packed_rows() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    iq1_m_packed_rows(&device).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA GGML kernels in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_q8_0_vector_rounding() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    q8_0_vector_rounding(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires a wave32 GGML image in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_q8_0_vector_rounding() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    q8_0_vector_rounding(&Device::hip_with_images(0, images)?).await
}

// With an identity weight, the decoded primal preserves 1/4. On packed
// backends, 127 sets the Q8_1 step to one and 1/4 rounds to zero.
async fn straight_through(device: &Device) -> Result<()> {
    const K: usize = 32;
    let blocks: [Q8_0; K] = core::array::from_fn(|row| Q8_0 {
        scale: F16::from_f32(1.),
        codes: core::array::from_fn(|col| i8::from(row == col)),
    });
    let weights = clumsy_tensor::quantized::from_blocks(&blocks, device)
        .await?
        .reshape(&[K, K])?;
    let original_bytes = clumsy_tensor::quantized::encoded_bytes(&weights).await?;
    let packed = match device {
        Device::Cpu => true,
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => {
            d.preload(&clumsy_kernels::GGML)?;
            d.gpu().subgroup_size == 32
        }
        #[cfg(feature = "hip")]
        Device::Hip(d) => d.module_gpu(&clumsy_kernels::GGML)?.subgroup_size == 32,
        _ => false,
    };
    let expected_quarter = if packed { 0. } else { 0.25 };
    for m in [1, 9] {
        let values = (0..m * K)
            .map(|i| {
                BF16::from_f32(match i % K {
                    0 => 127.,
                    1 => 0.25,
                    _ => 0.,
                })
            })
            .collect::<Vec<_>>();
        let seed = (0..m * K)
            .map(|i| match i % K {
                0 => 127.,
                1 => -0.375,
                _ => 0.,
            })
            .collect::<Vec<_>>();
        let x = Tensor::from_slice_on(&values, &[m, K], device).await?.with_grad()?;
        let g = Tensor::from_slice_on(&seed, &[m, K], device).await?;
        let w = weights.permute(&[1, 0])?.with_grad_dtype(DType::F32)?;
        let y = x.matmul(&w, None).await?;
        assert_eq!(y.dtype(), DType::BF16);
        let inference = x
            .detach()
            .matmul(&w.detach(), None)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        let got = y.detach().to_device(&Device::Cpu).await?;
        assert_eq!(&*got.as_slice::<BF16>()?, &*inference.as_slice::<BF16>()?);
        for row in got.as_slice::<BF16>()?.as_chunks::<K>().0 {
            assert_eq!(row[0].to_f32(), 127.);
            assert_eq!(row[1].to_f32(), expected_quarter);
            assert!(row[2..].iter().all(|x| x.to_f32() == 0.));
        }
        let grads = backward(&y, Some(&g), BackwardMode::Detached).await?;
        let dx = grads.get(&x)?.unwrap().to_device(&Device::Cpu).await?;
        assert_eq!(&*dx.as_slice::<f32>()?, &seed);
        let dw = grads.get(&w)?.unwrap().to_device(&Device::Cpu).await?;
        for (i, &v) in dw.as_slice::<f32>()?.iter().enumerate() {
            let want: f32 = (0..m)
                .map(|r| values[r * K + i / K].to_f32() * seed[r * K + i % K])
                .sum();
            assert_eq!(v, want, "dW must use the original activation at {i}");
        }
        assert_eq!(&*x.detach().to_device(&Device::Cpu).await?.as_slice::<BF16>()?, &values);
        // This view is ineligible in forward, but its transpose IS eligible in
        // backward. dX must not round the seed's -3/8 to zero in that case either.
        let y = x.matmul(&weights, None).await?;
        let grads = backward(&y, Some(&g), BackwardMode::Detached).await?;
        let dx = grads.get(&x)?.unwrap().to_device(&Device::Cpu).await?;
        assert_eq!(&*dx.as_slice::<f32>()?, &seed);
    }
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weights).await?, original_bytes);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_ggml_bf16_straight_through() -> Result<()> {
    straight_through(&Device::Cpu).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE and current GGML, dense GEMM and gradient images"]
async fn native_ggml_bf16_straight_through() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    straight_through(&device).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA ggml images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_ggml_decode_and_matmul() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::cuda_with_images(0, images)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP ggml images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_ggml_decode_and_matmul() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::hip_with_images(0, images)?).await
}
