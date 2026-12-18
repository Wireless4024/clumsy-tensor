//! Forward coverage for every registered format, including shared-header weights.
use clumsy_compute::encoding::QuantizedFormat;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    F16,
    Result,
    Tensor,
};
#[path = "common/quantized.rs"]
mod common;
const N: usize = 35;
const WIDTH: usize = 512;
const BATCH: usize = 2;

fn round(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => value,
        DType::F16 => F16::from_f32(value).to_f32(),
        DType::BF16 => BF16::from_f32(value).to_f32(),
        _ => unreachable!(),
    }
}
async fn run(device: &Device) -> Result<()> {
    let fixtures = common::fixtures(BATCH, N, WIDTH).await?;
    let formats = fixtures.len();
    let mut products = 0;
    for (format, raw, weights) in fixtures {
        let encoded = clumsy_tensor::quantized::from_encoded_format(format, &raw, device)
            .await?
            .reshape(&[BATCH, N, WIDTH])?;
        let mut shapes = vec![
            (1, 5, 65, 3, false, true),
            (4, 5, 257, 3, false, true),
            (17, 33, 65, 1, false, true),
            (33, 3, 511, 1, false, true),
            (17, 3, 65, 3, true, true),
        ];
        // 312 tiles exceed the 4080's 304-CTA policy cap, exercising scratch
        // reuse across grid-stride tiles with distinct weight columns/batches.
        if format == QuantizedFormat::ScaledF8E4M3FN {
            shapes.push((1233, 33, 65, 1, false, false));
        }
        for (m, n, k, offset, strided, all_dtypes) in shapes {
            // Five outputs leave the second logical32 group of a wave64 inactive.
            let batches = if m == 1 { 1 } else { BATCH };
            let encoded = encoded.narrow(0, 0, batches)?;
            let values = (0..m * k)
                .map(|i| ((i * 37 % 59) as f32 - 29.) / 64.)
                .collect::<Vec<_>>();
            let (physical, shape) = if strided {
                let transposed = (0..k)
                    .flat_map(|j| {
                        (0..m).map({
                            let values = &values;
                            move |i| values[i * k + j]
                        })
                    })
                    .collect::<Vec<_>>();
                (transposed, [1, k, m])
            } else {
                (values.clone(), [1, m, k])
            };
            for activation in [DType::F32, DType::F16, DType::BF16] {
                if !all_dtypes && activation != DType::F32 {
                    continue;
                }
                let x = Tensor::from_slice_on(&physical, &shape, device)
                    .await?
                    .to_dtype(activation)
                    .await?;
                let x = if strided { x.permute(&[0, 2, 1])? } else { x };
                for dtype in [DType::F32, DType::F16, DType::BF16] {
                    if !all_dtypes && dtype != DType::F32 {
                        continue;
                    }
                    let rhs = encoded
                        .narrow(1, 0, n)?
                        .narrow(2, offset, k)?
                        .with_dequant_dtype(dtype)?
                        .permute(&[0, 2, 1])?;
                    let output = x
                        .matmul(&rhs, None)
                        .await?
                        .to_device(&Device::Cpu)
                        .await?
                        .to_dtype(DType::F32)
                        .await?;
                    let got = output.as_slice::<f32>()?;
                    for batch in 0..batches {
                        for row in 0..m {
                            for column in 0..n {
                                let mut sum = 0f32;
                                for inner in 0..k {
                                    sum += round(values[row * k + inner], activation)
                                        * round(weights[(batch * N + column) * WIDTH + offset + inner], dtype);
                                }
                                let want = round(sum, activation);
                                let actual = got[(batch * m + row) * n + column];
                                assert!(
                                    (actual - want).abs() <= 2e-4 * want.abs().max(1.),
                                    "{} {activation:?}/{dtype:?} shape {m},{n},{k} offset {offset} strided {strided} [{batch},{row},{column}]: {actual} vs {want}",
                                    format.name()
                                );
                            }
                        }
                    }
                    products += 1;
                }
            }
        }
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&encoded).await?,
            raw,
            "forward mutated {}",
            format.name()
        );
    }
    #[cfg(feature = "ggml")]
    {
        products += run_ggml_matrix(device).await?;
    }
    println!(
        "QUANTIZED_FORWARD_PASS {device:?}: {formats} formats, {products} products, 9 dtype pairs, header/offset/tails/broadcast/strided fallback"
    );
    Ok(())
}

#[cfg(feature = "ggml")]
async fn run_ggml_matrix(device: &Device) -> Result<usize> {
    const PHYSICAL_N: usize = 1027;
    const M: usize = 257;
    const COLUMNS: usize = 1025;
    const OFFSET: usize = 3;
    let mut products = 0;
    for (format, raw, weights) in common::ggml_fixtures(BATCH, PHYSICAL_N, WIDTH) {
        if format == QuantizedFormat::Q8_0 {
            continue;
        }
        let encoded = clumsy_tensor::quantized::from_encoded_format(format, &raw, device)
            .await?
            .reshape(&[BATCH, PHYSICAL_N, WIDTH])?;
        // A crop inside a physical block must retain the golden values for
        // every column, including the partial tiles and broadcast batch.
        let widths: &[usize] = if format == QuantizedFormat::IQ3_S {
            &[65, 257]
        } else {
            &[65]
        };
        for &k in widths {
            let values = (0..M * k)
                .map(|i| ((i * 37 % 59) as f32 - 29.) / 64.)
                .collect::<Vec<_>>();
            let x = Tensor::from_slice_on(&values, &[1, M, k], device)
                .await?
                .to_dtype(DType::BF16)
                .await?;
            let rhs = encoded
                .narrow(1, 1, COLUMNS)?
                .narrow(2, OFFSET, k)?
                .with_dequant_dtype(DType::BF16)?
                .permute(&[0, 2, 1])?;
            let output = x
                .matmul(&rhs, None)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .to_dtype(DType::F32)
                .await?;
            let got = output.as_slice::<f32>()?;
            for batch in 0..BATCH {
                for row in 0..M {
                    for column in 0..COLUMNS {
                        let mut sum = 0f32;
                        for inner in 0..k {
                            sum += round(values[row * k + inner], DType::BF16)
                                * round(
                                    weights[(batch * PHYSICAL_N + column + 1) * WIDTH + OFFSET + inner],
                                    DType::BF16,
                                );
                        }
                        let want = round(sum, DType::BF16);
                        let actual = got[(batch * M + row) * COLUMNS + column];
                        assert!(
                            (actual - want).abs() <= 2e-4 * want.abs().max(1.),
                            "{} BF16 matrix {M},{COLUMNS},{k} [{batch},{row},{column}]: {actual} vs {want}",
                            format.name()
                        );
                    }
                }
            }
            products += 1;
        }
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&encoded).await?,
            raw,
            "matrix forward mutated {}",
            format.name()
        );
    }
    Ok(products)
}

// Exercise the public projection boundary on both sides of the MMVQ/MMQ split.
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
async fn native_ggml_prefill(device: &Device) -> Result<()> {
    for k in [WIDTH, 4096] {
        native_ggml_prefill_width(device, k).await?;
    }
    // The serialized scale is finite, but multiplying by a subgroup factor
    // before storing it in F16 would overflow. Select only the first weight.
    let (m, k) = (8, 256);
    let mut values = vec![BF16::from_f32(0.); m * k];
    for row in values.chunks_exact_mut(k) {
        row[0] = BF16::from_f32(127.);
    }
    let x = Tensor::from_slice_on(&values, &[m, k], device).await?;
    for format in [QuantizedFormat::Q2_K, QuantizedFormat::IQ1_S, QuantizedFormat::Q4_K] {
        let mut raw = vec![0; format.block_bytes()];
        let base = F16::from_f32(8192.).to_bits().to_le_bytes();
        let weight = match format {
            QuantizedFormat::Q2_K => {
                raw[80..82].copy_from_slice(&base);
                raw[82..84].copy_from_slice(&base);
                raw[0] = 0x98;
                raw[16] = 1;
                -8192.
            }
            QuantizedFormat::Q4_K => {
                raw[..2].copy_from_slice(&base);
                raw[2..4].copy_from_slice(&base);
                raw[4] = 8;
                raw[8] = 9;
                raw[16] = 1;
                -8192.
            }
            QuantizedFormat::IQ1_S => {
                raw[..2].copy_from_slice(&base);
                raw[34..36].copy_from_slice(&0xc000u16.to_le_bytes());
                -1.125 * 9. * 8192.
            }
            _ => unreachable!(),
        };
        let w = clumsy_tensor::quantized::from_encoded_format(format, &raw, device)
            .await?
            .reshape(&[1, k])?
            .with_dequant_dtype(DType::BF16)?;
        let w = clumsy_tensor::operation::Projection::prepare_weight(&x, &w)?;
        assert_eq!(w.dtype(), DType::F32, "native MMQ");
        let y = x
            .matmul(&w.permute(&[1, 0])?, None)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        assert_eq!(y.as_slice::<BF16>()?, &[BF16::from_f32(127. * weight); 8], "{format:?}");
    }
    Ok(())
}
#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
async fn native_ggml_prefill_width(device: &Device, k: usize) -> Result<()> {
    const M: usize = 9;
    let mut values = vec![BF16::from_f32(0.); M * k];
    // Different tokens select different K chunks, including the final partial plane.
    let index = |t: usize| t * (k - 1) / (M - 1);
    for t in 0..M {
        values[t * k + index(t)] = BF16::from_f32(127.);
    }
    let input = Tensor::from_slice_on(&values, &[M, k], device).await?;
    for (format, raw, weights) in common::ggml_fixtures(1, N, k) {
        let rhs = clumsy_tensor::quantized::from_encoded_format(format, &raw, device)
            .await?
            .reshape(&[N, k])?
            .with_dequant_dtype(DType::BF16)?;
        let cropped = rhs.narrow(1, 1, k - 1)?;
        assert_eq!(
            clumsy_tensor::operation::Projection::prepare_weight(&input.narrow(1, 1, k - 1)?, &cropped)?.dtype(),
            DType::BF16
        );
        for m in [1, 7, 8, M] {
            let x = input.narrow(0, 0, m)?;
            let w = clumsy_tensor::operation::Projection::prepare_weight(&x, &rhs)?;
            assert_eq!(w.dtype(), DType::F32, "missing packed {format:?} product for {m} rows");
            let output = x
                .matmul(&w.permute(&[1, 0])?, None)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            for (i, actual) in output.as_slice::<BF16>()?.iter().enumerate() {
                let (t, r) = (i / N, i % N);
                let dot = 127. * weights[r * k + index(t)];
                // These MMVQ formats divide the integer lane sum before applying
                // the block scale. For a one-hot activation and unit-magnitude
                // fixture scales that is truncation of the single decoded term.
                let expected = if m < 8
                    && matches!(
                        format,
                        QuantizedFormat::IQ2_XXS
                            | QuantizedFormat::IQ2_XS
                            | QuantizedFormat::IQ2_S
                            | QuantizedFormat::IQ3_XXS
                    ) {
                    dot.trunc()
                } else {
                    dot
                };
                assert_eq!(*actual, BF16::from_f32(expected), "{format:?} M={m} K={k} ({t},{r})");
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "ggml", feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires a native CUDA integer MMQ image"]
async fn cuda_ggml_prefill() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::cuda_with_images(0, images)?;
    // This oracle fixes the ordinary MMVQ/MMQ boundary explicitly.
    clumsy_tensor::without_tuning(|| native_ggml_prefill(&device)).await
}
#[cfg(all(feature = "ggml", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires a native wave32 HIP integer MMQ image"]
async fn hip_ggml_prefill() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    clumsy_tensor::without_tuning(|| native_ggml_prefill(&device)).await
}

#[clumsy_compute_macros::test]
async fn cpu_quantized_forward() -> Result<()> {
    run(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_quantized_forward() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::cuda_with_images(0, images)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_quantized_forward() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::hip_with_images(0, images)?).await
}
