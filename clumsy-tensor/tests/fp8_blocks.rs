//! Exact block-scale boundary and original-coordinate fixtures.
use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DType,
    Device,
    F8E4M3FN,
    Fp8Scale,
    QuantizedFormat,
    Result,
    StorageFormat,
    Tensor,
};

async fn values(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

async fn codec(device: &Device) -> Result<()> {
    let shape = [129, 257];
    let layout = Fp8BlockLayout::new(shape[0], shape[1], Fp8Grid::Cell128)?;
    let raw = vec![F8E4M3FN::from_bits(0x38); shape[0] * shape[1]];
    let scales = [1f32, 2., 4., 8., 16., 32.];
    let payload = Tensor::from_slice_on(&raw, &shape, device).await?;
    let grid = Tensor::from_slice_on(&scales, &[2, 3], device).await?;
    let encoded = clumsy_tensor::quantized::with_fp8_block_scales(&payload, &grid).await?;
    let (codes, actual_scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    assert_eq!(codes, vec![0x38; raw.len()]);
    assert_eq!(actual_scales, scales);
    assert_eq!(encoded.storage().num_bytes(), layout.byte_len()?);
    let view = encoded.narrow(0, 127, 2)?.narrow(1, 127, 3)?.permute(&[1, 0])?;
    assert!(view.shares_storage(&encoded));
    assert_eq!(
        values(&clumsy_tensor::quantized::dequantize::<f32>(&view).await?).await?,
        [1., 8., 2., 16., 2., 16.]
    );
    let flat_view = encoded.reshape(&[raw.len()])?.narrow(0, 128 * 257 + 127, 3)?;
    assert_eq!(
        values(&clumsy_tensor::quantized::dequantize::<f32>(&flat_view).await?).await?,
        [8., 16., 16.]
    );
    let bytes = clumsy_tensor::quantized::encoded_bytes(&encoded).await?;
    let pool = clumsy_tensor::TensorPool::new(0);
    let pooled = pool
        .load_bytes(
            &bytes,
            StorageFormat::Encoded(QuantizedFormat::BlockScaledF8E4M3FN(layout)),
            &shape,
            device,
            bytes.len(),
        )
        .await?;
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&pooled).await?, bytes);
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&encoded.to_device(&Device::Cpu).await?).await?,
        bytes
    );
    for at in [0, 32 + raw.len(), layout.scale_offset()?] {
        let mut invalid = bytes.clone();
        if at == layout.scale_offset()? {
            invalid[at..at + 4].copy_from_slice(&0f32.to_le_bytes());
        } else {
            invalid[at] ^= 1;
        }
        assert!(
            clumsy_tensor::quantized::from_encoded_format(
                QuantizedFormat::BlockScaledF8E4M3FN(layout),
                &invalid,
                device
            )
            .await
            .is_err()
        );
    }
    let wrong = Tensor::from_slice_on(&[1f32; 4], &[2, 2], device).await?;
    assert!(
        clumsy_tensor::quantized::with_fp8_block_scales(&payload, &wrong)
            .await
            .is_err()
    );
    for invalid in [0., -1., f32::NAN, f32::INFINITY] {
        let mut bad = scales;
        bad[3] = invalid;
        assert!(
            clumsy_tensor::quantized::with_fp8_block_scales(
                &payload,
                &Tensor::from_slice_on(&bad, &[2, 3], device).await?
            )
            .await
            .is_err()
        );
    }

    let exact = [
        0.,
        -0.,
        1.0625,
        1.1875,
        -1.0625,
        -1.1875,
        2f32.powi(-10),
        3. * 2f32.powi(-10),
        -2f32.powi(-10),
        -3. * 2f32.powi(-10),
        2f32.powi(-9),
        -2f32.powi(-9),
        448.,
        -448.,
    ];
    let expected = [
        0x00, 0x80, 0x38, 0x3a, 0xb8, 0xba, 0x00, 0x02, 0x80, 0x82, 0x01, 0x81, 0x7e, 0xfe,
    ];
    let mut input = vec![0f32; 128 * 128];
    input[..exact.len()].copy_from_slice(&exact);
    let source = Tensor::from_slice_on(&input, &[128, 128], device).await?;
    let encoded = clumsy_tensor::quantized::quantize_fp8_blockwise(&source).await?;
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    assert_eq!(&codes[..exact.len()], expected);
    assert_eq!(scales, [1.]);
    let transposed = clumsy_tensor::quantized::quantize_fp8_blockwise(&source.permute(&[1, 0])?).await?;
    let (transposed_codes, _) = clumsy_tensor::quantized::fp8_block_parts(&transposed).await?;
    for (column, &code) in expected.iter().enumerate() {
        assert_eq!(transposed_codes[column * 128], code);
    }

    // A weight cell still encodes when its reciprocal multiplier leaves F32.
    let mut tiny = vec![0f32; 128 * 128];
    tiny[..2].copy_from_slice(&[1e-37, -5e-38]);
    let encoded =
        clumsy_tensor::quantized::quantize_fp8_blockwise(&Tensor::from_slice_on(&tiny, &[128, 128], device).await?)
            .await?;
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    assert_eq!(&codes[..3], [0x7e, 0xf6, 0x00]);
    assert_eq!(scales[0].to_bits(), (1e-37f32 / 448.).to_bits());

    let zeros = Tensor::from_slice_on(&[0f32, -0.], &[1, 2], device).await?;
    for encoded in [
        clumsy_tensor::quantized::quantize_fp8_blockwise(&zeros).await?,
        clumsy_tensor::quantized::quantize_fp8_groupwise(&zeros).await?,
    ] {
        let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
        assert_eq!(codes, [0, 128]);
        assert_eq!(scales, [1.]);
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let source = Tensor::from_slice_on(&[bad], &[1, 1], device).await?;
        assert!(clumsy_tensor::quantized::quantize_fp8_blockwise(&source).await.is_err());
        assert!(clumsy_tensor::quantized::quantize_fp8_groupwise(&source).await.is_err());
    }
    println!(
        "FP8_BLOCK_CODEC_PASS {device:?}: exact bytes, tail grids, original-coordinate views, invalid metadata, rounding, signed zero"
    );
    Ok(())
}

async fn forward(device: &Device) -> Result<()> {
    let (n, k) = (129, 256);
    let codes = (0..n * k)
        .map(|i| {
            F8E4M3FN::from_bits(match (i / k < 128, i % k < 128) {
                (true, true) => 0x38,
                (true, false) => 0xc0,
                (false, true) => 0x44,
                (false, false) => 0x48,
            })
        })
        .collect::<Vec<_>>();
    let weight = clumsy_tensor::quantized::with_fp8_block_scales(
        &Tensor::from_slice_on(&codes, &[n, k], device).await?,
        &Tensor::from_slice_on(&[0.5f32, 2., 1., 0.25], &[2, 2], device).await?,
    )
    .await?;
    let input = (0..2 * k)
        .map(|i| match (i / k, i % k < 128) {
            (0, true) => 14f32,
            (0, false) => 7.,
            (_, true) => 28.,
            (_, false) => -56.,
        })
        .collect::<Vec<_>>();
    let rhs = weight.permute(&[1, 0])?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let lhs = Tensor::from_slice_on(&input, &[2, k], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let output = clumsy_tensor::operation::linalg::scaled_mm(&lhs, &rhs, Fp8Scale::DynamicGroups).await?;
        let got = values(&output).await?;
        assert_eq!(&got[..128], &[-2688.; 128]);
        assert_eq!(got[128], 6272.);
        assert_eq!(&got[129..257], &[30464.; 128]);
        assert_eq!(got[257], 3584.);
        let sliced = clumsy_tensor::operation::linalg::scaled_mm(
            &lhs.narrow(1, 128, 128)?,
            &rhs.narrow(0, 128, 128)?,
            Fp8Scale::DynamicGroups,
        )
        .await?;
        let got = values(&sliced).await?;
        assert_eq!(&got[..128], &[-3584.; 128]);
        assert_eq!(got[128], 896.);
        assert_eq!(&got[129..257], &[28672.; 128]);
        assert_eq!(got[257], -7168.);
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(&lhs, &rhs, Fp8Scale::AbsMax)
                .await
                .is_err()
        );
        assert!(
            clumsy_tensor::operation::linalg::scaled_mm(
                &lhs.narrow(1, 1, 128)?,
                &rhs.narrow(0, 1, 128)?,
                Fp8Scale::DynamicGroups
            )
            .await
            .is_err()
        );
    }
    // Tail K group is masked before both code and scale accesses.
    let weight = clumsy_tensor::quantized::with_fp8_block_scales(
        &Tensor::from_slice_on(&vec![F8E4M3FN::from_bits(0x38); 129 * 131], &[129, 131], device).await?,
        &Tensor::from_slice_on(&[1f32, 2., 4., 8.], &[2, 2], device).await?,
    )
    .await?;
    let lhs = Tensor::from_slice_on(&vec![448f32; 131], &[1, 131], device).await?;
    let got = values(
        &clumsy_tensor::operation::linalg::scaled_mm(&lhs, &weight.permute(&[1, 0])?, Fp8Scale::DynamicGroups).await?,
    )
    .await?;
    assert_eq!(&got[..128], &[60032.; 128]);
    assert_eq!(got[128], 240128.);
    println!("FP8_BLOCK_FORWARD_PASS {device:?}: exact K/N scale boundaries, F32/F16/BF16, aligned view, masked tails");
    Ok(())
}

async fn nonzero_tail_codec(device: &Device) -> Result<()> {
    let (rows, columns) = (129, 257);
    let mut source = Vec::with_capacity(rows * columns);
    let mut expected = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for column in 0..columns {
            let cell = row / 128 * 3 + column / 128;
            let peak = (1u32 << cell) as f32;
            let maximum = row % 128 == 0 && column % 128 == 0;
            let negative = (row + column) % 2 != 0;
            source.push((if maximum { peak } else { peak / 2. }) * if negative { -1. } else { 1. });
            expected.push((if maximum { 0x7e } else { 0x76 }) | if negative { 0x80 } else { 0 });
        }
    }
    let encoded = clumsy_tensor::quantized::quantize_fp8_blockwise(
        &Tensor::from_slice_on(&source, &[rows, columns], device).await?,
    )
    .await?;
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    assert_eq!(codes, expected);
    assert_eq!(
        scales.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        [0x3b124925, 0x3b924925, 0x3c124925, 0x3c924925, 0x3d124925, 0x3d924925]
    );
    // Direct F32-to-E4 nearest-even conversion distinguishes this BF16 witness
    // from a conversion that first truncates the normalized value to F16.
    let mut source = vec![0f32; 128];
    source[0] = 163.;
    source[1] = 0.38671875;
    let encoded = clumsy_tensor::quantized::quantize_fp8_groupwise(
        &Tensor::from_slice_on(&source, &[1, 128], device)
            .await?
            .to_dtype(DType::BF16)
            .await?,
    )
    .await?;
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    assert_eq!(&codes[..2], [0x7e, 0x39]);
    assert_eq!(scales, [163f32 / 448.]);
    println!(
        "FP8_BLOCK_TAIL_ENCODE_PASS {device:?}: six nonzero cells, one-row/one-column tails, direct nearest-even witness"
    );
    Ok(())
}

async fn ordinary_matmul(device: &Device) -> Result<()> {
    let weight = clumsy_tensor::quantized::with_fp8_block_scales(
        &Tensor::from_slice_on(&vec![F8E4M3FN::from_bits(0x38); 129 * 256], &[129, 256], device).await?,
        &Tensor::from_slice_on(&[1f32, 2., 4., 8.], &[2, 2], device).await?,
    )
    .await?;
    let rhs = weight.narrow(0, 127, 2)?.permute(&[1, 0])?;
    for rows in [2, 17] {
        let input = Tensor::from_slice_on(&vec![1f32; rows * 256], &[rows, 256], device).await?;
        let output = values(&input.matmul(&rhs, None).await?).await?;
        assert_eq!(output, [384f32, 1536.].repeat(rows));
    }
    println!("FP8_BLOCK_ORDINARY_MATMUL_PASS {device:?}: MMVQ/MMQ admission shapes, nonzero origin crossing N128");
    Ok(())
}

async fn block_broadcast_vjp(device: &Device) -> Result<()> {
    const N: usize = 128;
    const K: usize = 128;
    let input_values = (0..2 * K)
        .map(|index| 448f32 * (index / K + 1) as f32)
        .collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&input_values, &[2, 1, 1, K], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let weight_values = (0..3 * N * K)
        .map(|index| 448f32 * (index / (N * K) + 1) as f32)
        .collect::<Vec<_>>();
    let master = Tensor::from_slice_on(&weight_values, &[3 * N, K], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let packed = clumsy_tensor::quantized::quantize_fp8_blockwise(&master).await?;
    let before = clumsy_tensor::quantized::encoded_bytes(&packed).await?;
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&packed).await?;
    assert_eq!(codes, vec![0x7e; 3 * N * K]);
    assert_eq!(scales, [1., 2., 3.]);
    let rhs = packed.reshape(&[1, 3, N, K])?.permute(&[0, 1, 3, 2])?;
    let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &rhs, Fp8Scale::DynamicGroups).await?;
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [2, 3, 1, N]);
    let got = values(&output).await?;
    for a_batch in 0..2 {
        for w_batch in 0..3 {
            let expected = 25_690_112f32 * (a_batch + 1) as f32 * (w_batch + 1) as f32;
            let start = (a_batch * 3 + w_batch) * N;
            assert_eq!(&got[start..start + N], &vec![expected; N]);
        }
    }
    let seed = Tensor::from_slice_on(&vec![1f32; 2 * 3 * N], &[2, 3, 1, N], device).await?;
    let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    let da = gradients.get(&input)?.expect("original activation gradient");
    let dw = gradients.get(&master)?.expect("original physical weight gradient");
    assert_eq!(da.dtype(), DType::F32);
    assert_eq!(dw.dtype(), DType::F32);
    assert_eq!(da.layout().dims().collect::<Vec<_>>(), [2, 1, 1, K]);
    assert_eq!(dw.layout().dims().collect::<Vec<_>>(), [3 * N, K]);
    assert_eq!(values(da).await?, vec![344_064f32; 2 * K]);
    assert_eq!(values(dw).await?, vec![1344f32; 3 * N * K]);
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&packed).await?, before);
    drop(rhs);
    drop(packed);
    let replay = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(
        values(replay.get(&master)?.expect("retained physical producer")).await?,
        vec![1344f32; 3 * N * K]
    );
    println!(
        "FP8_BLOCK_BROADCAST_VJP_PASS {device:?}: both broadcast reductions, physical coordinates, original producer"
    );
    Ok(())
}

async fn rowwise_codec(device: &Device) -> Result<()> {
    let k = 129;
    let mut input = vec![0f32; 4 * k];
    input[0] = 163.;
    input[1] = 0.38671875;
    input[k] = 163. / 1024.;
    input[k + 1] = 0.38671875 / 1024.;
    input[2 * k + 1] = -0.;
    input[3 * k] = 1e-12;
    input[3 * k + 1] = 5e-13;
    let source = Tensor::from_slice_on(&input, &[4, k], device).await?;
    let encoded = clumsy_tensor::quantized::quantize_fp8_rowwise(&source).await?;
    let layout = Fp8BlockLayout::new(4, k, Fp8Grid::FullRow)?;
    let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
    assert_eq!(encoded.quantization(), Some(format));
    let (codes, scales) = clumsy_tensor::quantized::fp8_block_parts(&encoded).await?;
    assert_eq!(&codes[..2], &[0x7e, 0x38]);
    assert_eq!(&codes[k..k + 2], &[0x7e, 0x38]);
    assert_eq!(&codes[2 * k..2 * k + 2], &[0, 0x80]);
    assert_eq!(&codes[3 * k..3 * k + 2], &[0x38, 0x30]);
    assert_eq!(scales.len(), 4);
    assert_eq!(scales[2].to_bits(), 0);
    assert!(scales[3] > 0. && scales[3] < 1e-12);
    let bytes = clumsy_tensor::quantized::encoded_bytes(&encoded).await?;
    let restored = clumsy_tensor::quantized::from_encoded_format(format, &bytes, device)
        .await?
        .reshape(&[4, k])?;
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&restored).await?, bytes);
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&restored.to_device(&Device::Cpu).await?).await?,
        bytes
    );
    let view = restored.narrow(0, 1, 3)?.narrow(1, 1, 1)?;
    assert_eq!(
        values(&clumsy_tensor::quantized::dequantize::<f32>(&view).await?).await?,
        [scales[1], -0., scales[3] * 0.5]
    );
    let mut invalid = bytes.clone();
    invalid[layout.scale_offset()?..layout.scale_offset()? + 4].copy_from_slice(&(-1f32).to_le_bytes());
    assert!(
        clumsy_tensor::quantized::from_encoded_format(format, &invalid, device)
            .await
            .is_err()
    );
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(
            clumsy_tensor::quantized::quantize_fp8_rowwise(&Tensor::from_slice_on(&[bad], &[1, 1], device).await?)
                .await
                .is_err()
        );
    }
    let empty =
        clumsy_tensor::quantized::quantize_fp8_rowwise(&Tensor::from_slice_on(&[] as &[f32], &[2, 0], device).await?)
            .await?;
    assert_eq!(
        empty.storage().num_bytes(),
        Fp8BlockLayout::new(2, 0, Fp8Grid::FullRow)?.byte_len()?
    );
    {
        let source = source.with_grad_dtype(DType::F32)?;
        let weight = clumsy_tensor::quantized::with_fp8_scale(
            &Tensor::from_slice_on(&[F8E4M3FN::from_bits(0x38); 2 * 129], &[2, k], device).await?,
            0.5,
        )
        .await?
        .with_grad_dtype(DType::F32)?;
        let output =
            clumsy_tensor::operation::linalg::scaled_mm(&source, &weight.permute(&[1, 0])?, Fp8Scale::DynamicRows)
                .await?;
        let cotangent = Tensor::from_slice_on(&[1f32; 8], &[4, 2], device).await?;
        let gradients = backward(&output, Some(&cotangent), BackwardMode::Detached).await?;
        assert_eq!(values(gradients.get(&source)?.unwrap()).await?, vec![1.; 4 * k]);
        let decoded = values(&clumsy_tensor::quantized::dequantize::<f32>(&encoded).await?).await?;
        let expected = (0..2 * k)
            .map(|i| (0..4).map(|r| decoded[r * k + i % k]).sum::<f32>())
            .collect::<Vec<_>>();
        let actual = values(gradients.get(&weight)?.unwrap()).await?;
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs());
        }
    }
    // Cross the shared GEMM's M32 tile boundary with distinct row scales.
    let row_values = (0..33).map(|row| 448f32 * 2f32.powi(row % 9 - 4)).collect::<Vec<_>>();
    let multi_row = Tensor::from_slice_on(
        &row_values
            .iter()
            .flat_map(|&value| std::iter::repeat_n(value, k))
            .collect::<Vec<_>>(),
        &[33, k],
        device,
    )
    .await?;
    let weight = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice_on(&[F8E4M3FN::from_bits(0x38); 2 * 129], &[2, k], device).await?,
        0.5,
    )
    .await?;
    let output =
        clumsy_tensor::operation::linalg::scaled_mm(&multi_row, &weight.permute(&[1, 0])?, Fp8Scale::DynamicRows)
            .await?;
    let expected = row_values
        .iter()
        .flat_map(|&value| [value * k as f32 * 0.5; 2])
        .collect::<Vec<_>>();
    assert_eq!(values(&output).await?, expected);
    println!(
        "FP8_DYNAMIC_ROWS_PASS {device:?}: conversion, zero/tiny, full-row decode views, transfer, first-order saved-operand gradients, M33 tile scales"
    );
    Ok(())
}

async fn run(device: &Device) -> Result<()> {
    codec(device).await?;
    nonzero_tail_codec(device).await?;
    ordinary_matmul(device).await?;
    forward(device).await?;
    rowwise_codec(device).await?;
    block_broadcast_vjp(device).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_blocks() -> Result<()> {
    run(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA DATA/NN images"]
async fn cuda_fp8_blocks() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP DATA/NN images"]
async fn hip_fp8_blocks() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::hip_with_images(0, images)?).await
}
