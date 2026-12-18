//! Imported 1x32 weights retain original scale coordinates and dense activations.
use clumsy_compute::encoding::{
    BlockScaledF8E4M3FN,
    Fp8BlockHeader,
    Fp8BlockLayout,
    Fp8Grid,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    F8E4M3FN,
    F16,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
};

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

fn rounded(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => value,
        DType::F16 => F16::from_f32(value).to_f32(),
        DType::BF16 => BF16::from_f32(value).to_f32(),
        _ => unreachable!(),
    }
}

async fn batched_bf16_view(device: &Device) -> Result<()> {
    const BATCHES: usize = 2;
    const PHYSICAL_ROWS: usize = 7;
    const PHYSICAL_K: usize = 96;
    const M: usize = 33;
    const N: usize = 5;
    const K: usize = 65;
    let layout = Fp8BlockLayout::new(BATCHES * PHYSICAL_ROWS, PHYSICAL_K, Fp8Grid::Row32)?;
    let mut bytes = layout.header()?.to_vec();
    for row in 0..BATCHES * PHYSICAL_ROWS {
        let code = if row % 2 == 0 { 0x38 } else { 0xb8 };
        bytes.extend(std::iter::repeat_n(code, PHYSICAL_K));
    }
    bytes.resize(layout.scale_offset()?, 0);
    for row in 0..BATCHES * PHYSICAL_ROWS {
        let base = (1u32 << row) as f32 / 16.;
        for group in [0.25, 2., 8.] {
            bytes.extend((base * group).to_le_bytes());
        }
    }
    let encoded =
        clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::BlockScaledF8E4M3FN(layout), &bytes, device)
            .await?
            .reshape(&[BATCHES, PHYSICAL_ROWS, PHYSICAL_K])?;
    let weight = encoded
        .narrow(1, 1, N)?
        .narrow(2, 31, K)?
        .with_dequant_dtype(DType::BF16)?
        .permute(&[0, 2, 1])?;
    assert!(weight.shares_storage(&encoded));
    let mut input = vec![0f32; BATCHES * M * K];
    let mut expected = Vec::with_capacity(BATCHES * M * N);
    // Selected physical rows are 1..6 and 8..13. These signed row factors
    // are independent of the view's logical coordinates and scale decoder.
    let row_factors = [[-0.125f64, 0.25, -0.5, 1., -2.], [16., -32., 64., -128., 256.]];
    for batch in 0..BATCHES {
        for row in 0..M {
            let factor = (row + 1) as f64 / 32. * if batch == 0 { 1. } else { -1. };
            for (inner, value) in [(0, 1.), (1, 0.5), (32, -0.25), (33, -0.5), (64, 0.25)] {
                input[(batch * M + row) * K + inner] = (value * factor) as f32;
            }
            // Physical K indices 31, 32, 63, 64 and 95 contribute
            // (1/4 + 1 - 1/2 - 4 + 2) * factor * row_factor.
            // Every input, product, partial sum and result is binary-exact.
            expected.extend(row_factors[batch].map(|weight| BF16::from_f32((-1.25 * factor * weight) as f32).to_f32()));
        }
    }
    let input = Tensor::from_slice_on(&input, &[BATCHES, M, K], device)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    assert_eq!(values(&input.matmul(&weight, None).await?).await?, expected);
    assert!(weight.shares_storage(&encoded));
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&encoded).await?, bytes);
    Ok(())
}

async fn run(device: &Device) -> Result<()> {
    const K: usize = 65;
    let layout = Fp8BlockLayout::new(3, K, Fp8Grid::Row32)?;
    let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
    let scales = [0.25f32, 2., 16., 0.5, 4., 32., 1., 8., 64.];
    let codes = [0x38u8, 0x40, 0xb8]
        .into_iter()
        .flat_map(|code| std::iter::repeat_n(code, K))
        .collect::<Vec<_>>();
    let mut bytes = layout.header()?.to_vec();
    bytes.extend(&codes);
    bytes.resize(layout.scale_offset()?, 0);
    for scale in scales {
        bytes.extend(scale.to_le_bytes());
    }
    let encoded = clumsy_tensor::quantized::from_encoded_format(format, &bytes, device)
        .await?
        .reshape(&[3, K])?;
    assert_eq!(
        clumsy_tensor::quantized::fp8_block_parts(&encoded).await?,
        (codes, scales.to_vec())
    );
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&encoded.to_device(&Device::Cpu).await?).await?,
        bytes
    );
    let view = encoded.narrow(0, 1, 2)?.narrow(1, 31, 3)?.permute(&[1, 0])?;
    assert!(view.shares_storage(&encoded));
    assert_eq!(
        values(&clumsy_tensor::quantized::dequantize::<f32>(&view).await?).await?,
        [1., -1., 8., -8., 8., -8.]
    );
    let row_boundary = encoded.reshape(&[3 * K])?.narrow(0, K - 1, 2)?;
    assert_eq!(
        values(&clumsy_tensor::quantized::dequantize::<f32>(&row_boundary).await?).await?,
        [16., 1.]
    );

    // The three nonzero inputs are exactly representable in BF16/F16 but cannot
    // all be retained by E4M3FN activation quantization. Their products have
    // hand-computed binary-exact sums across both group boundaries and the tail.
    let sums = [-2.7421875f32, -10.96875, 10.96875];
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let weight = encoded.with_dequant_dtype(dtype)?.permute(&[1, 0])?;
        for m in [1, 15, 16, 17] {
            let mut input = vec![0f32; m * K];
            let mut expected = Vec::with_capacity(m * 3);
            for row in 0..m {
                let factor = if row % 2 == 0 { 1. } else { 2. };
                input[row * K + 31] = 0.53125 * factor;
                input[row * K + 32] = 1.0625 * factor;
                input[row * K + 64] = -0.3125 * factor;
                expected.extend(sums.map(|value| rounded(value * factor, dtype)));
            }
            let input = Tensor::from_slice_on(&input, &[m, K], device)
                .await?
                .to_dtype(dtype)
                .await?;
            assert_eq!(values(&input.matmul(&weight, None).await?).await?, expected);
            assert!(
                clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::DynamicGroups)
                    .await
                    .is_err()
            );
        }
        let input = Tensor::from_slice_on(&[0.53125f32, 1.0625, -0.3125], &[1, 3], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let output = input.matmul(&view.with_dequant_dtype(dtype)?, None).await?;
        assert_eq!(
            values(&output).await?,
            [rounded(6.53125, dtype), rounded(-6.53125, dtype)]
        );
    }

    {
        let input = Tensor::from_slice_on(&[0.53125f32; K], &[1, K], device)
            .await?
            .with_grad_dtype(DType::F32)?;
        let output = input.matmul(&encoded.permute(&[1, 0])?, None).await?;
        let seed = Tensor::from_slice_on(&[1f32, 2., -1.], &[1, 3], device).await?;
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        let mut expected = vec![3.25f32; 32];
        expected.extend([26f32; 32]);
        expected.push(208.);
        assert_eq!(
            values(gradients.get(&input)?.expect("dense input gradient")).await?,
            expected
        );
    }
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&encoded).await?, bytes);
    batched_bf16_view(device).await?;
    println!(
        "MXFP8_WEIGHT_ONLY_PASS {device:?}: exact codes/scales, row/group/tail and batched BF16 views, dense-activation F32/F16/BF16 matmul"
    );
    Ok(())
}

#[test]
fn row_grid_scale_counts_include_the_tail() -> Result<()> {
    assert_eq!(Fp8BlockLayout::new(3, 65, Fp8Grid::Row128)?.scale_count()?, 3);
    assert_eq!(Fp8BlockLayout::new(3, 65, Fp8Grid::Row32)?.scale_count()?, 9);
    assert_eq!(Fp8BlockLayout::new(3, 65, Fp8Grid::FullRow)?.scale_count()?, 3);
    Ok(())
}

#[test]
fn native_grid_encoder_does_not_quantize_mxfp8() {
    use clumsy_compute::memory::Global;
    let header = Fp8BlockHeader {
        rows: 1,
        columns: 32,
        row_group: 1,
        column_group: 32,
        scale_offset: 64,
        reserved: [0; 2],
    };
    let source = [1f32; 32];
    let mut codes = [BlockScaledF8E4M3FN(F8E4M3FN::from_bits(0x55)); 32];
    let mut scales = [99f32];
    let mut status = 0u32;
    unsafe {
        clumsy_compute::encoding::encode_grid(
            &Global::new(source.as_ptr()),
            &Global::new(&header),
            &Global::new_mut(codes.as_mut_ptr()),
            &Global::new_mut(scales.as_mut_ptr()),
            &Global::new_mut(&raw mut status),
            1,
        );
    }
    assert_eq!(status, 4);
    assert!(codes.iter().all(|code| code.0.to_bits() == 0x55));
    assert_eq!(scales, [99.]);
}

#[clumsy_compute_macros::test]
async fn cpu_mxfp8_weight_only() -> Result<()> {
    run(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA DATA/NN images"]
async fn cuda_mxfp8_weight_only() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP DATA/NN images"]
async fn hip_mxfp8_weight_only() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    run(&Device::hip_with_images(0, images)?).await
}
