use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    Fp8Scale,
    Result,
    Tensor,
};

#[test]
fn saved_fp8_weight_adjoint_preserves_full_seed_under_autocast() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        let (m, k, n) = if matches!(device, Device::Cpu) {
            (32, 5, 7)
        } else {
            (32, 1024, 2048)
        };
        let source = [0.2f32, -0.7, 1.1, 1.4];
        // E4M3FN values after quantization with decode scale 1/8.
        let rounded = [0.203125f32, -0.6875, 1.125, 1.375];
        let input = Tensor::from_slice_on(
            &(0..m * k).map(|i| source[i % k % 4]).collect::<Vec<_>>(),
            &[m, k],
            &device,
        )
        .await?;
        let mut seeds = vec![0f32; m * n];
        for col in 0..n {
            seeds[col] = 1. + 1. / [2048., 4096., 8192.][col % 3];
            seeds[n + col] = -1.;
        }
        let seed = Tensor::from_slice_on(&seeds, &[m, n], &device).await?;
        for dtype in [DType::F32, DType::BF16] {
            let master = Tensor::from_slice_on(&vec![0.125f32; n * k], &[n, k], &device)
                .await?
                .with_grad_dtype(dtype)?;
            let weight =
                clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&master, Fp8Scale::Value(0.125)).await?;
            let output =
                clumsy_tensor::operation::linalg::scaled_mm(&input, &weight.transpose(-2, -1)?, Fp8Scale::Value(0.125))
                    .await?;
            drop(weight);
            for _ in 0..2 {
                let gradients =
                    clumsy_tensor::amp::autocast_bf16(backward(&output, Some(&seed), BackwardMode::Detached)).await?;
                assert!(gradients.get(&input)?.is_none());
                let actual = gradients.get(&master)?.expect("physical weight producer gradient");
                assert_eq!(actual.dtype(), dtype);
                assert_eq!(actual.shape(), master.shape());
                let host = actual.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
                for (index, &got) in host.as_slice::<f32>()?.iter().enumerate() {
                    let col = index / k;
                    let saved = rounded[index % k % 4];
                    let mut expected = 0f32;
                    for row in 0..m {
                        expected = seeds[row * n + col].mul_add(saved, expected);
                    }
                    if dtype == DType::BF16 {
                        expected = BF16::from_f32(expected).to_f32();
                    }
                    assert_eq!(got.to_bits(), expected.to_bits(), "{dtype:?} index={index}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn fp8_weight_adjoint_keeps_negative_zero_at_contraction_boundaries() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        let (k, n) = if matches!(device, Device::Cpu) {
            (5, 7)
        } else {
            (1024, 2048)
        };
        for m in [32, 42] {
            let mut values = vec![0f32; m * k];
            // 2^-129. `powi` would compute 2^129, which overflows F32, and return its reciprocal +0 unless the
            // compiler folds the call.
            values[(m - 1) * k..].fill(f32::MIN_POSITIVE / 8.);
            let input = Tensor::from_slice_on(&values, &[m, k], &device).await?;
            let master = Tensor::from_slice_on(&vec![1f32; n * k], &[n, k], &device)
                .await?
                .with_grad()?;
            let weight =
                clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&master, Fp8Scale::Value(1.)).await?;
            let output = clumsy_tensor::operation::linalg::scaled_mm(
                &input,
                &weight.transpose(-2, -1)?,
                Fp8Scale::Value(2f32.powi(-120)),
            )
            .await?;
            let mut seeds = vec![0f32; m * n];
            seeds[(m - 1) * n..].fill(-2f32.powi(-22));
            let seed = Tensor::from_slice_on(&seeds, &[m, n], &device).await?;
            let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
            let actual = gradients
                .get(&master)?
                .expect("weight gradient")
                .to_device(&Device::Cpu)
                .await?;
            for &value in actual.as_slice::<f32>()?.iter() {
                assert_eq!(value.to_bits(), (-0f32).to_bits(), "contraction={m}");
            }
        }
        Ok(())
    })
}
