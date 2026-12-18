//! Fused bias boundary, descriptor rebinding, layout handling and first-order AD.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        ConstantOutputs,
        jvp,
        taylor,
    },
};

#[clumsy_compute_macros::test]
async fn cpu_optional_bias_dense_and_encoded() -> Result<()> {
    use clumsy_compute::encoding::ScaledF8E4M3FN;
    use clumsy_tensor::{
        Fp8Scale,
        quantized::quantize_with,
    };

    let x = Tensor::from_slice(&[1f32, 2., -1., 1.], &[2, 2])?;
    let w = Tensor::from_slice(&[1f32, -2., 3., 4.], &[2, 2])?;
    let b = Tensor::from_slice(&[1f32, -1.], &[2])?.with_grad()?;
    let encoded = quantize_with::<ScaledF8E4M3FN>(&w, Fp8Scale::Value(1.)).await?;
    for weight in [&w, &encoded] {
        let plain = x.matmul(weight, None).await?;
        assert_eq!(plain.as_slice::<f32>()?, [7., 6., 2., 6.]);
        let y = x.matmul(weight, Some(&b)).await?;
        assert_eq!(y.as_slice::<f32>()?, [8., 5., 3., 5.]);
        let grads = backward(&y.sum(.., false).await?, None, BackwardMode::Detached).await?;
        assert_eq!(grads.get(&b)?.unwrap().as_slice::<f32>()?, [2., 2.]);
        assert!(x.matmul(weight, Some(&b.reshape(&[1, 2])?)).await.is_err());
    }
    Ok(())
}

async fn tensor(values: &[f32], shape: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(
        &values.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
        shape,
        device,
    )
    .await
}
async fn bits(value: Tensor) -> Result<Vec<u16>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<BF16>()?
        .iter()
        .map(|x| x.to_bits())
        .collect())
}

#[clumsy_compute_macros::test]
async fn biased_matmul_applies_bias_before_output_and_rebinds_bias() -> Result<()> {
    let device = Device::from_env()?;
    let (m, n, k) = (32, 32, 32);
    let mut av = vec![0f32; m * k];
    let mut bv = vec![0f32; n * k];
    for row in 0..m {
        av[row * k] = 1.;
        av[row * k + 1] = 1. / 256.;
    }
    for column in 0..n {
        bv[column * k] = 1.;
        bv[column * k + 1] = 1.;
    }
    let a = tensor(&av, &[m, k], &device).await?;
    let b = tensor(&bv, &[n, k], &device).await?.permute(&[1, 0])?;
    let positive = tensor(&vec![1. / 256.; n], &[n], &device).await?;
    let negative = tensor(&vec![-1. / 256.; n], &[n], &device).await?;
    // The dot product is exactly a BF16 midpoint. A separate matrix output
    // rounds to 1; another half-ULP bias still rounds to 1. One final rounding
    // after the positive bias instead produces 1 + 1/128.
    let separate = a.matmul(&b, None).await?.add(&positive).await?;
    assert_eq!(bits(separate).await?, vec![0x3f80; m * n]);
    #[cfg(feature = "cublaslt")]
    let before = match &device {
        Device::Cuda(device) => Some(device.vendor_gemm_stats()),
        _ => None,
    };
    for (bias, expected) in [(&positive, 0x3f81), (&negative, 0x3f80), (&positive, 0x3f81)] {
        let output = a.matmul(&b, Some(bias)).await?;
        assert!(output.layout().dims().eq([m, n]));
        assert_eq!(output.dtype(), DType::BF16);
        assert_eq!(bits(output).await?, vec![expected; m * n]);
    }
    #[cfg(feature = "cublaslt")]
    if let (Device::Cuda(device), Some(before)) = (&device, before) {
        let after = device.vendor_gemm_stats();
        assert_eq!(
            after.executions - before.executions,
            3,
            "biased CUDA products bypassed cuBLASLt"
        );
        assert!(
            after.cache_hits >= before.cache_hits + 2,
            "equal geometries did not reuse the biased plan"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn biased_matmul_packed_bias_has_a_distinct_column_and_batch_contract() -> Result<()> {
    let device = Device::from_env()?;
    let (m, n, k) = (16, 48, 32);
    for batches in [1, 2] {
        let mut av = vec![0f32; batches * m * k];
        for batch in 0..batches {
            for row in 0..m {
                av[(batch * m + row) * k] = (batch + 1) as f32;
                av[(batch * m + row) * k + 1] = (row + 1) as f32 / 16.;
            }
        }
        let mut bv = vec![0f32; n * k];
        let biases = (0..n).map(|column| (column as f32 - 24.) / 8.).collect::<Vec<_>>();
        for column in 0..n {
            bv[column * k] = (column % 5 + 1) as f32 / 4.;
            bv[column * k + 1] = 1.;
        }
        let shape = if batches == 1 { vec![m, k] } else { vec![batches, m, k] };
        let a = tensor(&av, &shape, &device).await?;
        let b = tensor(&bv, &[n, k], &device).await?.permute(&[1, 0])?;
        let bias = tensor(&biases, &[n], &device).await?;
        #[cfg(feature = "cublaslt")]
        let before = match &device {
            Device::Cuda(device) => Some(device.vendor_gemm_stats().executions),
            _ => None,
        };
        let output = a.matmul(&b, Some(&bias)).await?;
        let mut expected = Vec::new();
        for batch in 0..batches {
            for row in 0..m {
                for (column, &bias) in biases.iter().enumerate() {
                    let value = (batch + 1) as f32 * (column % 5 + 1) as f32 / 4. + (row + 1) as f32 / 16. + bias;
                    expected.push(BF16::from_f32(value).to_bits());
                }
            }
        }
        assert_eq!(bits(output).await?, expected);
        #[cfg(feature = "cublaslt")]
        if let (Device::Cuda(device), Some(before)) = (&device, before) {
            assert_eq!(
                device.vendor_gemm_stats().executions - before,
                1,
                "packed bias bypassed cuBLASLt"
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn biased_matmul_broadcasts_batches_and_reads_strided_bias() -> Result<()> {
    let device = Device::from_env()?;
    let mut av = vec![-99f32; 30];
    for batch in 0..2 {
        for row in 0..2 {
            for p in 0..3 {
                av[1 + batch * 17 + row * 6 + p * 2] = (batch + 1) as f32 + row as f32 / 2.;
            }
        }
    }
    let mut bv = vec![0f32; 18];
    for batch in 0..3 {
        for column in 0..2 {
            for p in 0..3 {
                bv[batch * 6 + column * 3 + p] = ((batch + 1) * (column + 1)) as f32 / 2.;
            }
        }
    }
    let a = tensor(&av, &[av.len()], &device)
        .await?
        .view(DynLayout::strided(&[2, 1, 2, 3], &[17, 0, 6, 2])?, 1)?;
    let b = tensor(&bv, &[bv.len()], &device)
        .await?
        .view(DynLayout::strided(&[1, 3, 3, 2], &[0, 6, 1, 3])?, 0)?;
    let bias = tensor(&[-99., 0.25, -99., -0.5, -99.], &[5], &device)
        .await?
        .view(DynLayout::strided(&[2], &[2])?, 1)?;
    let output = a.matmul(&b, Some(&bias)).await?;
    assert!(output.layout().dims().eq([2, 3, 2, 2]));
    let mut expected = Vec::new();
    for left_batch in 0..2 {
        for right_batch in 0..3 {
            for row in 0..2 {
                for column in 0..2 {
                    let a = (left_batch + 1) as f32 + row as f32 / 2.;
                    let b = ((right_batch + 1) * (column + 1)) as f32 / 2.;
                    expected.push(BF16::from_f32(3. * a * b + [0.25, -0.5][column]).to_bits());
                }
            }
        }
    }
    assert_eq!(bits(output).await?, expected);
    let shared_bias = tensor(&[0.5], &[1], &device).await?.broadcast_as(&[2])?;
    let output = a.matmul(&b, Some(&shared_bias)).await?;
    assert_eq!(
        bits(output).await?[..2],
        [BF16::from_f32(2.).to_bits(), BF16::from_f32(3.5).to_bits()]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn biased_matmul_empty_contractions_and_validation() -> Result<()> {
    let device = Device::from_env()?;
    let bias = tensor(&[0.25, -0.5], &[2], &device).await?;
    let a = tensor(&[], &[2, 3, 0], &device).await?;
    let b = tensor(&[], &[1, 0, 2], &device).await?;
    let output = a.matmul(&b, Some(&bias)).await?;
    assert!(output.layout().dims().eq([2, 3, 2]));
    assert_eq!(bits(output).await?, [0x3e80, 0xbf00].repeat(6));
    let empty = tensor(&[], &[0, 3], &device).await?;
    let rhs = tensor(&[1.; 6], &[3, 2], &device).await?;
    assert!(bits(empty.matmul(&rhs, Some(&bias)).await?).await?.is_empty());
    let lhs = tensor(&[1.; 3], &[1, 3], &device).await?;
    assert!(lhs.matmul(&rhs, Some(&bias.reshape(&[1, 2])?)).await.is_err());
    assert!(lhs.matmul(&rhs, Some(&bias.narrow(0, 0, 1)?)).await.is_err());
    assert!(lhs.to_dtype(DType::F32).await?.matmul(&rhs, Some(&bias)).await.is_err());
    assert!(lhs.reshape(&[3])?.matmul(&rhs, Some(&bias)).await.is_err());
    assert!(lhs.matmul(&rhs.permute(&[1, 0])?, Some(&bias)).await.is_err());
    if !matches!(device, Device::Cpu) {
        let foreign_bias = tensor(&[0.25, -0.5], &[2], &Device::Cpu).await?;
        assert!(lhs.matmul(&rhs, Some(&foreign_bias)).await.is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn biased_matmul_first_order_gradients_reduce_broadcasts() -> Result<()> {
    let device = Device::from_env()?;
    let a = tensor(&[1., 2., 2., 3.], &[2, 1, 1, 2], &device).await?.with_grad()?;
    let b = tensor(&[1., 2., 2., 4., 3., 6.], &[1, 3, 2, 1], &device)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let bias = tensor(&[0.25], &[1], &device).await?.with_grad()?;
    let output = a.matmul(&b, Some(&bias)).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    let da = gradients.get(&a)?.unwrap().to_device(&Device::Cpu).await?;
    let db = gradients.get(&b)?.unwrap().to_device(&Device::Cpu).await?;
    let dc = gradients.get(&bias)?.unwrap().to_device(&Device::Cpu).await?;
    assert_eq!(da.dtype(), DType::F32);
    assert_eq!(da.as_slice::<f32>()?, [6., 12., 6., 12.]);
    assert_eq!(db.dtype(), DType::BF16);
    assert_eq!(db.as_slice::<BF16>()?, [3., 5., 3., 5., 3., 5.].map(BF16::from_f32));
    assert_eq!(dc.as_slice::<f32>()?, [6.]);
    assert!(backward(&output, None, BackwardMode::Recorded).await.is_err());
    let direction = Tensor::from_slice_on(&[1f32; 4], &[2, 1, 1, 2], &device).await?;
    assert!(
        jvp(&[&output], &[&a], &[&direction], ConstantOutputs::Reject)
            .await
            .is_err()
    );
    assert!(
        taylor(&[&output], &[&a], &[&[&direction]], ConstantOutputs::Reject)
            .await
            .is_err()
    );
    Ok(())
}
