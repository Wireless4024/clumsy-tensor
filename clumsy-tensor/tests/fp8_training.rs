use clumsy_compute::encoding::{
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
};

async fn host(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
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
fn close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= 3e-5 * (1. + e.abs()),
            "{label}[{i}]: {a} != {e}"
        );
    }
}

fn transposed_backing(values: &[f32], shape: &[usize], origin: usize) -> (Vec<f32>, Vec<usize>) {
    let rank = shape.len();
    let (rows, cols) = (shape[rank - 2], shape[rank - 1]);
    let mut physical = vec![64f32; origin + values.len() + 5];
    for batch in 0..values.len() / (rows * cols) {
        for row in 0..rows {
            for col in 0..cols {
                physical[origin + batch * rows * cols + col * rows + row] = values[(batch * rows + row) * cols + col];
            }
        }
    }
    let mut strides = vec![0; rank];
    strides[rank - 2] = 1;
    strides[rank - 1] = rows;
    let mut extent = rows * cols;
    for axis in (0..rank - 2).rev() {
        strides[axis] = extent;
        extent *= shape[axis];
    }
    (physical, strides)
}

async fn broadcast_gradients(device: &Device) -> Result<()> {
    let (m, k, n) = (2usize, 3usize, 2usize);
    // These logical values divided by the respective .5/.25 scales are exact
    // in both FP8 formats. The oracle does not decode the tested output or call
    // Tensor matmul, broadcasting or gradient reductions to obtain expectations.
    let activations = [
        [1f32, 2., 3., 4., 5., 6.],
        [-1., 0.5, 2., 3., -2., 1.],
        [0.25, 1.5, -3., 2., 0.75, -0.5],
    ];
    let weights = [
        [0.5f32, -1., 1.5, 0.25, -0.5, 2.],
        [1., 0.5, -1., 2., 0.25, -0.75],
        [-2., 0.25, 0.5, -1., 1., 1.5],
    ];
    let seeds = [[1f32, 2., 3., 4.], [-1., 0.5, 2., -2.], [0.25, -0.5, 1., 1.5]];
    // Each pair explicitly identifies the original LHS/RHS batch receiving a
    // contribution from one output batch, in output row-major order.
    let cases: [(&str, &[usize], &[usize], &[usize], &[(usize, usize)]); 3] = [
        (
            "RHS singleton",
            &[3, 2, 3],
            &[1, 3, 2],
            &[3, 2, 2],
            &[(0, 0), (1, 0), (2, 0)],
        ),
        (
            "different broadcast axes",
            &[2, 1, 2, 3],
            &[1, 3, 3, 2],
            &[2, 3, 2, 2],
            &[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
        ),
        (
            "unequal batch ranks",
            &[3, 2, 3],
            &[2, 1, 3, 2],
            &[2, 3, 2, 2],
            &[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)],
        ),
    ];
    for (case, (label, lhs_shape, rhs_shape, output_shape, batches)) in cases.into_iter().enumerate() {
        let lhs_batches = lhs_shape[..lhs_shape.len() - 2].iter().product::<usize>();
        let rhs_batches = rhs_shape[..rhs_shape.len() - 2].iter().product::<usize>();
        let a = activations[..lhs_batches].iter().flatten().copied().collect::<Vec<_>>();
        let w = weights[..rhs_batches].iter().flatten().copied().collect::<Vec<_>>();
        let g = (0..batches.len())
            .flat_map(|batch| seeds[batch % 3].map(|value| if batch < 3 { value } else { -value }))
            .collect::<Vec<_>>();
        let mut dx = vec![0f32; a.len()];
        let mut dw = vec![0f32; w.len()];
        for (batch, &(lhs_batch, rhs_batch)) in batches.iter().enumerate() {
            for row in 0..m {
                for col in 0..n {
                    let gradient = g[(batch * m + row) * n + col];
                    for inner in 0..k {
                        let lhs = (lhs_batch * m + row) * k + inner;
                        let rhs = (rhs_batch * k + inner) * n + col;
                        dx[lhs] += gradient * w[rhs];
                        dw[rhs] += a[lhs] * gradient;
                    }
                }
            }
        }
        let singleton_dw = [22.0625f32, 14.375, 13.625, 28.625, 19.75, 29.75];
        match case {
            0 => {
                assert_eq!(
                    dx,
                    [
                        -1.5, 2., 3.5, -2.5, 5.5, 6.5, -1., -1.375, 1.5, 3., 2.5, -5., 0.625, 0.25, -1.125, -1., 1.875,
                        2.5
                    ]
                );
                assert_eq!(dw, singleton_dw);
            }
            1 => assert_eq!(
                dw,
                [
                    5., 8., 22.5, 31., 16., 22., 0., -1., 12.5, -13.25, 9., -9.5, 1.5, 0.5, 7.375, 9.75, 5.25, 7.
                ]
            ),
            2 => assert_eq!(
                dw,
                singleton_dw
                    .into_iter()
                    .chain(singleton_dw.map(|v| -v))
                    .collect::<Vec<_>>()
            ),
            _ => unreachable!(),
        }
        let (lhs_storage, lhs_strides) = transposed_backing(&a, lhs_shape, 2);
        let (rhs_storage, rhs_strides) = transposed_backing(&w, rhs_shape, 3);
        for format in [QuantizedFormat::ScaledF8E4M3FN, QuantizedFormat::ScaledF8E5M2] {
            for gradient_dtype in [DType::F32, DType::BF16] {
                let input = Tensor::from_slice_on(&lhs_storage, &[lhs_storage.len()], device)
                    .await?
                    .view(DynLayout::strided(lhs_shape, &lhs_strides)?, 2)?
                    .with_grad_dtype(gradient_dtype)?;
                let source = Tensor::from_slice_on(&rhs_storage, &[rhs_storage.len()], device).await?;
                let allocation = encode(&source, format, Fp8Scale::Value(0.25)).await?;
                let before = clumsy_tensor::quantized::encoded_bytes(&allocation).await?;
                let weight = allocation
                    .view(DynLayout::strided(rhs_shape, &rhs_strides)?, 3)?
                    .with_dequant_dtype(DType::BF16)?
                    .with_grad_dtype(gradient_dtype)?;
                let seed = Tensor::from_slice_on(&g, output_shape, device).await?;
                let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::Value(0.5)).await?;
                assert!(
                    output.layout().dims().eq(output_shape.iter().copied()),
                    "{label}: output shape"
                );
                assert_eq!(output.gradient_spec().unwrap().dtype(), DType::F32);
                let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                for (name, original, shape, expected) in
                    [("dX", &input, lhs_shape, &dx), ("dW", &weight, rhs_shape, &dw)]
                {
                    let actual = gradients.get(original)?.expect("original broadcast operand gradient");
                    assert_eq!(actual.dtype(), gradient_dtype, "{label} {name}: requested cotangent");
                    assert!(actual.quantization().is_none());
                    assert!(
                        actual.layout().dims().eq(shape.iter().copied()),
                        "{label} {name}: reduced shape"
                    );
                    assert!(
                        actual.device().same_device(&original.device()),
                        "{label} {name}: gradient owner"
                    );
                    let expected = expected
                        .iter()
                        .map(|&value| {
                            if gradient_dtype == DType::BF16 {
                                BF16::from_f32(value).to_f32()
                            } else {
                                value
                            }
                        })
                        .collect::<Vec<_>>();
                    close(
                        &host(actual).await?,
                        &expected,
                        &format!("{label} {format:?} {gradient_dtype:?} {name}"),
                    );
                    if case == 0 && name == "dW" && gradient_dtype == DType::BF16 {
                        assert_eq!(expected, [22., 14.375, 13.625, 28.625, 19.75, 29.75]);
                    }
                }
                assert_eq!(
                    clumsy_tensor::quantized::encoded_bytes(&allocation).await?,
                    before,
                    "{label}: broadcast backward changed encoded weights"
                );
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_saved_operand_gradients() -> Result<()> {
    let input = Tensor::from_slice(&[0.2f32, -0.7, 1.1, 1.4, 0.3, -0.6], &[2, 3])?.with_grad()?;
    let weight = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice(&[0.5f32, -1., 1.5, 0.25, -0.75, 2.], &[3, 2])?,
        Fp8Scale::Value(0.25),
    )
    .await?
    .with_grad_dtype(DType::F32)?;
    let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::Value(0.5)).await?;
    let seed = Tensor::from_slice(&[1f32, -0.5, 0.75, 0.25], &[2, 2])?;
    let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(
        gradients.get(&input)?.unwrap().as_slice::<f32>()?,
        [1., 1.375, -1.75, 0.125, 1.1875, -0.0625]
    );
    // This differs from the unrounded source activation: backward must retain
    // the actual quantized activation values used by the forward computation.
    assert_eq!(
        gradients.get(&weight)?.unwrap().as_slice::<f32>()?,
        [1.234375, 0.2421875, -0.453125, 0.421875, 0.65625, -0.71875]
    );
    assert!(backward(&output, Some(&seed), BackwardMode::Recorded).await.is_err());
    Ok(())
}

async fn matrix_cases(device: &Device) -> Result<()> {
    broadcast_gradients(device).await?;
    let (m, k, n, batches) = (3usize, 17usize, 5usize, 2usize);
    for format in [QuantizedFormat::ScaledF8E4M3FN, QuantizedFormat::ScaledF8E5M2] {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for policy in [Fp8Scale::Value(0.5), Fp8Scale::AbsMax] {
                let physical = (0..1 + m * k)
                    .map(|i| ((i * 7 % 31) as f32 - 15.) * 0.11)
                    .collect::<Vec<_>>();
                let input = Tensor::from_slice_on(&physical, &[physical.len()], device)
                    .await?
                    .to_dtype(dtype)
                    .await?
                    .view(DynLayout::strided(&[1, m, k], &[m * k, 1, m])?, 1)?
                    .with_grad_dtype(DType::F32)?;
                let physical = (0..1 + batches * n * k)
                    .map(|i| ((i * 11 % 29) as f32 - 14.) * 0.13)
                    .collect::<Vec<_>>();
                // The original dense producer owns the eventual gradient; the
                // quantizer and strided encoded view must preserve that edge.
                let master = Tensor::from_slice_on(&physical, &[physical.len()], device)
                    .await?
                    .to_dtype(DType::BF16)
                    .await?
                    .with_grad_dtype(DType::F32)?;
                let allocation = encode(&master, format, Fp8Scale::Value(0.37)).await?;
                let before = clumsy_tensor::quantized::encoded_bytes(&allocation).await?;
                let weight = allocation
                    .with_dequant_dtype(DType::BF16)?
                    .narrow(0, 1, batches * n * k)?
                    .reshape(&[batches, n, k])?
                    .permute(&[0, 2, 1])?;
                let rounded = clumsy_tensor::no_grad(encode(&input, format, policy)).await?;
                let a = host(&clumsy_tensor::quantized::dequantize::<f32>(&rounded).await?).await?;
                let w = host(&clumsy_tensor::quantized::dequantize::<f32>(&weight.detach()).await?).await?;
                let seed_values = (0..batches * m * n)
                    .map(|i| ((i * 3 % 11) as f32 - 5.) / 16.)
                    .collect::<Vec<_>>();
                let seed = Tensor::from_slice_on(&seed_values, &[batches, m, n], device).await?;
                let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, policy).await?;
                assert_eq!(output.dtype(), dtype);
                assert_eq!(output.gradient_spec().unwrap().dtype(), DType::F32);
                let mut dx = vec![0f32; m * k];
                let mut dw = vec![0f32; 1 + batches * n * k];
                for batch in 0..batches {
                    for row in 0..m {
                        for col in 0..n {
                            let g = seed_values[(batch * m + row) * n + col];
                            for inner in 0..k {
                                dx[row * k + inner] += g * w[(batch * k + inner) * n + col];
                                dw[1 + batch * n * k + col * k + inner] += a[row * k + inner] * g;
                            }
                        }
                    }
                }
                let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                let actual = gradients.get(&input)?.expect("original strided activation gradient");
                assert_eq!(actual.dtype(), DType::F32);
                assert!(actual.device().same_device(&input.device()));
                close(&host(actual).await?, &dx, "broadcast dX");
                let actual = gradients
                    .get(&master)?
                    .expect("original dense weight producer gradient");
                close(&host(actual).await?, &dw, "quantizer/view dW");
                assert_eq!(clumsy_tensor::quantized::encoded_bytes(&allocation).await?, before);
                assert!(backward(&output, Some(&seed), BackwardMode::Recorded).await.is_err());
                drop(weight);
                drop(allocation);
                drop(rounded);
                let again = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                close(
                    &host(again.get(&master)?.unwrap()).await?,
                    &dw,
                    "retained saved activation",
                );
            }
        }
    }
    // BF16 logical cotangents use the final gradient conversion. All products
    // here are exact binary values, making this an exact dtype/rounding check.
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], device)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let weight = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&[0.5f32, -1., 1.5, 0.25], &[2, 2], device).await?,
        Fp8Scale::Value(0.25),
    )
    .await?
    .with_grad_dtype(DType::BF16)?;
    let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::Value(0.5)).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&input)?.unwrap().dtype(), DType::BF16);
    assert_eq!(gradients.get(&weight)?.unwrap().dtype(), DType::BF16);
    assert_eq!(host(gradients.get(&input)?.unwrap()).await?, [-0.5, 1.75, -0.5, 1.75]);
    assert_eq!(host(gradients.get(&weight)?.unwrap()).await?, [4., 4., 6., 6.]);
    let unsupported = input.detach().to_dtype(DType::F32).await?.with_grad_dtype(DType::F64)?;
    assert!(
        clumsy_tensor::operation::linalg::scaled_mm(&unsupported, &weight, Fp8Scale::AbsMax)
            .await
            .is_err()
    );
    let untracked = clumsy_tensor::no_grad(clumsy_tensor::operation::linalg::scaled_mm(
        &input,
        &weight,
        Fp8Scale::AbsMax,
    ))
    .await?;
    assert!(!untracked.requires_grad());
    for (batch, m, k, n) in [(1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (0, 2, 3, 2)] {
        let input = Tensor::from_slice_on(&vec![f32::NAN; batch * m * k], &[batch, m, k], device)
            .await?
            .with_grad()?;
        let weight = clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(
            &Tensor::from_slice_on(&vec![1f32; k * n], &[1, k, n], device).await?,
            Fp8Scale::AbsMax,
        )
        .await?
        .with_grad_dtype(DType::F32)?;
        let output = clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::AbsMax).await?;
        assert!(host(&output).await?.iter().all(|v| *v == 0.));
        let gradients = backward(&output, None, BackwardMode::Detached).await?;
        assert_eq!(host(gradients.get(&input)?.unwrap()).await?, vec![0.; batch * m * k]);
        assert_eq!(host(gradients.get(&weight)?.unwrap()).await?, vec![0.; k * n]);
    }
    println!(
        "FP8_TRAINING_PASS {device:?}: both formats, three primal dtypes, fixed/AbsMax scales, singleton/cross-axis/rank-padded strided broadcasts, BF16/F32 cotangents, original weight producers, retained payloads, zero contractions and first-order guards"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_training() -> Result<()> {
    matrix_cases(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images"]
async fn cuda_fp8_training() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    matrix_cases(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images"]
async fn hip_fp8_training() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    matrix_cases(&Device::hip_with_images(0, images)?).await
}
