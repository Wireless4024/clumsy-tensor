use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    DTypeCapabilities,
    Device,
    DynLayout,
    F8E4M3FN,
    F16,
    Fp8Scale,
    OptimizerStateFormat,
    Result,
    Tensor,
};
#[path = "common/quantized.rs"]
mod common;
#[path = "common/signed_fp8.rs"]
mod signed_fp8;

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
async fn close(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), DType::F32);
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    for (a, b) in host(actual).await?.into_iter().zip(host(expected).await?) {
        assert!((a - b).abs() <= 3e-5 * (1. + b.abs()), "{a} != {b}");
    }
    Ok(())
}
fn rounded(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => value,
        DType::F16 => F16::from_f32(value).to_f32(),
        DType::BF16 => BF16::from_f32(value).to_f32(),
        _ => unreachable!(),
    }
}
async fn values(data: &[f32], shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(data, shape, device).await?.to_dtype(dtype).await
}
#[clumsy_compute_macros::test]
async fn cpu_quantized_master_gradient() -> Result<()> {
    let w = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice(&[1f32; 64], &[2, 32])?,
        Fp8Scale::Value(1.),
    )
    .await?
    .with_grad()?;
    assert_eq!(w.gradient_spec().unwrap().dtype(), DType::BF16);
    let x = Tensor::from_slice(&[1f32; 96], &[3, 32])?;
    let gradients = backward(
        &x.matmul(&w.permute(&[1, 0])?, None).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    let dw = gradients.get(&w)?.unwrap();
    assert_eq!(dw.dtype(), DType::BF16);
    assert_eq!(host(dw).await?, [3.; 64]);
    Ok(())
}
async fn check(device: Device) -> Result<()> {
    for activation in [DType::F32, DType::F16, DType::BF16] {
        for decode in [DType::F32, DType::F16, DType::BF16] {
            for (m, k, n, batches) in [
                (2, 33, 3, 2),
                (3, 4, 5, 1),
                (0, 4, 3, 2),
                (2, 0, 3, 2),
                (2, 4, 0, 2),
                (2, 4, 3, 0),
            ] {
                let offset = usize::from(k * n * batches != 0);
                let count = offset + batches * n * k;
                let (q, weights) = signed_fp8::signed_weights(count, &device).await?;
                let decoded = weights.into_iter().map(|w| rounded(w, decode)).collect::<Vec<_>>();
                let before = clumsy_tensor::quantized::encoded_bytes(&q).await?;
                let layout = DynLayout::strided(&[batches, k, n], &[n * k, 1, k])?;
                let rhs = q.with_dequant_dtype(decode)?.view(layout.clone(), offset)?;
                let dense = Tensor::from_slice_on(&decoded, &[decoded.len()], &device)
                    .await?
                    .view(layout, offset)?;
                let input_layout = DynLayout::strided(&[1, m, k], &[m * k, 1, m])?;
                let origin = usize::from(m * k != 0);
                let data = (0..m * k + origin)
                    .map(|i| ((i % 11) as f32 - 5.) / 16.)
                    .collect::<Vec<_>>();
                let x = values(&data, &[data.len()], activation, &device)
                    .await?
                    .view(input_layout.clone(), origin)?
                    .with_grad()?;
                let control_data = data.iter().map(|v| rounded(*v, activation)).collect::<Vec<_>>();
                let control = Tensor::from_slice_on(&control_data, &[control_data.len()], &device)
                    .await?
                    .view(input_layout, origin)?
                    .with_grad()?;
                let y = x.matmul(&rhs, None).await?;
                assert_eq!(y.dtype(), activation);
                assert_eq!(y.gradient_spec().unwrap().dtype(), DType::F32);
                let reference = control.matmul(&dense, None).await?;
                let expected = reference
                    .detach()
                    .to_dtype(activation)
                    .await?
                    .to_dtype(DType::F32)
                    .await?;
                close(&y.detach().to_dtype(DType::F32).await?, &expected).await?;
                let seed_data = (0..batches * m * n + 1)
                    .map(|i| ((i % 7) as f32 - 3.) * 0.03125)
                    .collect::<Vec<_>>();
                let seed = Tensor::from_slice_on(&seed_data, &[seed_data.len()], &device)
                    .await?
                    .view(DynLayout::contiguous(&[batches, m, n])?, 1)?;
                let mut store = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                let want = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
                let grad = store.get(&x)?.unwrap();
                close(grad, want.get(&control)?.unwrap()).await?;
                assert!(grad.device().same_device(&x.device()));
                assert!(grad.layout().is_contiguous());
                assert_eq!(grad.start_offset(), 0);
                assert!(store.get(&rhs)?.is_none());
                assert_eq!(store.len()?, 1);
                let held = grad.clone();
                store.reset();
                store.accumulate(&y, Some(&seed)).await?;
                assert!(store.get(&x)?.unwrap().shares_storage(&held));
                close(store.get(&x)?.unwrap(), want.get(&control)?.unwrap()).await?;
                store.accumulate(&y, Some(&seed)).await?;
                close(
                    store.get(&x)?.unwrap(),
                    &want.get(&control)?.unwrap().add(want.get(&control)?.unwrap()).await?,
                )
                .await?;
                assert_eq!(
                    clumsy_tensor::quantized::encoded_bytes(&q).await?,
                    before,
                    "backward changed encoded values"
                );
                // Dropping external encoded handles leaves the saved operand valid.
                drop(rhs);
                drop(q);
                close(
                    backward(&y, Some(&seed), BackwardMode::Detached)
                        .await?
                        .get(&x)?
                        .unwrap(),
                    want.get(&control)?.unwrap(),
                )
                .await?;
                assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
            }
        }
    }
    // Backprop traverses ordinary operations on either side, with a shared input
    // and a trainable dense bias. Implicit seeds are F32 even for narrow outputs.
    let q = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice_on(&[F8E4M3FN::ONE; 32], &[1, 32], &device).await?,
        142.875,
    )
    .await?;
    let x = Tensor::from_slice_on(&[1f32; 32], &[1, 32], &device)
        .await?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[0.5f32], &[1], &device).await?.with_grad()?;
    let rhs = q.with_dequant_dtype(DType::BF16)?.permute(&[1, 0])?;
    let y = x.sqr().await?.matmul(&rhs, None).await?.add(&bias).await?;
    let y = y.add(&y).await?;
    let g = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(host(g.get(&x)?.unwrap()).await?, [4. * 143.; 32]);
    assert_eq!(host(g.get(&bias)?.unwrap()).await?, [2.]);
    for activation in [DType::F16, DType::BF16] {
        let leaf = x.detach().to_dtype(activation).await?.with_grad()?;
        let y = leaf.matmul(&rhs, None).await?;
        assert_eq!(
            host(backward(&y, None, BackwardMode::Detached).await?.get(&leaf)?.unwrap()).await?,
            [143.; 32]
        );
        let tiny = Tensor::from_slice_on(&[1e-12f32], &[1, 1], &device).await?;
        let gradient = host(
            backward(&y, Some(&tiny), BackwardMode::Detached)
                .await?
                .get(&leaf)?
                .unwrap(),
        )
        .await?;
        assert!(gradient.iter().all(|v| *v == 1e-12 * 143.));
    }
    let invalid = x.detach().with_grad_dtype(DType::F64)?;
    assert!(invalid.matmul(&rhs, None).await.is_err());
    assert_eq!(q.with_grad()?.gradient_spec().unwrap().dtype(), DType::BF16);
    #[cfg(feature = "ggml")]
    {
        assert!(
            clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q8_0>(&x)
                .await
                .is_err()
        );
        // F16 reconstruction overflow and numerical-zero seeds keep IEEE arithmetic.
        let large = clumsy_tensor::quantized::from_blocks(
            &[clumsy_compute::encoding::Q8_0 {
                scale: F16::from_f32(1024.),
                codes: [127; 32],
            }],
            &device,
        )
        .await?
        .reshape(&[1, 32])?
        .with_dequant_dtype(DType::F16)?
        .permute(&[1, 0])?;
        let y = x.matmul(&large, None).await?;
        assert!(host(&y).await?[0].is_infinite());
        assert!(
            host(backward(&y, None, BackwardMode::Detached).await?.get(&x)?.unwrap())
                .await?
                .iter()
                .all(|v| v.is_infinite())
        );
        let zero = Tensor::from_slice_on(&[0f32], &[1, 1], &device).await?;
        assert!(
            host(
                backward(&y, Some(&zero), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap()
            )
            .await?
            .iter()
            .all(|v| v.is_nan())
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_frozen_quantized_backward() -> Result<()> {
    check(Device::Cpu).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn packed_frozen_projection_preserves_input_gradient() -> Result<()> {
    use clumsy_compute::encoding::Q8_0;

    let device = Device::from_env()?;
    let scale = 1. + 1. / 1024.; // exact F16, not exact BF16
    let blocks = [0, 1].map(|column| {
        let mut codes = [0; 32];
        codes[column] = 1;
        Q8_0 {
            scale: F16::from_f32(scale),
            codes,
        }
    });
    let weight = clumsy_tensor::quantized::from_blocks(&blocks, &device)
        .await?
        .reshape(&[2, 32])?
        .with_dequant_dtype(DType::BF16)?;
    let bytes = clumsy_tensor::quantized::encoded_bytes(&weight).await?;
    // MMVQ on CPU/native; exercise tiled MMQ on the native prefill case too.
    let rows: &[usize] = if matches!(device, Device::Cpu) { &[1] } else { &[1, 8] };
    for &m in rows {
        let mut row = [0.; 32];
        row[..3].copy_from_slice(&[1., 0.125, 127.]); // 0.125 disappears in Q8_1
        let x = values(&row.repeat(m), &[m, 32], DType::BF16, &device)
            .await?
            .with_grad()?;
        let w = clumsy_tensor::operation::Projection::prepare_weight(&x, &weight)?;
        assert_eq!(w.dtype(), DType::F32, "eligible tracked input");
        let tracked = weight.with_grad()?;
        let prepared = clumsy_tensor::operation::Projection::prepare_weight(&x, &tracked)?;
        assert_eq!(prepared.dtype(), tracked.dtype());
        assert!(prepared.requires_grad());
        let y = x.matmul(&w.permute(&[1, 0])?, None).await?;
        assert_eq!(host(&y).await?, [1., 0.].repeat(m));

        let tiny = 1. / 4096.; // would also disappear if the seed were packed
        let seed = Tensor::from_slice_on(&[1f32, tiny].repeat(m), &[m, 2], &device).await?;
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        let dx = grads.get(&x)?.expect("gradient of original BF16 input");
        assert_eq!(dx.dtype(), DType::F32);
        let mut expected = [0.; 32];
        expected[..2].copy_from_slice(&[scale, tiny * scale]);
        assert_eq!(host(dx).await?, expected.repeat(m));
    }
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weight).await?, bytes);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current DATA/NN/UNARY/BINARY/TERNARY/REDUCE images"]
async fn cuda_frozen_quantized_backward() -> Result<()> {
    check(Device::cuda(0)?).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn ggml_input_adjoints_match_decoded_weights() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&[1f32; 256], &[1, 256], &device)
        .await?
        .with_grad()?;
    let seed = [1f32, -0.25, 1. / 4096.];
    let dy = Tensor::from_slice_on(&seed, &[1, 3], &device).await?;
    for (format, bytes, decoded) in common::ggml_fixtures(1, 3, 256) {
        let w = clumsy_tensor::quantized::from_encoded_format(format, &bytes, &device)
            .await?
            .reshape(&[3, 256])?;
        let y = x
            .matmul(&w.with_dequant_dtype(DType::F32)?.permute(&[1, 0])?, None)
            .await?;
        let grads = backward(&y, Some(&dy), BackwardMode::Detached).await?;
        let dx = host(grads.get(&x)?.unwrap()).await?;
        for (j, actual) in dx.into_iter().enumerate() {
            let expected: f32 = (0..3).map(|i| seed[i] * decoded[i * 256 + j]).sum();
            assert!(
                (actual - expected).abs() <= 3e-5 * (1. + expected.abs()),
                "{format:?} [{j}]: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and current DATA/NN/UNARY/BINARY/TERNARY/REDUCE images"]
async fn hip_frozen_quantized_backward() -> Result<()> {
    check(Device::hip(0)?).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "explicit mixed-owner qualification"]
async fn mixed_owner_frozen_fp8_backward() -> Result<()> {
    let owners = [Device::Cpu, Device::cuda(0)?, Device::hip(0)?];
    for source in &owners {
        for compute in &owners {
            let x = Tensor::from_slice_on(&[1f32; 32], &[1, 32], source)
                .await?
                .with_grad()?;
            let weight = clumsy_tensor::quantized::with_fp8_scale(
                &Tensor::from_slice_on(&[F8E4M3FN::ONE; 32], &[1, 32], compute).await?,
                142.875,
            )
            .await?
            .with_dequant_dtype(DType::BF16)?
            .permute(&[1, 0])?;
            let moved = x.to_device(compute).await?;
            let output = moved.matmul(&weight, None).await?;
            let gradients = backward(&output, None, BackwardMode::Detached).await?;
            let g = gradients.get(&x)?.unwrap();
            assert!(g.device().same_device(&source.as_ref()));
            assert_eq!(host(g).await?, [143.; 32]);
            clumsy_tensor::transfer::set_auto_transfer(true);
            let output = x.matmul(&weight, None).await?;
            clumsy_tensor::transfer::set_auto_transfer(false);
            let mut store = clumsy_tensor::GradStore::new();
            store.accumulate(&output, None).await?;
            assert_eq!(host(store.get(&x)?.unwrap()).await?, [143.; 32]);
        }
    }
    Ok(())
}

// Compare logical coordinates, not derivatives of packed bytes or encoder choices.
async fn gradient_matches(actual: &Tensor, want: &[f32], dtype: DType, dims: &[usize], device: &Device) -> Result<()> {
    assert_eq!(actual.dtype(), dtype);
    assert!(actual.layout().dims().eq(dims.iter().copied()));
    assert!(actual.device().same_device(&device.as_ref()));
    assert!(actual.layout().is_contiguous());
    assert_eq!(actual.start_offset(), 0);
    assert_eq!(actual.storage().num_bytes(), want.len() * dtype.size_in_bytes());
    let got = host(actual).await?;
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.into_iter().zip(want.iter().copied()).enumerate() {
        let b = rounded(b, dtype);
        assert!(
            (a - b).abs() <= 3e-5 * (1. + b.abs()),
            "gradient {dtype:?} [{i}]: {a} != {b}"
        );
    }
    Ok(())
}
async fn trainable_formats(device: Device) -> Result<()> {
    const ROWS: usize = 5;
    const WIDTH: usize = 512;
    let fixtures = common::fixtures(2, ROWS, WIDTH).await?;
    let formats = fixtures.len();
    let mut products = 0;
    for (format, raw, decoded) in fixtures {
        let encoded = clumsy_tensor::quantized::from_encoded_format(format, &raw, &device)
            .await?
            .reshape(&[2, ROWS, WIDTH])?;
        // Broadcast X or W, MMVQ/MMQ forward, padded/offset W, and strided saved X.
        for (m, n, k, offset, xb, wb, strided) in [
            (1, 3, 65, 3, 1, 2, false),
            (17, 5, 257, 1, 2, 1, true),
            (17, 5, 65, 3, 1, 2, false),
        ] {
            let source = (0..xb * m * k)
                .map(|i| ((i * 37 % 59) as f32 - 29.) / 64.)
                .collect::<Vec<_>>();
            let physical = if strided {
                (0..xb)
                    .flat_map(|b| {
                        (0..k).flat_map({
                            let source = &source;
                            move |j| (0..m).map(move |i| source[(b * m + i) * k + j])
                        })
                    })
                    .collect::<Vec<_>>()
            } else {
                source.clone()
            };
            let seed_data = (0..2 * m * n + 1)
                .map(|i| ((i * 13 + 7) % 19) as f32 / 32. - 0.25)
                .collect::<Vec<_>>();
            let seed = Tensor::from_slice_on(&seed_data, &[seed_data.len()], &device)
                .await?
                .view(DynLayout::contiguous(&[2, m, n])?, 1)?;
            for activation in [DType::F32, DType::F16, DType::BF16] {
                for decode in [DType::F32, DType::F16, DType::BF16] {
                    let mut dx = vec![0f32; xb * m * k];
                    let mut dw = vec![0f32; wb * n * k];
                    for b in 0..2 {
                        for row in 0..m {
                            for column in 0..n {
                                for inner in 0..k {
                                    let xi = ((b % xb) * m + row) * k + inner;
                                    let wi = ((b % wb) * n + column) * k + inner;
                                    let g = seed_data[1 + (b * m + row) * n + column];
                                    dx[xi] += g * rounded(
                                        decoded[((b % wb) * ROWS + column) * WIDTH + offset + inner],
                                        decode,
                                    );
                                    dw[wi] += g * rounded(source[xi], activation);
                                }
                            }
                        }
                    }
                    for dtype in [DType::BF16, DType::F32] {
                        let w = encoded
                            .narrow(0, 0, wb)?
                            .narrow(1, 0, n)?
                            .narrow(2, offset, k)?
                            .with_dequant_dtype(decode)?;
                        let w = if dtype == DType::BF16 {
                            w.with_grad()?
                        } else {
                            w.with_grad_dtype(dtype)?
                        };
                        let shape = if strided { [xb, k, m] } else { [xb, m, k] };
                        let x = values(&physical, &shape, activation, &device).await?;
                        let x = if strided { x.permute(&[0, 2, 1])? } else { x };
                        let x = x.with_grad_dtype(dtype)?;
                        let output = x.matmul(&w.permute(&[0, 2, 1])?, None).await?;
                        assert_eq!(output.gradient_spec().unwrap().dtype(), DType::F32);
                        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                        gradient_matches(gradients.get(&x)?.unwrap(), &dx, dtype, &[xb, m, k], &device).await?;
                        gradient_matches(gradients.get(&w)?.unwrap(), &dw, dtype, &[wb, n, k], &device).await?;
                        assert_eq!(gradients.len()?, 2);
                        products += 1;
                    }
                }
            }
        }
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&encoded).await?,
            raw,
            "backward changed {}",
            format.name()
        );
    }
    println!(
        "QUANTIZED_BACKWARD_PASS {device:?}: {formats} formats, {products} products, BF16/F32 dX+dW, 9 activation/decode pairs"
    );
    Ok(())
}
async fn trainable_contracts(device: Device) -> Result<()> {
    let encoded = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&[0.25f32; 64], &[2, 32], &device).await?,
        Fp8Scale::Value(1.),
    )
    .await?;
    let bytes = clumsy_tensor::quantized::encoded_bytes(&encoded).await?;
    assert_eq!(bytes.len(), 80);
    let format = encoded.format();
    assert_eq!(format.default_gradient_dtype(), Some(DType::BF16));
    assert!(!format.supports_gradient_dtype(DType::F64));
    assert_eq!(format.default_optimizer_dtype(), None);
    assert!(!format.supports_optimizer_dtype(DType::F32));
    assert!(!format.supports_optimizer_state(DType::F32, OptimizerStateFormat::Dense));
    assert!(!format.supports_optimizer_state(DType::F32, OptimizerStateFormat::Bnb8));
    for dtype in [DType::BF16, DType::F32] {
        assert!(format.supports_gradient_dtype(dtype));
        let w = encoded.with_dequant_dtype(DType::BF16)?.with_grad_dtype(dtype)?;
        assert_eq!(w.with_grad()?.id(), w.id());
        assert!(w.shares_storage(&encoded));
        assert_eq!(w.with_dequant_dtype(DType::BF16)?.id(), w.id());
        assert!(w.with_dequant_dtype(DType::F32).is_err());
        assert!(clumsy_tensor::quantized::dequantize::<f32>(&w).await.is_err());
        assert!(
            !clumsy_tensor::quantized::dequantize::<f32>(&w.detach())
                .await?
                .requires_grad()
        );
        assert!(
            !clumsy_tensor::no_grad(clumsy_tensor::quantized::dequantize::<f32>(&w))
                .await?
                .requires_grad()
        );
        let dense = Tensor::from_slice_on(&[1f32], &[1], &device).await?.with_grad()?;
        assert_eq!(
            clumsy_tensor::quantized::dequantize::<f32>(&dense).await?.id(),
            dense.id()
        );
        let rhs = w
            .reshape(&[1, 2, 32])?
            .broadcast_as(&[2, 2, 32])?
            .narrow(2, 3, 5)?
            .permute(&[0, 2, 1])?;
        let x = Tensor::from_slice_on(&[0.125f32; 30], &[2, 3, 5], &device).await?;
        // Separate products contribute to the same BF16/F32 view and leaf slots.
        let y = x.matmul(&rhs, None).await?.add(&x.matmul(&rhs, None).await?).await?;
        let mut want = vec![0f32; 64];
        for row in 0..2 {
            for j in 3..8 {
                want[row * 32 + j] = 1.5;
            }
        }
        let mut gradients = backward(&y, None, BackwardMode::Detached).await?;
        let held = gradients.get(&w)?.unwrap().clone();
        gradient_matches(&held, &want, dtype, &[2, 32], &device).await?;
        gradients.accumulate(&y, None).await?;
        gradient_matches(
            gradients.get(&w)?.unwrap(),
            &want.iter().map(|v| 2. * v).collect::<Vec<_>>(),
            dtype,
            &[2, 32],
            &device,
        )
        .await?;
        assert!(gradients.get(&w)?.unwrap().shares_storage(&held));
        gradients.reset();
        gradients.accumulate(&y, None).await?;
        assert!(gradients.get(&w)?.unwrap().shares_storage(&held));
        gradient_matches(gradients.get(&w)?.unwrap(), &want, dtype, &[2, 32], &device).await?;
        assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
        // The F32 activation convention is unchanged even with BF16 weight gradients.
        let x = x.with_grad()?;
        let y = x.matmul(&rhs, None).await?;
        let gradients = backward(&y, None, BackwardMode::Detached).await?;
        assert_eq!(gradients.get(&x)?.unwrap().dtype(), DType::F32);
        assert_eq!(gradients.get(&w)?.unwrap().dtype(), dtype);
    }
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&encoded).await?, bytes);
    for dtype in [DType::F16, DType::F64, DType::U8] {
        assert!(encoded.with_grad_dtype(dtype).is_err());
    }
    assert!(Tensor::from_slice(&[1u8], &[1])?.with_grad_dtype(DType::BF16).is_err());
    // Empty M, K, N, and batch axes still return logical, correctly typed zeros.
    for dtype in [DType::BF16, DType::F32] {
        for (batch, m, k, n) in [(1, 0, 32, 2), (1, 2, 0, 3), (1, 2, 32, 0), (0, 2, 32, 2)] {
            let x = Tensor::from_slice_on(&vec![1f32; batch * m * k], &[batch, m, k], &device)
                .await?
                .with_grad_dtype(dtype)?;
            let w = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
                &Tensor::from_slice_on(&vec![0.25f32; n * k], &[1, n, k], &device).await?,
                Fp8Scale::Value(1.),
            )
            .await?
            .with_grad_dtype(dtype)?;
            let y = x.matmul(&w.permute(&[0, 2, 1])?, None).await?;
            let gradients = backward(&y, None, BackwardMode::Detached).await?;
            gradient_matches(
                gradients.get(&x)?.unwrap(),
                &vec![0f32; batch * m * k],
                dtype,
                &[batch, m, k],
                &device,
            )
            .await?;
            gradient_matches(
                gradients.get(&w)?.unwrap(),
                &vec![0f32; n * k],
                dtype,
                &[1, n, k],
                &device,
            )
            .await?;
        }
    }
    // A BF16 accumulation slot rounds at each persistent write, including self-add.
    let mut slot = clumsy_tensor::TensorMut::from_slice_on(&[BF16::from_f32(1.)], &[1], &device).await?;
    let tiny = Tensor::from_slice_on(&[BF16::from_f32(1. / 512.)], &[1], &device).await?;
    slot.add_assign(&tiny).await?;
    assert_eq!(host(&slot).await?, [1.]);
    slot.add_assign(&slot.to_tensor()).await?;
    assert_eq!(host(&slot).await?, [2.]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_trainable_quantized_backward() -> Result<()> {
    trainable_formats(Device::Cpu).await?;
    trainable_contracts(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current DATA/NN/UNARY/BINARY/TERNARY/REDUCE/INDEXING images"]
async fn cuda_trainable_quantized_backward() -> Result<()> {
    trainable_formats(Device::cuda(0)?).await?;
    trainable_contracts(Device::cuda(0)?).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current NN/DATA artifacts"]
async fn cuda_quantized_weight_gradient_transfer() -> Result<()> {
    let owners = [Device::Cpu, Device::cuda(0)?];
    for (source, compute) in [(&owners[0], &owners[1]), (&owners[1], &owners[0])] {
        for dtype in [DType::BF16, DType::F32] {
            let w = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
                &Tensor::from_slice_on(&[0.25f32; 64], &[2, 32], source).await?,
                Fp8Scale::Value(1.),
            )
            .await?
            .with_grad_dtype(dtype)?;
            let before = clumsy_tensor::quantized::encoded_bytes(&w).await?;
            let moved = w.to_device(compute).await?;
            let x = Tensor::from_slice_on(&[0.5f32; 96], &[3, 32], compute).await?;
            let output = x.matmul(&moved.permute(&[1, 0])?, None).await?;
            let gradients = backward(&output, None, BackwardMode::Detached).await?;
            gradient_matches(gradients.get(&w)?.unwrap(), &[1.5; 64], dtype, &[2, 32], source).await?;
            clumsy_tensor::transfer::set_auto_transfer(true);
            let output = x.matmul(&w.permute(&[1, 0])?, None).await;
            clumsy_tensor::transfer::set_auto_transfer(false);
            let gradients = backward(&output?, None, BackwardMode::Detached).await?;
            gradient_matches(gradients.get(&w)?.unwrap(), &[1.5; 64], dtype, &[2, 32], source).await?;
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&w).await?, before);
        }
    }
    Ok(())
}
