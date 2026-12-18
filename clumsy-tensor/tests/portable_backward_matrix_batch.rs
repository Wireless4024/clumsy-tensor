use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    F16,
    Result,
    Tensor,
};

#[test]
fn shared_activation_gradients_preserve_row_seams() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        let shape = if matches!(device, Device::Cpu) {
            [3, 5, 7]
        } else {
            [42, 2049, 32]
        };
        check(&device, [3, 1], [1, 1], shape, 0, [true, true]).await?;
        for storage in [DType::BF16, DType::F16] {
            check_narrow(
                &device,
                [[3, 1], [1, 1]],
                shape,
                [[0, 1], [0, 1]],
                storage,
                [Some(DType::F32); 2],
                false,
            )
            .await?;
        }
        check_narrow(
            &device,
            [[3, 1], [1, 1]],
            shape,
            [[0, 1], [0, 1]],
            DType::BF16,
            [Some(DType::F32); 2],
            true,
        )
        .await
    })
}

#[test]
fn shared_activation_gradient_keeps_recorded_batch_grouping() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        let [m, k, n] = if matches!(device, Device::Cpu) {
            [3, 5, 2]
        } else {
            [42, 2048, 32]
        };
        let x = operand(&device, [3, 1], m, k, 0, x_value)
            .await?
            .with_grad_dtype(DType::F32)?;
        let w = operand(&device, [1, 1], n, k, 0, w_value)
            .await?
            .reshape(&[n, k])?
            .with_grad_dtype(DType::F32)?;
        let output = x.matmul(&w.transpose(-2, -1)?, None).await?;
        let mut seed = vec![0f32; 3 * m * n];
        seed[0] = 16_777_216.;
        seed[m * n] = 1.;
        seed[(m + 1) * n] = -16_777_216.;
        let seed = Tensor::from_slice_on(&seed, &[3, 1, m, n], &device).await?;

        // The numerical first-order route also covers a rank-two shared W.
        let expected = seed.matmul(&w.detach(), None).await?.to_device(&Device::Cpu).await?;
        let first = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        let dx = first
            .get(&x)?
            .expect("activation gradient")
            .to_device(&Device::Cpu)
            .await?;
        for (got, want) in dx.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        drop(first);

        let first = backward(&output, Some(&seed), BackwardMode::Recorded).await?;
        let dx = first.get(&x)?.expect("recorded activation gradient");
        assert!(dx.requires_grad());
        let mut h = vec![0f32; 3 * m * k];
        h[0] = 1.;
        h[m * k] = 1.;
        h[(m + 1) * k] = 1.;
        let h = Tensor::from_slice_on(&h, &[3, 1, m, k], &device).await?;
        let second = backward(dx, Some(&h), BackwardMode::Detached).await?;
        assert!(second.get(&x)?.is_none());
        let dw = second.get(&w)?.expect("mixed weight derivative");
        assert_eq!(dw.shape(), w.shape());
        let host = dw.to_device(&Device::Cpu).await?;
        // Per-batch contractions produce 2^24 + (1 - 2^24) = 1.
        // A wrongly recorded flat contraction instead rounds (2^24 + 1)
        // before subtracting 2^24 and produces zero.
        for (index, &value) in host.as_slice::<f32>()?.iter().enumerate() {
            assert_eq!(value, if index == 0 { 1. } else { 0. }, "index={index}");
        }
        Ok(())
    })
}

fn x_value(batch: usize, row: usize, col: usize) -> f32 {
    ((batch * 7 + row * 3 + col * 5) % 17) as f32 / 8. - 1.
}
fn w_value(batch: usize, row: usize, col: usize) -> f32 {
    ((batch * 11 + row * 7 + col * 3) % 19) as f32 / 8. - 1.
}
fn seed_value(batch: usize, row: usize, col: usize) -> f32 {
    (((batch * 29 + row * 11 + col * 7) % 1021) as i32 - 510) as f32 / 262144.
}

async fn operand(
    device: &Device,
    batches: [usize; 2],
    rows: usize,
    cols: usize,
    gap: usize,
    value: fn(usize, usize, usize) -> f32,
) -> Result<Tensor> {
    let pitch = rows * cols + gap;
    let mut values = vec![31f32; batches.iter().product::<usize>() * pitch + 2];
    for batch in 0..batches.iter().product() {
        for row in 0..rows {
            for col in 0..cols {
                values[1 + batch * pitch + row * cols + col] = value(batch, row, col);
            }
        }
    }
    Tensor::from_slice_on(&values, &[values.len()], device).await?.view(
        DynLayout::strided(
            &[batches[0], batches[1], rows, cols],
            &[batches[1] * pitch, pitch, cols, 1],
        )?,
        1,
    )
}

async fn check(
    device: &Device,
    xb: [usize; 2],
    wb: [usize; 2],
    [m, k, n]: [usize; 3],
    gap: usize,
    needed: [bool; 2],
) -> Result<()> {
    let mut x = operand(device, xb, m, k, gap, x_value).await?;
    let mut w = operand(device, wb, n, k, gap, w_value).await?;
    if needed[0] {
        x = x.with_grad_dtype(DType::F32)?;
    }
    if needed[1] {
        w = w.with_grad_dtype(DType::F32)?;
    }
    let out_batches = [xb[0].max(wb[0]), xb[1].max(wb[1])];
    let seed = operand(device, out_batches, m, n, gap, seed_value).await?;
    let output = x.matmul(&w.transpose(-2, -1)?, None).await?;
    let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    for (leaf, input, input_batches, rows, cols) in [(0, &x, xb, m, k), (1, &w, wb, n, k)] {
        let gradient = gradients.get(input)?;
        if !needed[leaf] {
            assert!(gradient.is_none(), "unrequested leaf {leaf}");
            continue;
        }
        let gradient = gradient.expect("requested leaf gradient");
        assert_eq!(gradient.dtype(), DType::F32);
        assert_eq!(gradient.shape(), input.shape());
        assert!(gradient.device().same_device(&input.device()));
        assert!(gradient.layout().is_contiguous());
        assert_eq!(gradient.start_offset(), 0);
        let host = gradient.detach().to_device(&Device::Cpu).await?;
        let actual = host.as_slice::<f32>()?;
        let mut expected = vec![0f64; input_batches.iter().product::<usize>() * rows * cols];
        for first in 0..out_batches[0] {
            for second in 0..out_batches[1] {
                let batch = first * out_batches[1] + second;
                let x_batch = first % xb[0] * xb[1] + second % xb[1];
                let w_batch = first % wb[0] * wb[1] + second % wb[1];
                if leaf == 0 {
                    for row in 0..m {
                        for col in 0..k {
                            for p in 0..n {
                                expected[(x_batch * m + row) * k + col] +=
                                    f64::from(seed_value(batch, row, p)) * f64::from(w_value(w_batch, p, col));
                            }
                        }
                    }
                } else {
                    for row in 0..n {
                        for col in 0..k {
                            for p in 0..m {
                                expected[(w_batch * n + row) * k + col] +=
                                    f64::from(x_value(x_batch, p, col)) * f64::from(seed_value(batch, p, row));
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                *actual, expected as f32,
                "leaf={leaf} index={index} batches={xb:?}/{wb:?}"
            );
        }
    }
    Ok(())
}

#[test]
fn batched_dx_preserves_saved_layouts_broadcast_reduction_and_requested_sides() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        check(&device, [2, 1], [2, 1], [65, 97, 35], 0, [true, false]).await?;
        check(&device, [2, 1], [1, 1], [33, 65, 35], 5, [true, true]).await?;
        check(&device, [2, 1], [1, 3], [33, 65, 35], 7, [true, false]).await?;
        check(&device, [1, 1], [1, 1], [65, 97, 35], 0, [true, false]).await?;
        if !matches!(device, Device::Cpu) {
            // These larger outputs exercise the optional native tile's work
            // floor with independent, shared and crossed broadcast origins.
            check(&device, [2, 1], [2, 1], [42, 4097, 33], 3, [true, false]).await?;
            check(&device, [2, 1], [1, 1], [42, 4097, 33], 3, [true, true]).await?;
            check(&device, [2, 1], [1, 3], [33, 2049, 35], 7, [true, false]).await?;
            // 650 tiles require a non-unit grid stride across batches when
            // the device's ordinary 8-block/unit cap is below that count.
            check(&device, [2, 1], [2, 1], [257, 4097, 33], 3, [true, false]).await?;
        }
        Ok(())
    })
}

#[test]
fn weight_gradients_preserve_batch_origins_reduction_and_requested_sides() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        check(&device, [2, 1], [2, 1], [35, 65, 97], 0, [false, true]).await?;
        check(&device, [2, 1], [1, 1], [35, 65, 97], 5, [false, true]).await?;
        check(&device, [2, 1], [1, 3], [35, 65, 97], 7, [true, true]).await?;
        check(&device, [1, 1], [1, 1], [35, 65, 97], 0, [false, true]).await?;
        if !matches!(device, Device::Cpu) {
            // Per-matrix rows remain dense while both saved activations and
            // cotangents have nonzero offsets and gaps between batches.
            check(&device, [2, 1], [2, 1], [35, 1025, 641], 7, [false, true]).await?;
            check(&device, [2, 1], [1, 1], [35, 1025, 641], 7, [false, true]).await?;
            check(&device, [2, 1], [1, 3], [35, 385, 577], 7, [true, true]).await?;
        }
        Ok(())
    })
}

async fn weight_gradient_graph(device: &Device, [m, k, n]: [usize; 3]) -> Result<()> {
    let x = operand(device, [1, 1], m, k, 0, x_value)
        .await?
        .reshape(&[m, k])?
        .with_grad_dtype(DType::F32)?;
    let w = operand(device, [1, 1], n, k, 0, w_value)
        .await?
        .reshape(&[n, k])?
        .with_grad_dtype(DType::F32)?;
    let seed = operand(device, [1, 1], m, n, 0, seed_value).await?.reshape(&[m, n])?;
    let output = x.matmul(&w.transpose(-2, -1)?, None).await?;
    let first = backward(&output, Some(&seed), BackwardMode::Recorded).await?;
    let dw = first.get(&w)?.expect("recorded weight gradient");
    assert!(dw.requires_grad());
    assert_eq!(dw.shape(), w.shape());
    assert_eq!(dw.dtype(), DType::F32);
    assert!(dw.device().same_device(&w.device()));

    // An untracked seed leaves X as the only possible source of dW history.
    // Sparse H makes the independent mixed derivative G @ H inexpensive.
    let mut h = vec![0f32; n * k];
    h[0] = 1.;
    h[n * k - 1] = 2.;
    let h = Tensor::from_slice_on(&h, &[n, k], device).await?;
    let second = backward(dw, Some(&h), BackwardMode::Detached).await?;
    assert!(second.get(&w)?.is_none());
    let dx = second.get(&x)?.expect("mixed derivative through saved activation");
    assert_eq!(dx.shape(), x.shape());
    assert_eq!(dx.dtype(), DType::F32);
    assert!(dx.device().same_device(&x.device()));
    let host = dx.detach().to_device(&Device::Cpu).await?;
    let actual = host.as_slice::<f32>()?;
    for row in 0..m {
        for col in 0..k {
            let expected = if col == 0 {
                seed_value(0, row, 0)
            } else if col == k - 1 {
                2. * seed_value(0, row, n - 1)
            } else {
                0.
            };
            assert_eq!(actual[row * k + col], expected, "mixed derivative ({row}, {col})");
        }
    }
    Ok(())
}

#[test]
fn weight_gradient_keeps_its_activation_history() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        weight_gradient_graph(&device, [2, 3, 2]).await?;
        if !matches!(device, Device::Cpu) {
            // This rank-two product has enough work to materialize X^T on
            // native devices, so the mixed derivative crosses that copy.
            weight_gradient_graph(&device, [35, 1537, 1025]).await?;
        }
        Ok(())
    })
}

async fn narrow_operand(
    device: &Device,
    batches: [usize; 2],
    [rows, cols]: [usize; 2],
    [gap, step]: [usize; 2],
    dtype: DType,
    value: fn(usize, usize, usize) -> f32,
) -> Result<Tensor> {
    let pitch = rows * cols * step + gap;
    let mut values = vec![31f32; batches.iter().product::<usize>() * pitch + 2];
    for batch in 0..batches.iter().product() {
        for row in 0..rows {
            for col in 0..cols {
                values[1 + batch * pitch + (row * cols + col) * step] = value(batch, row, col);
            }
        }
    }
    // Cast the allocation before creating the view so the saved strides survive.
    Tensor::from_slice_on(&values, &[values.len()], device)
        .await?
        .to_dtype(dtype)
        .await?
        .view(
            DynLayout::strided(
                &[batches[0], batches[1], rows, cols],
                &[batches[1] * pitch, pitch, cols * step, step],
            )?,
            1,
        )
}

fn scalar_dtype(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => f64::from(BF16::from_f32(value as f32).to_f32()),
        DType::F16 => f64::from(F16::from_f32(value as f32).to_f32()),
        DType::F32 => f64::from(value as f32),
        DType::F64 => value,
        _ => unreachable!(),
    }
}

async fn check_narrow(
    device: &Device,
    [xb, wb]: [[usize; 2]; 2],
    [m, k, n]: [usize; 3],
    [saved_layout, seed_layout]: [[usize; 2]; 2],
    storage: DType,
    retained: [Option<DType>; 2],
    biased: bool,
) -> Result<()> {
    let mut x = narrow_operand(device, xb, [m, k], saved_layout, storage, x_value).await?;
    let mut w = narrow_operand(device, wb, [n, k], saved_layout, storage, w_value).await?;
    if let Some(dtype) = retained[0] {
        x = x.with_grad_dtype(dtype)?;
    }
    if let Some(dtype) = retained[1] {
        w = w.with_grad_dtype(dtype)?;
    }
    let seed_dtype = if storage == DType::BF16
        && retained
            .iter()
            .all(|dtype| dtype.is_none_or(|dtype| dtype == DType::BF16))
    {
        DType::BF16
    } else {
        DType::F32
    };
    let out_batches = [xb[0].max(wb[0]), xb[1].max(wb[1])];
    let seed = narrow_operand(device, out_batches, [m, n], seed_layout, seed_dtype, seed_value).await?;
    let output = if biased {
        let bias = Tensor::from_slice_on(&vec![0f32; n], &[n], device)
            .await?
            .to_dtype(storage)
            .await?;
        x.matmul(&w.transpose(-2, -1)?, Some(&bias)).await?
    } else {
        x.matmul(&w.transpose(-2, -1)?, None).await?
    };
    assert_eq!(output.gradient_spec().expect("tracked output").dtype(), seed_dtype);
    let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    for (leaf, input, input_batches, rows, cols) in [(0, &x, xb, m, k), (1, &w, wb, n, k)] {
        let actual = gradients.get(input)?;
        let Some(dtype) = retained[leaf] else {
            assert!(actual.is_none());
            continue;
        };
        let actual = actual.expect("requested narrow gradient");
        assert_eq!(actual.dtype(), dtype);
        assert_eq!(actual.shape(), input.shape());
        assert!(actual.device().same_device(&input.device()));
        assert!(actual.layout().is_contiguous());
        assert_eq!(actual.start_offset(), 0);
        let host = actual
            .detach()
            .to_dtype(DType::F64)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        let values = host.as_slice::<f64>()?;
        let mut expected = vec![0f64; input_batches.iter().product::<usize>() * rows * cols];
        for first in 0..out_batches[0] {
            for second in 0..out_batches[1] {
                let batch = first * out_batches[1] + second;
                let x_batch = first % xb[0] * xb[1] + second % xb[1];
                let w_batch = first % wb[0] * wb[1] + second % wb[1];
                if leaf == 0 {
                    for row in 0..m {
                        for col in 0..k {
                            for p in 0..n {
                                expected[(x_batch * m + row) * k + col] +=
                                    scalar_dtype(f64::from(seed_value(batch, row, p)), seed_dtype)
                                        * scalar_dtype(f64::from(w_value(w_batch, p, col)), storage);
                            }
                        }
                    }
                } else {
                    for row in 0..n {
                        for col in 0..k {
                            for p in 0..m {
                                expected[(w_batch * n + row) * k + col] +=
                                    scalar_dtype(f64::from(x_value(x_batch, p, col)), storage)
                                        * scalar_dtype(f64::from(seed_value(batch, p, row)), seed_dtype);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(values.len(), expected.len());
        // Dyadic inputs keep these bounded contractions exact before the
        // explicitly requested retained-gradient rounding.
        for (index, (actual, expected)) in values.iter().zip(expected).enumerate() {
            assert_eq!(
                *actual,
                scalar_dtype(expected, dtype),
                "storage={storage:?}, leaf={leaf}, index={index}"
            );
        }
    }
    Ok(())
}

#[test]
fn narrow_batches_preserve_saved_values_layouts_and_cotangent_precision() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        for storage in [DType::BF16, DType::F16] {
            check_narrow(
                &device,
                [[2, 1], [2, 1]],
                [3, 5, 7],
                [[3, 2], [5, 2]],
                storage,
                [Some(DType::F32); 2],
                false,
            )
            .await?;
            check_narrow(
                &device,
                [[2, 1], [1, 3]],
                [3, 5, 7],
                [[5, 1], [0, 1]],
                storage,
                [Some(DType::BF16), Some(DType::F32)],
                false,
            )
            .await?;
            check_narrow(
                &device,
                [[2, 1], [1, 1]],
                [3, 5, 7],
                [[3, 2], [0, 1]],
                storage,
                [Some(DType::F64); 2],
                false,
            )
            .await?;
            if !matches!(device, Device::Cpu) {
                // Genuine batches with M>=64 and enough useful dX work.
                check_narrow(
                    &device,
                    [[2, 1], [2, 1]],
                    [64, 2048, 32],
                    [[3, 2], [0, 1]],
                    storage,
                    [Some(DType::F32), None],
                    false,
                )
                .await?;
                // The dW work floor counts both output batches before reduction.
                check_narrow(
                    &device,
                    [[2, 1], [1, 1]],
                    [32, 1024, 640],
                    [[7, 1], [0, 1]],
                    storage,
                    [None, Some(DType::F32)],
                    false,
                )
                .await?;
            }
        }
        check_narrow(
            &device,
            [[2, 1], [1, 1]],
            [3, 5, 7],
            [[3, 2], [5, 2]],
            DType::BF16,
            [Some(DType::BF16); 2],
            false,
        )
        .await?;
        if !matches!(device, Device::Cpu) {
            check_narrow(
                &device,
                [[2, 1], [1, 3]],
                [64, 512, 512],
                [[7, 1], [0, 1]],
                DType::BF16,
                [Some(DType::F32); 2],
                false,
            )
            .await?;
            // F64 work and a noncontiguous working F32 seed retain their route.
            check_narrow(
                &device,
                [[2, 1], [2, 1]],
                [64, 2048, 32],
                [[3, 1], [0, 1]],
                DType::BF16,
                [Some(DType::F64), None],
                false,
            )
            .await?;
            check_narrow(
                &device,
                [[2, 1], [2, 1]],
                [32, 1024, 640],
                [[0, 1], [3, 2]],
                DType::BF16,
                [None, Some(DType::F32)],
                false,
            )
            .await?;
        }
        Ok(())
    })
}

#[test]
fn biased_narrow_batches_keep_shared_weight_reduction() -> Result<()> {
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        let shape = if matches!(device, Device::Cpu) {
            [3, 5, 7]
        } else {
            [32, 1024, 640]
        };
        check_narrow(
            &device,
            [[2, 1], [1, 1]],
            shape,
            [[3, 1], [0, 1]],
            DType::BF16,
            [Some(DType::F32); 2],
            true,
        )
        .await
    })
}

#[test]
fn narrow_normal_weights_preserve_full_f32_cotangents() -> Result<()> {
    fn normal_weight(batch: usize, k: usize, n: usize) -> f32 {
        w_value(batch, n, k)
    }
    clumsy_tensor::block_on(async {
        let device = Device::from_env()?;
        let (m, k, widths) = if matches!(device, Device::Cpu) {
            (3, 5, [3, 7])
        } else {
            (64, 2048, [32, 64])
        };
        for storage in [DType::BF16, DType::F16] {
            for n in widths {
                let x = narrow_operand(&device, [2, 1], [m, k], [0, 1], storage, x_value)
                    .await?
                    .with_grad_dtype(DType::F32)?;
                let w = narrow_operand(&device, [2, 1], [k, n], [0, 1], storage, normal_weight).await?;
                let seed = narrow_operand(&device, [2, 1], [m, n], [0, 1], DType::F32, seed_value).await?;
                let expected = seed
                    .matmul(&w.to_dtype(DType::F32).await?.transpose(-2, -1)?, None)
                    .await?;
                let output = x.matmul(&w, None).await?;
                let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                let actual = gradients.get(&x)?.expect("requested activation gradient");
                assert_eq!(actual.dtype(), DType::F32);
                assert_eq!(actual.shape(), x.shape());
                assert!(actual.layout().is_contiguous());
                let actual = actual.to_device(&Device::Cpu).await?;
                let expected = expected.to_device(&Device::Cpu).await?;
                for (got, want) in actual.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
                    assert_eq!(got.to_bits(), want.to_bits(), "storage={storage:?}, n={n}");
                }
            }
        }
        Ok(())
    })
}
