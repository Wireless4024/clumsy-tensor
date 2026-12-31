use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Gemm,
    Result,
    Tensor,
};

#[clumsy_compute_macros::test]
async fn cpu_narrow_backward_smoke() -> Result<()> {
    let a = Tensor::from_slice(&[1f32, 2., 3., 4.], &[2, 2])?
        .to_dtype(DType::BF16)
        .await?
        .with_grad()?;
    let b = Tensor::from_slice(&[5f32, 6., 7., 8.], &[2, 2])?
        .to_dtype(DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let output = clumsy_tensor::operation::linalg::gemm(&a, &b, Gemm::default()).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&a)?.unwrap().as_slice::<f32>()?, [11., 15., 11., 15.]);
    assert_eq!(
        gradients.get(&b)?.unwrap().as_slice::<BF16>()?,
        [
            BF16::from_f32(4.),
            BF16::from_f32(4.),
            BF16::from_f32(6.),
            BF16::from_f32(6.)
        ]
    );
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Ordinary,
    Configured(Gemm),
}
async fn product(a: &Tensor, b: &Tensor, entry: Entry) -> Result<Tensor> {
    match entry {
        Entry::Ordinary => a.matmul(b, None).await,
        Entry::Configured(op) => clumsy_tensor::operation::linalg::gemm(a, b, op).await,
    }
}
async fn host(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn operand(
    device: &Device,
    dtype: DType,
    rows: usize,
    cols: usize,
    batch: Option<usize>,
    strided: bool,
    salt: usize,
) -> Result<Tensor> {
    let count = batch.unwrap_or(1) * rows * cols;
    let offset = usize::from(strided);
    let data = (0..count + offset)
        .map(|i| (((i * 13 + salt) % 31) as f32 - 15.) / 16.)
        .collect::<Vec<_>>();
    let dims = match batch {
        Some(b) => vec![b, rows, cols],
        None => vec![rows, cols],
    };
    let layout = if strided {
        let strides = if batch.is_some() {
            vec![rows * cols, 1, rows]
        } else {
            vec![1, rows]
        };
        DynLayout::strided(&dims, &strides)?
    } else {
        DynLayout::contiguous(&dims)?
    };
    Tensor::from_slice_on(&data, &[data.len()], device)
        .await?
        .to_dtype(dtype)
        .await?
        .view(layout, offset)
}
fn rounded(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => f64::from(BF16::from_f32(value as f32).to_f32()),
        DType::F32 => f64::from(value as f32),
        DType::F64 => value,
        _ => unreachable!(),
    }
}
async fn gradient_matches(actual: &Tensor, input: &Tensor, want: &[f64], dtype: DType) -> Result<()> {
    assert_eq!(actual.dtype(), dtype);
    assert!(actual.layout().dims().eq(input.layout().dims()));
    assert!(actual.device().same_device(&input.device()));
    assert!(actual.layout().is_contiguous());
    assert_eq!(actual.start_offset(), 0);
    assert_eq!(actual.storage().num_bytes(), want.len() * dtype.size_in_bytes());
    let got = host(actual).await?;
    assert_eq!(got.len(), want.len());
    for (i, (got, want)) in got.into_iter().zip(want.iter().copied()).enumerate() {
        assert_eq!(got, rounded(want, dtype), "{dtype:?} gradient element {i}");
    }
    Ok(())
}
async fn matrix_case(
    device: &Device,
    dtype: DType,
    entry: Entry,
    shape: (usize, usize, usize),
    batch: Option<(usize, usize)>,
    strided: bool,
    contracts: (Option<DType>, Option<DType>),
) -> Result<()> {
    let (m, n, k) = shape;
    let (ab, bb) = batch.unwrap_or((1, 1));
    let batches = if ab == 1 { bb } else { ab };
    let a = operand(device, dtype, m, k, batch.map(|b| b.0), strided, 3).await?;
    let b = operand(device, dtype, k, n, batch.map(|b| b.1), strided, 7).await?;
    let av = host(&a).await?;
    let bv = host(&b).await?;
    let frozen = product(&a, &b, entry).await?;
    let a = if let Some(dtype) = contracts.0 {
        a.with_grad_dtype(dtype)?
    } else {
        a
    };
    let b = if let Some(dtype) = contracts.1 {
        b.with_grad_dtype(dtype)?
    } else {
        b
    };
    let output = product(&a, &b, entry).await?;
    assert_eq!(
        host(&output).await?,
        host(&frozen).await?,
        "tracking changed {dtype:?} {entry:?} forward"
    );
    // Explicit BF16 cotangents on every tracked BF16 input keep a BF16 output
    // cotangent; any F32 contract, or a wider dtype, widens it.
    let output_grad = if dtype == DType::F64 {
        DType::F64
    } else if dtype == DType::BF16
        && [contracts.0, contracts.1]
            .iter()
            .all(|c| c.is_none_or(|d| d == DType::BF16))
    {
        DType::BF16
    } else {
        DType::F32
    };
    assert_eq!(output.gradient_spec().unwrap().dtype(), output_grad);
    let shape = output.layout().dims().collect::<Vec<_>>();
    let data = (0..batches * m * n + 1)
        .map(|i| ((i % 1021) as f32 - 510.) / 262144.)
        .collect::<Vec<_>>();
    let seed = Tensor::from_slice_on(&data, &[data.len()], device)
        .await?
        .to_dtype(output_grad)
        .await?
        .view(DynLayout::contiguous(&shape)?, 1)?;
    let gv = host(&seed).await?;
    let mut da = vec![0f64; av.len()];
    let mut db = vec![0f64; bv.len()];
    // Independent scalar adjoints from actual stored values. Dyadic fixtures
    // make these sums exact in F32 and F64, including the broadcast reductions.
    for batch in 0..batches {
        for i in 0..m {
            for j in 0..n {
                for p in 0..k {
                    let ai = ((if ab == 1 { 0 } else { batch }) * m + i) * k + p;
                    let bi = ((if bb == 1 { 0 } else { batch }) * k + p) * n + j;
                    let g = gv[(batch * m + i) * n + j];
                    da[ai] += g * bv[bi];
                    db[bi] += av[ai] * g;
                }
            }
        }
    }
    let grads = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    for (input, want, contract) in [(&a, &da, contracts.0), (&b, &db, contracts.1)] {
        if let Some(dtype) = contract {
            gradient_matches(grads.get(input)?.unwrap(), input, want, dtype).await?;
        } else {
            assert!(grads.get(input)?.is_none());
        }
    }
    assert_eq!(host(&a).await?, av);
    assert_eq!(host(&b).await?, bv);
    Ok(())
}
async fn all_modes(device: Device) -> Result<()> {
    let dtypes = [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::F8E4M3FN,
        DType::F8E5M2,
    ];
    let mut cases = 0;
    for dtype in dtypes {
        for reduced_precision in [false, true] {
            for reduced_accumulator_precision in [false, true] {
                let entry = Entry::Configured(Gemm {
                    reduced_precision,
                    reduced_accumulator_precision,
                });
                for contracts in [
                    (Some(DType::BF16), Some(DType::F32)),
                    (Some(DType::F32), Some(DType::BF16)),
                    (Some(DType::F64), Some(DType::F64)),
                    (None, Some(DType::F64)),
                    (Some(DType::BF16), None),
                ] {
                    matrix_case(&device, dtype, entry, (3, 4, 5), None, false, contracts).await?;
                    cases += 1;
                }
                // Complete dense tiles reach MMA on qualified CUDA; CPU remains ALU.
                if dtype != DType::F64 {
                    matrix_case(
                        &device,
                        dtype,
                        entry,
                        (64, 128, 64),
                        None,
                        false,
                        (Some(DType::BF16), Some(DType::F32)),
                    )
                    .await?;
                    cases += 1;
                }
            }
        }
    }
    for dtype in dtypes {
        for (m, n, k, ab, bb) in [
            (3, 4, 5, 1, 2),
            (3, 4, 5, 2, 1),
            (0, 4, 5, 1, 2),
            (3, 0, 5, 2, 1),
            (3, 4, 0, 1, 2),
            (3, 4, 5, 0, 1),
        ] {
            matrix_case(
                &device,
                dtype,
                Entry::Configured(Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision: true,
                }),
                (m, n, k),
                Some((ab, bb)),
                true,
                (Some(DType::BF16), Some(DType::F64)),
            )
            .await?;
            cases += 1;
        }
        if matches!(dtype, DType::F16 | DType::BF16 | DType::F8E4M3FN | DType::F8E5M2) {
            for gradient in [DType::BF16, DType::F32, DType::F64] {
                matrix_case(
                    &device,
                    dtype,
                    Entry::Ordinary,
                    (3, 4, 5),
                    None,
                    true,
                    (Some(gradient), Some(gradient)),
                )
                .await?;
                cases += 1;
            }
        }
    }
    {
        for (shape, strided) in [((64, 64, 32), true), ((128, 128, 64), false)] {
            matrix_case(
                &device,
                DType::F32,
                Entry::Configured(Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision: false,
                }),
                shape,
                None,
                strided,
                (Some(DType::BF16), Some(DType::F64)),
            )
            .await?;
            cases += 1;
        }
    }
    println!("DENSE_GEMM_BACKWARD_PASS device={device:?} cases={cases} modes=all storage_dtypes=6 gradient_dtypes=3");
    Ok(())
}

async fn contracts(device: Device) -> Result<()> {
    for gradient in [DType::BF16, DType::F32, DType::F64] {
        let a = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &device)
            .await?
            .to_dtype(DType::F16)
            .await?
            .with_grad_dtype(gradient)?;
        let y = a.matmul(&a.clone(), None).await?;
        let want = [7., 11., 9., 13.];
        let mut grads = backward(&y, None, BackwardMode::Detached).await?;
        assert_eq!(grads.len()?, 1);
        gradient_matches(grads.get(&a)?.unwrap(), &a, &want, gradient).await?;
        let held = grads.get(&a)?.unwrap().clone();
        grads.accumulate(&y, None).await?;
        gradient_matches(grads.get(&a)?.unwrap(), &a, &want.map(|v| v * 2.), gradient).await?;
        grads.reset();
        grads.accumulate(&y, None).await?;
        assert!(grads.get(&a)?.unwrap().shares_storage(&held));
        gradient_matches(grads.get(&a)?.unwrap(), &a, &want, gradient).await?;
        assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
        let tangent = Tensor::from_slice_on(&[1f32; 4], &[2, 2], &device)
            .await?
            .to_dtype(gradient)
            .await?;
        assert!(
            clumsy_tensor::autograd::jvp(
                &[&y],
                &[&a],
                &[&tangent],
                clumsy_tensor::autograd::ConstantOutputs::Reject
            )
            .await
            .is_err()
        );
        let wrong = Tensor::from_slice_on(&[1f64; 4], &[2, 2], &device).await?;
        assert!(backward(&y, Some(&wrong), BackwardMode::Detached).await.is_err());
        let untracked = clumsy_tensor::no_grad(async {
            clumsy_tensor::operation::linalg::gemm(
                &a,
                &a,
                Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision: true,
                },
            )
            .await
        })
        .await?;
        assert!(!untracked.requires_grad());
        assert!(
            !clumsy_tensor::no_grad(async { a.matmul(&a, None).await })
                .await?
                .requires_grad()
        );
        let b = a.detach().with_grad_dtype(if gradient == DType::BF16 {
            DType::F64
        } else {
            DType::BF16
        })?;
        let separate = backward(&a.matmul(&b, None).await?, None, BackwardMode::Detached).await?;
        assert_eq!(separate.len()?, 2);
        gradient_matches(separate.get(&a)?.unwrap(), &a, &[3., 7., 3., 7.], gradient).await?;
        gradient_matches(
            separate.get(&b)?.unwrap(),
            &b,
            &[4., 4., 6., 6.],
            b.gradient_spec().unwrap().dtype(),
        )
        .await?;
        let base = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 99.], &[6], &device)
            .await?
            .to_dtype(DType::BF16)
            .await?
            .with_grad_dtype(gradient)?;
        let view = base
            .narrow(0, 1, 4)?
            .reshape(&[1, 2, 2])?
            .permute(&[0, 2, 1])?
            .broadcast_as(&[3, 2, 2])?;
        let weight = Tensor::from_slice_on(&[1f32; 4], &[2, 2], &device)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let grads = backward(&view.matmul(&weight, None).await?, None, BackwardMode::Detached).await?;
        gradient_matches(grads.get(&base)?.unwrap(), &base, &[0., 6., 6., 6., 6., 0.], gradient).await?;
    }
    // F64 work must preserve information before accumulation/conversion.
    let a = Tensor::from_slice_on(&[16777216f32, 1., -16777216.], &[3, 1], &device).await?;
    let b = Tensor::from_slice_on(&[1f32], &[1, 1], &device)
        .await?
        .with_grad_dtype(DType::F64)?;
    assert_eq!(
        host(
            backward(&a.matmul(&b, None).await?, None, BackwardMode::Detached)
                .await?
                .get(&b)?
                .unwrap()
        )
        .await?,
        [1.]
    );
    let a = Tensor::from_slice_on(&[1f64 + 2f64.powi(-30), -1.], &[2, 1], &device).await?;
    let b = Tensor::from_slice_on(&[1f64], &[1, 1], &device)
        .await?
        .with_grad_dtype(DType::BF16)?;
    assert_eq!(
        host(
            backward(&a.matmul(&b, None).await?, None, BackwardMode::Detached)
                .await?
                .get(&b)?
                .unwrap()
        )
        .await?,
        [2f64.powi(-30)]
    );
    let a = Tensor::from_slice_on(&[1f32], &[1, 1], &device)
        .await?
        .to_dtype(DType::F16)
        .await?
        .with_grad()?;
    let b = Tensor::from_slice_on(&[f32::INFINITY], &[1, 1], &device)
        .await?
        .to_dtype(DType::F16)
        .await?;
    let zero = Tensor::from_slice_on(&[0f32], &[1, 1], &device).await?;
    assert!(
        host(
            backward(&a.matmul(&b, None).await?, Some(&zero), BackwardMode::Detached)
                .await?
                .get(&a)?
                .unwrap()
        )
        .await?[0]
            .is_nan()
    );
    // Configured GEMM keeps no_grad and graph rejection on tracked, strided inputs.
    let a = operand(&device, DType::F32, 64, 32, None, true, 2)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let b = operand(&device, DType::F32, 32, 64, None, true, 7).await?.with_grad()?;
    let output = clumsy_tensor::no_grad(async {
        clumsy_tensor::operation::linalg::gemm(
            &a,
            &b,
            Gemm {
                reduced_precision: true,
                reduced_accumulator_precision: false,
            },
        )
        .await
    })
    .await?;
    assert!(!output.requires_grad());
    assert!(
        backward(
            &clumsy_tensor::operation::linalg::gemm(
                &a,
                &b,
                Gemm {
                    reduced_precision: true,
                    reduced_accumulator_precision: false
                }
            )
            .await?,
            None,
            BackwardMode::Recorded
        )
        .await
        .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_all_dense_gemm_gradients() -> Result<()> {
    all_modes(Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_dense_gemm_gradient_contracts() -> Result<()> {
    contracts(Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn dense_gradients_preserve_projection_layouts() -> Result<()> {
    let device = Device::from_env()?;
    // Enough useful output work to exercise native transpose-before-widening
    // on the projection devices, while keeping the full scalar oracle small.
    for (dtype, strided) in [(DType::F16, false), (DType::BF16, true)] {
        matrix_case(
            &device,
            dtype,
            Entry::Ordinary,
            (42, 320, 4096),
            None,
            strided,
            (Some(DType::F32), Some(DType::F32)),
        )
        .await?;
    }
    for dtype in [DType::F16, DType::BF16, DType::F8E4M3FN, DType::F8E5M2] {
        for strided in [false, true] {
            matrix_case(
                &device,
                dtype,
                Entry::Ordinary,
                (42, 96, 64),
                None,
                strided,
                (Some(DType::F32), Some(DType::F32)),
            )
            .await?;
        }
    }
    for contracts in [
        (Some(DType::BF16), Some(DType::BF16)),
        (Some(DType::BF16), Some(DType::F32)),
        (Some(DType::F32), None),
        (None, Some(DType::F32)),
    ] {
        matrix_case(
            &device,
            DType::BF16,
            Entry::Configured(Gemm::default()),
            (42, 96, 64),
            None,
            false,
            contracts,
        )
        .await?;
    }
    for strided in [false, true] {
        // Alternate cotangents select the first-order rule while its F32 work
        // conversion is an identity. F64 cotangents still require F64 work.
        for (dtype, contracts) in [
            (DType::F32, (Some(DType::BF16), Some(DType::F32))),
            (DType::BF16, (Some(DType::F64), Some(DType::F64))),
        ] {
            matrix_case(&device, dtype, Entry::Ordinary, (42, 96, 64), None, strided, contracts).await?;
        }
    }
    for (shape, batch) in [((1, 33, 31), None), ((33, 65, 47), None), ((42, 96, 64), Some((1, 1)))] {
        matrix_case(
            &device,
            DType::BF16,
            Entry::Ordinary,
            shape,
            batch,
            false,
            (Some(DType::F32), Some(DType::F32)),
        )
        .await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA DATA/NN/UNARY/BINARY/TERNARY/REDUCE/INDEXING images"]
async fn cuda_all_dense_gemm_gradients() -> Result<()> {
    all_modes(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA DATA/NN/UNARY/BINARY/TERNARY/REDUCE/INDEXING images"]
async fn cuda_dense_gemm_gradient_contracts() -> Result<()> {
    contracts(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM80+ and CUDA NN image"]
async fn cuda_tracking_keeps_tf32_forward_policy() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    let av = (0..64 * 32)
        .map(|i| ((i * 47 % 131) as f32 - 65.) / 83.)
        .collect::<Vec<_>>();
    let bv = (0..32 * 64)
        .map(|i| ((i * 31 % 113) as f32 - 55.) / 113.)
        .collect::<Vec<_>>();
    let a = Tensor::from_slice_on(&av, &[64, 32], &device).await?;
    let b = Tensor::from_slice_on(&bv, &[32, 64], &device).await?;
    let operation = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: false,
    };
    let expected = host(&clumsy_tensor::operation::linalg::gemm(&a, &b, operation).await?).await?;
    let tracked = clumsy_tensor::operation::linalg::gemm(
        &a.with_grad_dtype(DType::BF16)?,
        &b.with_grad_dtype(DType::F64)?,
        operation,
    )
    .await?;
    assert_eq!(host(&tracked).await?, expected);
    if !cfg!(feature = "cublaslt") {
        assert_ne!(
            host(&a.matmul(&b, None).await?).await?,
            expected,
            "fixture must distinguish TF32 from full-F32 forward"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and gradient transfers"]
async fn cuda_dense_mixed_owner_gradients() -> Result<()> {
    let cpu = Device::Cpu;
    let cuda = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    for (left, right) in [(&cpu, &cuda), (&cuda, &cpu)] {
        let a = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], left)
            .await?
            .with_grad_dtype(DType::BF16)?;
        let b = Tensor::from_slice_on(&[5f32, 6., 7., 8.], &[2, 2], right)
            .await?
            .with_grad_dtype(DType::F64)?;
        clumsy_tensor::transfer::set_auto_transfer(true);
        let output = a.matmul(&b, None).await;
        clumsy_tensor::transfer::set_auto_transfer(false);
        let gradients = backward(&output?, None, BackwardMode::Detached).await?;
        gradient_matches(gradients.get(&a)?.unwrap(), &a, &[11., 15., 11., 15.], DType::BF16).await?;
        gradient_matches(gradients.get(&b)?.unwrap(), &b, &[4., 4., 6., 6.], DType::F64).await?;
    }
    Ok(())
}
