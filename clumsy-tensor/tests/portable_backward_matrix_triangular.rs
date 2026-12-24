use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::linalg::solve_lower_unit;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

#[derive(Clone, Copy)]
enum Layout {
    Dense,
    Strided,
    Gapped,
}

#[derive(Clone, Copy)]
struct Case {
    batches: usize,
    rows: usize,
    cols: usize,
    rank_two: bool,
    layout: Layout,
}

async fn input(values: &[f64], case: Case, cols: usize, device: &Device) -> Result<Tensor> {
    let Case {
        batches,
        rows,
        rank_two,
        layout,
        ..
    } = case;
    let shape = if rank_two {
        vec![rows, cols]
    } else {
        vec![batches, rows, cols]
    }
    .into_boxed_slice();
    let values = values.iter().map(|&value| value as f32).collect::<Box<[_]>>();
    if matches!(layout, Layout::Dense) || values.is_empty() {
        return Tensor::from_slice_on(&values, &shape, device).await;
    }
    let step = if matches!(layout, Layout::Strided) { 2 } else { 1 };
    let row_stride = cols * step + 3;
    let batch_stride = rows * row_stride + 7;
    let origin = 3;
    let mut backing = vec![19.25f32; origin + (batches - 1) * batch_stride + (rows - 1) * row_stride + cols * step + 3]
        .into_boxed_slice();
    for batch in 0..batches {
        for row in 0..rows {
            for col in 0..cols {
                backing[origin + batch * batch_stride + row * row_stride + col * step] =
                    values[(batch * rows + row) * cols + col];
            }
        }
    }
    let strides = if rank_two {
        vec![row_stride, step]
    } else {
        vec![batch_stride, row_stride, step]
    }
    .into_boxed_slice();
    Tensor::from_slice_on(&backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(&shape, &strides)?, origin)
}

fn solution(matrix: &[f64], rhs: &[f64], case: Case) -> Box<[f64]> {
    let Case {
        batches, rows, cols, ..
    } = case;
    let mut output = Box::<[f64]>::from(rhs);
    for batch in 0..batches {
        for row in 0..rows {
            for col in 0..cols {
                for inner in 0..row {
                    let term =
                        matrix[(batch * rows + row) * rows + inner] * output[(batch * rows + inner) * cols + col];
                    output[(batch * rows + row) * cols + col] -= term;
                }
            }
        }
    }
    output
}

async fn check(device: Device) -> Result<()> {
    let cases = [
        Case {
            batches: 1,
            rows: 1,
            cols: 3,
            rank_two: true,
            layout: Layout::Dense,
        },
        Case {
            batches: 2,
            rows: 4,
            cols: 3,
            rank_two: false,
            layout: Layout::Dense,
        },
        Case {
            batches: 1,
            rows: 9,
            cols: 5,
            rank_two: false,
            layout: Layout::Strided,
        },
        Case {
            batches: 2,
            rows: 17,
            cols: 3,
            rank_two: false,
            layout: Layout::Gapped,
        },
        Case {
            batches: 1,
            rows: 9,
            cols: 3,
            rank_two: true,
            layout: Layout::Strided,
        },
        Case {
            batches: 2,
            rows: 0,
            cols: 3,
            rank_two: false,
            layout: Layout::Dense,
        },
        Case {
            batches: 2,
            rows: 4,
            cols: 0,
            rank_two: false,
            layout: Layout::Dense,
        },
        Case {
            batches: 0,
            rows: 4,
            cols: 3,
            rank_two: false,
            layout: Layout::Dense,
        },
    ];
    for case in cases {
        let Case {
            batches, rows, cols, ..
        } = case;
        let mut matrix = vec![f64::NAN; batches * rows * rows].into_boxed_slice();
        for batch in 0..batches {
            for row in 0..rows {
                for col in 0..row {
                    matrix[(batch * rows + row) * rows + col] = ((row + 2 * col + batch) % 11) as f64 / 64. - 5. / 64.;
                }
            }
        }
        let rhs = (0..batches * rows * cols)
            .map(|i| (i % 19) as f64 / 16. - 9. / 16.)
            .collect::<Box<[_]>>();
        let seed = (0..batches * rows * cols)
            .map(|i| (i % 13) as f64 / 8. - 6. / 8.)
            .collect::<Box<[_]>>();
        let expected_output = solution(&matrix, &rhs, case);
        // Independent central differences of an F64 forward-only seeded objective, not the adjoint recipe.
        let objective = |a: &[f64], b: &[f64]| {
            solution(a, b, case)
                .iter()
                .zip(seed.iter())
                .map(|(value, seed)| value * seed)
                .sum::<f64>()
        };
        for needed in [[true, true], [true, false], [false, true]] {
            let a = input(&matrix, case, rows, &device).await?;
            let b = input(&rhs, case, cols, &device).await?;
            let a = if needed[0] { a.with_grad()? } else { a };
            let b = if needed[1] { b.with_grad()? } else { b };
            let g = input(&seed, case, cols, &device).await?;
            let output = solve_lower_unit(&a, &b).await?;
            assert!(output.device().same_device(&device.as_ref()));
            let host = output.to_device(&Device::Cpu).await?;
            for (&actual, &expected) in host.as_slice::<f32>()?.iter().zip(expected_output.iter()) {
                assert!((f64::from(actual) - expected).abs() <= 1e-5 * expected.abs().max(1.));
            }
            let gradients = backward(&output, Some(&g), BackwardMode::Detached).await?;
            if batches == 2 && rows == 4 && cols == 3 && needed == [true, true] {
                let wrong_shape = Tensor::from_slice_on(&[0f32; 24], &[24], &device).await?;
                let wrong_dtype = Tensor::from_slice_on(&[0f64; 24], &[2, 4, 3], &device).await?;
                assert!(
                    backward(&output, Some(&wrong_shape), BackwardMode::Detached)
                        .await
                        .is_err()
                );
                assert!(
                    backward(&output, Some(&wrong_dtype), BackwardMode::Detached)
                        .await
                        .is_err()
                );
                if !matches!(device, Device::Cpu) {
                    let wrong_owner = g.to_device(&Device::Cpu).await?;
                    assert!(
                        backward(&output, Some(&wrong_owner), BackwardMode::Detached)
                            .await
                            .is_err()
                    );
                }
            }
            for (port, tensor) in [&a, &b].into_iter().enumerate() {
                let gradient = gradients.get(tensor)?;
                if !needed[port] {
                    assert!(gradient.is_none());
                    continue;
                }
                let gradient = gradient.expect("requested gradient");
                assert!(gradient.device().same_device(&device.as_ref()));
                assert_eq!(gradient.dtype(), DType::F32);
                assert_eq!(gradient.shape(), tensor.shape());
                let host = gradient.to_device(&Device::Cpu).await?;
                for (index, &actual) in host.as_slice::<f32>()?.iter().enumerate() {
                    if port == 1 && rows == 1 {
                        assert_eq!(actual.to_bits(), (seed[index] as f32).to_bits());
                    }
                    if port == 0 && index % (rows * rows) / rows <= index % rows {
                        assert_eq!(actual.to_bits(), 0, "ignored A entry must be positive zero");
                        continue;
                    }
                    let mut a = matrix.clone();
                    let mut b = rhs.clone();
                    let values = if port == 0 { &mut a } else { &mut b };
                    values[index] += 1e-5;
                    let plus = objective(&a, &b);
                    let values = if port == 0 { &mut a } else { &mut b };
                    values[index] -= 2e-5;
                    let expected = (plus - objective(&a, &b)) / 2e-5;
                    assert!(
                        actual.is_finite() && (f64::from(actual) - expected).abs() <= 1e-5 * expected.abs().max(1.),
                        "port {port}, index {index}: {actual} != {expected}"
                    );
                }
            }
            // The ignored NaN payloads and strided source values must survive the solve/backward unchanged.
            for (tensor, expected) in [(&a, &matrix), (&b, &rhs)] {
                let host = tensor.contiguous().await?.to_device(&Device::Cpu).await?;
                for (&actual, &expected) in host.as_slice::<f32>()?.iter().zip(expected.iter()) {
                    assert_eq!(actual.to_bits(), (expected as f32).to_bits());
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_triangular_adjoint_requested_layouts_and_empty_domains() -> Result<()> {
    check(Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires WGPU and the NN, indexing, data, unary and ternary shaders"]
async fn wgpu_triangular_adjoint_requested_layouts_and_empty_domains() -> Result<()> {
    let device = Device::from_env()?;
    clumsy_tensor::transfer::set_auto_transfer(false);
    anyhow::ensure!(matches!(&device, Device::Dynamic(d) if d.erased().backend().name() == "wgpu"));
    check(device).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and current NN/indexing/data/binary/unary/ternary images"]
async fn cuda_triangular_adjoint_requested_layouts_and_empty_domains() -> Result<()> {
    let device = Device::from_env()?;
    anyhow::ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and current NN/indexing/data/binary/unary/ternary images"]
async fn hip_triangular_adjoint_requested_layouts_and_empty_domains() -> Result<()> {
    let device = Device::from_env()?;
    anyhow::ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check(device).await
}
