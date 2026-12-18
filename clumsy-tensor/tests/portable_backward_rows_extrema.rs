#![cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::Context;
use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchDecision,
        PlanResult,
    },
    memory::Global,
    ops::Policy,
};
use clumsy_kernels::{
    REDUCE,
    reduce::backward::extrema::{
        Args,
        clumsy_extreme_mask_rows_f32,
        plan,
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
    autograd::{
        ConstantOutputs,
        grad,
        jvp,
        jvp_graph,
        vjp_graph,
    },
    operation::kernel::Kernel,
};

async fn same(a: &Tensor, e: &Tensor) -> Result<()> {
    assert_eq!(a.dtype(), e.dtype());
    assert!(a.device().same_device(&e.device()));
    assert!(a.layout().dims().eq(e.layout().dims()));
    let a = a
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?;
    let e = e
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?;
    for (i, (&a, &e)) in a.as_slice::<f64>()?.iter().zip(e.as_slice::<f64>()?.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{i}: {a} != NaN");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{i}: {a} != {e}");
        }
    }
    Ok(())
}
async fn old(input: &Tensor, saved: &Tensor, seed: &Tensor) -> Result<Tensor> {
    clumsy_tensor::no_grad(async {
        let mask = input.eq(saved).await?.to_dtype(input.dtype()).await?;
        let count = reduction::sum_to_shape(&mask, &saved.layout().dims().collect::<Vec<_>>()).await?;
        let count = if input.numel() == 0 {
            creation::ones_like(&count).await?
        } else {
            count
        };
        seed.div_custom(&count, Policy::Full).await?.mul(&mask).await
    })
    .await
}
async fn view(data: &[f32], shape: &[usize], strides: &[usize], origin: usize, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(data, &[data.len()], device)
        .await?
        .view(DynLayout::strided(shape, strides)?, origin)
}
fn limited(a: &Args, w: &(), c: &LaunchContext<'_>) -> PlanResult {
    let mut d = plan(a, w, c)?;
    if let LaunchDecision::Run(p) = &mut d {
        p.config.workgroup_count[0] = 1;
        c.validate(&p.config)?;
    }
    Ok(d)
}
async fn raw(device: &Device) -> Result<()> {
    for (rows, cols) in [(1usize, 1usize), (1, 127), (17, 129), (33, 131), (17, 8161)] {
        for layout in 0..5 {
            let (rs, cs) = match layout {
                0 => (cols, 1),
                1 => (2 * cols + 5, 2),
                2 => (1, rows + 3),
                3 => (0, 1),
                _ => (2, 0),
            };
            let mut x = vec![99f32; 3 + (rows - 1) * rs + (cols - 1) * cs + 1];
            let mut y = vec![99f32; 2 + rows * 2];
            for r in 0..rows {
                y[2 + r * 2] = match r % 7 {
                    0 => 0.,
                    2 => f32::NAN,
                    3 => f32::INFINITY,
                    _ => 7.,
                };
                for c in 0..cols {
                    x[3 + r * rs + c * cs] = match r % 7 {
                        0 => {
                            if c % 2 == 0 {
                                0.
                            } else {
                                -0.
                            }
                        }
                        2 => {
                            if c == 0 {
                                f32::NAN
                            } else {
                                1.
                            }
                        }
                        3 => {
                            if c < 3 {
                                f32::INFINITY
                            } else {
                                -1.
                            }
                        }
                        _ => {
                            if c < 3 {
                                7.
                            } else {
                                -1.
                            }
                        }
                    };
                }
            }
            let x = view(&x, &[rows, cols], &[rs, cs], 3, device).await?;
            let y = view(&y, &[rows, 1], &[2, 1], 2, device).await?;
            let expected = x.eq(&y).await?.to_dtype(DType::F32).await?;
            let mut out = TensorMut::full(37f32, &[rows * cols + 4], device).await?;
            // SAFETY: only the grid is reduced; complete waves and mapping are
            // unchanged, forcing reuse across the remaining logical rows.
            let entry = unsafe { TypedKernel::from_raw(clumsy_extreme_mask_rows_f32::TYPED.code(), Some(limited)) };
            let kernel = Kernel::new(device, &REDUCE, &entry);
            let mut outputs = [&mut out];
            // SAFETY: independent origins and strides cover each read; the
            // guarded dense output is disjoint and retains all owners.
            unsafe {
                kernel
                    .write_into(&[&x, &y], &mut outputs, &[], &(), |p, o, _| {
                        Ok(Args {
                            source: Global::new(p[0].dense::<f32>()?),
                            values: Global::new(p[1].dense::<f32>()?),
                            output: Global::new_mut(o[0].dense::<f32>()?.add(2)),
                            rows: rows as u64,
                            cols: cols as u64,
                            source_row_stride: rs as u64,
                            source_col_stride: cs as u64,
                            value_row_stride: 2,
                        })
                    })
                    .await?;
            }
            let full = out.as_tensor();
            let actual = full.view(DynLayout::contiguous(&[rows, cols])?, 2)?;
            same(&actual, &expected)
                .await
                .with_context(|| format!("raw {rows}x{cols}, layout {layout}"))?;
            let h = full.to_device(&Device::Cpu).await?;
            assert_eq!(&h.as_slice::<f32>()?[..2], &[37.; 2]);
            assert_eq!(&h.as_slice::<f32>()?[rows * cols + 2..], &[37.; 2]);
        }
    }
    Ok(())
}
async fn public(device: &Device) -> Result<()> {
    for (rows, cols) in [
        (16usize, 128usize),
        (17, 129),
        (17, 130),
        (17, 131),
        (17, 8160),
        (15, 129),
        (17, 127),
        (17, 8161),
        (17, 0),
    ] {
        for strided in [false, true] {
            let cs = if strided { 2 } else { 1 };
            let rs = cols * cs + 3;
            let mut data = vec![99f32; 1 + rows * rs];
            for r in 0..rows {
                for c in 0..cols {
                    data[1 + r * rs + c * cs] = if c < 3 { 7. } else { -1. };
                }
            }
            let x = view(&data, &[rows, cols], &[rs, cs], 1, device).await?.with_grad()?;
            let seeds: Vec<_> = (0..rows * 2 + 3).map(|i| if i % 5 == 0 { -0. } else { -5. }).collect();
            let seed = view(&seeds, &[rows, 1], &[2, 0], 3, device).await?;
            for maximum in [false, true] {
                let y = if maximum {
                    x.max(1usize, true).await?
                } else {
                    x.min(1usize, true).await?
                };
                let expected = old(&x, &y, &seed).await?;
                let gs = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                let actual = gs.get(&x)?.unwrap();
                assert!(!actual.requires_grad());
                assert!(actual.layout().is_contiguous());
                same(actual, &expected).await?;
            }
        }
    }
    for shape in [&[17usize, 3, 43][..], &[3usize, 4][..]] {
        for dtype in [DType::F32, DType::F64] {
            let n: usize = shape.iter().product();
            let x = Tensor::from_slice_on(&(0..n).map(|i| (i % 7) as f32).collect::<Vec<_>>(), shape, device)
                .await?
                .to_dtype(dtype)
                .await?
                .with_grad()?;
            for maximum in [false, true] {
                let y = if maximum {
                    x.max(0usize, true).await?
                } else {
                    x.min(0usize, true).await?
                };
                let seed = creation::ones_like(&y).await?;
                let expected = old(&x, &y, &seed).await?;
                same(
                    backward(&y, Some(&seed), BackwardMode::Detached)
                        .await?
                        .get(&x)?
                        .unwrap(),
                    &expected,
                )
                .await?;
            }
        }
    }
    Ok(())
}
async fn exceptional(device: &Device) -> Result<()> {
    let (rows, cols) = (17usize, 129usize);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| match (i / cols) % 4 {
            0 => {
                if i % 2 == 0 {
                    0.
                } else {
                    -0.
                }
            }
            1 => {
                if i % cols < 3 {
                    f32::INFINITY
                } else {
                    -1.
                }
            }
            2 => {
                if i % cols == 0 {
                    f32::NAN
                } else {
                    1.
                }
            }
            _ => {
                if i % cols < 3 {
                    -7.
                } else {
                    1.
                }
            }
        })
        .collect();
    let x = Tensor::from_slice_on(&data, &[rows, cols], device).await?.with_grad()?;
    let seeds: Vec<f32> = (0..rows)
        .map(|r| match r % 5 {
            0 => -0.,
            1 => f32::INFINITY,
            2 => f32::NAN,
            3 => 5.,
            _ => -5.,
        })
        .collect();
    let seed = Tensor::from_slice_on(&seeds, &[rows, 1], device).await?;
    for maximum in [false, true] {
        let y = if maximum {
            x.max(1usize, true).await?
        } else {
            x.min(1usize, true).await?
        };
        let expected = old(&x, &y, &seed).await?;
        same(
            backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap(),
            &expected,
        )
        .await?;
    }
    Ok(())
}

async fn history(device: &Device) -> Result<()> {
    let (rows, cols) = (17usize, 129usize);
    let reject = ConstantOutputs::Reject;
    for maximum in [false, true] {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| {
                if i % cols < 2 {
                    if maximum { 2. } else { -2. }
                } else {
                    0.
                }
            })
            .collect();
        let x = Tensor::from_slice_on(&data, &[rows, cols], device).await?.with_grad()?;
        let y = if maximum {
            x.max(1usize, true).await?
        } else {
            x.min(1usize, true).await?
        };
        for value in [0f32, f32::NAN, f32::INFINITY] {
            let seed = Tensor::from_slice_on(&vec![value; rows], &[rows, 1], device)
                .await?
                .with_grad()?;
            let recorded = clumsy_tensor::no_grad(async { vjp_graph(&[(&y, &seed)], &[&x], reject).await })
                .await?
                .remove(0);
            assert!(recorded.requires_grad());
            same(&recorded, &old(&x, &y, &seed).await?).await?;
            let dseed = grad(&recorded.sum(.., false).await?, &[&seed]).await?.remove(0);
            same(&dseed, &creation::ones_like(&seed).await?).await?;
        }
        let direction_data: Vec<f32> = (0..rows * cols)
            .map(|i| match i % cols {
                0 => 2.,
                1 => 4.,
                _ => f32::NAN,
            })
            .collect();
        let direction = Tensor::from_slice_on(&direction_data, &[rows, cols], device)
            .await?
            .with_grad()?;
        let tangent = jvp(&[&y], &[&x], &[&direction], reject).await?.remove(0);
        assert!(!tangent.requires_grad());
        let expected = Tensor::from_slice_on(&vec![3f32; rows], &[rows, 1], device).await?;
        same(&tangent, &expected).await?;
        let recorded = clumsy_tensor::no_grad(async { jvp_graph(&[&y], &[&x], &[&direction], reject).await })
            .await?
            .remove(0);
        assert!(recorded.requires_grad());
        same(&recorded, &expected).await?;
        let dd = grad(&recorded.sum(.., false).await?, &[&direction]).await?.remove(0);
        let coeffs: Vec<f32> = (0..rows * cols).map(|i| if i % cols < 2 { 0.5 } else { 0. }).collect();
        same(&dd, &Tensor::from_slice_on(&coeffs, &[rows, cols], device).await?).await?;
    }
    Ok(())
}
async fn check(device: &Device) -> Result<()> {
    raw(device).await.context("raw entry")?;
    public(device).await.context("public route")?;
    exceptional(device).await.context("nonfinite first-order gradients")?;
    history(device).await.context("retained history")
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and matching reduce/data/binary/ternary images"]
async fn cuda_extrema_rows_preserve_composition() -> Result<()> {
    let d = Device::from_env()?;
    assert!(matches!(d, Device::Cuda(_)));
    check(&d).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and matching reduce/data/binary/ternary images"]
async fn hip_extrema_rows_preserve_composition() -> Result<()> {
    let d = Device::from_env()?;
    assert!(matches!(d, Device::Hip(_)));
    check(&d).await
}
