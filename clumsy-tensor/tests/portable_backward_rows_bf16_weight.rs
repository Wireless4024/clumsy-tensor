#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::memory::Global;
use clumsy_kernels::{
    REDUCE,
    reduce::{
        PreparedReduce,
        arguments::ColumnOutput,
        backward::bf16::{
            BackwardKernel,
            weight_sum::Args,
        },
    },
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
    operation::kernel::Kernel,
};

async fn offset(data: &[f32], shape: &[usize], dtype: DType, origin: usize, device: &Device) -> Result<Tensor> {
    let mut values = vec![37.; origin];
    values.extend_from_slice(data);
    values.push(37.);
    Tensor::from_slice_on(&values, &[values.len()], device)
        .await?
        .to_dtype(dtype)
        .await?
        .view(DynLayout::contiguous(shape)?, origin)
}

async fn guards(value: &Tensor, len: usize) -> Result<()> {
    let host = value.to_device(&Device::Cpu).await?;
    let values = host.as_slice::<f32>()?;
    assert_eq!(&values[..2], &[37.; 2]);
    assert_eq!(&values[len + 2..], &[37.; 2]);
    Ok(())
}

async fn materialized_f64(device: &Device) -> Result<()> {
    for (rows, cols, pitch, origin) in [(2048usize, 128usize, 128usize, 0usize), (4096, 130, 133, 1)] {
        let data: Vec<f64> = (0..rows * pitch + origin).map(|i| (i % 31) as f64 - 15.).collect();
        let source = Tensor::from_slice_on(&data, &[data.len()], device)
            .await?
            .view(DynLayout::strided(&[rows, cols], &[pitch, 1])?, origin)?;
        let actual = reduction::sum_to_shape(&source, &[cols])
            .await?
            .to_device(&Device::Cpu)
            .await?;
        for (column, &actual) in actual.as_slice::<f64>()?.iter().enumerate() {
            let expected: f64 = (0..rows).map(|row| data[origin + row * pitch + column]).sum();
            assert_eq!(actual, expected, "{rows}x{cols}/{column}");
        }
    }
    Ok(())
}

async fn check<G: TensorElement + BackwardKernel>(device: &Device) -> Result<()> {
    let gpu = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => d.gpu(),
        #[cfg(feature = "hip")]
        Device::Hip(d) => d.gpu(),
        _ => unreachable!(),
    };
    for (rows, cols) in [(128usize, 128usize), (129, 130), (257, 131), (2048, 128), (2048, 130)] {
        for exceptional in [false, true] {
            let n = rows * cols;
            let x: Vec<_> = (0..n)
                .map(|i| BF16::from_f32(((i * 13 % 43) as f32 - 21.) / 7.3).to_f32())
                .collect();
            let mut g: Vec<_> = (0..n).map(|i| ((i * 7 % 31) as f32 - 15.) / 13.7).collect();
            if exceptional {
                for (i, v) in g.iter_mut().enumerate() {
                    if i % 71 == 0 {
                        *v = f32::NAN;
                    } else if i % 73 == 0 {
                        *v = f32::INFINITY;
                    } else if i % 11 == 0 {
                        *v = -0.;
                    }
                }
            }
            if G::DTYPE == DType::BF16 {
                for v in &mut g {
                    *v = BF16::from_f32(*v).to_f32();
                }
            }
            let stats: Vec<_> = (0..2 * rows).map(|i| 0.713 + (i % 13) as f32 / 113.7).collect();
            let terms: Vec<_> = (0..n)
                .map(|at| {
                    let norm = BF16::from_f32(x[at] * stats[2 * (at / cols) + 1]).to_f32();
                    let term = g[at] * norm;
                    if G::DTYPE == DType::BF16 {
                        BF16::from_f32(term).to_f32()
                    } else {
                        term
                    }
                })
                .collect();
            let expected =
                reduction::sum_to_shape(&Tensor::from_slice_on(&terms, &[rows, cols], device).await?, &[cols]).await?;
            let x = offset(&x, &[rows, cols], DType::BF16, 1, device).await?;
            let g = offset(&g, &[rows, cols], G::DTYPE, 3, device).await?;
            let stats = offset(&stats, &[rows, 2], DType::F32, 1, device).await?;
            let layout = DynLayout::contiguous(&[rows, cols])?;
            let schedule = PreparedReduce::new(&layout, &[cols])?
                .column_sum_plan::<f32>(gpu)
                .unwrap()
                .produced_output::<f32>(16)
                .unwrap();
            let mut output = TensorMut::full(37f32, &[cols + 4], device).await?;
            let scratch_len = schedule.scratch_len();
            let mut scratch = TensorMut::full(37f32, &[scratch_len + 4], device).await?;
            let kernel = Kernel::new(device, &REDUCE, &G::WEIGHT_SUM);
            let target = if schedule.parts > 1 { &mut scratch } else { &mut output };
            let mut targets = [target];
            // SAFETY: actual source origins are independent of the fresh term
            // schedule. First pass never reads partials; all output slots are
            // bounded by the guarded target and all owners remain live.
            unsafe {
                kernel
                    .write_into(&[&x, &g, &stats], &mut targets, &[], &(), |p, o, _| {
                        Ok(Args {
                            source: Global::new(p[0].dense::<BF16>()?),
                            grad: Global::new(p[1].dense::<G>()?),
                            stats: Global::new(p[2].dense::<f32>()?),
                            partials: Global::new(p[2].dense::<f32>()?),
                            output: Global::new_mut(o[0].dense::<f32>()?.add(2)),
                            schedule,
                        })
                    })
                    .await?;
            }
            if schedule.parts > 1 {
                let partials = scratch.as_tensor().view(DynLayout::contiguous(&[scratch_len])?, 2)?;
                let mut targets = [&mut output];
                // SAFETY: the first pass filled every partial, including padded
                // columns; this pass uses the same partition count and height.
                unsafe {
                    kernel
                        .write_into(&[&x, &g, &stats, &partials], &mut targets, &[], &(), |p, o, _| {
                            Ok(Args {
                                source: Global::new(p[0].dense::<BF16>()?),
                                grad: Global::new(p[1].dense::<G>()?),
                                stats: Global::new(p[2].dense::<f32>()?),
                                partials: Global::new(p[3].dense::<f32>()?),
                                output: Global::new_mut(o[0].dense::<f32>()?.add(2)),
                                schedule: ColumnOutput {
                                    final_pass: 1,
                                    ..schedule
                                },
                            })
                        })
                        .await?;
                }
            }
            guards(output.as_tensor(), cols).await?;
            guards(scratch.as_tensor(), scratch_len).await?;
            let host = output.as_tensor().to_device(&Device::Cpu).await?;
            let expected = expected.to_device(&Device::Cpu).await?;
            for (i, (&a, &e)) in host.as_slice::<f32>()?[2..cols + 2]
                .iter()
                .zip(expected.as_slice::<f32>()?.iter())
                .enumerate()
            {
                if e.is_nan() {
                    assert!(a.is_nan(), "{rows}x{cols}/{i}: {a} != NaN");
                } else {
                    assert_eq!(a.to_bits(), e.to_bits(), "{rows}x{cols}/{i}: {a} != {e}");
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA reduce/data images"]
async fn cuda_bf16_weight_sum_preserves_materialized_columns() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    check::<f32>(&device).await?;
    check::<BF16>(&device).await?;
    materialized_f64(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP reduce/data images"]
async fn hip_bf16_weight_sum_preserves_materialized_columns() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    check::<f32>(&device).await?;
    check::<BF16>(&device).await?;
    materialized_f64(&device).await
}
