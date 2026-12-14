//! Forward row boundaries, special values and prepared-output replay. Native
//! CUDA/HIP/ATen comparisons on saved identical inputs live in the benchmark suite.
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
};

async fn check(device: &Device) -> Result<()> {
    let many = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => d.gpu().compute_unit_count as usize * 4 + 3,
        _ => 307,
    };
    macro_rules! dtype {
        ($ty:ty,$atol:expr,$rtol:expr) => {{
            for (rows, cols) in [
                0usize, 1, 7, 32, 33, 128, 129, 256, 257, 1024, 1025, 2048, 2049, 4096, 4097, 16384, 16385,
            ]
            .map(|c| (5, c))
            .into_iter()
            .chain([(0, 7), (many, 33), (many, 64), (many, 65), (many, 512)])
            {
                let data: Vec<$ty> = (0..rows * cols)
                    .map(|i| {
                        let col = i % cols;
                        match i / cols % 5 {
                            0 => {
                                if col == 0 {
                                    0.
                                } else {
                                    -16.
                                }
                            }
                            1 => 0.,
                            _ => ((col * 17 + i / cols) % 127) as $ty / 8. - 8.,
                        }
                    })
                    .collect();
                let input = Tensor::from_slice_on(&data, &[rows, cols], device).await?;
                let actual = input.softmax_last_dim().await?.to_device(&Device::Cpu).await?;
                let mut expected = Vec::new();
                if cols > 0 {
                    for row in data.chunks(cols) {
                        let max = row.iter().copied().fold(<$ty>::NEG_INFINITY, <$ty>::max) as f64;
                        let exps: Vec<_> = row.iter().map(|&v| ((v as f64) - max).exp()).collect();
                        let sum = exps.iter().sum::<f64>();
                        expected.extend(exps.iter().map(|v| v / sum));
                    }
                }
                for (&a, &e) in actual.as_slice::<$ty>()?.iter().zip(&expected) {
                    assert!(
                        (a as f64 - e).abs() <= $atol + $rtol * e.abs(),
                        "{} {rows}x{cols}: {a} != {e}",
                        stringify!($ty)
                    );
                }
                #[cfg(any(feature = "cuda", feature = "hip"))]
                let native = match device {
                    #[cfg(feature = "cuda")]
                    Device::Cuda(_) => true,
                    #[cfg(feature = "hip")]
                    Device::Hip(_) => true,
                    _ => false,
                };
                #[cfg(any(feature = "cuda", feature = "hip"))]
                if native {
                    if rows > 0 && cols > 0 {
                        use clumsy_compute::memory::Global;
                        use clumsy_kernels::reduce::arguments::{
                            RowArgs,
                            RowKernel,
                        };
                        use clumsy_tensor::{
                            TensorMut,
                            operation::kernel::Kernel,
                        };
                        let entry = <$ty>::softmax(cols);
                        let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
                        let mut output = TensorMut::full(-7 as $ty, &[data.len() + 2], device).await?;
                        let mut outputs = [&mut output];
                        let mut prepared = unsafe {
                            kernel
                                .prepare_into(&[&input], &mut outputs, &[], &(), |inputs, outputs, _| {
                                    Ok(RowArgs {
                                        source: Global::new(inputs[0].dense::<$ty>()?),
                                        output: Global::new_mut(outputs[0].dense::<$ty>()?.add(1)),
                                        rows: rows as u64,
                                        cols: cols as u64,
                                    })
                                })
                                .await?
                        };
                        prepared.run()?;
                        assert!(prepared.time(2)?.elapsed_ms > 0.);
                        assert!(prepared.time(3)?.elapsed_ms > 0.);
                        drop(prepared);
                        let output = output.as_tensor().to_device(&Device::Cpu).await?;
                        let out = output.as_slice::<$ty>()?;
                        assert_eq!((out[0], out[data.len() + 1]), (-7 as $ty, -7 as $ty));
                        for (&a, &e) in out[1..=data.len()].iter().zip(&expected) {
                            assert!((a as f64 - e).abs() <= $atol + $rtol * e.abs());
                        }
                    }
                }
            }
            for cols in [1, 33, 257, 4097, 16385] {
                let mut data = vec![0 as $ty; 5 * cols];
                data[0] = <$ty>::NAN;
                data[cols] = <$ty>::INFINITY;
                data[2 * cols..3 * cols].fill(<$ty>::NEG_INFINITY);
                data[3 * cols] = <$ty>::NEG_INFINITY;
                data[4 * cols..].fill(-100.);
                data[4 * cols] = 0.;
                let input = Tensor::from_slice_on(&data, &[5, cols], device).await?;
                let output = input.softmax_last_dim().await?.to_device(&Device::Cpu).await?;
                let out = output.as_slice::<$ty>()?;
                assert!(out[..3 * cols].iter().all(|v| v.is_nan()));
                if cols == 1 {
                    assert!(out[3 * cols].is_nan());
                } else {
                    assert_eq!(out[3 * cols], 0.);
                    for &v in &out[3 * cols + 1..4 * cols] {
                        assert!((v as f64 - 1. / (cols - 1) as f64).abs() <= $atol + $rtol / (cols - 1) as f64);
                    }
                }
                assert!(out[4 * cols..].iter().all(|v| v.is_finite()));
                assert!(
                    out[4 * cols..].iter().all(|&v| v > 0.),
                    "small exponentials must not flush to zero"
                );
            }
            let backing: Vec<$ty> = (0..217).map(|i| (i % 13) as $ty - 6.).collect();
            for strides in [[70, 2], [1, 3]] {
                let input = Tensor::from_slice_on(&backing, &[backing.len()], device)
                    .await?
                    .view(DynLayout::strided(&[3, 33], &strides)?, 1)?;
                let actual = input.softmax_last_dim().await?.to_device(&Device::Cpu).await?;
                let cpu = Tensor::from_slice(&backing, &[backing.len()])?
                    .view(DynLayout::strided(&[3, 33], &strides)?, 1)?
                    .softmax_last_dim()
                    .await?;
                for (&a, &b) in actual.as_slice::<$ty>()?.iter().zip(cpu.as_slice::<$ty>()?.iter()) {
                    assert!((a as f64 - b as f64).abs() <= $atol + $rtol * (b as f64).abs());
                }
            }
        }};
    }
    dtype!(f32, 1e-7, 1e-5);
    dtype!(f64, 1e-12, 1e-12);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_softmax_edges() -> Result<()> {
    check(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA reduce/data images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_softmax_edges_and_replay() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    check(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP reduce/data images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_softmax_edges_and_replay() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    check(&Device::hip_with_images(0, images)?).await
}
