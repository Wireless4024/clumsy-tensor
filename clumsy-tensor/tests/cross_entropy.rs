//! Native GPU forward scheduling boundaries, packet alignment, exceptional rows and
//! prepared replay. Native ATen parity is collected separately on saved inputs.
#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::memory::Global;
use clumsy_kernels::reduce::cross_entropy::{
    CrossEntropyArgs,
    CrossEntropyKernel,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
    operation::kernel::Kernel,
};

async fn check(device: Device) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty,$atol:expr,$rtol:expr) => {{
            for origin in [1usize, 16 / size_of::<$ty>()] {
                for cols in [4095usize, 4096, 4097, 16384, 32769, 131072] {
                    let rows = 10;
                    let target = cols - 1;
                    let data: Vec<$ty> = (0..rows * cols)
                        .map(|i| match i / cols {
                            0 | 8 | 9 => (i % 127) as $ty / 16. - 4.,
                            1 => 10000. + (i % 17) as $ty / 32.,
                            2 => 0.,
                            3 => <$ty>::from_bits(1),
                            4 => {
                                if i % cols == 0 {
                                    <$ty>::NAN
                                } else {
                                    0.
                                }
                            }
                            5 => {
                                if i % cols == 0 {
                                    <$ty>::INFINITY
                                } else {
                                    0.
                                }
                            }
                            6 => <$ty>::NEG_INFINITY,
                            _ => {
                                if i % cols == target {
                                    <$ty>::NEG_INFINITY
                                } else {
                                    0.
                                }
                            }
                        })
                        .collect();
                    let backing = std::iter::repeat_n(-7 as $ty, origin)
                        .chain(data.iter().copied())
                        .chain([-7 as $ty])
                        .collect::<Vec<_>>();
                    let input = Tensor::from_slice_on(&backing, &[backing.len()], &device)
                        .await?
                        .view(DynLayout::contiguous(&[rows, cols])?, origin)?;
                    let labels = Tensor::from_slice_on(&vec![target as i64; rows], &[rows], &device).await?;
                    let actual = cross_entropy(&input, &labels, -1, Reduction::None)
                        .await?
                        .to_device(&Device::Cpu)
                        .await?;
                    let cpu = Tensor::from_slice(&data, &[rows, cols])?;
                    let expected = cross_entropy(
                        &cpu,
                        &Tensor::from_slice(&vec![target as i64; rows], &[rows])?,
                        -1,
                        Reduction::None,
                    )
                    .await?;
                    let expected = expected.as_slice::<$ty>()?;
                    let close = |a: $ty, b: $ty| {
                        if b.is_nan() {
                            assert!(a.is_nan());
                        } else if b.is_infinite() {
                            assert_eq!(a, b);
                        } else {
                            assert!(
                                a.is_finite() && (a as f64 - b as f64).abs() <= $atol + $rtol * (b as f64).abs(),
                                "{} {rows}x{cols} origin={origin}: {a} != {b}",
                                stringify!($ty)
                            );
                        }
                    };
                    for (&a, &b) in actual.as_slice::<$ty>()?.iter().zip(expected.iter()) {
                        close(a, b);
                    }
                    let mut targets = vec![target as i64; rows];
                    targets[8] = -1;
                    targets[9] = cols as i64;
                    let bad = Tensor::from_slice_on(&targets, &[rows], &device).await?;
                    assert!(
                        cross_entropy(&input, &bad, -1, Reduction::None)
                            .await
                            .unwrap_err()
                            .to_string()
                            .contains("row 8")
                    );
                    let entry = <$ty as CrossEntropyKernel<i64>>::FORWARD;
                    let kernel = Kernel::new(&device, &clumsy_kernels::REDUCE, &entry);
                    let mut output = TensorMut::full(-7 as $ty, &[rows + origin + 1], &device).await?;
                    let mut outputs = [&mut output];
                    let mut prepared = unsafe {
                        kernel
                            .prepare_into(&[&input, &bad], &mut outputs, &[], &(), |inputs, outputs, _| {
                                Ok(CrossEntropyArgs {
                                    logits: Global::new(inputs[0].dense::<$ty>()?),
                                    labels: Global::new(inputs[1].dense::<i64>()?),
                                    grad: Global::new(std::ptr::null()),
                                    output: Global::new_mut(outputs[0].dense::<$ty>()?.add(origin)),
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
                    let values = output.as_slice::<$ty>()?;
                    assert!(values[..origin].iter().all(|&x| x == (-7 as $ty)));
                    assert_eq!(values[rows + origin], -7 as $ty);
                    for (i, (&a, &b)) in values[origin..origin + rows].iter().zip(expected.iter()).enumerate() {
                        close(a, if i >= 8 { <$ty>::NAN } else { b });
                    }
                    assert_eq!(
                        input
                            .to_device(&Device::Cpu)
                            .await?
                            .as_slice::<$ty>()?
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        data.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
            let input = Tensor::from_slice_on::<$ty>(&[], &[0, 4096], &device).await?;
            let labels = Tensor::from_slice_on::<i64>(&[], &[0], &device).await?;
            assert_eq!(cross_entropy(&input, &labels, -1, Reduction::None).await?.numel(), 0);
        }};
    }
    dtype!(f32, 1e-6, 1e-5);
    dtype!(f64, 1e-11, 1e-12);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA cross-entropy artifacts"]
async fn cuda_cross_entropy_edges_and_replay() -> Result<()> {
    check(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP cross-entropy artifacts"]
async fn hip_cross_entropy_edges_and_replay() -> Result<()> {
    check(clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}
