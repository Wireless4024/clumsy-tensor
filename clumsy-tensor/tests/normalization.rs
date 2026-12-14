//! Native normalization: row/partition boundaries, offsets, exceptional values and
//! prepared replay. CPU and native checks use the same bound layout. The LayerNorm
//! expectation is `layernorm_as`, which merges vector rows in 32-lane waves.
//! Independent wider-precision accuracy is covered by
//! row_accuracy and the family tests.
#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::memory::Global;
use clumsy_kernels::reduce::arguments::{
    NormArgs,
    RowKernel,
};
use clumsy_kernels::reduce::rows::layernorm_as;
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
    operation::kernel::Kernel,
};

/// Sixteen bytes at the alignment the vector LayerNorm entry requires of its operands.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Block([u8; 16]);

/// A host copy of `values` that starts `origin` elements past a 16-byte boundary,
/// as a device operand viewed at that origin does, with the storage that owns it.
fn placed<T: Copy>(values: &[T], origin: usize) -> (Vec<Block>, *mut T) {
    const { assert!(align_of::<T>() <= align_of::<Block>()) };
    let mut blocks = vec![Block([0; 16]); ((origin + values.len()) * size_of::<T>()).div_ceil(size_of::<Block>())];
    // SAFETY: the blocks span `origin + values.len()` elements of `T`, which a block's
    // alignment satisfies, and a fresh allocation cannot overlap `values`.
    let first = unsafe {
        let first = blocks.as_mut_ptr().cast::<T>().add(origin);
        first.copy_from_nonoverlapping(values.as_ptr(), values.len());
        first
    };
    (blocks, first)
}

async fn check(device: Device) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty,$atol:expr,$rtol:expr) => {{
            for origin in [1usize, 16 / size_of::<$ty>()] {
                for (rows, cols) in [
                    0usize, 1, 32, 33, 36, 64, 65, 128, 129, 256, 257, 511, 512, 513, 1024, 1025, 4096, 4097, 8191,
                    8192, 16384, 16385,
                ]
                .map(|cols| (6, cols))
                .into_iter()
                .chain([(0, 33), (307, 33)])
                {
                    let data: Vec<$ty> = (0..rows * cols)
                        .map(|i| match i / cols % 6 {
                            0 => (i % 127) as $ty / 16. - 4.,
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
                            _ => {
                                if i % cols == 0 {
                                    <$ty>::INFINITY
                                } else {
                                    0.
                                }
                            }
                        })
                        .collect();
                    let weights: Vec<$ty> = (0..cols).map(|i| 0.75 + (i % 7) as $ty / 16.).collect();
                    let biases: Vec<$ty> = (0..cols).map(|i| -0.25 + (i % 5) as $ty / 16.).collect();
                    let offset = |values: &[$ty]| {
                        std::iter::repeat_n(-7 as $ty, origin)
                            .chain(values.iter().copied())
                            .chain([-7 as $ty])
                            .collect::<Vec<_>>()
                    };
                    let input = Tensor::from_slice_on(&offset(&data), &[data.len() + origin + 1], &device)
                        .await?
                        .view(DynLayout::contiguous(&[rows, cols])?, origin)?;
                    let weight = Tensor::from_slice_on(&offset(&weights), &[cols + origin + 1], &device)
                        .await?
                        .view(DynLayout::contiguous(&[cols])?, origin)?;
                    let bias = Tensor::from_slice_on(&offset(&biases), &[cols + origin + 1], &device)
                        .await?
                        .view(DynLayout::contiguous(&[cols])?, origin)?;
                    let cpu = Tensor::from_slice(&offset(&data), &[data.len() + origin + 1])?
                        .view(DynLayout::contiguous(&[rows, cols])?, origin)?;
                    let cpu_weight = Tensor::from_slice(&offset(&weights), &[cols + origin + 1])?
                        .view(DynLayout::contiguous(&[cols])?, origin)?;
                    for layer in [false, true] {
                        let actual = if layer {
                            layer_norm(&input, &weight, &bias, 1e-6).await?
                        } else {
                            rms_norm(&input, &weight, 1e-6).await?
                        };
                        let expected = if layer {
                            let (_source, source_at) = placed(&data, origin);
                            let (_weight, weight_at) = placed(&weights, origin);
                            let (_bias, bias_at) = placed(&biases, origin);
                            let (_output, output_at) = placed(&vec![0 as $ty; data.len()], origin);
                            // SAFETY: the four operands are live, disjoint and dense; source and
                            // output hold `rows * cols` elements and the parameters `cols`.
                            unsafe {
                                layernorm_as(&NormArgs {
                                    source: Global::new(source_at),
                                    weight: Global::new(weight_at),
                                    bias: Global::new(bias_at),
                                    output: Global::new_mut(output_at),
                                    rows: rows as u64,
                                    cols: cols as u64,
                                    eps: 1e-6 as $ty,
                                });
                                std::slice::from_raw_parts(output_at, data.len()).to_vec()
                            }
                        } else {
                            rms_norm(&cpu, &cpu_weight, 1e-6).await?.as_slice::<$ty>()?.to_vec()
                        };
                        let actual = actual.to_device(&Device::Cpu).await?;
                        let close = |a: $ty, b: $ty| {
                            if b.is_nan() {
                                assert!(a.is_nan());
                            } else if b.is_infinite() {
                                assert_eq!(a, b);
                            } else {
                                assert!(
                                    a.is_finite() && (a as f64 - b as f64).abs() <= $atol + $rtol * (b as f64).abs(),
                                    "{} layer={layer} {rows}x{cols} origin={origin}: {a} != {b}",
                                    stringify!($ty)
                                );
                            }
                        };
                        for (&a, &b) in actual.as_slice::<$ty>()?.iter().zip(expected.iter()) {
                            close(a, b);
                        }
                        if rows == 0 || cols == 0 {
                            continue;
                        }
                        let mut output = TensorMut::full(-7 as $ty, &[data.len() + origin + 1], &device).await?;
                        let inputs = if layer {
                            vec![&input, &weight, &bias]
                        } else {
                            vec![&input, &weight]
                        };
                        let mut outputs = [&mut output];
                        if layer {
                            let plan = clumsy_kernels::reduce::LayerNormPlan::new(rows, cols)?;
                            let entry = <$ty>::LAYERNORM_MOMENTS;
                            let kernel = Kernel::new(&device, &clumsy_kernels::REDUCE, &entry);
                            let mut prepared = unsafe {
                                kernel.prepare_dispatches_into(
                                    &inputs,
                                    &mut outputs,
                                    &[plan.scratch_len() * size_of::<$ty>()],
                                    &(),
                                    |inputs, outputs, scratch| {
                                        Ok(plan.bind(
                                            inputs[0].dense::<$ty>()?,
                                            inputs[1].dense::<$ty>()?,
                                            inputs[2].dense::<$ty>()?,
                                            outputs[0].dense::<$ty>()?.add(origin),
                                            scratch[0].pointer::<$ty>()?,
                                            1e-6 as $ty,
                                        ))
                                    },
                                )?
                            };
                            let vector = size_of::<$ty>() == 4 && cols % 4 == 0 && origin * size_of::<$ty>() % 16 == 0;
                            assert_eq!(prepared.second_entry_name().is_none(), vector);
                            prepared.run()?;
                            assert!(prepared.time(2)?.elapsed_ms > 0.);
                            assert!(prepared.time(3)?.elapsed_ms > 0.);
                        } else {
                            let entry = <$ty>::RMSNORM;
                            let kernel = Kernel::new(&device, &clumsy_kernels::REDUCE, &entry);
                            let mut prepared = unsafe {
                                kernel
                                    .prepare_into(&inputs, &mut outputs, &[], &(), |inputs, outputs, _| {
                                        Ok(NormArgs {
                                            source: Global::new(inputs[0].dense::<$ty>()?),
                                            weight: Global::new(inputs[1].dense::<$ty>()?),
                                            bias: Global::new(std::ptr::null()),
                                            output: Global::new_mut(outputs[0].dense::<$ty>()?.add(origin)),
                                            rows: rows as u64,
                                            cols: cols as u64,
                                            eps: 1e-6 as $ty,
                                        })
                                    })
                                    .await?
                            };
                            prepared.run()?;
                            assert!(prepared.time(2)?.elapsed_ms > 0.);
                            assert!(prepared.time(3)?.elapsed_ms > 0.);
                        }
                        let output = output.as_tensor().to_device(&Device::Cpu).await?;
                        let values = output.as_slice::<$ty>()?;
                        assert!(values[..origin].iter().all(|&x| x == (-7 as $ty)));
                        assert_eq!(values[data.len() + origin], -7 as $ty);
                        for (&a, &b) in values[origin..origin + data.len()].iter().zip(expected.iter()) {
                            close(a, b);
                        }
                    }
                }
            }
        }};
    }
    dtype!(f32, 1e-6, 1e-5);
    dtype!(f64, 1e-12, 1e-12);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA normalization images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_norm_edges_and_replay() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    check(Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP normalization images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_norm_edges_and_replay() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    check(Device::hip_with_images(0, images)?).await
}
