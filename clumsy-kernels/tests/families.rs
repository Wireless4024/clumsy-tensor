#![cfg(any(feature = "cuda", feature = "hip"))]
//! Family qualification on the production CUDA/HIP module owners: data,
//! elementwise, reduction, NN, optimizer, indexing and convolution fixtures
//! dispatched through the native loaders and held against the CPU entries of
//! the same kernels. The storage fixture below checks the fill and copy
//! entries of every word; the family modules own the rest.
use anyhow::Result;
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F16,
};
use clumsy_kernels_data::arguments::*;
#[path = "families/casts.rs"]
mod casts;
#[path = "families/codec.rs"]
mod codec;
#[path = "families/columns.rs"]
mod columns;
#[path = "families/conv.rs"]
mod conv;
#[path = "families/conv2d.rs"]
mod conv2d;
#[path = "families/conv_backward.rs"]
mod conv_backward;
#[path = "families/elementwise.rs"]
mod elementwise;
#[path = "families/extra_backward.rs"]
mod extra_backward;
#[path = "families/extremes.rs"]
mod extremes;
#[path = "families/index_backward.rs"]
mod index_backward;
#[path = "families/indexing.rs"]
mod indexing;
#[path = "families/math.rs"]
mod math;
#[path = "families/matmul_fp8.rs"]
mod matmul_fp8;
#[path = "families/pooling.rs"]
mod pooling;
#[path = "families/reduce.rs"]
mod reduce;
#[path = "families/resizing.rs"]
mod resizing;
#[path = "families/row_sort.rs"]
mod row_sort;
#[path = "families/sort.rs"]
mod sort;
#[path = "families/spatial_backward.rs"]
mod spatial_backward;
#[path = "families/training.rs"]
mod training;
#[path = "families/transport.rs"]
mod transport;
#[path = "families/transpose1d.rs"]
mod transpose1d;
#[path = "families/transpose2d.rs"]
mod transpose2d;
use transport::{
    Runner,
    Step,
};

/// A deferred context error surfaces from the completion checks as the native
/// error, never as a counted rejection or a pass, and is consumed once reported.
fn deferred_errors(mut runner: Runner) {
    for finishing in [false, true] {
        runner.record_error(1);
        let error = if finishing { runner.finish() } else { runner.negatives() }.unwrap_err();
        assert!(error.downcast_ref::<clumsy_gpu_driver::Error>().is_some(), "{error:#}");
    }
    runner.negatives().unwrap();
}

// Fixture storage is restricted to the padding-free scalar types below and u64
// metadata. Native argument aggregates are always passed through TypedKernel.
fn bytes<T: Copy>(values: &[T]) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)).to_vec() }
}
fn padded(size: usize, value: u8) -> Vec<u8> {
    vec![value; size.max(4).next_multiple_of(4)]
}
fn storage<T>(runner: &mut Runner, values: &[T]) -> Result<()>
where
    T: StoredWord<Word = T>
        + FillKernel
        + CopyKernel<()>
        + CopyKernel<clumsy_compute::element::packet::Axes<2, 4>>
        + CopyKernel<clumsy_compute::element::packet::BoundAxes<2>>
        + Copy,
{
    let width = size_of::<T>();
    let prefix = 16 + width;
    for len in [0usize, 1, 17, 257] {
        let value = values[(len + 1) % values.len()];
        let initial = padded(prefix + len * width + 17, 0xa7);
        let mut expected = initial.clone();
        expected[prefix..prefix + len * width].copy_from_slice(&bytes(&vec![value; len]));
        let kernel = <T as FillKernel>::KERNEL;
        let output = runner.dispatch(
            &clumsy_kernels::DATA,
            kernel,
            &[(2, initial)],
            &[],
            &[Step { work: len as u64 }],
            |_, p, _| FillArgs::new((p[0] + prefix) as *mut T, len, value),
        )?;
        runner.bytes(&output[0], &expected, kernel.name());
        for inline in [false, true] {
            let stride = if inline { 2 } else { 1 };
            let payload: Vec<_> = (0..len * stride + 1).map(|i| values[i % values.len()]).collect();
            let mut source = padded(prefix + payload.len() * width + 19, 0x53);
            source[prefix..prefix + payload.len() * width].copy_from_slice(&bytes(&payload));
            let initial = padded(prefix + len * width + 17, 0xa7);
            let mut expected = initial.clone();
            let wanted: Vec<_> = (0..len).map(|i| payload[i * stride]).collect();
            expected[prefix..prefix + len * width].copy_from_slice(&bytes(&wanted));
            let buffers = [(0, source.clone()), (2, initial)];
            let output = if inline {
                let layout = clumsy_compute::element::packet::Axes::<2, 4>::inline(
                    &[len as u32],
                    [&[stride as u32]],
                    clumsy_compute::element::packet::Dividers::None,
                );
                runner.dispatch(
                    &clumsy_kernels::DATA,
                    <T as CopyKernel<clumsy_compute::element::packet::Axes<2, 4>>>::KERNEL,
                    &buffers,
                    &[],
                    &[Step { work: len as u64 }],
                    |_, p, _| {
                        CopyArgs::new((p[0] + prefix) as *const T, (p[1] + prefix) as *mut T, len).with_inline(layout)
                    },
                )?
            } else {
                runner.dispatch(
                    &clumsy_kernels::DATA,
                    <T as CopyKernel<()>>::KERNEL,
                    &buffers,
                    &[],
                    &[Step { work: len as u64 }],
                    |_, p, _| CopyArgs::new((p[0] + prefix) as *const T, (p[1] + prefix) as *mut T, len),
                )?
            };
            runner.bytes(&output[0], &source, "copy source");
            runner.bytes(&output[1], &expected, "flat/inline copy");
        }
    }
    // Padded transpose, broadcast and rank-seven external metadata.
    for (dims, strides, external) in [
        (vec![3u64, 5], vec![1, 7], false),
        (vec![4, 3], vec![0, 2], false),
        (vec![2; 7], vec![257, 109, 47, 19, 7, 3, 1], true),
    ] {
        let len = dims.iter().product::<u64>() as usize;
        let indices: Vec<_> = (0..len)
            .map(|mut index| {
                let mut source = 0;
                for (&dim, &stride) in dims.iter().zip(&strides).rev() {
                    source += index % dim as usize * stride as usize;
                    index /= dim as usize;
                }
                source
            })
            .collect();
        let payload: Vec<_> = (0..=*indices.iter().max().unwrap())
            .map(|i| values[i % values.len()])
            .collect();
        let mut source = padded(prefix + payload.len() * width + 19, 0x53);
        source[prefix..prefix + payload.len() * width].copy_from_slice(&bytes(&payload));
        let initial = padded(prefix + len * width + 17, 0xa7);
        let mut expected = initial.clone();
        expected[prefix..prefix + len * width]
            .copy_from_slice(&bytes(&indices.iter().map(|&i| payload[i]).collect::<Vec<_>>()));
        let buffers = [(0, source.clone()), (2, initial)];
        let output = if external {
            let axes = [dims.clone(), strides.clone()].concat();
            let metadata = bytes(&axes);
            runner.dispatch(
                &clumsy_kernels::DATA,
                <T as CopyKernel<clumsy_compute::element::packet::BoundAxes<2>>>::KERNEL,
                &buffers,
                &metadata,
                &[Step { work: len as u64 }],
                |_, p, axes| {
                    CopyArgs::new((p[0] + prefix) as *const T, (p[1] + prefix) as *mut T, len)
                        .with_strides(axes as *const u64, dims.len())
                },
            )?
        } else {
            let layout = clumsy_compute::element::packet::Axes::<2, 4>::inline(
                &dims.iter().map(|&x| x as u32).collect::<Vec<_>>(),
                [&strides.iter().map(|&x| x as u32).collect::<Vec<_>>()],
                clumsy_compute::element::packet::Dividers::None,
            );
            runner.dispatch(
                &clumsy_kernels::DATA,
                <T as CopyKernel<clumsy_compute::element::packet::Axes<2, 4>>>::KERNEL,
                &buffers,
                &[],
                &[Step { work: len as u64 }],
                |_, p, _| {
                    CopyArgs::new((p[0] + prefix) as *const T, (p[1] + prefix) as *mut T, len).with_inline(layout)
                },
            )?
        };
        runner.bytes(&output[0], &source, "strided source");
        runner.bytes(&output[1], &expected, "strided output");
    }
    Ok(())
}

fn run(mut runner: Runner) -> Result<()> {
    macro_rules! integers { ($($ty:ty),*) => { $(storage::<$ty>(&mut runner, &[0, 1, 0x73 as $ty, !0])?;)* }; }
    integers!(u8, u16, u32, u64);
    eprintln!(
        "storage fixture: {} dispatches, {} byte comparisons",
        runner.dispatches, runner.comparisons
    );
    math::run(&mut runner)?;
    reduce::run(&mut runner)?;
    elementwise::run(&mut runner)?;
    extra_backward::run(&mut runner)?;
    casts::run(&mut runner)?;
    training::dropout(&mut runner)?;
    training::softmax(&mut runner)?;
    training::normalization(&mut runner)?;
    training::run(&mut runner)?;
    reduce::extrema(&mut runner)?;
    extremes::index_reductions(&mut runner)?;
    sort::run(&mut runner)?;
    codec::run(&mut runner)?;
    matmul_fp8::run(&mut runner)?;
    extremes::run(&mut runner)?;
    indexing::run(&mut runner)?;
    index_backward::run(&mut runner)?;
    row_sort::run(&mut runner)?;
    conv::run(&mut runner)?;
    conv_backward::run(&mut runner)?;
    spatial_backward::run(&mut runner)?;
    conv2d::run(&mut runner)?;
    transpose1d::run(&mut runner)?;
    transpose2d::run(&mut runner)?;
    pooling::run(&mut runner)?;
    resizing::run(&mut runner)?;
    columns::run(&mut runner)?;
    runner.negatives()?;
    runner.finish()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; use --ignored --test-threads=1"]
fn cuda_families() {
    run(Runner::cuda(0).unwrap()).unwrap();
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device; use --ignored --test-threads=1"]
fn cuda_deferred_errors_cannot_count_as_rejections_or_success() {
    deferred_errors(Runner::cuda(0).unwrap());
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device with published code objects; use --ignored --test-threads=1"]
fn hip_families() {
    run(Runner::hip(0).unwrap()).unwrap();
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device with published code objects; use --ignored --test-threads=1"]
fn hip_deferred_errors_cannot_count_as_rejections_or_success() {
    deferred_errors(Runner::hip(0).unwrap());
}
