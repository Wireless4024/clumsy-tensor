//! Native strided batches and irregular host traversal; kernel metadata pointers stay opaque.
use crate::{
    Gemm,
    QuantizedFormat,
    Result,
};
use clumsy_compute::{
    DType,
    Scalar,
    memory::Memory,
};
use clumsy_gpu_driver::blaslt::{
    Matmul,
    ScaledFp8Matmul,
};
use clumsy_kernels::nn::{
    arguments::WideMatmulArgs,
    fp8::Fp8MatmulArgs,
};
fn batch_stride(dims: &[u64], strides: &[u64]) -> Option<u64> {
    let mut step = None;
    let mut extent = 1u64;
    for (&dim, &stride) in dims.iter().zip(strides).rev() {
        if dim <= 1 {
            continue;
        }
        let base = *step.get_or_insert(stride);
        if base.checked_mul(extent)? != stride {
            return None;
        }
        extent = extent.checked_mul(dim)?;
    }
    Some(step.unwrap_or(0))
}
pub(super) unsafe fn batches<T: Scalar>(
    args: &WideMatmulArgs<T>,
    metadata: &[u64],
    operation: Gemm,
    mut enqueue: impl FnMut(&Matmul) -> Result<bool>,
) -> Result<bool> {
    let rank = usize::try_from(args.batch_rank)?;
    anyhow::ensure!(
        rank.checked_mul(3) == Some(metadata.len()),
        "vendor GEMM batch metadata length mismatch"
    );
    let matrix = args
        .m
        .checked_mul(args.n)
        .ok_or_else(|| anyhow::anyhow!("vendor GEMM output matrix extent overflow"))?;
    if matrix == 0 || args.k == 0 {
        return Ok(false);
    }
    anyhow::ensure!(
        args.len.is_multiple_of(matrix),
        "vendor GEMM output batch extent mismatch"
    );
    let count = args.len / matrix;
    if count > 1
        && let (Some(left), Some(right)) = (
            batch_stride(&metadata[..rank], &metadata[rank..2 * rank]),
            batch_stride(&metadata[..rank], &metadata[2 * rank..]),
        )
    {
        let product = Matmul {
            lhs: args.lhs.as_ptr().cast(),
            rhs: args.rhs.as_ptr().cast(),
            output: args.output.as_ptr().cast_mut().cast(),
            dtype: T::DTYPE,
            operation,
            shape: [args.m, args.n, args.k],
            lhs_strides: args.lhs_strides,
            rhs_strides: args.rhs_strides,
            batch_count: count,
            batch_strides: [left, right],
        };
        if enqueue(&product)? {
            return Ok(true);
        }
    }
    for batch in 0..args.len / matrix {
        let mut coordinates = batch;
        let mut left = 0u64;
        let mut right = 0u64;
        for axis in (0..rank).rev() {
            anyhow::ensure!(
                metadata[axis] != 0,
                "vendor GEMM has an empty batch dimension with nonempty output"
            );
            let coordinate = coordinates % metadata[axis];
            coordinates /= metadata[axis];
            left = coordinate
                .checked_mul(metadata[rank + axis])
                .and_then(|x| left.checked_add(x))
                .ok_or_else(|| anyhow::anyhow!("vendor GEMM lhs batch offset overflow"))?;
            right = coordinate
                .checked_mul(metadata[2 * rank + axis])
                .and_then(|x| right.checked_add(x))
                .ok_or_else(|| anyhow::anyhow!("vendor GEMM rhs batch offset overflow"))?;
        }
        let product = Matmul {
            lhs: args.lhs.as_ptr().wrapping_add(usize::try_from(left)?).cast(),
            rhs: args.rhs.as_ptr().wrapping_add(usize::try_from(right)?).cast(),
            output: args
                .output
                .as_ptr()
                .cast_mut()
                .wrapping_add(usize::try_from(batch * matrix)?)
                .cast(),
            dtype: T::DTYPE,
            operation,
            shape: [args.m, args.n, args.k],
            lhs_strides: args.lhs_strides,
            rhs_strides: args.rhs_strides,
            batch_count: 1,
            batch_strides: [0; 2],
        };
        // A later unsupported batch can safely fall back over the whole output:
        // earlier writes precede that overwrite on this same stream.
        if !enqueue(&product)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) unsafe fn fp8_batches<T: Scalar>(
    args: &Fp8MatmulArgs<T>,
    metadata: &[u64],
    format: QuantizedFormat,
    mut enqueue: impl FnMut(&ScaledFp8Matmul) -> Result<bool>,
) -> Result<bool> {
    if !args.lhs_scale_layout.scalar() || !args.rhs_scale_layout.scalar() {
        return Ok(false);
    }
    let dtype = match format {
        QuantizedFormat::ScaledF8E4M3FN => DType::F8E4M3FN,
        QuantizedFormat::ScaledF8E5M2 => DType::F8E5M2,
        _ => return Ok(false),
    };
    let rank = usize::try_from(args.batch_rank)?;
    anyhow::ensure!(
        rank.checked_mul(3) == Some(metadata.len()),
        "scaled FP8 vendor batch metadata length mismatch"
    );
    let matrix = args
        .m
        .checked_mul(args.n)
        .ok_or_else(|| anyhow::anyhow!("scaled FP8 vendor output extent overflow"))?;
    if matrix == 0 || args.k == 0 || args.len == 0 {
        return Ok(false);
    }
    anyhow::ensure!(
        args.len.is_multiple_of(matrix),
        "scaled FP8 vendor output batch extent mismatch"
    );
    let count = args.len / matrix;
    let batch_strides = if count > 1 {
        let (Some(left), Some(right)) = (
            batch_stride(&metadata[..rank], &metadata[rank..2 * rank]),
            batch_stride(&metadata[..rank], &metadata[2 * rank..]),
        ) else {
            // Irregular broadcasts retain the kernel's device-side batch traversal.
            return Ok(false);
        };
        [left, right]
    } else {
        [0; 2]
    };
    let payload_offset = |offset: u64| -> Result<usize> {
        let bytes = usize::try_from(offset)?;
        anyhow::ensure!(
            bytes <= isize::MAX as usize,
            "scaled FP8 vendor payload offset overflow"
        );
        Ok(bytes)
    };
    let lhs = args.lhs.as_ptr();
    let rhs = args.rhs.as_ptr();
    let product = ScaledFp8Matmul {
        product: Matmul {
            lhs: lhs.wrapping_add(payload_offset(args.lhs_offset)?).cast(),
            rhs: rhs.wrapping_add(payload_offset(args.rhs_offset)?).cast(),
            output: args.output.as_ptr().cast_mut().cast(),
            dtype,
            operation: Gemm::default(),
            shape: [args.m, args.n, args.k],
            lhs_strides: args.lhs_strides,
            rhs_strides: args.rhs_strides,
            batch_count: count,
            batch_strides,
        },
        output_dtype: T::DTYPE,
        // Logical views move only the payload cursor. The decode scale remains
        // the first device F32 in the allocation's shared tensor-wide header.
        lhs_scale: args.lhs_scales.as_ptr(),
        rhs_scale: args.rhs_scales.as_ptr(),
    };
    enqueue(&product)
}
