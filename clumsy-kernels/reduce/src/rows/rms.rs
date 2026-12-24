//! Workgroup RMSNorm with vectorized loading and a subgroup sum reduction.
//! Adapted from PyTorch cf30153 Reduce.cuh; see ../../THIRD_PARTY_NOTICES.md.
#[cfg(clumsy_host)]
use crate::arguments::{
    NormArgs,
    RmsNormArgs,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};

/// The invocations a shader launch asks for each row. An entry built with a
/// workgroup of this size gets one row per group. A capped grid strides over rows.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub(crate) const SHADER_ROW_INVOCATIONS: u64 = 256;

pub(crate) fn rms_workgroup<T>(cols: u64) -> bool {
    (size_of::<T>() == 4 && cols >= 128) || cols >= 8192
}

#[inline(always)]
pub(crate) fn width(rows: u64, cols: u64) -> usize {
    let inputs = (cols / 4).clamp(1, 512);
    let outputs = rows.clamp(1, 512);
    let x = 1usize << (63 - inputs.leading_zeros());
    let y = 1usize << (63 - outputs.leading_zeros());
    x.min(512 / y.min(512 / x.min(32)))
}

#[clumsy_compute::kernel(plan)]
fn plan<T, A>(args: &NormArgs<T, A>, context: &LaunchContext<'_>, workgroup_size: u32) -> PlanResult {
    let gpu = context.gpu;
    if args.rows == 0 || args.cols == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let workgroup_size = workgroup_size.max(gpu.lanes()?.get());
    let grid = args.rows.min(u64::from(gpu.max_grid(0, workgroup_size)));
    let config = LaunchConfig {
        workgroup_count: [grid as u32, 1, 1],
        workgroup_size: [workgroup_size, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.rows,
    }))
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn rms_plan<T, A>(args: &NormArgs<T, A>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if rms_workgroup::<A>(args.cols) {
        return plan(args, context, width(args.rows, args.cols) as u32);
    }
    super::norm_plan(args, &(), context)
}

#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_rows<T, A>(args: &NormArgs<T, A>) -> Result<u64, LaunchError> {
    crate::row_execution::admit(args.rows, args.cols)
}

/// The metadata predicate of a launcher whose device cannot run [`rms_plan`],
/// a shader's. It admits the workgroup form only, rows of at least the width
/// [`rms_workgroup`] names, and returns the invocations the launch asks for:
/// [`SHADER_ROW_INVOCATIONS`] for each row. The entry strides over its rows,
/// so a grid of fewer workgroups still writes them all. Every value's index fits
/// the 32-bit index of a shader.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit<T, A>(args: &RmsNormArgs<T, A>) -> Result<u64, LaunchError> {
    let values = args.rows.checked_mul(args.cols);
    if args.rows == 0 || !rms_workgroup::<A>(args.cols) || values.is_none_or(|values| values > i32::MAX as u64) {
        return Err(LaunchError::InvalidWork(
            "RMSNorm in a shader requires rows of at least 128 values and fewer than 2^31 values in all",
        ));
    }
    Ok(args.rows * SHADER_ROW_INVOCATIONS)
}

mod tile {
    use crate::row_execution::phased::{
        Workgroup,
        each_strided_workgroup,
        reduce,
    };
    use clumsy_compute::{
        Cast,
        CastImpl,
        IeeeFloat,
        Simd128,
        VectorElement,
        memory::{
            Memory,
            MemoryValue,
            Writable,
        },
        ops::{
            Policy,
            Rsqrt,
            UnaryOp,
        },
        subgroup::{
            DEFAULT_LANES,
            ShuffleValue,
        },
    };
    use core::ops::{
        Add,
        Div,
        Mul,
    };

    /// The workgroup form over the handles it reads and writes.
    /// `UNIT_OFFSET` fuses widening BF16 inputs, F32 RMSNorm with `weight + 1`,
    /// and narrowing the final product. Ordinary RMSNorm rounds before scaling.
    ///
    /// # Safety
    /// `source` and `output` each cover `rows` dense rows of `cols` values
    /// and are disjoint, and `weight` covers `cols` values. `cols` is zero or
    /// at least the width `rms_workgroup` selects this form for. CUDA/HIP use
    /// `rms_plan`. A shader's workgroup holds whole subgroups along X only;
    /// the dedicated wide-row entry also requires `admit`.
    #[inline(always)]
    pub(crate) unsafe fn rmsnorm<T, A, const UNIT_OFFSET: bool>(
        source: impl Memory<T>,
        weight: impl Memory<T>,
        output: impl Memory<T, Access: Writable>,
        rows: u64,
        cols: u64,
        eps: A,
    ) where
        T: MemoryValue + VectorElement<16> + CastImpl<A>,
        A: IeeeFloat + MemoryValue + ShuffleValue + CastImpl<T> + Add<Output = A> + Mul<Output = A> + Div<Output = A>,
        f64: CastImpl<A>,
        Rsqrt: UnaryOp<A, Output = A>,
    {
        if cols == 0 {
            return;
        }
        let width = super::width(rows, cols);
        // A shader cannot use more workers than the launched workgroup provides.
        #[cfg(clumsy_spirv)]
        let width = width.min(clumsy_compute::execution::workgroup_size_x() as usize);
        let (rows, cols) = (rows as usize, cols as usize);
        let packet = !UNIT_OFFSET
            && size_of::<T>() == 4
            && cols.is_multiple_of(4)
            && source.packet_offset(16) == Some(0)
            && weight.packet_offset(16) == Some(0)
            && output.packet_offset(16) == Some(0);
        each_strided_workgroup(
            rows,
            #[inline(always)]
            |row| {
                let source = source.offset_elements(row * cols);
                let mut workers = Workgroup::<_, 512>::with_active(A::ZERO, width.max(DEFAULT_LANES));
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, sum| {
                        let work_item = work_item.index as usize;
                        if work_item >= width {
                            return;
                        }
                        // The unfused cast produces a fresh, zero-origin F32 tensor.
                        // Use its packet phase, not the BF16 view's, for the same sum tree.
                        let shift = if UNIT_OFFSET {
                            (row * cols) % 4
                        } else {
                            source.packet_offset(4 * size_of::<T>()).unwrap() / size_of::<T>()
                        };
                        let head = if shift == 0 { 0 } else { 4 - shift };
                        let end = cols - head;
                        let mut sums = [A::ZERO; 4];
                        if shift != 0 && work_item >= shift && work_item < 4 {
                            let value = source.get(work_item - shift).conv::<A>();
                            sums[0] = value * value;
                        }
                        let mut index = work_item;
                        while index < end / 4 {
                            if UNIT_OFFSET || Simd128::<T>::VALUES > 4 {
                                for slot in 0..4 {
                                    let value = source.get(head + index * 4 + slot).conv::<A>();
                                    sums[slot] = sums[slot] + value * value;
                                }
                            } else {
                                for packet in 0..4 / Simd128::<T>::VALUES {
                                    let values = Simd128::<T>::load(
                                        &source.offset_elements(head + index * 4 + packet * Simd128::<T>::VALUES),
                                    )
                                    .into_buffer();
                                    for item in 0..Simd128::<T>::VALUES {
                                        let value = values.as_ref()[item].conv::<A>();
                                        let slot = packet * Simd128::<T>::VALUES + item;
                                        sums[slot] = sums[slot] + value * value;
                                    }
                                }
                            }
                            index += width;
                        }
                        let tail = end / 4 * 4 + work_item;
                        if tail < end {
                            let value = source.get(head + tail).conv::<A>();
                            sums[0] = sums[0] + value * value;
                        }
                        *sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
                    },
                );
                reduce(
                    &mut workers,
                    width.max(DEFAULT_LANES),
                    A::ZERO,
                    #[inline(always)]
                    |sum| *sum,
                    #[inline(always)]
                    |a, b| a + b,
                    #[inline(always)]
                    |sum, value| *sum = value,
                );
                workers.phase::<512>(
                    #[inline(always)]
                    |work_item, sum| {
                        let work_item = work_item.index as usize;
                        if work_item >= width {
                            return;
                        }
                        let inverse = Rsqrt(Policy::Full).scalar(*sum / (cols as f64).conv::<A>() + eps);
                        if packet {
                            let mut col = work_item * 4;
                            while col < cols {
                                let values = Simd128::<T>::load(&source.offset_elements(col)).into_buffer();
                                let weights = Simd128::<T>::load(&weight.offset_elements(col)).into_buffer();
                                let packed = Simd128::<T>::from_buffer(T::gather(|i| {
                                    let normalized = (values.as_ref()[i].conv::<A>() * inverse).conv::<T>();
                                    (normalized.conv::<A>() * weights.as_ref()[i].conv::<A>()).conv::<T>()
                                }));
                                packed.store(&output.offset_elements(row * cols + col));
                                col += width * 4;
                            }
                        } else {
                            let mut col = work_item;
                            while col < cols {
                                let normalized = source.get(col).conv::<A>() * inverse;
                                let scale = weight.get(col).conv::<A>();
                                let value = if UNIT_OFFSET {
                                    normalized * (scale + A::ONE)
                                } else {
                                    normalized.conv::<T>().conv::<A>() * scale
                                };
                                output.set(row * cols + col, value.conv::<T>());
                                col += width;
                            }
                        }
                    },
                );
            },
        );
    }
}
pub(crate) use tile::rmsnorm;
