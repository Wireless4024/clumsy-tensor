//! Indexed reductions over retained/reduced coordinates, sharing the row tree.
#[cfg(all(test, clumsy_host, feature = "alloc"))]
mod tests;
#[cfg(clumsy_host)]
use crate::arguments::ReduceArgs;
use crate::arguments::ReduceArgsView;
#[cfg(clumsy_host)]
use crate::row_execution;
use crate::row_execution::{
    Value,
    each_row,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
};
use clumsy_compute::{
    Contiguous,
    FloatConstants,
    RawTensor,
    memory::{
        Memory,
        MemoryValue,
    },
    subgroup::ShuffleValue,
};
use core::ops::Add;

#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &ReduceArgs<T>, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    admit(args)?;
    row_execution::plan(args.len, context)
}

/// One logical subgroup per output on a shader. The grid can be capped:
/// `each_row` strides over the remaining outputs. The caller still owns the
/// contents and bounds of the axes table, which admission cannot dereference.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit<T>(args: &ReduceArgs<T>) -> Result<u64, LaunchError> {
    if args.kept_rank > args.rank {
        return Err(LaunchError::InvalidWork("retained rank exceeds reduction rank"));
    }
    args.len.checked_mul(32).ok_or(LaunchError::ArithmeticOverflow)
}

/// # Safety
/// All scalar fields and metadata fit usize; kept_rank <= rank. Metadata owns
/// 2*rank initialized u64 words: dimensions then source strides, with retained
/// axes before reduced axes. len and reduced_len are the respective dimension
/// products. Nonempty products have positive dimensions. Every selected source
/// offset is readable/aligned; output addresses len writable T values disjoint
/// from source and metadata. All arithmetic fits the allocations. Empty output
/// touches no pointer; empty reductions write positive zero without source reads.
/// GPU callers use plan's one-dimensional, complete-subgroup launch geometry.
#[inline(always)]
pub unsafe fn map<T: FloatConstants + MemoryValue + ShuffleValue + Add<Output = T>>(args: &impl ReduceArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    if args.reduced_len() == 0 {
        output.fill(T::ZERO);
        return;
    }
    let rank = args.rank() as usize;
    let kept = args.kept_rank() as usize;
    let axes = args.axes();
    each_row(
        args.len() as usize,
        args.reduced_len() as usize,
        #[inline(always)]
        || {
            let kept_stride = if kept != 0 { axes.get(rank) as usize } else { 0 };
            let reduced_stride = if kept < rank { axes.get(rank + kept) as usize } else { 0 };
            #[inline(always)]
            move |index, row| {
                let out = args.output().offset_elements(index);
                let mut index = index;
                let mut base = 0;
                for axis in (1..kept).rev() {
                    let dim = core::num::NonZeroUsize::new_unchecked(axes.get(axis) as usize).get();
                    base += (index % dim) * axes.get(rank + axis) as usize;
                    index /= dim;
                }
                // The remaining coordinate already fits the first axis of each product.
                base += index * kept_stride;
                // Prepared reductions with at most one reduced axis have an
                // affine source address. Keep their invariant rank decision
                // outside the lane fold, preserving its original addition tree.
                let sum = if rank - kept <= 1 {
                    row.reduce(
                        Value::splat(()),
                        T::ZERO,
                        #[inline(always)]
                        |element, _| args.source().get(base + element * reduced_stride),
                        #[inline(always)]
                        |a, b| a + b,
                    )
                } else {
                    row.reduce(
                        Value::splat(()),
                        T::ZERO,
                        #[inline(always)]
                        |element, _| {
                            let mut index = element;
                            let mut at = base;
                            for axis in (kept + 1..rank).rev() {
                                let dim = core::num::NonZeroUsize::new_unchecked(axes.get(axis) as usize).get();
                                at += (index % dim) * axes.get(rank + axis) as usize;
                                index /= dim;
                            }
                            at += index * reduced_stride;
                            args.source().get(at)
                        },
                        #[inline(always)]
                        |a, b| a + b,
                    )
                };
                sum.write_lane(out, 0);
            }
        },
    );
}
