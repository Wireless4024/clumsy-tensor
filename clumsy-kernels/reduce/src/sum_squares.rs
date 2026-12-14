//! Locally widened squares with the materialized F64 full-sum schedule.
use crate::{
    arguments::{
        FullSumArgs,
        SumSquaresF64Args,
    },
    full_sum,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    memory::{
        Global,
        Memory,
        MemoryValue,
    },
};

#[inline(always)]
fn partials<T>(args: &SumSquaresF64Args<T>) -> FullSumArgs<f64> {
    FullSumArgs {
        source: args.partial_source,
        output: args.output,
        axes: Global::new(core::ptr::null()),
        len: args.len,
        rank: 0,
        parts: args.parts,
        work_items: args.work_items,
        vectorize: args.vectorize,
        final_pass: args.final_pass,
        reserved: 0,
    }
}

#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &SumSquaresF64Args<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    // Planning checks metadata only; it does not read either source pointer.
    full_sum::plan(&partials(args), &(), context)
}

/// # Safety
/// The first pass reads len contiguous, scalar-aligned T values. Its output
/// owns parts disjoint F64 slots. The virtual squared plane is freshly dense
/// and aligned to 32 bytes; vectorization describes that plane, not source T.
/// A final pass reads len initialized F64 partials and writes one output,
/// retaining the first pass's logical width. All owners and offsets are valid
/// through execution, and all workgroup work items participate as full_sum requires.
#[inline(always)]
pub unsafe fn map<T: MemoryValue + CastImpl<f64>>(args: &SumSquaresF64Args<T>) {
    if args.final_pass != 0 {
        full_sum::map(&partials(args));
    } else {
        full_sum::map_with(args.parts as usize, args.work_items, args.output, |part, local_id| {
            full_sum::fold_with(
                args.len as usize,
                args.parts as usize,
                args.work_items,
                args.vectorize != 0,
                part,
                local_id,
                |index| {
                    let value: f64 = args.source.get(index).conv();
                    value * value
                },
            )
        });
    }
}
