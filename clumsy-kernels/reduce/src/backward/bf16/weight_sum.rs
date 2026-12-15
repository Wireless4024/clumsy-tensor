//! Produce BF16 RMSNorm weight terms inside the existing F32 column schedule.
use super::weight_term;
use crate::{
    arguments::ColumnOutput,
    column_sum,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    Scalar,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
};

/// Dense BF16 source and G seeds cover rows*columns; stats covers [rows,2].
/// First-pass output owns columns scalars or the complete partial layout.
/// Final-pass partials cover that layout, and output owns columns scalars.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Args<G> {
    pub source: Global<BF16>,
    pub grad: Global<G>,
    pub stats: Global<f32>,
    pub partials: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub schedule: ColumnOutput,
}
impl<G> Copy for Args<G> {}
impl<G> Clone for Args<G> {
    fn clone(&self) -> Self {
        *self
    }
}

#[clumsy_compute::kernel(plan)]
pub fn plan<G>(a: &Args<G>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let len = a
        .schedule
        .rows
        .checked_mul(a.schedule.columns)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if len > (isize::MAX as usize / size_of::<f32>()) as u64 {
        return Err(LaunchError::InvalidWork("invalid BF16 RMSNorm weight-term extent"));
    }
    column_sum::output_plan(&a.schedule, context)
}

#[inline(always)]
unsafe fn vector<G: Scalar + MemoryValue + CastImpl<f32>, const V: usize>(a: &Args<G>) {
    column_sum::vector_output_with::<f32, V>(
        &a.schedule,
        a.output,
        &#[inline(always)]
        |row, column| {
            let inverse = a.stats.get(2 * row + 1);
            let mut values = [0.; V];
            #[rustc_unroll(full)]
            for (item, value) in values.iter_mut().enumerate() {
                let at = row * a.schedule.columns as usize + column + item;
                *value = weight_term::<G>(a.source.get(at).to_f32(), a.grad.get(at).conv::<f32>(), inverse);
            }
            values
        },
        &#[inline(always)]
        |at| a.partials.get(at),
    );
}

/// # Safety
/// All dense extents, products and partial indexes fit usize and their live
/// allocations. Source, seeds and stats are immutable and disjoint from output.
/// Vector widths above one divide columns. The first pass initializes every
/// partial slot, including padded columns, before the final pass reads them.
/// Final output is exclusive and disjoint from partials. Native launches use
/// plan's complete workgroup-Y geometry; every work item reaches the shared barriers.
#[inline(always)]
pub unsafe fn map<G: Scalar + MemoryValue + CastImpl<f32>>(a: &Args<G>) {
    match a.schedule.output_vec {
        4 => vector::<G, 4>(a),
        2 => vector::<G, 2>(a),
        _ => vector::<G, 1>(a),
    }
}

#[clumsy_compute::kernel(launch=plan, shader_workgroup=[512,1,1])]
/// # Safety
/// See map's dense source and partial-layout contract.
pub unsafe fn clumsy_rmsnorm_weight_sum_bf16(a: Args<BF16>) {
    map(&a);
}

#[clumsy_compute::kernel(launch=plan, shader_workgroup=[512,1,1])]
/// # Safety
/// See map's dense source and partial-layout contract.
pub unsafe fn clumsy_rmsnorm_weight_sum_f32(a: Args<f32>) {
    map(&a);
}
