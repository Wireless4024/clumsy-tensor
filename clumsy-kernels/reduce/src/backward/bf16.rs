//! BF16 RMSNorm's composed cast/multiply/rsqrt/mean/square VJP.
//! Statistics and reduction terms stay F32; saved tensors are loaded as stored.
pub mod rows;
pub mod softmax_output;
pub mod weight_sum;
#[cfg(clumsy_host)]
use super::stats_plan;
use super::{
    NormStatsArgs,
    stats,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    Contiguous,
    DType,
    RawTensor,
    Scalar,
    TypedKernel,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::{
        UDiv,
        UnaryOp,
    },
};

#[clumsy_compute::kernel(launch=stats_plan, admit=super::admit_stats, shader_workgroup=[32,1,1])]
/// # Safety
/// See stats's disjoint row-statistics contract, with BF16 source and F32 output.
pub unsafe fn clumsy_rmsnorm_stats_bf16(a: NormStatsArgs<f32, BF16>) {
    stats(&a, false);
}

/// Dense inputs; stats is `[rows, 2]`, projection is `[rows]` and output is
/// `[rows, cols]`. The projection pointer is read only by the input finalizer.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Args<G, O = f32> {
    pub source: Global<BF16>,
    pub weight: Global<BF16>,
    pub grad: Global<G>,
    pub stats: Global<f32>,
    pub projection: Global<f32>,
    pub output: Global<O, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}
pub trait BackwardKernel: Scalar {
    const WEIGHT_TERMS: TypedKernel<Args<Self>>;
    const WEIGHT_SUM: TypedKernel<weight_sum::Args<Self>>;
    const PROJECTION_TERMS: TypedKernel<Args<Self>>;
    const INPUT_BF16: TypedKernel<Args<Self, BF16>>;
    const INPUT_F32: TypedKernel<Args<Self>>;
}

#[inline(always)]
fn weight_term<G: Scalar>(x: f32, grad: f32, inverse: f32) -> f32 {
    let value = grad * BF16::from_f32(x * inverse).to_f32();
    if G::DTYPE == DType::BF16 {
        BF16::from_f32(value).to_f32()
    } else {
        value
    }
}
#[clumsy_compute::kernel(plan)]
fn admit<G, O>(a: &Args<G, O>) -> Result<u64, LaunchError> {
    let len = a.rows.checked_mul(a.cols).ok_or(LaunchError::ArithmeticOverflow)?;
    if len > (isize::MAX as usize / size_of::<O>()) as u64 || (a.rows != 0 && a.cols == 0) {
        return Err(LaunchError::InvalidWork("invalid BF16 RMSNorm gradient extent"));
    }
    Ok(len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<G, O>(a: &Args<G, O>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit(a)?, 256, 4, context)
}
/// # Safety
/// Source/grad/output cover rows*cols elements, weight covers cols and stats
/// covers 2*rows. Finalization also reads rows projection values. Output is
/// disjoint and exclusive; all owners remain live through execution. No input
/// is mutated. Terms use phase 0 (weight) or 1 (projection); phase 2 finalizes dx.
#[inline(always)]
unsafe fn map<G, O, const PHASE: u8>(a: &Args<G, O>)
where
    G: Scalar + MemoryValue + CastImpl<f32>,
    O: MemoryValue,
    f32: CastImpl<O>,
{
    let cols = a.cols as usize;
    if cols == 0 {
        return;
    }
    RawTensor::new(a.output, Contiguous::new((a.rows * a.cols) as usize)).generate(
        #[inline(always)]
        |at| {
            let row = at / cols;
            let x = a.source.get(at).to_f32();
            let g = a.grad.get(at).conv::<f32>();
            let inverse = a.stats.get(2 * row + 1);
            let round = #[inline(always)]
            |value: f32| {
                if G::DTYPE == DType::BF16 {
                    BF16::from_f32(value).to_f32()
                } else {
                    value
                }
            };
            if PHASE == 0 {
                return weight_term::<G>(x, g, inverse).conv::<O>();
            }
            let w = a.weight.get(at % cols).to_f32();
            let scaled = round(g * w);
            if PHASE == 1 {
                return (scaled * x).conv::<O>();
            }
            let projection = a.projection.get(row);
            // Match the composed reference, without reassociation or FMA.
            let variance = ((inverse * inverse) * inverse) * -0.5f32 * projection;
            let square = UDiv(a.cols as f32).scalar(variance) * (x * 2f32);
            (scaled * inverse + square).conv::<O>()
        },
    );
}
macro_rules! exports {($($name:ident=>$G:ty),+) => {paste::paste! {$(
    #[clumsy_compute::kernel(launch=plan, admit=admit)]
    /// # Safety
    /// See map's dense term contract.
    pub unsafe fn [<clumsy_rmsnorm_weight_terms_ $name>](a:Args<$G>) {map::<$G,f32,0>(&a);}
    #[clumsy_compute::kernel(launch=plan, admit=admit)]
    /// # Safety
    /// See map's dense term contract.
    pub unsafe fn [<clumsy_rmsnorm_projection_terms_ $name>](a:Args<$G>) {map::<$G,f32,1>(&a);}
    #[clumsy_compute::kernel(launch=plan, admit=admit)]
    /// # Safety
    /// See map's dense finalization contract.
    pub unsafe fn [<clumsy_rmsnorm_input_ $name _bf16>](a:Args<$G,BF16>) {map::<$G,BF16,2>(&a);}
    #[clumsy_compute::kernel(launch=plan, admit=admit)]
    /// # Safety
    /// See map's dense finalization contract.
    pub unsafe fn [<clumsy_rmsnorm_input_ $name _f32>](a:Args<$G>) {map::<$G,f32,2>(&a);}
    impl BackwardKernel for $G {
        const WEIGHT_TERMS:TypedKernel<Args<Self>>=[<clumsy_rmsnorm_weight_terms_ $name>]::TYPED;
        const WEIGHT_SUM:TypedKernel<weight_sum::Args<Self>>=weight_sum::[<clumsy_rmsnorm_weight_sum_ $name>]::TYPED;
        const PROJECTION_TERMS:TypedKernel<Args<Self>>=[<clumsy_rmsnorm_projection_terms_ $name>]::TYPED;
        const INPUT_BF16:TypedKernel<Args<Self,BF16>>=[<clumsy_rmsnorm_input_ $name _bf16>]::TYPED;
        const INPUT_F32:TypedKernel<Args<Self>>=[<clumsy_rmsnorm_input_ $name _f32>]::TYPED;
    }
)+}};}
exports!(bf16=>BF16,f32=>f32);
