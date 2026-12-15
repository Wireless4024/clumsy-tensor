//! NN launch plans and entrypoints for the reusable FP32 split-K components.
use super::TileWorker;
use clumsy_compute::launch::LaunchError;
use clumsy_compute::memory::Memory;
use clumsy_compute::nn::gemm::direct::Shape;
use clumsy_compute::nn::gemm::splitk::{
    AWORDS,
    BWORDS,
};
pub use clumsy_compute::nn::gemm::splitk::{
    SplitKArgs,
    SplitKReduceArgs,
};
const INVALID: LaunchError = LaunchError::InvalidWork("wide split-K needs aligned full 64x128 and BK16 tiles");

/// Complete row-major F32 tiles writing disjoint split-K partials.
pub struct Worker;
impl TileWorker for Worker {
    type Args = SplitKArgs;
    const KERNEL: clumsy_compute::TypedKernel<Self::Args> = clumsy_gemm_alu_splitk_64x128_f32::TYPED;
    const TILE: [u64; 3] = [Shape::M as u64, Shape::N as u64, Shape::K as u64];
    const WORKGROUP_SIZE: u64 = Shape::WORKGROUP_SIZE as u64;
    const SCRATCH_BYTES: usize = (AWORDS + BWORDS) * size_of::<u32>();

    fn admit(args: &Self::Args) -> Result<u64, LaunchError> {
        // All packet-domain refusals precede checked work arithmetic, including
        // the workspace address that is not available during preflight.
        if (args.partial.as_ptr() as usize) & 15 != 0 {
            return Err(INVALID);
        }
        Self::preflight(
            [args.m, args.n, args.k],
            args.partitions,
            args.lhs.as_ptr(),
            args.rhs.as_ptr(),
        )
    }
}
impl Worker {
    /// Check known metadata before allocating partial storage. Full admission
    /// also checks the actual partial pointer after allocation.
    pub fn preflight(
        [m, n, k]: [u64; 3],
        partitions: u64,
        lhs: *const f32,
        rhs: *const f32,
    ) -> Result<u64, LaunchError> {
        if m == 0
            || n == 0
            || k == 0
            || partitions == 0
            || partitions > 32
            || !m.is_multiple_of(Self::TILE[0])
            || !n.is_multiple_of(Self::TILE[1])
            || !k.is_multiple_of(Self::TILE[2] * partitions)
            || (lhs as usize) & 15 != 0
            || (rhs as usize) & 15 != 0
        {
            return Err(INVALID);
        }
        (m / Self::TILE[0])
            .checked_mul(n / Self::TILE[1])
            .and_then(|v| v.checked_mul(partitions))
            .and_then(|v| v.checked_mul(Self::WORKGROUP_SIZE))
            .ok_or(LaunchError::ArithmeticOverflow)
    }
}

#[clumsy_compute::kernel(plan)]
pub fn plan_split128(
    args: &SplitKArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    super::plan_simt(Worker::admit(args)?, context)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_reduce(
    args: &SplitKReduceArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchError,
        LaunchPlan,
    };
    if args.m == 0 || args.n == 0 || args.partitions == 0 || args.partitions > 32 {
        return Err(LaunchError::InvalidWork(
            "split-K reduction requires nonempty FP32 partials",
        ));
    }
    let work = args.m.checked_mul(args.n).ok_or(LaunchError::ArithmeticOverflow)?;
    LaunchPlan::linear(work, 256, 8, context)
}

#[clumsy_compute::kernel(launch=plan_split128, shader_workgroup=[Shape::WORKGROUP_SIZE as u32,1,1])]
/// # Safety
/// Complete aligned 64x128 FP32 tiles, disjoint scratch planes and stream-ordered reduction.
pub unsafe fn clumsy_gemm_alu_splitk_64x128_f32(args: SplitKArgs) {
    clumsy_compute::with_workgroup_scratch!(|b_stage: [u32; BWORDS], a_transpose: [f32; AWORDS]| {
        unsafe { clumsy_compute::nn::gemm::splitk::partition_64x128(args, b_stage, a_transpose) };
    });
}
#[clumsy_compute::kernel(launch=plan_reduce)]
/// # Safety
/// All FP32 partial planes were written before this same-stream reduction.
pub unsafe fn clumsy_gemm_alu_splitk_reduce_f32(args: SplitKReduceArgs) {
    unsafe {
        clumsy_compute::nn::gemm::splitk::reduce(args);
    }
}
