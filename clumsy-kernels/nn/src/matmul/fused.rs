//! NN launch planner and typed entrypoint for last-workgroup split-K fusion.
use super::TileWorker;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::launch::LaunchError;
use clumsy_compute::memory::Memory;
use clumsy_compute::nn::gemm::direct::Shape;
pub use clumsy_compute::nn::gemm::fused::SplitKFusedArgs;
use clumsy_compute::nn::gemm::fused::{
    AWORDS,
    BWORDS,
};
const INVALID: LaunchError = LaunchError::InvalidWork("last-workgroup split-K needs aligned full FP32 tiles");

/// Complete row-major F32 tiles with last-workgroup split-K reduction.
pub struct Worker;
impl TileWorker for Worker {
    type Args = SplitKFusedArgs;
    const KERNEL: clumsy_compute::TypedKernel<Self::Args> = clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED;
    const TILE: [u64; 3] = [Shape::M as u64, Shape::N as u64, Shape::K as u64];
    const WORKGROUP_SIZE: u64 = Shape::WORKGROUP_SIZE as u64;
    const SCRATCH_BYTES: usize = (AWORDS + BWORDS) * size_of::<u32>() + size_of::<u32>();

    fn admit(args: &Self::Args) -> Result<u64, LaunchError> {
        // Keep workspace alignment ahead of checked work arithmetic.
        if (args.partial.as_ptr() as usize) & 15 != 0 {
            return Err(INVALID);
        }
        Self::preflight(
            [args.m, args.n, args.k],
            args.partitions,
            args.lhs.as_ptr(),
            args.rhs.as_ptr(),
            args.output.as_ptr(),
        )
    }
}
impl Worker {
    /// Check known metadata before allocating partials and completion counters.
    /// Full admission also checks the allocated partial pointer. Counter
    /// initialization and the entry's memory contract remain caller obligations.
    pub fn preflight(
        [m, n, k]: [u64; 3],
        partitions: u64,
        lhs: *const f32,
        rhs: *const f32,
        output: *const f32,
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
            || (output as usize) & 15 != 0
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
pub fn plan(args: &SplitKFusedArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    super::plan_simt(Worker::admit(args)?, context)
}

#[clumsy_compute::kernel(launch=plan, shader_exclude="fused split-K requires device-scope release/acquire completion flags")]
/// # Safety
/// Stream-zeroed per-tile completion flags, nonaliasing partial/output and
/// device-scope release/acquire ordering for the final arriving workgroup.
pub unsafe fn clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32(args: SplitKFusedArgs) {
    clumsy_compute::with_workgroup_scratch!(|b_stage: [u32; BWORDS],
                                             a_transpose: [f32; AWORDS],
                                             last_arrival: [u32; 1]| {
        unsafe { clumsy_compute::nn::gemm::fused::run(args, b_stage, a_transpose, last_arrival) };
    });
}
