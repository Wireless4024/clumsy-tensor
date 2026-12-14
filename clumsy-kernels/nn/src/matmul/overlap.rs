//! NN kernel entrypoint for the reusable F32 overlap worker.
use super::TileWorker;
use crate::arguments::WideMatmulArgs;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::memory::Memory;
use clumsy_compute::nn::gemm::overlap::{
    AWORDS,
    BWORDS,
    Shape,
};

/// Complete row-major F32 tiles with overlapped direct-A staging.
pub struct Worker;
impl TileWorker for Worker {
    type Args = WideMatmulArgs<f32>;
    const KERNEL: clumsy_compute::TypedKernel<Self::Args> = clumsy_gemm_alu_direct_a_overlap2_f32::TYPED;
    const TILE: [u64; 3] = [Shape::M as u64, Shape::N as u64, Shape::K as u64];
    const WORKGROUP_SIZE: u64 = Shape::WORKGROUP_SIZE as u64;
    const SCRATCH_BYTES: usize = (AWORDS + BWORDS) * size_of::<u32>();

    fn admit(args: &Self::Args) -> Result<u64, clumsy_compute::launch::LaunchError> {
        use clumsy_compute::launch::LaunchError;
        if args.batch_rank != 0
            || args.m == 0
            || args.n == 0
            || args.k == 0
            || !args.m.is_multiple_of(Self::TILE[0])
            || !args.n.is_multiple_of(Self::TILE[1])
            || !args.k.is_multiple_of(Self::TILE[2])
            || args.lhs_strides != [args.k, 1]
            || args.rhs_strides != [args.n, 1]
            || (args.lhs.as_ptr() as usize) & 15 != 0
            || (args.rhs.as_ptr() as usize) & 15 != 0
            || (args.output.as_ptr() as usize) & 15 != 0
        {
            return Err(LaunchError::InvalidWork(
                "direct A prefetch needs complete aligned row-major F32 tiles",
            ));
        }
        (args.m / Self::TILE[0])
            .checked_mul(args.n / Self::TILE[1])
            .and_then(|x| x.checked_mul(Self::WORKGROUP_SIZE))
            .ok_or(LaunchError::ArithmeticOverflow)
    }
}

#[clumsy_compute::kernel(plan)]
pub fn plan(args: &WideMatmulArgs<f32>, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    super::plan_simt(Worker::admit(args)?, context)
}

#[clumsy_compute::kernel(launch=plan,shader_workgroup=[256,1,1])]
/// # Safety
/// Complete aligned row-major dense FP32 matrices and convergent workgroup stages.
pub unsafe fn clumsy_gemm_alu_direct_a_overlap2_f32(args: WideMatmulArgs<f32>) {
    clumsy_compute::with_workgroup_scratch!(|b_stage: [u32; BWORDS], a_transpose: [f32; AWORDS]| {
        unsafe { clumsy_compute::nn::gemm::overlap::run(&args, b_stage, a_transpose) };
    });
}
