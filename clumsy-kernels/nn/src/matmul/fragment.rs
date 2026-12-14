//! NN ABI and launch rules for full-F32 4x4 register-fragment SGEMM.
use super::TileWorker;
use crate::arguments::WideMatmulArgs;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::memory::Memory;
use clumsy_compute::nn::gemm::fragment::{
    SHARED_WORDS,
    Shape,
};

/// Complete 64x64 F32 register-fragment tiles.
pub struct Worker;
impl TileWorker for Worker {
    type Args = WideMatmulArgs<f32>;
    const KERNEL: clumsy_compute::TypedKernel<Self::Args> = clumsy_gemm_simt_frag4_64_f32::TYPED;
    const TILE: [u64; 3] = [Shape::M as u64, Shape::N as u64, Shape::K as u64];
    const WORKGROUP_SIZE: u64 = Shape::WORKGROUP_SIZE as u64;
    const SCRATCH_BYTES: usize = SHARED_WORDS * size_of::<u32>();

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
        {
            return Err(LaunchError::InvalidWork(
                "SIMT 4x4 GEMM needs complete aligned contiguous FP32 tiles",
            ));
        }
        (args.m / Self::TILE[0])
            .checked_mul(args.n / Self::TILE[1])
            .and_then(|tiles| tiles.checked_mul(Self::WORKGROUP_SIZE))
            .ok_or(LaunchError::ArithmeticOverflow)
    }
}

#[clumsy_compute::kernel(plan)]
pub fn plan64(a: &WideMatmulArgs<f32>, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    super::plan_simt(Worker::admit(a)?, context)
}
#[clumsy_compute::kernel(launch=plan64,shader_workgroup=[256,1,1])]
/// # Safety
/// Complete 64x64 FP32 tiles with 16-byte-aligned inputs; 256 convergent workgroup
/// work items; nonaliasing arrays.
pub unsafe fn clumsy_gemm_simt_frag4_64_f32(args: WideMatmulArgs<f32>) {
    clumsy_compute::with_workgroup_scratch!(|scratch: [u32; SHARED_WORDS]| {
        unsafe { clumsy_compute::nn::gemm::fragment::run(&args, scratch) };
    });
}
