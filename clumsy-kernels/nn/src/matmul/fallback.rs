//! Launch plan and ABI for shared F32 FMA GEMM.
use crate::arguments::WideMatmulArgs;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::nn::gemm::fallback::SHARED_WORDS;
#[cfg(clumsy_host)]
const BM: usize = 64;
#[cfg(clumsy_host)]
const TILE_N: usize = 64;
#[cfg(clumsy_host)]
const SUBGROUP_SIZE: usize = 32;

#[clumsy_compute::kernel(plan)]
pub fn eligible(args: &WideMatmulArgs<f32>) -> bool {
    args.m > 0
        && args.n >= SUBGROUP_SIZE as u64
        && args.k >= 32
        && args.lhs_strides == [args.k, 1]
        && (args.rhs_strides == [args.n, 1] || args.rhs_strides == [1, args.k])
        // Batched admission covers the row-major product; the existing
        // nonbatched tuner retains its transposed-B heuristic.
        && (args.batch_rank == 0 || args.rhs_strides == [args.n, 1])
        && args.m <= isize::MAX as u64
        && args.n <= isize::MAX as u64
        && args.k <= isize::MAX as u64
}
#[clumsy_compute::kernel(plan)]
pub fn shared64_plan(
    args: &WideMatmulArgs<f32>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
    };
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if !eligible(args) {
        return Err(LaunchError::InvalidWork(
            "shared64 GEMM requires row-major A and dense B",
        ));
    }
    let matrix_len = args.m.checked_mul(args.n).ok_or(LaunchError::ArithmeticOverflow)?;
    if !args.len.is_multiple_of(matrix_len) || (args.batch_rank == 0 && args.len != matrix_len) {
        return Err(LaunchError::InvalidWork(
            "shared64 GEMM requires complete output matrices",
        ));
    }
    let batches = args.len / matrix_len;
    let tiles = args
        .m
        .div_ceil(BM as u64)
        .checked_mul(args.n.div_ceil(TILE_N as u64))
        .and_then(|tiles| tiles.checked_mul(batches))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let work = tiles.checked_mul(256).ok_or(LaunchError::ArithmeticOverflow)?;
    super::plan_simt(work, context)
}

#[clumsy_compute::kernel(launch=shared64_plan,shader_workgroup=[256,1,1])]
/// # Safety
/// The packet satisfies the shared worker's dense matrix, batch metadata,
/// contiguous output and nonaliasing contracts, with matching workgroup barriers.
pub unsafe fn clumsy_gemm_alu_shared64_fma_f32(args: WideMatmulArgs<f32>) {
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; SHARED_WORDS]| {
        unsafe { clumsy_compute::nn::gemm::fallback::shared_map(&args, scratch) };
    });
}
