//! NN kernel entrypoint for the reusable F32 direct worker.
#[cfg(clumsy_host)]
use super::TileWorker;
use crate::arguments::WideMatmulArgs;
use clumsy_compute::nn::gemm::direct::{
    AWORDS,
    BWORDS,
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    launch::LaunchContext,
    memory::Memory,
    nn::gemm::direct::Shape,
};

/// Host descriptor for direct-A F32 tiles with either dense B orientation.
#[cfg(clumsy_host)]
pub struct Worker<const BT: bool>;
#[cfg(clumsy_host)]
impl<const BT: bool> TileWorker for Worker<BT> {
    type Args = WideMatmulArgs<f32>;
    const KERNEL: clumsy_compute::TypedKernel<Self::Args> = if BT {
        clumsy_gemm_alu_direct_a_bt_f32::TYPED
    } else {
        clumsy_gemm_alu_direct_a_s1_f32::TYPED
    };
    const TILE: [u64; 3] = [Shape::M as u64, Shape::N as u64, Shape::K as u64];
    const WORKGROUP_SIZE: u64 = Shape::WORKGROUP_SIZE as u64;
    const SCRATCH_BYTES: usize = (AWORDS + BWORDS) * size_of::<u32>();

    fn admit(args: &Self::Args) -> Result<u64, clumsy_compute::launch::LaunchError> {
        use clumsy_compute::launch::LaunchError;
        if !Self::accepts_packet(args) {
            return Err(LaunchError::InvalidWork(
                "direct A staging requires aligned contiguous F32 tiles",
            ));
        }
        (args.m / Self::TILE[0])
            .checked_mul(args.n / Self::TILE[1])
            .and_then(|x| x.checked_mul(Self::WORKGROUP_SIZE))
            .ok_or(LaunchError::ArithmeticOverflow)
    }
}
#[cfg(clumsy_host)]
impl<const BT: bool> Worker<BT> {
    /// Packet-domain predicate used by host shortlisting before checked work
    /// arithmetic. Backend availability and device resources are separate.
    pub fn accepts_packet(args: &WideMatmulArgs<f32>) -> bool {
        args.batch_rank == 0
            && args.m != 0
            && args.n != 0
            && args.k != 0
            && args.m.is_multiple_of(Self::TILE[0])
            && args.n.is_multiple_of(Self::TILE[1])
            && args.k.is_multiple_of(Self::TILE[2])
            && args.lhs_strides == [args.k, 1]
            && args.rhs_strides == if BT { [1, args.k] } else { [args.n, 1] }
            && (args.lhs.as_ptr() as usize) & 15 == 0
            && (args.rhs.as_ptr() as usize) & 15 == 0
            && (args.output.as_ptr() as usize) & 15 == 0
    }
}

#[clumsy_compute::kernel(plan)]
fn plan<const BT: bool>(
    args: &WideMatmulArgs<f32>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let work = Worker::<BT>::admit(args)?;
    super::plan_simt(work, context)
}

#[inline(always)]
unsafe fn launch<const BT: bool>(args: WideMatmulArgs<f32>) {
    clumsy_compute::with_workgroup_scratch!(|b_stage: [u32; BWORDS], a_transpose: [f32; AWORDS]| {
        unsafe { clumsy_compute::nn::gemm::direct::run::<BT, _, _>(&args, b_stage, a_transpose) };
    });
}

#[clumsy_compute::kernel(launch=plan::<false>,shader_workgroup=[clumsy_compute::nn::gemm::direct::Shape::WORKGROUP_SIZE as u32,1,1])]
/// # Safety
/// Complete aligned row-major FP32 matrices satisfying the plan and convergent workgroup stages.
pub unsafe fn clumsy_gemm_alu_direct_a_s1_f32(args: WideMatmulArgs<f32>) {
    unsafe { launch::<false>(args) }
}

#[clumsy_compute::kernel(launch=plan::<true>,shader_workgroup=[clumsy_compute::nn::gemm::direct::Shape::WORKGROUP_SIZE as u32,1,1])]
/// # Safety
/// As for the row-major entry, but B must be physically contiguous N×K.
pub unsafe fn clumsy_gemm_alu_direct_a_bt_f32(args: WideMatmulArgs<f32>) {
    unsafe { launch::<true>(args) }
}
