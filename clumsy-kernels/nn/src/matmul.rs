//! One output cell per job, with a serial dot product and no shared scratch.
#[cfg(clumsy_host)]
use crate::arguments::WideMatmulArgs;
use clumsy_compute::{
    FloatConstants,
    FusedMulAdd,
    memory::MemoryValue,
};
use core::ops::{
    Add,
    Mul,
};

/// Host-only tuning for custom ALU and MMA entries. Cooperative tiled entries
/// fix their workgroup dimensions and shared-memory layout. The reference
/// route can choose a smaller workgroup independently of the count override.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GemmLaunch {
    /// Zero selects automatic scheduling. A positive count requests exactly
    /// this many workgroups along X, subject to launch validation.
    pub workgroup_count: u32,
}

/// A fixed-tile entry and its device-independent packet admission.
/// Admission reads metadata and addresses only, returning the checked linear
/// work count used by the entry's plan. Device resources are checked separately.
pub trait TileWorker {
    type Args;
    const KERNEL: clumsy_compute::TypedKernel<Self::Args>;
    /// Full tile extents in M, N and K order, from the compute worker's shape.
    const TILE: [u64; 3];
    /// Logical participants per workgroup, independent of native subgroup width.
    const WORKGROUP_SIZE: u64;
    /// Bytes in the worker's backing arrays, including its explicit padding.
    /// Loaded function resources remain authoritative for compiled allocation.
    const SCRATCH_BYTES: usize;

    fn admit(args: &Self::Args) -> Result<u64, clumsy_compute::launch::LaunchError>;

    /// Reject unsupported packets before invoking the CPU entry.
    ///
    /// # Safety
    /// If admission succeeds, the arguments must satisfy the entry's remaining
    /// CPU contract, including allocation extents, lifetimes, initialization and
    /// aliasing. Admission does not validate pointees or make device addresses
    /// accessible to the CPU. A rejected packet is never dereferenced.
    #[cfg(clumsy_host)]
    unsafe fn dispatch_checked(args: Self::Args) -> Result<(), clumsy_compute::launch::LaunchError> {
        Self::admit(&args)?;
        unsafe { Self::KERNEL.dispatch(args) };
        Ok(())
    }
}

/// Host-only launch policy; external layout pointers are never dereferenced.
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(
    args: &WideMatmulArgs<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(args.len, 256, 4, context)
}

/// Specialized FP32 tiles own 256 logical work items, independent of native subgroup width.
#[clumsy_compute::kernel(plan)]
pub(crate) fn plan_simt(
    work: u64,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
        LaunchPlan,
    };
    let decision = LaunchPlan::linear(work, 256, 8, context)?;
    if let LaunchDecision::Run(plan) = &decision
        && plan.config.workgroup_size != [256, 1, 1]
    {
        return Err(LaunchError::InvalidGeometry(
            "specialized FP32 GEMM requires 256 work items",
        ));
    }
    Ok(decision)
}

/// # Safety
/// The prepared NN arguments satisfy the generic dense reference contract.
#[inline(always)]
pub unsafe fn map<T: FloatConstants + FusedMulAdd + MemoryValue + Add<Output = T> + Mul<Output = T>>(
    args: &impl clumsy_compute::nn::gemm::Dense<T, Dim = u64>,
) {
    unsafe {
        clumsy_compute::nn::gemm::reference::map(args);
    }
}
// Concrete kernel exports and launch plans. Full GEMM bodies live in compute.
pub mod alu;
pub mod bias;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub mod cooperative;
#[cfg(feature = "bigdecimal")]
pub mod decimal;
pub mod direct;
pub mod fallback;
pub mod fragment;
pub mod fused;
pub mod overlap;
pub mod splitk;

pub mod mma;
mod selection;
pub use selection::{
    MatmulChoice,
    NativeMma,
    select,
    select_available,
    select_with_mode,
};
