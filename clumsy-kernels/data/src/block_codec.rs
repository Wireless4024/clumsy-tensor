//! Typed block codec packets/exports. All numerical work is in compute::encoding.
#[cfg(clumsy_host)]
use clumsy_compute::encoding::FP8_TRANSCODE_CHUNK;
use clumsy_compute::encoding::{
    BlockScaledF8E4M3FN,
    E5M2Source,
    Fp8BlockLayout,
    Fp8Header,
    ScaledF8E4M3FN,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::memory::{
    Global,
    Memory,
    MemoryValue,
    ReadWrite,
};
/// Codec registrations exported by this device image.
pub struct Codecs;
/// Known metadata travels in the launch packet. Unlike the encoder, this
/// also runs for empty storage and imports, which have no payload launch.
#[cfg(not(clumsy_spirv))]
pub mod init {
    use super::*;

    #[repr(C)]
    #[derive(clumsy_compute::KernelArg)]
    pub struct Fp8InitArgs {
        pub output: Global<u8, ReadWrite>,
        pub header: [u8; 16],
        pub grid_tail: [u8; 16],
        /// Zero for a tensor scale. For a grid, the byte offset just after
        /// the last code (at least 32, even for an empty grid).
        pub grid_payload_end: u64,
    }

    #[clumsy_compute::kernel(plan)]
    pub fn plan(_: &Fp8InitArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
        clumsy_compute::launch::LaunchPlan::linear(1, 1, 1, context)
    }

    /// # Safety
    /// One worker owns the aligned 16-byte header or both aligned halves
    /// of the grid header and the gap up to the aligned scale table.
    #[clumsy_compute::kernel(launch = plan)]
    pub unsafe fn clumsy_fp8_init(args: Fp8InitArgs) {
        args.output.store(args.header);
        if args.grid_payload_end != 0 {
            args.output.offset_elements(16).store(args.grid_tail);
            let mut i = args.grid_payload_end as usize;
            while i & 15 != 0 {
                args.output.set(i, 0);
                i += 1;
            }
        }
    }
}

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Fp8HeaderArgs {
    pub peak: Global<f32>,
    pub output: Global<u8, ReadWrite>,
    pub maximum: f32,
}

#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Fp8BlockEncodeArgs<X> {
    pub source: Global<X>,
    pub parameters: Global<clumsy_compute::encoding::Fp8BlockHeader>,
    pub output: Global<BlockScaledF8E4M3FN, ReadWrite>,
    pub scales: Global<f32, ReadWrite>,
    pub status: Global<u32, ReadWrite>,
    pub groups: u64,
}
/// A shader workgroup is one complete logical subgroup per scale cell.
#[clumsy_compute::kernel(plan)]
fn fp8_rows(rows: u64) -> Result<u64, clumsy_compute::launch::LaunchError> {
    rows.checked_mul(32)
        .ok_or(clumsy_compute::launch::LaunchError::InvalidWork(
            "FP8 row grid overflow",
        ))
}
#[clumsy_compute::kernel(plan)]
fn fp8_block_jobs<X>(args: &Fp8BlockEncodeArgs<X>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    fp8_rows(args.groups)
}
#[clumsy_compute::kernel(plan)]
pub fn fp8_block_encode_plan<X>(
    args: &Fp8BlockEncodeArgs<X>,
    layout: &Fp8BlockLayout,
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let mut decision = clumsy_compute::row::plan(args.groups, context)?;
    // The peak barrier is local to one cell, so blocks need not be resident
    // together. The subgroups can share both passes only with a block per cell.
    if layout.grid == clumsy_compute::encoding::Fp8Grid::Cell128
        && layout.rows >= 128
        && let clumsy_compute::launch::LaunchDecision::Run(plan) = &mut decision
        && args.groups <= u64::from(context.gpu.max_grid(0, plan.config.workgroup_size[0]))
    {
        plan.config.workgroup_count[0] = args.groups as u32;
    }
    Ok(decision)
}
pub trait Fp8BlockEncodeKernel: MemoryValue {
    const FP8_BLOCK_ENCODE: clumsy_compute::TypedKernel<Fp8BlockEncodeArgs<Self>, Fp8BlockLayout>;
}
macro_rules! fp8_block_encoders {($($name:ident=>$ty:ty),+)=>{paste::paste! {$(
    #[clumsy_compute::kernel(launch=fp8_block_encode_plan,work=Fp8BlockLayout,admit=fp8_block_jobs,shader_workgroup=[32,1,1])]
    /// # Safety
    /// The packet satisfies compute::encoding::encode_grid's complete contract.
    pub unsafe fn [<clumsy_fp8_block_encode_ $name>](args:Fp8BlockEncodeArgs<$ty>) {
        clumsy_compute::encoding::encode_grid(&args.source, &args.parameters, &args.output,
            &args.scales, &args.status, args.groups as usize);
    }
    impl Fp8BlockEncodeKernel for $ty {
        const FP8_BLOCK_ENCODE:clumsy_compute::TypedKernel<Fp8BlockEncodeArgs<Self>, Fp8BlockLayout>=[<clumsy_fp8_block_encode_ $name>]::TYPED;
    }
)+}};}
fp8_block_encoders!(f32=>f32,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16);
#[clumsy_compute::kernel(plan)]
pub fn fp8_header_plan(_: &Fp8HeaderArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(1, 1, 1, context)
}
#[clumsy_compute::kernel(plan)]
fn fp8_header_jobs(_: &Fp8HeaderArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(1)
}
#[clumsy_compute::kernel(launch=fp8_header_plan,admit=fp8_header_jobs)]
/// # Safety
/// Peak covers one initialized F32; output covers 16 disjoint writable bytes,
/// aligned to four bytes. Maximum is the format's positive finite FP8 limit.
pub unsafe fn clumsy_fp8_header(args: Fp8HeaderArgs) {
    let output = clumsy_compute::RawTensor::new(args.output.cast::<u32>(), clumsy_compute::Contiguous::new(4));
    unsafe {
        output.generate(
            #[inline(always)]
            |i| {
                if i == 0 {
                    Fp8Header::from_abs_max(args.peak.load::<f32>(), args.maximum)
                        .scale
                        .to_bits()
                        .to_le()
                } else {
                    0
                }
            },
        );
    }
}
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct E5M2PeakArgs {
    pub source: E5M2Source,
    pub output: Global<f32, ReadWrite>,
}
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct E5M2TranscodeArgs {
    pub source: E5M2Source,
    pub parameters: Global<Fp8Header>,
    pub output: Global<ScaledF8E4M3FN, ReadWrite>,
    pub status: Global<u32, ReadWrite>,
}
#[clumsy_compute::kernel(plan)]
pub fn e5m2_peak_plan(args: &E5M2PeakArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::row::plan(args.source.len.div_ceil(FP8_TRANSCODE_CHUNK as u64), context)
}
#[clumsy_compute::kernel(plan)]
pub fn e5m2_transcode_plan(
    args: &E5M2TranscodeArgs,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(args.source.len, 256, 4, context)
}
#[clumsy_compute::kernel(plan)]
fn e5m2_peak_jobs(args: &E5M2PeakArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    fp8_rows(args.source.len.div_ceil(FP8_TRANSCODE_CHUNK as u64))
}
#[clumsy_compute::kernel(plan)]
fn e5m2_transcode_jobs(args: &E5M2TranscodeArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(args.source.len)
}
#[clumsy_compute::kernel(launch=e5m2_peak_plan,admit=e5m2_peak_jobs,shader_workgroup=[32,1,1])]
/// # Safety
/// See compute::encoding::e5m2_absmax. All metadata fits the target address space.
pub unsafe fn clumsy_fp8_e5m2_peak(args: E5M2PeakArgs) {
    unsafe { clumsy_compute::encoding::e5m2_absmax(args.source, &args.output) }
}
#[clumsy_compute::kernel(launch=e5m2_transcode_plan,admit=e5m2_transcode_jobs)]
/// # Safety
/// See compute::encoding::e5m2_to_e4, including initialized validation status.
pub unsafe fn clumsy_fp8_e5m2_to_e4(args: E5M2TranscodeArgs) {
    unsafe { clumsy_compute::encoding::e5m2_to_e4(args.source, &args.parameters, &args.output, &args.status) }
}
clumsy_compute::register_block_codecs!(Fp8, Codecs);
