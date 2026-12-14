//! Typed block codec packets/exports. All numerical work is in compute::encoding.
#[cfg(clumsy_host)]
use clumsy_compute::encoding::FP8_TRANSCODE_CHUNK;
use clumsy_compute::encoding::{
    BlockScaledF8E4M3FN,
    E5M2Source,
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
#[clumsy_compute::kernel(plan)]
pub fn fp8_block_encode_plan<X>(
    args: &Fp8BlockEncodeArgs<X>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::row::plan(args.groups, context)
}
pub trait Fp8BlockEncodeKernel: MemoryValue {
    const FP8_BLOCK_ENCODE: clumsy_compute::TypedKernel<Fp8BlockEncodeArgs<Self>>;
}
macro_rules! fp8_block_encoders {($($name:ident=>$ty:ty),+)=>{paste::paste! {$(
    #[clumsy_compute::kernel(launch=fp8_block_encode_plan,shader_workgroup=[32,1,1])]
    /// # Safety
    /// The packet satisfies compute::encoding::encode_grid's complete contract.
    pub unsafe fn [<clumsy_fp8_block_encode_ $name>](args:Fp8BlockEncodeArgs<$ty>) {
        clumsy_compute::encoding::encode_grid(&args.source, &args.parameters, &args.output,
            &args.scales, &args.status, args.groups as usize);
    }
    impl Fp8BlockEncodeKernel for $ty {
        const FP8_BLOCK_ENCODE:clumsy_compute::TypedKernel<Fp8BlockEncodeArgs<Self>>=[<clumsy_fp8_block_encode_ $name>]::TYPED;
    }
)+}};}
fp8_block_encoders!(f32=>f32,f16=>clumsy_compute::F16,bf16=>clumsy_compute::BF16);
#[clumsy_compute::kernel(plan)]
pub fn fp8_header_plan(_: &Fp8HeaderArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(1, 1, 1, context)
}
#[clumsy_compute::kernel(launch=fp8_header_plan)]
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
#[clumsy_compute::kernel(launch=e5m2_peak_plan,shader_workgroup=[32,1,1])]
/// # Safety
/// See compute::encoding::e5m2_absmax. All metadata fits the target address space.
pub unsafe fn clumsy_fp8_e5m2_peak(args: E5M2PeakArgs) {
    unsafe { clumsy_compute::encoding::e5m2_absmax(args.source, &args.output) }
}
#[clumsy_compute::kernel(launch=e5m2_transcode_plan)]
/// # Safety
/// See compute::encoding::e5m2_to_e4, including initialized validation status.
pub unsafe fn clumsy_fp8_e5m2_to_e4(args: E5M2TranscodeArgs) {
    unsafe { clumsy_compute::encoding::e5m2_to_e4(args.source, &args.parameters, &args.output, &args.status) }
}
clumsy_compute::register_block_codecs!(Fp8, Codecs);
