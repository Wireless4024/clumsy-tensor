//! Thin real-transform launch and memory adapters for the shared spectral body.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
#[cfg(not(clumsy_spirv))]
use clumsy_compute::memory::LaunchShared;
#[cfg(clumsy_host)]
use clumsy_compute::spectral::WORKGROUP_SIZE;
use clumsy_compute::{
    memory::{
        Global,
        ReadWrite,
    },
    spectral::{
        self,
        Geometry,
        MAX_STAGES,
    },
};

/// Pointers include logical origins. Host geometry validates strides, frame
/// extents, source bounds, factors and nonaliasing before binding this packet.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct TransformArgs {
    pub source: Global<f32>,
    pub window: Global<f32>,
    pub twiddles: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub n_fft: u64,
    pub batches: u64,
    pub samples: u64,
    pub frames: u64,
    pub hop: u64,
    pub padding: u64,
    pub source_strides: [u64; 2],
    pub window_stride: u64,
    pub radices: [u32; MAX_STAGES],
    pub stages: u32,
    pub reflect: u32,
    pub windowed: u32,
}

#[clumsy_compute::kernel(plan)]
fn transform_work(args: &TransformArgs) -> Result<u64, LaunchError> {
    let n = usize::try_from(args.n_fft).map_err(|_| LaunchError::ArithmeticOverflow)?;
    let Some((radices, stages)) = spectral::factors(n) else {
        return Err(LaunchError::InvalidWork("unsupported real-transform length"));
    };
    if args.radices != radices || args.stages as usize != stages || args.hop == 0 {
        return Err(LaunchError::InvalidWork("invalid real-transform factors or hop"));
    }
    if args.reflect != 0 && args.padding >= args.samples {
        return Err(LaunchError::InvalidWork(
            "reflection padding must be shorter than the signal",
        ));
    }
    args.batches
        .checked_mul(args.frames)
        .and_then(|v| v.checked_mul(WORKGROUP_SIZE as u64))
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
fn admit_transform(args: &TransformArgs) -> Result<u64, LaunchError> {
    let work = transform_work(args)?;
    // Decoding bounds individual fields, and the provider bounds storage spans.
    // A broadcast signal can still put the last padded coordinate past u32.
    if work != 0 {
        (args.frames - 1)
            .checked_mul(args.hop)
            .and_then(|start| start.checked_add(args.n_fft - 1))
            .and_then(|last| u32::try_from(last).ok())
            .ok_or(LaunchError::ArithmeticOverflow)?;
    }
    Ok(work)
}

#[clumsy_compute::kernel(plan)]
pub fn transform_plan(args: &TransformArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let work = transform_work(args)?;
    let n = args.n_fft as usize;
    // Frames own disjoint outputs and workgroup-local scratch. Expose each frame
    // to the scheduler; the body's grid-stride loop handles device grid limits.
    let workgroups =
        (work / WORKGROUP_SIZE as u64).min(u64::from(context.gpu.max_grid(0, WORKGROUP_SIZE as u32))) as u32;
    LaunchPlan::fixed_workgroup(
        work,
        workgroups,
        WORKGROUP_SIZE as u32,
        LaunchShared::<f32>::first(4 * n).end(),
        context,
    )
}

#[clumsy_compute::kernel(launch=transform_plan, admit=admit_transform, shader_workgroup=[clumsy_compute::spectral::WORKGROUP_SIZE as u32,1,1])]
/// # Safety
/// The packet satisfies spectral::transform's shape, memory and participation
/// contract. Native dynamic shared memory contains at least 4*n_fft F32 values.
pub unsafe fn clumsy_rfft_stft_f32(args: TransformArgs) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = LaunchShared::<f32>::first(4 * args.n_fft as usize).view();
    #[cfg(clumsy_spirv)]
    clumsy_compute::shared_memory!(scratch: [f32; 4 * spectral::MAX_FFT_LEN]);
    #[cfg(clumsy_host)]
    let mut storage = crate::Aligned(core::mem::MaybeUninit::<[f32; 4 * spectral::MAX_FFT_LEN]>::uninit());
    #[cfg(clumsy_host)]
    let scratch = Global::new_mut(storage.0.as_mut_ptr().cast::<f32>());
    spectral::transform(
        args.source,
        args.window,
        args.twiddles,
        args.output,
        scratch,
        Geometry {
            n_fft: args.n_fft as usize,
            radices: args.radices,
            stages: args.stages as usize,
            batches: args.batches as usize,
            samples: args.samples as usize,
            frames: args.frames as usize,
            hop: args.hop as usize,
            padding: args.padding as usize,
            reflect: args.reflect != 0,
            windowed: args.windowed != 0,
            source_strides: args.source_strides.map(|v| v as usize),
            window_stride: args.window_stride as usize,
        },
    );
}

/// Read-only strided complex pairs, with dense magnitude or power output.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct PowerArgs {
    pub source: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub batches: u64,
    pub bins: u64,
    pub frames: u64,
    pub source_strides: [u64; 4],
    pub squared: u32,
}

#[clumsy_compute::kernel(plan)]
fn power_work(args: &PowerArgs) -> Result<u64, LaunchError> {
    if args.batches == 0 || args.bins == 0 || args.frames == 0 {
        return Ok(0);
    }
    args.batches
        .checked_mul(args.bins)
        .and_then(|v| v.checked_mul(args.frames))
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
pub fn power_plan(args: &PowerArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(power_work(args)?, 256, 4, context)
}

#[clumsy_compute::kernel(launch=power_plan, admit=power_work)]
/// # Safety
/// The packet satisfies spectral::power's checked extent, stride, origin and
/// disjoint-output contract; the input's final logical dimension is exactly two.
pub unsafe fn clumsy_complex_power_f32(args: PowerArgs) {
    spectral::power(
        args.source,
        args.output,
        args.batches as usize,
        args.bins as usize,
        args.frames as usize,
        args.source_strides.map(|v| v as usize),
        args.squared != 0,
    );
}
