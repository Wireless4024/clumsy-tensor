//! Per-output gather, kernel height/width then input channel in increasing order.
use crate::arguments::{
    ConvTranspose2dArgs,
    ConvTranspose2dArgsView,
    ConvValue,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Contiguous,
    RawTensor,
    element::{
        Dense4,
        Strides4,
        window::Axis,
    },
    launch::LaunchError,
    memory::Memory,
};

/// Validate scalar metadata and return the logical work count.
pub fn admit<T>(args: &ConvTranspose2dArgs<T>) -> Result<u64, LaunchError> {
    if !crate::admission::valid_window(args.kernel_size, args.stride, args.dilation) {
        return Err(LaunchError::InvalidWork(
            "transpose strides, dilations and kernels must be positive",
        ));
    }
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0
        && (args.output_size.contains(&0) || args.output_channels == 0 || args.output_channels_per_group == 0)
    {
        return Err(LaunchError::InvalidWork(
            "nonempty transpose needs positive output extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &ConvTranspose2dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit(args)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: ConvValue>(args: ConvTranspose2dArgs<T>) -> Result<(), LaunchError>
where
    ConvTranspose2dArgs<T>: clumsy_compute::Entry,
{
    crate::admission::dispatch(args, <ConvTranspose2dArgs<T> as clumsy_compute::Entry>::KERNEL, admit)
}

/// # Safety
/// PreparedConvTranspose2d's scalar/shape/stride invariants hold and fit usize.
/// Source NCHW and weight IOHW cover selected addresses; output is exclusive,
/// disjoint and writable for len=N*O*Hout*Wout. Nonempty output extents and strides
/// are positive. Each output+padding and tap*dilation fits usize. Accessed offsets
/// fit live allocations; GPU Y/Z axes are one. All accessed GPU addresses have
/// T's scalar alignment; CPU supports unaligned values through Memory. Retain
/// allocations/native owners through completion and access guards through
/// submission. Empty work accesses no pointer.
#[inline(always)]
pub unsafe fn map<T: ConvValue>(args: &impl ConvTranspose2dArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let out = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let ci = args.input_channels_per_group() as usize;
    let input = args.input_size();
    if ci == 0 || input.contains(&0) {
        out.fill(T::finish(T::zero()));
        return;
    }
    let size = args.output_size();
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let ws = Strides4::new(args.weight_strides().map(|s| s as usize));
    let dense = Dense4::new_unchecked([args.output_channels() as usize, size[0] as usize, size[1] as usize]);
    let per_group = core::num::NonZeroUsize::new_unchecked(args.output_channels_per_group() as usize).get();
    let stride = args.stride();
    let kernel = args.kernel_size();
    let dilation = args.dilation();
    let pad = args.padding_before();
    let axes = core::array::from_fn::<_, 2, _>(|a| {
        Axis::new_unchecked(stride[a] as usize, dilation[a] as usize, pad[a] as usize)
    });
    out.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, y, x] = dense.unravel(index);
            let group = channel / per_group;
            let local = channel % per_group;
            let mut sum = T::zero();
            for ky in 0..kernel[0] as usize {
                let Some(iy) = axes[0].output_of(y, ky, input[0] as usize) else {
                    continue;
                };
                for kx in 0..kernel[1] as usize {
                    let Some(ix) = axes[1].output_of(x, kx, input[1] as usize) else {
                        continue;
                    };
                    for c in 0..ci {
                        let ic = group * ci + c;
                        let source = ss.offset([batch, ic, iy, ix]);
                        let weight = ws.offset([ic, local, ky, kx]);
                        sum = T::accumulate(sum, args.source().get(source), args.weight().get(weight));
                    }
                }
            }
            T::finish(sum)
        },
    );
}
