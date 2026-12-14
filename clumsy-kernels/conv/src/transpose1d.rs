//! Direct transposed cross-correlation: gather contributors for each output,
//! visiting taps then input channels. No zero-insertion array or scatter atomics.
use crate::arguments::{
    ConvTranspose1dArgs,
    ConvTranspose1dArgsView,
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
pub fn admit<T>(args: &ConvTranspose1dArgs<T>) -> Result<u64, LaunchError> {
    if !crate::admission::valid_window([args.kernel_length], [args.stride], [args.dilation]) {
        return Err(LaunchError::InvalidWork(
            "ConvTranspose1D stride, dilation and kernel length must be positive",
        ));
    }
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0 && (args.output_length == 0 || args.output_channels == 0 || args.output_channels_per_group == 0) {
        return Err(LaunchError::InvalidWork(
            "nonempty ConvTranspose1D output needs positive output extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &ConvTranspose1dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit(args)?, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: ConvValue>(args: ConvTranspose1dArgs<T>) -> Result<(), LaunchError>
where
    ConvTranspose1dArgs<T>: clumsy_compute::Entry,
{
    crate::admission::dispatch(args, <ConvTranspose1dArgs<T> as clumsy_compute::Entry>::KERNEL, admit)
}

/// # Safety
/// Arguments satisfy PreparedConvTranspose1d's checked shape/scalar/stride
/// contract and fit usize. Source NCL and weight IOK cover selected addresses;
/// output covers len=N*O*Lout exclusive writable elements, disjoint from inputs.
/// Nonempty output has positive O/Lout/O-per-group and stride. The maximum
/// output+padding_left and tap*dilation fit usize. All addressed offsets fit
/// retained allocations; GPU Y/Z launch axes are one. Empty output touches no
/// pointer; an empty contraction writes positive zero without reading inputs.
#[inline(always)]
pub unsafe fn map<T: ConvValue>(args: &impl ConvTranspose1dArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let channels = args.input_channels_per_group() as usize;
    let input_length = args.input_length() as usize;
    if channels == 0 || input_length == 0 {
        output.fill(T::finish(T::zero()));
        return;
    }
    let dense = Dense4::new_unchecked([args.output_channels() as usize, 1, args.output_length() as usize]);
    let per_group = core::num::NonZeroUsize::new_unchecked(args.output_channels_per_group() as usize).get();
    let [sn, sc, sx] = args.source_strides().map(|s| s as usize);
    let [wn, wc, wx] = args.weight_strides().map(|s| s as usize);
    let ss = Strides4::new([sn, sc, 0, sx]);
    let ws = Strides4::new([wn, wc, 0, wx]);
    let axis = Axis::new_unchecked(
        args.stride() as usize,
        args.dilation() as usize,
        args.padding_left() as usize,
    );
    output.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, _, position] = dense.unravel(index);
            let group = channel / per_group;
            let local = channel % per_group;
            let mut sum = T::zero();
            for tap in 0..args.kernel_length() as usize {
                let Some(at) = axis.output_of(position, tap, input_length) else {
                    continue;
                };
                for c in 0..channels {
                    let input_channel = group * channels + c;
                    let source = ss.offset([batch, input_channel, 0, at]);
                    let weight = ws.offset([input_channel, local, 0, tap]);
                    sum = T::accumulate(sum, args.source().get(source), args.weight().get(weight));
                }
            }
            T::finish(sum)
        },
    );
}
