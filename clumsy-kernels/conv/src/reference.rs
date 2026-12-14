//! Cross-correlation with an ordered direct path and cooperative Fast pointwise
//! contractions. Virtual padding skips absent taps, not numerical zero data.
use crate::arguments::{
    Conv1dArgs,
    Conv1dArgsView,
    ConvValue,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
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
pub fn admit<T>(args: &Conv1dArgs<T>) -> Result<u64, LaunchError> {
    if !crate::admission::valid_window([args.kernel_length], [args.stride], [args.dilation]) {
        return Err(LaunchError::InvalidWork(
            "Conv1D stride, dilation and kernel length must be positive",
        ));
    }
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0 && (args.output_length == 0 || args.output_channels == 0 || args.output_channels_per_group == 0) {
        return Err(LaunchError::InvalidWork(
            "nonempty Conv1D output needs positive output extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T: ConvValue>(args: &Conv1dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    admit(args)?;
    crate::pointwise::plan(&crate::pointwise::Lifted1d(args), context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`conv1d`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: ConvValue>(args: Conv1dArgs<T>) -> Result<(), LaunchError>
where
    Conv1dArgs<T>: clumsy_compute::Entry,
{
    crate::admission::dispatch(args, <Conv1dArgs<T> as clumsy_compute::Entry>::KERNEL, admit)
}

/// # Safety
/// Arguments satisfy PreparedConv1d's checked scalar/shape/stride contract and
/// fit usize. Source NCL and weight OIK are readable at their selected offsets;
/// output covers len = N*O*Lout exclusive writable elements, disjoint from inputs.
/// Nonempty output has positive O/Lout/O-per-group. The maximum padded coordinate
/// fits usize. All addressed offsets fit retained allocations. Y/Z launch axes
/// are one. Empty output touches nothing; an empty contraction writes +0 without
/// reading inputs. Padding taps are omitted even if their unused weights are NaN.
/// Native Fast launches use this entry's planner: its workgroup size selects matrix
/// or direct ownership and its shared allocation covers the selected worker.
#[inline(always)]
pub unsafe fn conv1d<T: ConvValue>(args: &impl Conv1dArgsView<T>) {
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
    #[cfg(not(clumsy_spirv))]
    if crate::pointwise::dispatch(&crate::pointwise::Lifted1d(args)) {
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
            let mut sum = T::zero();
            for tap in 0..args.kernel_length() as usize {
                let Some(at) = axis.source_of(position, tap, input_length) else {
                    continue;
                };
                for c in 0..channels {
                    let source = ss.offset([batch, group * channels + c, 0, at]);
                    let weight = ws.offset([channel, c, 0, tap]);
                    sum = T::accumulate(sum, args.source().get(source), args.weight().get(weight));
                }
            }
            T::finish(sum)
        },
    );
}
