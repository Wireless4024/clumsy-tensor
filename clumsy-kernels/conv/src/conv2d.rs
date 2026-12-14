//! NCHW cross-correlation. The direct path visits height, width, then channel in
//! increasing order. Fast pointwise layouts may use cooperative contractions.
use crate::arguments::{
    Conv2dArgs,
    Conv2dArgsView,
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
pub fn admit<T>(args: &Conv2dArgs<T>) -> Result<u64, LaunchError> {
    if !crate::admission::valid_window(args.kernel_size, args.stride, args.dilation) {
        return Err(LaunchError::InvalidWork(
            "Conv2D strides, dilations and kernel dimensions must be positive",
        ));
    }
    if args.len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    if args.len != 0
        && (args.output_size.contains(&0) || args.output_channels == 0 || args.output_channels_per_group == 0)
    {
        return Err(LaunchError::InvalidWork(
            "nonempty Conv2D output needs positive output extents",
        ));
    }
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T: ConvValue>(args: &Conv2dArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    admit(args)?;
    crate::pointwise::plan(args, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn dispatch_checked<T: ConvValue>(args: Conv2dArgs<T>) -> Result<(), LaunchError>
where
    Conv2dArgs<T>: clumsy_compute::Entry,
{
    crate::admission::dispatch(args, <Conv2dArgs<T> as clumsy_compute::Entry>::KERNEL, admit)
}

/// # Safety
/// Arguments satisfy PreparedConv2d's checked shape/scalar/stride contract and
/// fit usize. Source NCHW and weight OIHW cover their selected addresses; output
/// covers len=N*O*Hout*Wout writable disjoint elements. Nonempty output has positive
/// O/Hout/Wout/O-per-group. Maximum padded coordinates and addressed offsets fit
/// usize and their retained allocations. GPU Y/Z launch axes are one. Empty work
/// touches no pointer; empty contractions write +0 without reading either input.
/// Structural padding omits taps, including unused weights with nonfinite values.
/// Native Fast launches use this entry's planner: its workgroup size selects matrix
/// or direct ownership and its shared allocation covers the selected worker.
#[inline(always)]
pub unsafe fn map<T: ConvValue>(args: &impl Conv2dArgsView<T>) {
    if args.len() == 0 {
        return;
    }
    let output = RawTensor::new(args.output(), Contiguous::new(args.len() as usize));
    let channels = args.input_channels_per_group() as usize;
    let input = args.input_size();
    if channels == 0 || input.contains(&0) {
        output.fill(T::finish(T::zero()));
        return;
    }
    #[cfg(not(clumsy_spirv))]
    if crate::pointwise::dispatch(args) {
        return;
    }
    let size = args.output_size();
    let dense = Dense4::new_unchecked([args.output_channels() as usize, size[0] as usize, size[1] as usize]);
    let per_group = core::num::NonZeroUsize::new_unchecked(args.output_channels_per_group() as usize).get();
    let source_strides = args.source_strides().map(|s| s as usize);
    let weight_strides = args.weight_strides().map(|s| s as usize);
    let ss = Strides4::new(source_strides);
    let ws = Strides4::new(weight_strides);
    let kernel = args.kernel_size();
    let stride = args.stride();
    let dilation = args.dilation();
    let padding = args.padding_before();
    let axes = core::array::from_fn::<_, 2, _>(|a| {
        Axis::new_unchecked(stride[a] as usize, dilation[a] as usize, padding[a] as usize)
    });
    output.generate(
        #[inline(always)]
        |index| {
            let [batch, channel, y, x] = dense.unravel(index);
            let group = channel / per_group;
            let mut sum = T::zero();
            for ky in 0..kernel[0] as usize {
                let Some(iy) = axes[0].source_of(y, ky, input[0] as usize) else {
                    continue;
                };
                for kx in 0..kernel[1] as usize {
                    let Some(ix) = axes[1].source_of(x, kx, input[1] as usize) else {
                        continue;
                    };
                    let mut source = ss.offset([batch, group * channels, iy, ix]);
                    let mut weight = ws.offset([channel, 0, ky, kx]);
                    for _ in 0..channels {
                        sum = T::accumulate(sum, args.source().get(source), args.weight().get(weight));
                        // No pointer is formed by the unused final advance.
                        source = source.wrapping_add(source_strides[1]);
                        weight = weight.wrapping_add(weight_strides[1]);
                    }
                }
            }
            T::finish(sum)
        },
    );
}
