//! Dense logical adjoints of ordinary and transposed convolutions. One worker
//! owns one input/weight gradient; no scatter, atomics or im2col workspace.
#[cfg(not(clumsy_spirv))]
mod weight_tile;

use crate::arguments::ConvValue;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    Contiguous,
    RawTensor,
    element::{
        Dense4,
        Strides4,
        window::Axis,
    },
    launch::LaunchError,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};

/// NCHW geometry; a 1D operation has singleton height and a zero height stride.
/// Weights are OIHW for ordinary convolution and IOHW for transposed convolution.
/// The output is a dense input or weight gradient, selected by the entry name.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct ConvBackwardArgs<T, G = T, O = T> {
    pub source: Global<T>,
    pub weight: Global<T>,
    pub gradient: Global<G>,
    pub output: Global<O, ReadWrite>,
    pub len: u64,
    pub batch: u64,
    pub input_channels: u64,
    pub output_channels: u64,
    pub groups: u64,
    pub input_size: [u64; 2],
    pub output_size: [u64; 2],
    pub kernel_size: [u64; 2],
    pub stride: [u64; 2],
    pub dilation: [u64; 2],
    pub padding_before: [u64; 2],
    pub source_strides: [u64; 4],
    pub weight_strides: [u64; 4],
    pub gradient_strides: [u64; 4],
    pub transposed: u32,
    /// Initialized ABI padding.
    pub reserved: u32,
}
/// Select the input-gradient entry for a convolution packet.
pub struct Input;
/// Select the weight-gradient entry for a convolution packet.
pub struct Weight;
fn checked<T, G, O>(args: &ConvBackwardArgs<T, G, O>, input: bool) -> Result<(), LaunchError> {
    if args.groups == 0
        || args.transposed > 1
        || !crate::admission::valid_window(args.kernel_size, args.stride, args.dilation)
    {
        return Err(LaunchError::InvalidWork("invalid convolution adjoint configuration"));
    }
    if !args.input_channels.is_multiple_of(args.groups) || !args.output_channels.is_multiple_of(args.groups) {
        return Err(LaunchError::InvalidWork(
            "convolution adjoint channels do not divide into groups",
        ));
    }
    let dims = if input {
        [args.batch, args.input_channels, args.input_size[0], args.input_size[1]]
    } else if args.transposed == 0 {
        [
            args.output_channels,
            args.input_channels / args.groups,
            args.kernel_size[0],
            args.kernel_size[1],
        ]
    } else {
        [
            args.input_channels,
            args.output_channels / args.groups,
            args.kernel_size[0],
            args.kernel_size[1],
        ]
    };
    let len = if dims.contains(&0) {
        0
    } else {
        dims.into_iter()
            .try_fold(1u64, |n, d| n.checked_mul(d))
            .ok_or(LaunchError::ArithmeticOverflow)?
    };
    if args.len != len {
        return Err(LaunchError::InvalidWork(
            "convolution adjoint destination extent mismatch",
        ));
    }
    if args.len > (isize::MAX as usize / size_of::<O>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    Ok(())
}
/// Validate scalar metadata and return the logical work count.
pub fn input_admit<T, G, O>(args: &ConvBackwardArgs<T, G, O>) -> Result<u64, LaunchError> {
    checked(args, true)?;
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn input_plan<T, G, O>(args: &ConvBackwardArgs<T, G, O>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(input_admit(args)?, context)
}
/// Validate scalar metadata and return the logical work count.
pub fn weight_admit<T, G, O>(args: &ConvBackwardArgs<T, G, O>) -> Result<u64, LaunchError> {
    checked(args, false)?;
    Ok(args.len)
}
#[clumsy_compute::kernel(plan)]
pub fn weight_plan<T: ConvValue + clumsy_compute::Scalar, G, O>(
    args: &ConvBackwardArgs<T, G, O>,
    _: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    let len = weight_admit(args)?;
    if !weight_tile::eligible(args) {
        return LaunchPlan::elementwise(len, context);
    }
    let width = weight_tile::WORK_ITEMS as u32;
    let tiles = len / u64::from(width);
    let groups = tiles.min(u64::from(context.gpu.max_grid(0, width))) as u32;
    let bytes = weight_tile::SHARED * size_of::<T::Accumulator>();
    LaunchPlan::fixed_workgroup(len, groups, width, bytes, context)
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn input_dispatch_checked<T: ConvValue, G, O>(args: ConvBackwardArgs<T, G, O>) -> Result<(), LaunchError>
where
    ConvBackwardArgs<T, G, O>: clumsy_compute::Entry<Input>,
{
    crate::admission::dispatch(
        args,
        <ConvBackwardArgs<T, G, O> as clumsy_compute::Entry<Input>>::KERNEL,
        input_admit,
    )
}

/// Validate metadata before invoking the CPU entry; empty work is skipped.
/// # Safety
/// For admitted nonempty work, the complete shape, address and lifetime
/// contract of [`map`] still holds. Admission does not validate pointers.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub unsafe fn weight_dispatch_checked<T: ConvValue, G, O>(args: ConvBackwardArgs<T, G, O>) -> Result<(), LaunchError>
where
    ConvBackwardArgs<T, G, O>: clumsy_compute::Entry<Weight>,
{
    crate::admission::dispatch(
        args,
        <ConvBackwardArgs<T, G, O> as clumsy_compute::Entry<Weight>>::KERNEL,
        weight_admit,
    )
}

/// # Safety
/// The corresponding forward PreparedConv or PreparedConvTranspose validated
/// shapes/groups, padding, maximum coordinate products/sums and original spans;
/// this packet is its normalized geometry, with exact cotangent shape. Scalars
/// and addressed offsets fit usize and retained allocations. Source/weight/grad
/// cover their described strided regions; output covers the chosen dense gradient
/// and is exclusive/disjoint from all inputs. GPU pointers are scalar aligned.
/// Retain allocations/native owners through completion and access guards through
/// submission. GPU Y/Z axes are one. Empty gradient domains touch no pointer;
/// nonempty gradients with no contributing forward terms initialize positive zero.
/// Native weight launches must use `weight_plan`'s workgroup and shared storage.
#[inline(always)]
pub unsafe fn map<T, G, O, const INPUT: bool>(args: &impl ConvBackwardArgsView<T, G, O>)
where
    T: ConvValue + clumsy_compute::Scalar + CastImpl<T::Accumulator>,
    G: clumsy_compute::memory::MemoryValue + CastImpl<T::Accumulator>,
    O: clumsy_compute::memory::MemoryValue,
    T::Accumulator: ConvValue<Accumulator = T::Accumulator> + CastImpl<O>,
{
    if args.len() == 0 {
        return;
    }
    if args.batch() == 0
        || args.input_channels() == 0
        || args.output_channels() == 0
        || args.input_size().contains(&0)
        || args.output_size().contains(&0)
    {
        RawTensor::new(args.output(), Contiguous::new(args.len() as usize)).fill(T::zero().conv::<O>());
        return;
    }
    #[cfg(not(clumsy_spirv))]
    if !INPUT
        && weight_tile::eligible(args)
        && (cfg!(clumsy_host) || clumsy_compute::execution::workgroup_size_x() == weight_tile::WORK_ITEMS as u32)
    {
        weight_tile::map(args);
        return;
    }
    if args.transposed() == 0 {
        traverse::<T, G, O, INPUT, false>(args);
    } else {
        traverse::<T, G, O, INPUT, true>(args);
    }
}
#[inline(always)]
unsafe fn traverse<T, G, O, const INPUT: bool, const TRANSPOSED: bool>(args: &impl ConvBackwardArgsView<T, G, O>)
where
    T: ConvValue + CastImpl<T::Accumulator>,
    G: clumsy_compute::memory::MemoryValue + CastImpl<T::Accumulator>,
    O: clumsy_compute::memory::MemoryValue,
    T::Accumulator: ConvValue<Accumulator = T::Accumulator> + CastImpl<O>,
{
    let n = args.batch() as usize;
    let ci = args.input_channels() as usize;
    let co = args.output_channels() as usize;
    let groups = core::num::NonZeroUsize::new_unchecked(args.groups() as usize).get();
    let ic = core::num::NonZeroUsize::new_unchecked(ci / groups).get();
    let oc = core::num::NonZeroUsize::new_unchecked(co / groups).get();
    let input = args.input_size().map(|n| n as usize);
    let output = args.output_size().map(|n| n as usize);
    let kernel = args.kernel_size().map(|n| n as usize);
    let dense = if INPUT {
        Dense4::new_unchecked([ci, input[0], input[1]])
    } else {
        Dense4::new_unchecked([if TRANSPOSED { oc } else { ic }, kernel[0], kernel[1]])
    };
    let stride = args.stride().map(|n| n as usize);
    let dilation = args.dilation().map(|n| n as usize);
    let padding = args.padding_before().map(|n| n as usize);
    let axes = core::array::from_fn::<_, 2, _>(|a| Axis::new_unchecked(stride[a], dilation[a], padding[a]));
    let ss = Strides4::new(args.source_strides().map(|s| s as usize));
    let ws = Strides4::new(args.weight_strides().map(|s| s as usize));
    let gs = Strides4::new(args.gradient_strides().map(|s| s as usize));
    RawTensor::new(args.output(), Contiguous::new(args.len() as usize)).generate(
        #[inline(always)]
        |index| {
            let mut sum = T::zero();
            if INPUT {
                let [batch, channel, y, x] = dense.unravel(index);
                let group = channel / ic;
                let local = channel % ic;
                for ky in 0..kernel[0] {
                    let gy = if TRANSPOSED {
                        axes[0].source_of(y, ky, output[0])
                    } else {
                        axes[0].output_of(y, ky, output[0])
                    };
                    let Some(gy) = gy else {
                        continue;
                    };
                    for kx in 0..kernel[1] {
                        let gx = if TRANSPOSED {
                            axes[1].source_of(x, kx, output[1])
                        } else {
                            axes[1].output_of(x, kx, output[1])
                        };
                        let Some(gx) = gx else {
                            continue;
                        };
                        for out in 0..oc {
                            let output_channel = group * oc + out;
                            let weight = if TRANSPOSED {
                                ws.offset([channel, out, ky, kx])
                            } else {
                                ws.offset([output_channel, local, ky, kx])
                            };
                            let grad = gs.offset([batch, output_channel, gy, gx]);
                            sum = T::Accumulator::accumulate(
                                sum,
                                args.gradient().get(grad).conv(),
                                args.weight().get(weight).conv(),
                            );
                        }
                    }
                }
            } else {
                let [channel, local, ky, kx] = dense.unravel(index);
                let (input_channel, output_channel) = if TRANSPOSED {
                    (channel, (channel / ic) * oc + local)
                } else {
                    ((channel / oc) * ic + local, channel)
                };
                let extent = if TRANSPOSED { input } else { output };
                for batch in 0..n {
                    for y in 0..extent[0] {
                        let other = if TRANSPOSED {
                            axes[0].source_of(y, ky, output[0])
                        } else {
                            axes[0].source_of(y, ky, input[0])
                        };
                        let Some(other_y) = other else {
                            continue;
                        };
                        for x in 0..extent[1] {
                            let other = if TRANSPOSED {
                                axes[1].source_of(x, kx, output[1])
                            } else {
                                axes[1].source_of(x, kx, input[1])
                            };
                            let Some(other_x) = other else {
                                continue;
                            };
                            let (iy, ix, gy, gx) = if TRANSPOSED {
                                (y, x, other_y, other_x)
                            } else {
                                (other_y, other_x, y, x)
                            };
                            let source = ss.offset([batch, input_channel, iy, ix]);
                            let grad = gs.offset([batch, output_channel, gy, gx]);
                            sum = T::Accumulator::accumulate(
                                sum,
                                args.source().get(source).conv(),
                                args.gradient().get(grad).conv(),
                            );
                        }
                    }
                }
            }
            sum.conv::<O>()
        },
    );
}
macro_rules! exports {($($(#[$cfg:meta])? $name:ident=>($ty:ty,$grad:ty,$out:ty)),+) => {paste::paste! {$(
    $(#[$cfg])?
    #[clumsy_compute::kernel(launch=input_plan, admit=input_admit, entry = Input)]
    /// # Safety
    /// backward::map's input-gradient shape, coordinate, address and lifetime contract.
    pub unsafe fn [<clumsy_conv_input_backward_ $name>](args:ConvBackwardArgs<$ty,$grad,$out>) {map::<$ty,$grad,$out,true>(&args);}
    $(#[$cfg])?
    #[clumsy_compute::kernel(launch=weight_plan, admit=weight_admit, entry = Weight)]
    /// # Safety
    /// backward::map's weight-gradient shape, coordinate, address and lifetime contract.
    pub unsafe fn [<clumsy_conv_weight_backward_ $name>](args:ConvBackwardArgs<$ty,$grad,$out>) {map::<$ty,$grad,$out,false>(&args);}

)+
    #[cfg(test)]
    pub(crate) fn capabilities(rows: &mut std::vec::Vec<crate::capabilities::Row>) {
        $(
        rows.push(crate::capabilities::entry([<clumsy_conv_input_backward_ $name>]::TYPED));
        rows.push(crate::capabilities::entry([<clumsy_conv_weight_backward_ $name>]::TYPED));
        )+
    }
}};}
exports!(f32=>(f32,f32,f32),f64=>(f64,f64,f64),
    #[cfg(clumsy_host)] decimal128=>(clumsy_compute::BigDecimal<3>,clumsy_compute::BigDecimal<3>,clumsy_compute::BigDecimal<3>),
    #[cfg(clumsy_host)] decimal512=>(clumsy_compute::BigDecimal<15>,clumsy_compute::BigDecimal<15>,clumsy_compute::BigDecimal<15>),
    f16_f32=>(clumsy_compute::F16,f32,f32),
    bf16=>(clumsy_compute::BF16,clumsy_compute::BF16,clumsy_compute::BF16),
    bf16_f32=>(clumsy_compute::BF16,f32,f32),
    bf16_f32_bf16=>(clumsy_compute::BF16,f32,clumsy_compute::BF16));
