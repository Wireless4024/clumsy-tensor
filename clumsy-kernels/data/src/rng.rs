//! Whole-block distribution generation directly into final output storage.
//!
//! The fills ignore the result of `try_fill_blocks`: all use two or four lanes,
//! so `None` can only mean the last logical sample index exceeds `u64::MAX`.
//! The launch plan rejects that range; raw callers must provide a range that fits.
#[cfg(clumsy_host)]
use crate::arguments::{
    NormalArgs,
    RandomKernel,
    UniformArgs,
};
use crate::arguments::{
    NormalArgsView,
    UniformArgsView,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    VectorElement,
    memory::MemoryValue,
    rng,
};

#[cfg(clumsy_host)]
use clumsy_compute::memory::{
    Global,
    Memory,
};

/// One job per Philox block, including any partially covered first and last blocks.
#[clumsy_compute::kernel(plan)]
fn blocks<T: RandomKernel>(len: u64, offset: u64) -> Result<u64, LaunchError> {
    if len > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::ArithmeticOverflow);
    }
    rng::groups(offset, len, T::LANES).ok_or(LaunchError::ArithmeticOverflow)
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_uniform<T: RandomKernel>(args: &UniformArgs<T, T::Compute>) -> Result<u64, LaunchError> {
    blocks::<T>(args.len, args.offset)
}
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit_normal<T: RandomKernel>(args: &NormalArgs<T, T::Compute>) -> Result<u64, LaunchError> {
    blocks::<T>(args.len, args.offset)
}
#[clumsy_compute::kernel(plan)]
pub fn uniform_plan<T: RandomKernel>(
    args: &UniformArgs<T, T::Compute>,
    _: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    LaunchPlan::linear(admit_uniform(args)?, 256, 4, context)
}
#[clumsy_compute::kernel(plan)]
pub fn normal_plan<T: RandomKernel>(
    args: &NormalArgs<T, T::Compute>,
    _: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    LaunchPlan::linear(admit_normal(args)?, 256, 4, context)
}

/// # Safety
/// Output is exclusive for len elements; the logical range fits U64 and the
/// distribution parameters satisfy UniformArgs. Native GPU Y/Z launch axes are one.
pub unsafe fn uniform_f32<T: MemoryValue + VectorElement<16>>(args: &impl UniformArgsView<T, f32>)
where
    f32: CastImpl<T>,
{
    let _ = rng::try_fill_blocks::<T, 4>(
        args.output(),
        args.len() as usize,
        args.seed(),
        args.stream(),
        args.offset(),
        #[inline(always)]
        |words| {
            let convert = #[inline(always)]
            |word| {
                ((args.max() - args.min()) * rng::uniform_f32(word) + args.min())
                    .min(args.max().next_down())
                    .conv::<T>()
            };
            [
                convert(words[0]),
                convert(words[1]),
                convert(words[2]),
                convert(words[3]),
            ]
        },
    );
}
/// # Safety
/// Same contiguous/random-range contract as uniform_f32.
pub unsafe fn uniform_f64<T: MemoryValue + VectorElement<16>>(args: &impl UniformArgsView<T, f64>)
where
    f64: CastImpl<T>,
{
    // Unit samples are already exact members of [0, 1); no affine scaling or
    // endpoint correction is needed. Keep arbitrary bounds on the normal path.
    if args.min() == 0. && args.max() == 1. {
        let _ = rng::try_fill_blocks::<T, 2>(
            args.output(),
            args.len() as usize,
            args.seed(),
            args.stream(),
            args.offset(),
            #[inline(always)]
            |words| {
                [
                    rng::uniform_f64(rng::join(words[0], words[1])).conv::<T>(),
                    rng::uniform_f64(rng::join(words[2], words[3])).conv::<T>(),
                ]
            },
        );
        return;
    }
    let _ = rng::try_fill_blocks::<T, 2>(
        args.output(),
        args.len() as usize,
        args.seed(),
        args.stream(),
        args.offset(),
        #[inline(always)]
        |words| {
            [rng::join(words[0], words[1]), rng::join(words[2], words[3])].map(
                #[inline(always)]
                |word| {
                    ((args.max() - args.min()) * rng::uniform_f64(word) + args.min())
                        .min(args.max().next_down())
                        .conv::<T>()
                },
            )
        },
    );
}
/// # Safety
/// Output is exclusive for len elements; the logical range fits U64. Mean and
/// std are finite with std >= 0. Native GPU Y/Z launch axes are one.
pub unsafe fn normal_f32<T: MemoryValue + VectorElement<16>>(args: &impl NormalArgsView<T, f32>)
where
    f32: CastImpl<T>,
{
    let _ = rng::try_fill_blocks::<T, 4>(
        args.output(),
        args.len() as usize,
        args.seed(),
        args.stream(),
        args.offset(),
        #[inline(always)]
        |words| {
            let a = rng::normal_f32(words[0], words[1]);
            let b = rng::normal_f32(words[2], words[3]);
            [a[0], a[1], b[0], b[1]].map(
                #[inline(always)]
                |value| (args.mean() + args.std() * value).conv::<T>(),
            )
        },
    );
}
/// # Safety
/// Same contiguous/random-range contract as normal_f32.
pub unsafe fn normal_f64<T: MemoryValue + VectorElement<16>>(args: &impl NormalArgsView<T, f64>)
where
    f64: CastImpl<T>,
{
    let _ = rng::try_fill_blocks::<T, 2>(
        args.output(),
        args.len() as usize,
        args.seed(),
        args.stream(),
        args.offset(),
        #[inline(always)]
        |words| {
            rng::normal_f64(rng::join(words[0], words[1]), rng::join(words[2], words[3])).map(
                #[inline(always)]
                |value| (args.mean() + args.std() * value).conv::<T>(),
            )
        },
    );
}

// Separate host generation from narrowing so both contiguous loops can
// vectorize. The tile is reused; no allocation or state survives the call.
#[cfg(clumsy_host)]
unsafe fn bf16_tiles(output: *mut BF16, len: usize, offset: u64, fill: impl Fn(*mut f32, usize, u64)) {
    let mut tile = [0f32; 256];
    let mut done = 0;
    while done < len {
        let count = (len - done).min(tile.len());
        fill(tile.as_mut_ptr(), count, offset + done as u64);
        for (i, value) in tile[..count].iter().enumerate() {
            output.add(done + i).write(BF16::from_f32(*value));
        }
        done += count;
    }
}
pub(crate) unsafe fn uniform_bf16(args: &impl UniformArgsView<BF16, f32>) {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_device)] { uniform_f32(args); }
        else {
            bf16_tiles(args.output().as_mut_ptr(), args.len() as usize, args.offset(), #[inline(always)] |output, len, offset| {
                uniform_f32(&UniformArgs::<f32, _> { output: Global::new_mut(output), len: len as u64,
                    seed: args.seed(), stream: args.stream(), offset, min: args.min(), max: args.max() });
            });
        }
    }
}
pub(crate) unsafe fn normal_bf16(args: &impl NormalArgsView<BF16, f32>) {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_device)] { normal_f32(args); }
        else {
            bf16_tiles(args.output().as_mut_ptr(), args.len() as usize, args.offset(), #[inline(always)] |output, len, offset| {
                normal_f32(&NormalArgs::<f32, _> { output: Global::new_mut(output), len: len as u64,
                    seed: args.seed(), stream: args.stream(), offset, mean: args.mean(), std: args.std() });
            });
        }
    }
}
