//! Cooperate on the reads, not the reduction. One workgroup owns a square of
//! channel pairs at a single tap; each worker keeps its own ordered dot product.
use super::{
    ConvBackwardArgsView,
    ConvValue,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    element::{
        Dense4,
        Strides4,
        window::Axis,
    },
    execution,
    memory::{
        LaunchShared,
        Memory,
        MemoryValue,
        RelativeOffset::Elements32,
    },
    workgroup,
};

const SIDE: usize = 8;
const STRIP: usize = 32;
// A padding column keeps adjacent channel reads in different shared banks.
const PITCH: usize = STRIP + 1;
pub(super) const WORK_ITEMS: usize = SIDE * SIDE;
pub(super) const SHARED: usize = 2 * SIDE * PITCH;

#[inline(always)]
pub(super) fn eligible<T: clumsy_compute::Scalar, G, O>(args: &impl ConvBackwardArgsView<T, G, O>) -> bool {
    // Keeping the tile out of other dtype entries also keeps its register
    // footprint out of their scalar path.
    if !matches!(T::DTYPE, clumsy_compute::DType::F32) {
        return false;
    }
    // Every tile stays in one group. Unit horizontal stride gives both operands
    // the same run of valid positions; physical strides remain independent.
    let Some(groups) = core::num::NonZeroU64::new(args.groups()) else {
        return false;
    };
    args.transposed() == 0
        && args.stride()[1] == 1
        && args.batch() != 0
        && args.input_size()[1].min(args.output_size()[1]) >= STRIP as u64
        && (args.input_channels() / groups).is_multiple_of(SIDE as u64)
        && (args.output_channels() / groups).is_multiple_of(SIDE as u64)
}

/// Caller has checked `eligible` and the nonempty domains in `super::map`.
#[inline(always)]
pub(super) unsafe fn map<T, G, O>(args: &impl ConvBackwardArgsView<T, G, O>)
where
    T: ConvValue + CastImpl<T::Accumulator>,
    G: MemoryValue + CastImpl<T::Accumulator>,
    O: MemoryValue,
    T::Accumulator: ConvValue<Accumulator = T::Accumulator> + CastImpl<O>,
{
    let groups = core::num::NonZeroUsize::new_unchecked(args.groups() as usize);
    let ic = args.input_channels() as usize / groups;
    let oc = core::num::NonZeroUsize::new_unchecked(args.output_channels() as usize / groups);
    let [kh, kw] = args.kernel_size().map(|v| v as usize);
    let [ih, iw] = args.input_size().map(|v| v as usize);
    let [oh, ow] = args.output_size().map(|v| v as usize);
    let [dy, dx] = args.dilation().map(|v| v as usize);
    let [py, px] = args.padding_before().map(|v| v as usize);
    let vertical = Axis::new_unchecked(args.stride()[0] as usize, dy, py);
    let ss = Strides4::new(args.source_strides().map(|v| v as usize));
    let gs = Strides4::new(args.gradient_strides().map(|v| v as usize));
    let tiles = Dense4::new_unchecked([ic / SIDE, kh, kw]);
    let source = args.source();
    let gradient = args.gradient();
    let mut job = execution::workgroup_id_x() as usize;
    // Keep the packet in kernel parameters rather than spilling a closure's
    // captured arguments to per-worker local memory on every launch.
    LaunchShared::<T::Accumulator>::first(SHARED).with_scratch::<SHARED>(
        #[inline(always)]
        |tile| {
            while job < args.len() as usize / WORK_ITEMS {
                let [out, local, ky, kx] = tiles.unravel(job);
                let co = out * SIDE;
                let ci = co / oc * ic + local * SIDE;
                // Intersect the two rows before staging. Padding is absent, not a
                // synthetic zero product (which could consume a NaN or change -0).
                let gx = px.saturating_sub(kx * dx);
                let ix = (kx * dx).saturating_sub(px);
                let width = (ow.saturating_sub(gx)).min(iw.saturating_sub(ix));
                let mut workers = workgroup::Workgroup::<_, WORK_ITEMS>::new(T::zero());
                for batch in 0..args.batch() as usize {
                    for y in 0..oh {
                        let Some(iy) = vertical.source_of(y, ky, ih) else {
                            continue;
                        };
                        let mut start = 0;
                        while start < width {
                            let count = (width - start).min(STRIP);
                            workers.phase_linear(|lane, _| {
                                let x = lane as usize % STRIP;
                                if x < count {
                                    for i in 0..SIDE * STRIP / WORK_ITEMS {
                                        let c = lane as usize / STRIP + i * (WORK_ITEMS / STRIP);
                                        let src = ss.offset([batch, ci + c, iy, ix + start + x]);
                                        let grad = gs.offset([batch, co + c, y, gx + start + x]);
                                        tile.set(Elements32((c * PITCH + x) as u32), source.get(src).conv());
                                        tile.set(
                                            Elements32(((SIDE + c) * PITCH + x) as u32),
                                            gradient.get(grad).conv(),
                                        );
                                    }
                                }
                            });
                            workgroup::shared_barrier();
                            workers.phase_linear(|lane, sum| {
                                let s = lane as usize % SIDE * PITCH;
                                let g = (SIDE + lane as usize / SIDE) * PITCH;
                                for x in 0..count {
                                    *sum = T::Accumulator::accumulate(
                                        *sum,
                                        tile.get(Elements32((s + x) as u32)),
                                        tile.get(Elements32((g + x) as u32)),
                                    );
                                }
                            });
                            workgroup::shared_barrier();
                            start += count;
                        }
                    }
                }
                workers.phase_linear(|lane, sum| {
                    let pair = (co + lane as usize / SIDE) * ic + local * SIDE + lane as usize % SIDE;
                    args.output().set((pair * kh + ky) * kw + kx, (*sum).conv());
                });
                job += execution::num_workgroups_x() as usize;
            }
        },
    );
}
