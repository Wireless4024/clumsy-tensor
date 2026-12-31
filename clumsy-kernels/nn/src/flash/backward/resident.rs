//! Full-head schedule. The row-major swizzle serves both orientations of
//! each operand, so neither transposition needs a second shared panel.
use super::*;

/// Opt in to this many dynamic shared bytes on each resident CUDA entry used.
pub const RESIDENT_BYTES: usize = RESIDENT_SIZE * size_of::<BF16>();

#[clumsy_compute::kernel(plan)]
fn admit(p: &Backward) -> Result<u64, LaunchError> {
    let keys = match p.input.dim {
        64 => 128,
        128 => 64,
        _ => return Err(LaunchError::InvalidWork("resident attention requires width 64 or 128")),
    };
    jobs(p, keys, p.input.dim)
}

#[clumsy_compute::kernel(plan)]
fn launch(p: &Backward, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    resident_plan(admit(p)?, context)
}

#[clumsy_compute::kernel(plan)]
fn resident_plan(jobs: u64, context: &LaunchContext<'_>) -> PlanResult {
    let lanes = context.gpu.lanes()?.get();
    LaunchPlan::subgroups(jobs, WIDE_THREADS as u32 / lanes, jobs, RESIDENT_BYTES, context)
}

/// Keep a full-width K/V panel in shared memory across query tiles. Available
/// on CPU and CUDA BF16 MMA images with [`RESIDENT_BYTES`] configured.
/// # Safety
/// Same requirements as [`clumsy_flash_backward`], with the geometry of
/// this entry and a head width of exactly 64 or 128.
#[clumsy_compute::kernel(admit = admit, launch = launch, max_threads = WIDE_THREADS)]
pub unsafe fn clumsy_flash_backward_resident(args: Backward) {
    unsafe {
        LaunchShared::<BF16>::first(RESIDENT_SIZE).with_scratch::<RESIDENT_SIZE>(
            #[inline(always)]
            |base| {
                if args.input.dim == 64 {
                    run::<WIDE_THREADS, 128, 64, 4, 2, false, 1>(args, base);
                } else {
                    run::<WIDE_THREADS, 64, 128, 2, 4, false, 1>(args, base);
                }
            },
        );
    }
}

#[clumsy_compute::kernel(plan)]
fn admit_dense(p: &DenseBackward) -> Result<u64, LaunchError> {
    dense::jobs(p, true)
}

#[clumsy_compute::kernel(plan)]
fn launch_dense(p: &DenseBackward, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    resident_plan(admit_dense(p)?, context)
}

/// Resident dense backward for width 128. Configure [`RESIDENT_BYTES`].
/// # Safety
/// As for [`clumsy_flash_backward_dense_256`], with this entry's geometry.
#[clumsy_compute::kernel(admit = admit_dense, launch = launch_dense, max_threads = WIDE_THREADS)]
pub unsafe fn clumsy_flash_backward_dense(p: DenseBackward) {
    unsafe {
        LaunchShared::<BF16>::first(RESIDENT_SIZE).with_scratch::<RESIDENT_SIZE>(
            #[inline(always)]
            |base| dense::run::<WIDE_COLS, 4, false, 1>(p, base, 128),
        );
    }
}

// Transposing a CUDA 16×16 operand exchanges the middle two 8×8
// quadrants. Swap the 8-lane address groups supplying ldmatrix, not
// its result registers. The opposite load handles each 8×8 transpose.
#[cfg(clumsy_cuda)]
#[inline(always)]
fn transpose_lane(lane: u32) -> u32 {
    (lane & 7) | ((lane & 8) << 1) | ((lane & 16) >> 1)
}

#[inline(always)]
unsafe fn left<const M: usize>(lane: u32, a: Shared, at: usize) -> <BF16Step as Atom>::Left {
    #[cfg(clumsy_cuda)]
    unsafe {
        BF16Step::right::<M>(transpose_lane(lane), a, at)
    }
    #[cfg(clumsy_host)]
    core::array::from_fn(|i| unsafe { BF16Step::right::<M>(lane / 16 * 8 + i as u32, a, at) })
}

#[inline(always)]
unsafe fn right<const K: usize>(lane: u32, b: Shared, at: usize) -> <BF16Step as Atom>::Right {
    #[cfg(clumsy_cuda)]
    unsafe {
        BF16Step::left::<K>(transpose_lane(lane), b, at)
    }
    #[cfg(clumsy_host)]
    core::array::from_fn(|i| unsafe {
        b.get(BF16Step::A_LAYOUT.index::<K>(at + lane as usize % 16 * K + i))
            .to_f32()
    })
}

// AᵀB for dK/dV, ABᵀ for scores and dP. All three pitches are
// multiples of 16; each K step advances by a whole swizzle period.
#[inline(always)]
pub(super) unsafe fn transpose_product<
    const K: usize,
    const N: usize,
    const C: usize,
    const M: usize,
    const LEFT: bool,
>(
    item: u32,
    a: Shared,
    b: Shared,
    acc: &mut Acc<C>,
) {
    let (row, col) = origin::<C>(item, N);
    let lane = item % 32;
    let mut k = 0;
    while k < K {
        unsafe {
            let lhs = if LEFT {
                left::<M>(lane, a.offset_elements(k * M), row as usize)
            } else {
                BF16Step::left::<K>(lane, a.offset_elements(row as usize * K), k)
            };
            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
            for j in 0..C {
                let c = col as usize + j * 16;
                let rhs = if LEFT {
                    BF16Step::right::<N>(lane, b.offset_elements(k * N), c)
                } else {
                    right::<K>(lane, b.offset_elements(c * K), k)
                };
                BF16Step::mac(lhs, rhs, &mut acc[0][j]);
            }
        }
        k += BF16Step::K;
    }
}
