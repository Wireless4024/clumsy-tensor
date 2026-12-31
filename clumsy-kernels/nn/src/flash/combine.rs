//! Split-KV combination adapted from FlashAttention-2 (flash_fwd_kernel.h).
//! Copyright (c) 2024, Tri Dao. BSD-3-Clause; see LICENSE-FLASH-ATTENTION
//! and THIRD_PARTY_NOTICES.md.
use super::*;

/// Combine normalized F32 partials `[splits, rows, dim]` and their natural
/// LSE `[splits, rows]`. `rows = tokens * heads`. Final LSE is optional.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Combine<T = BF16> {
    pub partial: Global<f32>,
    pub lse: Global<f32>,
    pub output: Global<T, ReadWrite>,
    pub final_lse: Global<f32, ReadWrite>,
    pub rows: u64,
    pub dim: u32,
    pub splits: u32,
}

const BATCH: usize = THREADS / 32;
const SIZE: usize = BATCH * MAX_SPLITS as usize;

#[clumsy_compute::kernel(plan)]
fn admit<T>(a: &Combine<T>) -> Result<u64, LaunchError> {
    if !(2..=MAX_SPLITS).contains(&a.splits) || !(1..=512).contains(&a.dim) {
        return Err(LaunchError::InvalidWork("invalid split-KV combine geometry"));
    }
    extent(a.rows, a.dim, a.splits)?;
    Ok(a.rows.div_ceil(BATCH as u64))
}

#[clumsy_compute::kernel(plan)]
fn launch<T>(a: &Combine<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(admit(a)?, SIZE * 4, context)
}

#[inline(always)]
fn weight(lse: f32, origin: f32) -> f32 {
    if lse == f32::NEG_INFINITY {
        0.
    } else {
        exp2((lse - origin) * core::f32::consts::LOG2_E)
    }
}

#[inline(always)]
unsafe fn combine<T: MemoryValue, const ROUND: bool>(a: Combine<T>, weights: WorkgroupScratch<f32>)
where
    f32: CastImpl<T>,
{
    let mut block = execution::workgroup_id_x() as usize;
    let rows = a.rows as usize;
    let dim = a.dim as usize;
    unsafe {
        while block < rows.div_ceil(BATCH) {
            let mut lanes = Workgroup::<_, THREADS>::new(([f32::NEG_INFINITY; 4], f32::NEG_INFINITY, 0f32));
            let row = |i: u32| block * BATCH + i as usize / 32;
            lanes.phase_linear(
                #[inline(always)]
                |i, (values, max, _)| {
                    for (j, x) in values.iter_mut().enumerate() {
                        let split = j * 32 + i as usize % 32;
                        if split < a.splits as usize && row(i) < rows {
                            *x = a.lse.get(split * rows + row(i));
                            *max = max.max(*x);
                        }
                    }
                },
            );
            lanes.subgroup(
                |s| s.1,
                |v| v.fold_shuffle_xor::<32>(SubgroupValue::full_mask(), 16, |n| n / 2, f32::max),
                |s, x| s.1 = x,
            );
            lanes.phase_linear(
                #[inline(always)]
                |_, (values, max, sum)| {
                    for x in values {
                        *x = weight(*x, *max);
                        *sum += *x;
                    }
                },
            );
            lanes.subgroup(
                |s| s.2,
                |v| v.fold_shuffle_xor::<32>(SubgroupValue::full_mask(), 16, |n| n / 2, |x, y| x + y),
                |s, x| s.2 = x,
            );
            lanes.phase_linear(
                #[inline(always)]
                |i, (values, max, sum)| {
                    if i.is_multiple_of(32) && row(i) < rows && !a.final_lse.as_ptr().is_null() {
                        let lse = if *sum == 0. { f32::INFINITY } else { *max + log(*sum) };
                        a.final_lse.set(row(i), lse);
                    }
                    // At large scores, adding log(sum) to max can round away
                    // the entire correction. Normalize in the shifted frame.
                    let inv = if *sum == 0. { 0. } else { 1. / *sum };
                    for (j, &x) in values.iter().enumerate() {
                        let split = j * 32 + i as usize % 32;
                        if split < a.splits as usize {
                            weights.set(split * BATCH + i as usize / 32, x * inv);
                        }
                    }
                },
            );
            shared_barrier();
            WorkItemDomain::Full(THREADS as u32).for_each_item(
                #[inline(always)]
                |i| {
                    if row(i) < rows {
                        let mut col = i as usize % 32;
                        while col < dim {
                            let mut out = 0f32;
                            for split in 0..a.splits as usize {
                                let scale = weights.get(split * BATCH + i as usize / 32);
                                let value = a.partial.get((split * rows + row(i)) * dim + col);
                                out = FusedMulAdd::mul_add(scale, value, out);
                            }
                            if ROUND {
                                out = BF16::from_f32(out).to_f32();
                            }
                            a.output.set(row(i) * dim + col, out.conv::<T>());
                            col += 32;
                        }
                    }
                },
            );
            shared_barrier();
            block += execution::num_workgroups_x() as usize;
        }
    }
}

macro_rules! entry {
    ($name:ident, $ty:ty, $round:literal) => {
        /// # Safety
        /// Supply the planned geometry, initialized partials and disjoint writable
        /// output and optional final LSE described by [`Combine`]. The basis entry
        /// retains F32 precision; both query-output entries round to BF16.
        #[clumsy_compute::kernel(admit = admit::<$ty>, launch = launch::<$ty>, max_threads = THREADS)]
        pub unsafe fn $name(args: Combine<$ty>) {
            unsafe {
                LaunchShared::<f32>::first(SIZE).with_scratch::<SIZE>(
                    #[inline(always)]
                    |w| combine::<$ty, $round>(args, w),
                );
            }
        }
    };
}
entry!(clumsy_flash_combine_bf16, BF16, true);
entry!(clumsy_flash_combine_f32, f32, true);
entry!(clumsy_flash_combine_basis, f32, false);
