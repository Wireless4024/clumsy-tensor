//! Shared full-F32 GEMM with fused multiply-add accumulation.
use super::Dense;
use crate::{
    FusedMulAdd,
    execution,
    layout::{
        Mapping,
        XorSwizzle,
    },
    memory::{
        Memory,
        ReadWrite,
    },
    workgroup::Workgroup,
};
const BM: usize = 64;
const WORKGROUP_SIZE: usize = 256;
const SUBGROUP_SIZE: usize = 32;
const ROWS: usize = 8;
const TILE_N: usize = 64;
const TILE_K: usize = 32;
pub const SHARED_WORDS: usize = (BM + TILE_N) * TILE_K;

#[inline(always)]
fn b_offset(transposed: bool, k: usize, n: usize) -> usize {
    let word = k * TILE_N + n;
    // Consecutive K lanes of the transposed copy must reach different banks.
    // This permutes each 64-word row and leaves the two consumer halves 32 words apart.
    if transposed {
        XorSwizzle::<5, 0, 6>.map(word)
    } else {
        word
    }
}

/// # Safety
/// 256 convergent native work items (all logical work items on CPU) cooperate on row-major A
/// and dense row-major or transposed B with disjoint output. Scratch is SHARED_WORDS F32 values in
/// exclusive per-workgroup shared memory; the worker initializes every panel before
/// consumers and barriers before reuse. Matrix edges and K tails are supported.
/// Nonempty output is contiguous with `len = batches * M * N`; M and N are
/// positive. `Dense::batch_offsets` supplies readable origins for every batch,
/// including broadcast strides. Counts, padded tile work and offsets fit usize.
#[inline(always)]
pub unsafe fn shared_map<S: Memory<f32, Access = ReadWrite>>(args: &impl Dense<f32, Dim = u64>, scratch: S) {
    const {
        assert!(BM / ROWS * SUBGROUP_SIZE == WORKGROUP_SIZE);
    }
    if args.len() == 0 {
        return;
    }
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);
    let cols = n.div_ceil(TILE_N);
    // The nonempty complete-output contract gives positive M/N and a total
    // count that fits usize, so this matrix product cannot wrap to zero.
    let matrix_len = unsafe { core::num::NonZeroUsize::new_unchecked(m * n) }.get();
    let matrix_tiles = m.div_ceil(BM) * cols;
    let tiles = matrix_tiles * (args.len() as usize / matrix_len);
    let transposed = args.rhs_strides() == [1, args.k()];

    let mut job = execution::workgroup_id_x() as usize;
    let stride = execution::num_workgroups_x() as usize;
    while job < tiles {
        // Either zero factor would make tiles zero, excluding this active job.
        let matrix_tiles = unsafe { core::num::NonZeroUsize::new_unchecked(matrix_tiles) }.get();
        let cols = unsafe { core::num::NonZeroUsize::new_unchecked(cols) }.get();
        let batch = job / matrix_tiles;
        let tile = job % matrix_tiles;
        let (left, right) = unsafe { args.batch_offsets(batch) };
        let lhs = args.lhs().offset_elements(left);
        let rhs = args.rhs().offset_elements(right);
        let output = args.output().offset_elements(batch * matrix_len);
        let row = tile / cols * BM;
        let column = tile % cols * TILE_N;
        let mut workgroup = Workgroup::<_, WORKGROUP_SIZE>::new(([0f32; ROWS], [0f32; ROWS]));
        for p in (0..k).step_by(TILE_K) {
            Workgroup::<_, WORKGROUP_SIZE>::new(()).phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let tid = work_item.index as usize;
                    for pos in (tid..BM * TILE_K).step_by(WORKGROUP_SIZE) {
                        let r = row + pos / TILE_K;
                        let c = p + pos % TILE_K;
                        let value = if r < m && c < k {
                            unsafe { lhs.get(r * k + c) }
                        } else {
                            0.
                        };
                        unsafe {
                            scratch.set(pos, value);
                        }
                    }
                    for pos in (tid..TILE_K * TILE_N).step_by(WORKGROUP_SIZE) {
                        // Read consecutive physical B elements in either layout, and
                        // present the same [K, N] panel to the accumulator.
                        let (kk, nn) = if transposed {
                            (pos % TILE_K, pos / TILE_K)
                        } else {
                            (pos / TILE_N, pos % TILE_N)
                        };
                        let r = p + kk;
                        let c = column + nn;
                        let value = if r < k && c < n {
                            unsafe { rhs.get(if transposed { c * k + r } else { r * n + c }) }
                        } else {
                            0.
                        };
                        unsafe {
                            scratch.set(BM * TILE_K + b_offset(transposed, kk, nn), value);
                        }
                    }
                },
            );
            // Only the LDS panel is published between lanes; A and B are immutable.
            unsafe { crate::workgroup::shared_barrier() };
            workgroup.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, (acc0, acc1)| {
                    let lane = (work_item.x % SUBGROUP_SIZE as u32) as usize;
                    let subgroup = (work_item.x / SUBGROUP_SIZE as u32) as usize;
                    for kk in 0..TILE_K {
                        let b = BM * TILE_K + b_offset(transposed, kk, lane);
                        let b0 = unsafe { scratch.get(b) };
                        let b1 = unsafe { scratch.get(b + SUBGROUP_SIZE) };
                        for i in 0..ROWS {
                            let a = unsafe { scratch.get((subgroup * ROWS + i) * TILE_K + kk) };
                            acc0[i] = FusedMulAdd::mul_add(a, b0, acc0[i]);
                            acc1[i] = FusedMulAdd::mul_add(a, b1, acc1[i]);
                        }
                    }
                },
            );
            unsafe { crate::workgroup::shared_barrier() };
        }
        workgroup.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, (acc0, acc1)| {
                let lane = (work_item.x % SUBGROUP_SIZE as u32) as usize;
                let subgroup = (work_item.x / SUBGROUP_SIZE as u32) as usize;
                for i in 0..ROWS {
                    let r = row + subgroup * ROWS + i;
                    if r < m {
                        let c0 = column + lane;
                        let c1 = column + SUBGROUP_SIZE + lane;
                        if c0 < n {
                            unsafe {
                                output.set(r * n + c0, acc0[i]);
                            }
                        }
                        if c1 < n {
                            unsafe {
                                output.set(r * n + c1, acc1[i]);
                            }
                        }
                    }
                }
            },
        );
        job += stride;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transposed_b_mapping_separates_banks_and_preserves_paired_reads() {
        let mut seen = [false; TILE_K * TILE_N];
        for k in 0..TILE_K {
            let mut banks = [false; SUBGROUP_SIZE];
            for n in 0..TILE_N {
                let word = b_offset(true, k, n);
                assert!(word < seen.len());
                assert!(!core::mem::replace(&mut seen[word], true));
                assert_eq!(b_offset(false, k, n), k * TILE_N + n);
                if n < SUBGROUP_SIZE {
                    assert!(!core::mem::replace(&mut banks[word % SUBGROUP_SIZE], true));
                    assert_eq!(b_offset(true, k, n + SUBGROUP_SIZE), word + SUBGROUP_SIZE);
                }
            }
        }
        assert!(seen.into_iter().all(|x| x));
        for n in 0..TILE_N {
            let mut banks = [false; SUBGROUP_SIZE];
            for lane in 0..SUBGROUP_SIZE {
                let word = b_offset(true, lane, n);
                assert!(!core::mem::replace(&mut banks[word % SUBGROUP_SIZE], true));
            }
        }
    }
}
