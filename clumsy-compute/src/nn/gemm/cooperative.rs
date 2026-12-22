//! Dense BF16 × transposed BF16. The matrix leaf owns the opaque subgroup
//! fragments; the workgroup rounds the F32 results to packed BF16 only once.
use super::Dense;
use crate::{
    BF16,
    execution,
    memory::{
        Memory,
        MemoryInfo,
        ReadWrite,
    },
    workgroup::{
        self,
        WorkItemDomain,
    },
};

pub const SIDE: u32 = 16;
pub const WORKGROUP: u32 = 64;
const ELEMENTS: u32 = SIDE * SIDE;
// Two subgroups of 32 can work side by side. A subgroup of 64 takes both
// tiles in turn. Neither case depends on the order of local invocation IDs.
const TILES: u32 = 2;
pub const SCRATCH: usize = (TILES * ELEMENTS) as usize;

/// Workgroups for a whole-tile product whose element count fits U32.
#[inline(always)]
pub fn groups(m: u32, n: u32) -> u32 {
    ((m / SIDE) * (n / SIDE)).div_ceil(TILES)
}

/// # Safety
/// One nonempty dense `[m,k]` input and `[n,k]` weights, 16-byte aligned,
/// dimensions multiples of 16, with disjoint word-aligned `[m,n]` output.
/// All extents fit in 31 bits of bytes. Launch full 1D groups of `WORKGROUP`
/// with `SCRATCH` private-to-the-group F32s. The shader requires the KHR
/// subgroup BF16/F32 matrix operation; its summation order is device-defined.
#[inline(always)]
pub unsafe fn run(args: &impl Dense<BF16, Dim = u64>, scratch: impl Memory<f32, Access = ReadWrite>) {
    let (m, n, k) = (args.m() as u32, args.n() as u32, args.k() as u32);
    let columns = n / SIDE;
    // Make the host's word-alignment proof visible to shader storage
    // lowering too: every store owns a whole word, never a masked atomic.
    if columns == 0 || !args.output().is_aligned_by(4) {
        return;
    }
    let tiles = (m / SIDE) * columns;
    let mut group = execution::workgroup_id_x();
    while group < groups(m, n) {
        let first = group * TILES;
        let count = (tiles - first).min(TILES);
        #[cfg(clumsy_spirv)]
        let (mut slot, step) = crate::spirv::subgroups();
        #[cfg(clumsy_host)]
        let (mut slot, step) = (0, 1);
        while slot < count {
            let tile = first + slot;
            let lhs = args.lhs().offset_elements((tile / columns * SIDE * k) as usize);
            let rhs = args.rhs().offset_elements((tile % columns * SIDE * k) as usize);
            let dst = scratch.offset_elements((slot * ELEMENTS) as usize);
            #[cfg(clumsy_spirv)]
            unsafe {
                crate::spirv::bf16_tile(lhs.as_ptr(), rhs.as_ptr(), dst.as_mut_ptr(), k);
            }
            #[cfg(clumsy_host)]
            for i in 0..ELEMENTS {
                let mut sum = 0.0;
                for p in 0..k {
                    let a = unsafe { lhs.get(((i / SIDE) * k + p) as usize) };
                    let b = unsafe { rhs.get(((i % SIDE) * k + p) as usize) };
                    sum += a.to_f32() * b.to_f32();
                }
                unsafe { dst.set(i as usize, sum) };
            }
            slot += step;
        }
        workgroup::shared_barrier();
        WorkItemDomain::Full(WORKGROUP).for_each_item(|lane| {
            let mut pair = lane * 2;
            while pair < count * ELEMENTS {
                let tile = first + pair / ELEMENTS;
                let row = tile / columns * SIDE + pair % ELEMENTS / SIDE;
                let col = tile % columns * SIDE + pair % SIDE;
                // Each invocation owns both halves of the physical word.
                let bits = |i: u32| BF16::from_f32(unsafe { scratch.get(i as usize) }).to_bits();
                let word = u32::from(bits(pair)) | (u32::from(bits(pair + 1)) << 16);
                unsafe { args.output().cast::<u32>().set(((row * n + col) / 2) as usize, word) };
                pair += WORKGROUP * 2;
            }
        });
        group += execution::num_workgroups_x();
        if group < groups(m, n) {
            workgroup::shared_barrier();
        }
    }
}
