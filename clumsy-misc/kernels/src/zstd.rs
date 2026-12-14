//! zstd building blocks. One workgroup owns one zstd block of the input, so every
//! entry takes the block size and derives its block from the workgroup index; the CPU
//! entry walks the blocks with its single thread through the same body; `frame`
//! builds whole frames in one resident launch out of the same bodies. The
//! entropy coders and price-driven parser adapt the zstd reference implementation
//! under its BSD license; see `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` in this
//! crate. Everything on an entry's path is
//! `#[inline(always)]`, the coders included, and must stay so on AMDGPU: as
//! out-of-line calls there, the frame entry's Huffman streams are wrong on
//! gfx1036 while the body entry's are right.
use clumsy_compute::execution;
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::memory::{
    AtomicOp,
    Global,
    Memory,
    ReadWrite,
    RelativeOffset::Elements32,
    Scope,
};
use core::sync::atomic::Ordering;

pub use clumsy_compute::TypedKernel as Kernel;

pub mod bits;
pub mod block;
pub mod frame;
pub mod fse;
pub mod huffman;
pub mod optimal;
pub mod sequences;

/// Largest block the zstd format allows (Block_Maximum_Size at the default window).
pub const MAX_BLOCK_BYTES: u32 = 128 << 10;
/// Work items per workgroup for the block-scoped entries.
pub const BLOCK_WORKGROUP_SIZE: u32 = 256;
/// Counts per block in a histogram: one per byte value.
pub const BINS: usize = 256;

/// Byte histogram of every block: `histograms` holds `BINS` counts per block.
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct HistogramArgs {
    pub input: Global<u8>,
    pub histograms: Global<u32, ReadWrite>,
    pub len: u64,
    pub block_bytes: u32,
}
impl HistogramArgs {
    /// Blocks the input splits into; the last one may be shorter.
    pub fn blocks(&self) -> u64 {
        if self.block_bytes == 0 {
            0
        } else {
            self.len.div_ceil(u64::from(self.block_bytes))
        }
    }
}

/// One workgroup of `BLOCK_WORKGROUP_SIZE` per block; an empty input skips the launch. Block
/// sizes below the workgroup width leave most work items idle and multiply the grid; they
/// exist for tests, since the format's blocks are 128 KiB.
pub fn histogram_plan(args: &HistogramArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if args.block_bytes == 0 || args.block_bytes > MAX_BLOCK_BYTES {
        return Err(LaunchError::InvalidWork(
            "block size must be between 1 byte and 128 KiB",
        ));
    }
    let blocks = args.blocks();
    if blocks == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if blocks > u64::from(gpu.max_grid(0, BLOCK_WORKGROUP_SIZE)) {
        return Err(LaunchError::InvalidGeometry("more blocks than the grid allows"));
    }
    let config = LaunchConfig {
        workgroup_count: [blocks as u32, 1, 1],
        workgroup_size: [BLOCK_WORKGROUP_SIZE, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: blocks,
    }))
}

/// Each workgroup zeroes its block's counts, then every work item strides through the
/// block's bytes adding to them. Only this workgroup's work items touch its counts, so
/// block-scope atomics on the global rows suffice on every target without
/// shared memory. A zero block size or empty input touches nothing.
/// # Safety
/// `input` addresses `len` readable bytes and `histograms` addresses
/// `blocks() * BINS` writable counts disjoint from them, both for the duration
/// of the entry. Every work item of a workgroup reaches the barrier.
#[inline(always)]
pub unsafe fn histogram(args: &impl HistogramArgsView) {
    let len = args.len() as usize;
    let block_bytes = args.block_bytes() as usize;
    if len == 0 || block_bytes == 0 {
        return;
    }
    let blocks = len.div_ceil(block_bytes);
    let width = execution::workgroup_size_x();
    let item = execution::local_id_x();
    let mut block = execution::workgroup_id_x() as usize;
    while block < blocks {
        let counts = args.histograms().offset_elements(block * BINS);
        let mut bin = item;
        while bin < BINS as u32 {
            counts.set(Elements32(bin), 0u32);
            bin += width;
        }
        clumsy_compute::workgroup::barrier();
        let start = block * block_bytes;
        let end = (start + block_bytes).min(len);
        let mut at = start + item as usize;
        while at < end {
            let byte = args.input().get(at) as usize;
            counts
                .offset_elements(byte)
                .atomic_rmw(AtomicOp::Add, 1, Ordering::Relaxed, Scope::Workgroup);
            at += width as usize;
        }
        block += execution::num_workgroups_x() as usize;
    }
}

#[clumsy_compute::kernel(launch = histogram_plan)]
/// # Safety
/// `histogram`'s contract.
pub unsafe fn clumsy_zstd_histogram(args: HistogramArgs) {
    histogram(&args);
}

/// The same count with this workgroup's bins in the shared memory the launch sizes,
/// published to the block's row once. The CPU reference uses a local stack array.
pub mod shared {
    use super::*;
    use clumsy_compute::memory::LaunchShared;

    /// This workgroup's bins while it counts.
    pub const BINS_REGION: LaunchShared<u32> = LaunchShared::first(BINS);

    /// `histogram_plan` with the bins sized into the launch.
    pub fn plan(args: &HistogramArgs, work: &(), context: &LaunchContext<'_>) -> PlanResult {
        match histogram_plan(args, work, context)? {
            LaunchDecision::Run(mut plan) => {
                plan.config.dynamic_shared_bytes = BINS_REGION.end();
                Ok(LaunchDecision::Run(plan))
            }
            LaunchDecision::Skip => Ok(LaunchDecision::Skip),
        }
    }

    /// Zero the bins, count with block-scope atomics on them, publish the row,
    /// with a barrier between each phase and before the next block reuses them.
    /// # Safety
    /// `super::histogram`'s contract, and the launch sized shared memory to
    /// `BINS_REGION.end()` bytes.
    #[inline(always)]
    pub unsafe fn histogram(args: &impl HistogramArgsView) {
        let len = args.len() as usize;
        let block_bytes = args.block_bytes() as usize;
        if len == 0 || block_bytes == 0 {
            return;
        }
        let blocks = len.div_ceil(block_bytes);
        let width = execution::workgroup_size_x();
        let item = execution::local_id_x();
        clumsy_compute::__cfg_if! {
            if #[cfg(any(clumsy_cuda, clumsy_hip))] {
                let bins = BINS_REGION.view();
            } else {
                let mut bins_storage = core::mem::MaybeUninit::<[u32; BINS_REGION.len()]>::uninit();
                let bins = bins_storage.as_mut_ptr().cast::<u32>();
            }
        }
        let mut block = execution::workgroup_id_x() as usize;
        while block < blocks {
            let mut bin = item;
            while bin < BINS as u32 {
                bins.set(Elements32(bin), 0u32);
                bin += width;
            }
            clumsy_compute::workgroup::shared_barrier();
            let start = block * block_bytes;
            let end = (start + block_bytes).min(len);
            let mut at = start + item as usize;
            while at < end {
                let byte = args.input().get(at) as usize;
                bins.offset_elements(byte)
                    .atomic_rmw(AtomicOp::Add, 1, Ordering::Relaxed, Scope::Workgroup);
                at += width as usize;
            }
            clumsy_compute::workgroup::shared_barrier();
            let counts = args.histograms().offset_elements(block * BINS);
            let mut bin = item;
            while bin < BINS as u32 {
                counts.set(Elements32(bin), bins.get(Elements32(bin)));
                bin += width;
            }
            clumsy_compute::workgroup::shared_barrier();
            block += execution::num_workgroups_x() as usize;
        }
    }

    #[clumsy_compute::kernel(launch = plan)]
    /// # Safety
    /// `histogram`'s contract.
    pub unsafe fn clumsy_zstd_histogram_shared(args: HistogramArgs) {
        histogram(&args);
    }
}

#[cfg(test)]
#[test]
fn histograms_separate_full_blocks_and_short_tails() {
    let input: [u8; 520] = core::array::from_fn(|i| i as u8);
    let mut expected = [0; 3 * BINS];
    for (index, &byte) in input.iter().enumerate() {
        expected[index / 257 * BINS + byte as usize] += 1;
    }
    for shared_bins in [false, true] {
        let mut counts = [u32::MAX; 3 * BINS];
        let args = HistogramArgs {
            input: Global::from(&input),
            histograms: Global::from(&mut counts),
            len: input.len() as u64,
            block_bytes: 257,
        };
        // SAFETY: input covers len bytes, with a disjoint histogram for each block.
        unsafe {
            if shared_bins {
                shared::histogram(&args);
            } else {
                histogram(&args);
            }
        }
        assert_eq!(counts, expected);
    }
}
