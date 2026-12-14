//! Stable least-significant-digit radix sort of `u32` keys carrying `u32` values,
//! four bits per pass. A pass is three phases on one argument record: per-tile
//! digit counts, one exclusive scan over all counts (digit-major, so tiles of one
//! digit follow each other), then the stable scatter. The host alternates the two
//! key/value buffers between passes.
//!
//! Every entry is written for a tile of `WORKGROUP_SIZE` work items: a GPU launches
//! that many and each runs once, the CPU's single thread runs them all in order
//! within each phase, so per-work-item state lives in shared memory indexed by the
//! work item, and phases are separated by barriers. A tile's keys are
//! staged in shared memory with coalesced loads, and the scatter orders the tile
//! in shared memory first so that its writes to each digit's run are coalesced
//! too. The CPU reference uses local stack arrays for that storage.
//! The kernel crates that link this module export the phases as entries.
#[cfg(not(clumsy_spirv))]
pub mod row;

use clumsy_compute::execution;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    Gpu,
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::memory::{
    Global,
    LaunchShared,
    Memory,
    ReadWrite,
    RelativeOffset::Elements32,
};

pub use crate::scan::{
    CARRY,
    PER_WORK_ITEM,
    TILE,
    WORKGROUP_SIZE,
};
/// Key bits consumed per pass.
pub const DIGIT_BITS: u32 = 4;
/// Distinct digit values.
pub const DIGITS: usize = 1 << DIGIT_BITS;

/// One pass over `len` pairs: `keys`/`values` in, `out_keys`/`out_values` out,
/// `counts` holding `DIGITS * tiles` words, digit-major, and the key bits to
/// sort by starting at `shift`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct SortArgs {
    pub keys: Global<u32>,
    pub values: Global<u32>,
    pub out_keys: Global<u32, ReadWrite>,
    pub out_values: Global<u32, ReadWrite>,
    pub counts: Global<u32, ReadWrite>,
    pub len: u64,
    pub shift: u32,
    /// Initialized tail of the native launch packet.
    pub reserved: [u8; align_of::<u64>() - size_of::<u32>()],
}
impl SortArgs {
    /// Tiles the pairs split into; the last may be partial.
    pub fn tiles(&self) -> u64 {
        self.len.div_ceil(TILE as u64)
    }
    /// Words of `counts` a pass needs.
    pub fn count_words(&self) -> u64 {
        self.tiles() * DIGITS as u64
    }
}

/// The tile's keys, loaded together.
pub const TILE_KEYS: LaunchShared<u32> = LaunchShared::first(TILE);
/// Per-work-item digit counts of the tile, `[digit][local_id]`; a tile's count fits 16 bits.
pub const TILE_COUNTS: LaunchShared<u16> = LaunchShared::after(&TILE_KEYS, DIGITS * WORKGROUP_SIZE);
/// Second buffer of the same shape for the ping-pong scan.
pub const TILE_SCAN: LaunchShared<u16> = LaunchShared::after(&TILE_COUNTS, DIGITS * WORKGROUP_SIZE);
/// The tile's elements in sorted order: the element at each sorted position.
pub const TILE_ORDER: LaunchShared<u16> = LaunchShared::after(&TILE_SCAN, TILE);

#[clumsy_compute::kernel(plan)]
fn tile_plan(args: &SortArgs, gpu: &Gpu, shared: usize) -> PlanResult {
    if args.shift >= u32::BITS {
        return Err(LaunchError::InvalidWork("shift beyond the key width"));
    }
    if args.len > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more pairs than 32-bit counts hold"));
    }
    let tiles = args.tiles();
    if tiles == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if tiles > u64::from(gpu.max_grid(0, WORKGROUP_SIZE as u32)) {
        return Err(LaunchError::InvalidGeometry("more tiles than the grid allows"));
    }
    let config = LaunchConfig {
        workgroup_count: [tiles as u32, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: shared,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: tiles,
    }))
}
/// One workgroup per tile with the keys and the per-work-item counts in shared memory.
#[clumsy_compute::kernel(plan)]
pub fn count_plan(args: &SortArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    tile_plan(args, gpu, TILE_COUNTS.end())
}
/// One workgroup scanning every count in order; nothing to scan skips.
#[clumsy_compute::kernel(plan)]
pub fn scan_plan(args: &SortArgs, _: &(), _: &LaunchContext<'_>) -> PlanResult {
    if args.shift >= u32::BITS {
        return Err(LaunchError::InvalidWork("shift beyond the key width"));
    }
    if args.len > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more pairs than 32-bit counts hold"));
    }
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let config = LaunchConfig {
        workgroup_count: [1, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: CARRY.end(),
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan { config, work_items: 1 }))
}
/// One workgroup per tile with the keys, the counts, their scan and the order in shared memory.
#[clumsy_compute::kernel(plan)]
pub fn scatter_plan(args: &SortArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    tile_plan(args, gpu, TILE_ORDER.end())
}

const TILE_WORK_ITEMS: crate::workgroup::WorkItemDomain =
    crate::workgroup::WorkItemDomain::Virtual(WORKGROUP_SIZE as u32);

#[inline(always)]
fn digit(key: u32, shift: u32) -> u32 {
    (key >> shift) & (DIGITS as u32 - 1)
}

// Stage the tile's keys in shared memory, every work item loading consecutive words.
#[inline(always)]
unsafe fn stage_keys(
    args: &impl SortArgsView,
    tile: usize,
    valid: u32,
    keys: &impl Memory<u32, Access: clumsy_compute::memory::Writable>,
) {
    TILE_WORK_ITEMS.for_each_item(|local_id| {
        let mut at = local_id;
        while at < valid {
            keys.set(Elements32(at), args.keys().get(tile * TILE + at as usize));
            at += WORKGROUP_SIZE as u32;
        }
    });
}
// Count the digits of the chunk `local_id` owns among the staged keys into `counts[digit][local_id]`.
#[inline(always)]
unsafe fn count_chunk(
    shift: u32,
    valid: u32,
    local_id: u32,
    keys: &impl Memory<u32>,
    counts: &impl Memory<u16, Access: clumsy_compute::memory::Writable>,
) {
    // Each work item owns one column, including workers with empty chunks.
    // Accumulate in its shared slots instead of an indirectly indexed private array.
    let mut bucket = 0;
    while bucket < DIGITS as u32 {
        counts.set(Elements32(bucket * WORKGROUP_SIZE as u32 + local_id), 0);
        bucket += 1;
    }
    let start = local_id * PER_WORK_ITEM;
    let end = (start + PER_WORK_ITEM).min(valid);
    let mut at = start;
    while at < end {
        let bucket = Elements32(digit(keys.get(Elements32(at)), shift) * WORKGROUP_SIZE as u32 + local_id);
        counts.set(bucket, counts.get(bucket) + 1);
        at += 1;
    }
}

// Exclusive scan of every digit column of `counts` over the tile's work items, into
// `scan`, Hillis-Steele with the two buffers alternating; `scan` ends up holding the
// exclusive prefix and `counts` the inclusive one.
#[inline(always)]
unsafe fn scan_columns<M: Memory<u16, Access: clumsy_compute::memory::Writable>>(counts: &M, scan: &M) {
    let mut step = 0;
    while step < WORKGROUP_SIZE.trailing_zeros() {
        let distance = 1u32 << step;
        let (source, target) = if step.is_multiple_of(2) {
            (counts, scan)
        } else {
            (scan, counts)
        };
        TILE_WORK_ITEMS.for_each_item(|local_id| {
            let mut digit = 0;
            while digit < DIGITS as u32 {
                let at = digit * WORKGROUP_SIZE as u32 + local_id;
                let mut value = source.get(Elements32(at));
                if local_id >= distance {
                    value += source.get(Elements32(at - distance));
                }
                target.set(Elements32(at), value);
                digit += 1;
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        step += 1;
    }
    // Eight steps leave the inclusive scan in `counts`; the exclusive form is one element up.
    TILE_WORK_ITEMS.for_each_item(|local_id| {
        let mut digit = 0;
        while digit < DIGITS as u32 {
            let at = digit * WORKGROUP_SIZE as u32 + local_id;
            let exclusive = if local_id == 0 {
                0
            } else {
                counts.get(Elements32(at - 1))
            };
            scan.set(Elements32(at), exclusive);
            digit += 1;
        }
    });
    clumsy_compute::workgroup::shared_barrier();
}

/// # Safety
/// `keys` addresses `len` readable keys; `counts` addresses `count_words()`
/// writable words disjoint from them; every work item of a workgroup reaches the barriers;
/// the launch sized shared memory to `TILE_COUNTS.end()`.
#[inline(always)]
pub unsafe fn count(args: &impl SortArgsView) {
    let len = args.len() as usize;
    let shift = args.shift();
    let tiles = len.div_ceil(TILE);
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let keys = TILE_KEYS.view();
            let counts = TILE_COUNTS.view();
        } else {
            let mut keys_storage = core::mem::MaybeUninit::<[u32; TILE]>::uninit();
            let keys = keys_storage.as_mut_ptr().cast::<u32>();
            let mut counts_storage = core::mem::MaybeUninit::<[u16; DIGITS * WORKGROUP_SIZE]>::uninit();
            let counts = counts_storage.as_mut_ptr().cast::<u16>();
        }
    }
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        let valid = (len - tile * TILE).min(TILE) as u32;
        stage_keys(args, tile, valid, &keys);
        clumsy_compute::workgroup::shared_barrier();
        TILE_WORK_ITEMS.for_each_item(|local_id| count_chunk(shift, valid, local_id, &keys, &counts));
        clumsy_compute::workgroup::shared_barrier();
        TILE_WORK_ITEMS.for_each_item(|local_id| {
            if local_id < DIGITS as u32 {
                let mut total = 0u32;
                let mut other = 0;
                while other < WORKGROUP_SIZE as u32 {
                    total += u32::from(counts.get(Elements32(local_id * WORKGROUP_SIZE as u32 + other)));
                    other += 1;
                }
                args.counts().set(local_id as usize * tiles + tile, total);
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        tile += execution::num_workgroups_x() as usize;
    }
}

/// Exclusive scan of `counts` in place, one chunk of `WORKGROUP_SIZE` words at a time
/// with the carry between chunks in shared memory.
/// # Safety
/// `counts` addresses `count_words()` writable words; one workgroup runs this entry and
/// every work item reaches the barriers; the launch sized shared memory to `CARRY.end()`.
#[inline(always)]
pub unsafe fn scan(args: &impl SortArgsView) {
    let words = (args.len().div_ceil(TILE as u64) as usize) * DIGITS;
    crate::scan::scan_chunks::<false>(args.counts(), words);
}

/// # Safety
/// `keys`/`values` address `len` readable pairs, `out_keys`/`out_values` `len`
/// writable pairs disjoint from them and from `counts`, which contains the
/// scanned `count_words()` offsets; every work item of a workgroup reaches the barriers; the launch sized shared
/// memory to `TILE_ORDER.end()`.
#[inline(always)]
pub unsafe fn scatter(args: &impl SortArgsView) {
    let len = args.len() as usize;
    let shift = args.shift();
    let tiles = len.div_ceil(TILE);
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let keys = TILE_KEYS.view();
            let counts = TILE_COUNTS.view();
            let scan = TILE_SCAN.view();
            let order = TILE_ORDER.view();
        } else {
            let mut keys_storage = core::mem::MaybeUninit::<[u32; TILE]>::uninit();
            let keys = keys_storage.as_mut_ptr().cast::<u32>();
            let mut counts_storage = core::mem::MaybeUninit::<[u16; DIGITS * WORKGROUP_SIZE]>::uninit();
            let counts = counts_storage.as_mut_ptr().cast::<u16>();
            let mut scan_storage = core::mem::MaybeUninit::<[u16; DIGITS * WORKGROUP_SIZE]>::uninit();
            let scan = scan_storage.as_mut_ptr().cast::<u16>();
            let mut order_storage = core::mem::MaybeUninit::<[u16; TILE]>::uninit();
            let order = order_storage.as_mut_ptr().cast::<u16>();
        }
    }
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        let valid = (len - tile * TILE).min(TILE) as u32;
        stage_keys(args, tile, valid, &keys);
        clumsy_compute::workgroup::shared_barrier();
        TILE_WORK_ITEMS.for_each_item(|local_id| count_chunk(shift, valid, local_id, &keys, &counts));
        clumsy_compute::workgroup::shared_barrier();
        scan_columns(&counts, &scan);
        // Where each digit's run starts within the tile, the inclusive totals of the
        // digits before it, and where it goes in the output less that start.
        let mut starts = [0u32; DIGITS];
        let mut bases = [0u32; DIGITS];
        let mut run = 0;
        while run < DIGITS {
            if run > 0 {
                starts[run] = starts[run - 1] + u32::from(counts.get((run - 1) * WORKGROUP_SIZE + WORKGROUP_SIZE - 1));
            }
            bases[run] = args.counts().get(run * tiles + tile).wrapping_sub(starts[run]);
            run += 1;
        }
        // Each work item places its chunk's elements at their sorted positions, in order.
        TILE_WORK_ITEMS.for_each_item(|local_id| {
            let start = local_id * PER_WORK_ITEM;
            let end = (start + PER_WORK_ITEM).min(valid);
            let mut at = start;
            while at < end {
                let digit = digit(keys.get(Elements32(at)), shift);
                let slot = scan.offset_by(Elements32(digit * WORKGROUP_SIZE as u32 + local_id));
                let rank = slot.load::<u16>();
                let start = starts[digit as usize];
                let position = start + u32::from(rank);
                #[cfg(debug_assertions)]
                assert!(
                    position < valid,
                    "radix scatter order: shift={shift} tile={tile} local_id={local_id} digit={digit} start={start} rank={rank} valid={valid}"
                );
                slot.store(rank + 1);
                order.set(Elements32(position), at as u16);
                at += 1;
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        // Consecutive sorted positions of one digit go to consecutive destinations.
        TILE_WORK_ITEMS.for_each_item(|local_id| {
            let mut position = local_id;
            while position < valid {
                let at = u32::from(order.get(Elements32(position)));
                #[cfg(debug_assertions)]
                assert!(
                    at < valid,
                    "radix scatter input: shift={shift} tile={tile} position={position} at={at} valid={valid}"
                );
                let key = keys.get(Elements32(at));
                let digit = digit(key, shift);
                let base = bases[digit as usize];
                let destination = base.wrapping_add(position) as usize;
                #[cfg(debug_assertions)]
                assert!(
                    destination < len,
                    "radix scatter destination: shift={shift} tile={tile} position={position} at={at} digit={digit} base={base} destination={destination} len={len}"
                );
                args.out_keys().set(destination, key);
                args.out_values().set(destination, args.values().get(tile * TILE + at as usize));
                position += WORKGROUP_SIZE as u32;
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        tile += execution::num_workgroups_x() as usize;
    }
}

#[cfg(all(test, clumsy_host))]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn radix_pass_preserves_stable_order_across_a_partial_tile() {
        const LEN: usize = TILE + 17;
        let keys: [u32; LEN] = core::array::from_fn(|i| (i * 7 % DIGITS) as u32);
        let values: [u32; LEN] = core::array::from_fn(|i| i as u32);
        let mut out_keys = [u32::MAX; LEN];
        let mut out_values = [u32::MAX; LEN];
        let mut counts = [0; 2 * DIGITS];
        let args = SortArgs {
            keys: Global::from(&keys[..]),
            values: Global::from(&values[..]),
            out_keys: Global::from(&mut out_keys[..]),
            out_values: Global::from(&mut out_values[..]),
            counts: Global::from(&mut counts[..]),
            len: LEN as u64,
            shift: 0,
            reserved: [0; _],
        };
        unsafe {
            count(&args);
            scan(&args);
            scatter(&args);
        }
        let mut expected = values;
        expected.sort_by_key(|&i| keys[i as usize]);
        assert_eq!(out_values, expected);
        assert_eq!(out_keys, expected.map(|i| keys[i as usize]));
    }

    #[cfg(debug_assertions)]
    #[test]
    fn invalid_scanned_offset_panics_before_writing_outputs() {
        let keys = [0u32];
        let values = [7u32];
        let mut out_keys = [11u32];
        let mut out_values = [13u32];
        let mut counts = [1u32; DIGITS];
        counts[0] = u32::MAX;
        let args = SortArgs {
            keys: Global::from(&keys[..]),
            values: Global::from(&values[..]),
            out_keys: Global::from(&mut out_keys[..]),
            out_values: Global::from(&mut out_values[..]),
            counts: Global::from(&mut counts[..]),
            len: 1,
            shift: 0,
            reserved: [0; _],
        };
        let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            scatter(&args);
        }))
        .unwrap_err();
        let message = error.downcast_ref::<std::string::String>().unwrap();
        assert!(message.contains("radix scatter destination:"));
        assert!(message.contains("destination=4294967295 len=1"));
        assert_eq!((out_keys, out_values), ([11], [13]));
    }
}
