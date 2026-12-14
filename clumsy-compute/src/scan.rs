//! Exclusive prefix sum of `u32` words in place, three phases: every tile's
//! sum, one workgroup scanning the tile sums (and leaving the grand total after
//! them), then every tile rescanned from its offset. A workgroup covers tiles in a
//! grid stride; within a tile each of `WORKGROUP_SIZE` work items owns
//! `PER_WORK_ITEM` consecutive words, so the CPU's single thread runs them all in
//! order and per-work-item state lives in shared memory (stack arrays on the CPU).
//! The kernel crates that link this module export the phases as entries.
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
    Writable,
};

/// Workgroup size shared by all scan phases.
pub const WORKGROUP_SIZE: usize = 256;
/// Consecutive words each work item owns within a tile.
pub const PER_WORK_ITEM: u32 = 16;
/// Words per tile.
pub const TILE: usize = WORKGROUP_SIZE * PER_WORK_ITEM as usize;

/// `len` words scanned in place; `sums` holds one word per tile and, after
/// the tile scan, the total of every word after them. The words are counts
/// whose total the caller keeps within `u32`: the launch plan checks `len`
/// only, and a larger total does not produce valid offsets.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct ScanArgs {
    pub words: Global<u32, ReadWrite>,
    pub sums: Global<u32, ReadWrite>,
    pub len: u64,
}
impl ScanArgs {
    /// Tiles the words split into; the last may be partial.
    pub fn tiles(&self) -> u64 {
        self.len.div_ceil(TILE as u64)
    }
    /// Words `sums` needs: the tiles and the total.
    pub fn sum_words(&self) -> u64 {
        self.tiles() + 1
    }
}

/// The two buffers of the ping-pong workgroup scan and the carry between chunks.
pub const CHUNK_A: LaunchShared<u32> = LaunchShared::first(WORKGROUP_SIZE);
pub const CHUNK_B: LaunchShared<u32> = LaunchShared::after(&CHUNK_A, WORKGROUP_SIZE);
pub const CARRY: LaunchShared<u32> = LaunchShared::after(&CHUNK_B, 1);
/// Shared memory every entry needs.
pub const SHARED: usize = CARRY.end();

#[clumsy_compute::kernel(plan)]
fn check(args: &ScanArgs) -> Result<(), LaunchError> {
    if args.len > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more words than 32-bit positions"));
    }
    Ok(())
}
#[clumsy_compute::kernel(plan)]
fn tile_plan(args: &ScanArgs, gpu: &Gpu) -> PlanResult {
    check(args)?;
    let tiles = args.tiles();
    if tiles == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let grid = tiles
        .min(u64::from(gpu.max_grid(0, WORKGROUP_SIZE as u32)))
        .min(u64::from(gpu.compute_unit_count) * 8)
        .max(1);
    let config = LaunchConfig {
        workgroup_count: [grid as u32, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: SHARED,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: tiles,
    }))
}
/// Workgroups over the tiles, each summing the tiles it covers.
#[clumsy_compute::kernel(plan)]
pub fn sums_plan(args: &ScanArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    tile_plan(args, gpu)
}
/// One workgroup scanning the tile sums; it runs for no words too, to write the zero total.
#[clumsy_compute::kernel(plan)]
pub fn tiles_plan(args: &ScanArgs, _: &(), _: &LaunchContext<'_>) -> PlanResult {
    check(args)?;
    let config = LaunchConfig {
        workgroup_count: [1, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: SHARED,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan { config, work_items: 1 }))
}
/// Workgroups over the tiles, each rescanning the tiles it covers from their offsets.
#[clumsy_compute::kernel(plan)]
pub fn apply_plan(args: &ScanArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    tile_plan(args, gpu)
}

/// Run `body` for every work item of the workgroup's tile.
#[inline(always)]
pub fn for_each_item(body: impl FnMut(u32)) {
    crate::workgroup::WorkItemDomain::Virtual(WORKGROUP_SIZE as u32).for_each_item(body);
}

/// Inclusive scan of the `WORKGROUP_SIZE` words in `a` across the workgroup, Hillis-Steele
/// with `b` as the other buffer; the result is in `a`.
/// # Safety
/// Every work item of the workgroup reaches the barriers. `a` contains WORKGROUP_SIZE initialized
/// words and disjoint `b` provides writable scratch of the same extent. Both
/// are workgroup-shared memory on a GPU (or the CPU caller's local storage).
/// Global publication belongs to the caller
/// at the dispatch or grid boundary. This helper is only used by this module.
#[inline(always)]
unsafe fn workgroup_scan<M: Memory<u32, Access: Writable>>(a: &M, b: &M) {
    const { assert!(WORKGROUP_SIZE.is_power_of_two() && WORKGROUP_SIZE.trailing_zeros().is_multiple_of(2)) };
    let mut step = 0;
    while step < WORKGROUP_SIZE.trailing_zeros() {
        let distance = 1u32 << step;
        let (source, target) = if step.is_multiple_of(2) { (a, b) } else { (b, a) };
        for_each_item(|local_id| {
            let mut value = source.get(Elements32(local_id));
            if local_id >= distance {
                value += source.get(Elements32(local_id - distance));
            }
            target.set(Elements32(local_id), value);
        });
        clumsy_compute::workgroup::shared_barrier();
        step += 1;
    }
}

// The sum of the words the work item owns in the tile.
#[inline(always)]
unsafe fn own_sum(words: &impl Memory<u32>, tile: usize, valid: u32, local_id: u32) -> u32 {
    let start = local_id * PER_WORK_ITEM;
    let end = (start + PER_WORK_ITEM).min(valid);
    let mut sum = 0u32;
    let mut at = start;
    while at < end {
        sum += words.get(tile * TILE + at as usize);
        at += 1;
    }
    sum
}

/// # Safety
/// `words` addresses `len` readable words and `sums` `sum_words()` writable
/// words disjoint from them; every work item of a workgroup reaches the barriers; the
/// launch sized shared memory to `SHARED`.
#[inline(always)]
pub unsafe fn sums(args: &impl ScanArgsView) {
    let len = args.len() as usize;
    let tiles = len.div_ceil(TILE);
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let a = CHUNK_A.view();
            let b = CHUNK_B.view();
        } else {
            let mut a_storage = core::mem::MaybeUninit::<[u32; WORKGROUP_SIZE]>::uninit();
            let a = a_storage.as_mut_ptr().cast::<u32>();
            let mut b_storage = core::mem::MaybeUninit::<[u32; WORKGROUP_SIZE]>::uninit();
            let b = b_storage.as_mut_ptr().cast::<u32>();
        }
    }
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        let valid = (len - tile * TILE).min(TILE) as u32;
        for_each_item(|local_id| a.set(Elements32(local_id), own_sum(&args.words(), tile, valid, local_id)));
        clumsy_compute::workgroup::shared_barrier();
        workgroup_scan(&a, &b);
        for_each_item(|local_id| {
            if local_id == 0 {
                args.sums().set(tile, a.get(WORKGROUP_SIZE - 1));
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        tile += execution::num_workgroups_x() as usize;
    }
}

/// Exclusive scan of the tile sums in place, `WORKGROUP_SIZE` at a time with the
/// carry in shared memory, then the total after them.
/// # Safety
/// `sums` addresses `sum_words()` writable words; one workgroup runs this entry and
/// every work item reaches the barriers; the launch sized shared memory to `SHARED`.
#[inline(always)]
pub unsafe fn tiles(args: &impl ScanArgsView) {
    let tiles = args.len().div_ceil(TILE as u64) as usize;
    scan_chunks::<true>(args.sums(), tiles);
}

/// Exclusive scan in place. When `TOTAL` is set the caller supplies one extra
/// word for the trailing total. All work items in the workgroup must participate.
#[inline(always)]
pub(crate) unsafe fn scan_chunks<const TOTAL: bool>(words: impl Memory<u32, Access: Writable>, len: usize) {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let a = CHUNK_A.view();
            let b = CHUNK_B.view();
            let carry = CARRY.view();
        } else {
            let mut a_storage = core::mem::MaybeUninit::<[u32; WORKGROUP_SIZE]>::uninit();
            let a = a_storage.as_mut_ptr().cast::<u32>();
            let mut b_storage = core::mem::MaybeUninit::<[u32; WORKGROUP_SIZE]>::uninit();
            let b = b_storage.as_mut_ptr().cast::<u32>();
            let mut carry_storage = core::mem::MaybeUninit::<[u32; 1]>::uninit();
            let carry = carry_storage.as_mut_ptr().cast::<u32>();
        }
    }
    for_each_item(|local_id| {
        if local_id == 0 {
            carry.store(0u32);
        }
    });
    clumsy_compute::workgroup::shared_barrier();
    let mut base = 0;
    while base < len {
        let valid = (len - base).min(WORKGROUP_SIZE) as u32;
        for_each_item(|local_id| {
            let value = if local_id < valid {
                words.get(base + local_id as usize)
            } else {
                0
            };
            a.set(Elements32(local_id), value);
        });
        clumsy_compute::workgroup::shared_barrier();
        workgroup_scan(&a, &b);
        // The previous inclusive prefix is this worker's exclusive prefix.
        // `a` remains unchanged until all workers have published their words.
        let offset = carry.load::<u32>();
        for_each_item(|local_id| {
            if local_id < valid {
                let at = base + local_id as usize;
                let prefix = if local_id == 0 {
                    0
                } else {
                    a.get(Elements32(local_id - 1))
                };
                words.set(at, offset + prefix);
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        for_each_item(|local_id| {
            if local_id == 0 {
                carry.store(offset + a.get(Elements32(valid - 1)));
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        base += WORKGROUP_SIZE;
    }
    if TOTAL {
        for_each_item(|local_id| {
            if local_id == 0 {
                words.set(len, carry.load::<u32>());
            }
        });
    }
}

#[cfg(all(test, not(any(clumsy_cuda, clumsy_hip))))]
mod tests {
    extern crate std;
    use super::*;

    fn check_chunks<const TOTAL: bool>(len: usize, maximum: bool) {
        const GUARD: usize = 8;
        const CANARY: u32 = 0xa5a5_5a5a;
        let mut words = std::vec![CANARY; GUARD + len + usize::from(TOTAL) + GUARD];
        let mut expected = std::vec::Vec::with_capacity(len);
        let mut sum = 0u64;
        for index in 0..len {
            let value = if maximum {
                if index == 0 {
                    u32::MAX - 31
                } else if index + 1 == len {
                    31
                } else {
                    0
                }
            } else {
                ((index * 7 + index / 13) % 5) as u32
            };
            expected.push(sum as u32);
            sum += u64::from(value);
            words[GUARD + index] = value;
        }
        let total = u32::try_from(sum).unwrap();
        // The interior contains every initialized input and, for TOTAL, a
        // separate writable total slot. CPU virtual workers cover all chunks.
        unsafe { scan_chunks::<TOTAL>(words.as_mut_ptr().add(GUARD), len) };
        assert_eq!(&words[GUARD..GUARD + len], expected);
        if TOTAL {
            assert_eq!(words[GUARD + len], total);
        }
        assert!(words[..GUARD].iter().all(|&word| word == CANARY));
        assert!(
            words[GUARD + len + usize::from(TOTAL)..]
                .iter()
                .all(|&word| word == CANARY)
        );
    }

    #[test]
    fn chunk_prefixes_preserve_carry_total_and_guards() {
        for len in [
            0,
            1,
            WORKGROUP_SIZE - 1,
            WORKGROUP_SIZE,
            WORKGROUP_SIZE + 1,
            3 * WORKGROUP_SIZE + 17,
        ] {
            check_chunks::<false>(len, false);
            check_chunks::<true>(len, false);
        }
    }

    #[test]
    fn chunk_prefixes_accept_the_maximum_total() {
        check_chunks::<false>(WORKGROUP_SIZE + 1, true);
        check_chunks::<true>(WORKGROUP_SIZE + 1, true);
    }
}

/// # Safety
/// `words` addresses `len` writable words and disjoint `sums` the scanned tile offsets;
/// every work item of a workgroup reaches the barriers; the launch sized shared memory to `SHARED`.
#[inline(always)]
pub unsafe fn apply(args: &impl ScanArgsView) {
    let len = args.len() as usize;
    let tiles = len.div_ceil(TILE);
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let a = CHUNK_A.view();
            let b = CHUNK_B.view();
        } else {
            let mut a_storage = core::mem::MaybeUninit::<[u32; WORKGROUP_SIZE]>::uninit();
            let a = a_storage.as_mut_ptr().cast::<u32>();
            let mut b_storage = core::mem::MaybeUninit::<[u32; WORKGROUP_SIZE]>::uninit();
            let b = b_storage.as_mut_ptr().cast::<u32>();
        }
    }
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        let valid = (len - tile * TILE).min(TILE) as u32;
        for_each_item(|local_id| a.set(Elements32(local_id), own_sum(&args.words(), tile, valid, local_id)));
        clumsy_compute::workgroup::shared_barrier();
        workgroup_scan(&a, &b);
        let offset = args.sums().get(tile);
        for_each_item(|local_id| {
            let start = local_id * PER_WORK_ITEM;
            let end = (start + PER_WORK_ITEM).min(valid);
            // The work item's words start where the earlier work items' sums end.
            // The completed inclusive scan already holds that prefix; `a`
            // stays unchanged until every work item finishes this tile.
            let mut running = offset
                + if local_id == 0 {
                    0
                } else {
                    a.get(Elements32(local_id - 1))
                };
            let mut at = start;
            while at < end {
                let slot = args.words().offset_elements(tile * TILE + at as usize);
                let word = slot.load::<u32>();
                slot.store(running);
                running += word;
                at += 1;
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        tile += execution::num_workgroups_x() as usize;
    }
}
