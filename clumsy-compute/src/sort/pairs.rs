//! Stable byte radix for standalone `u32` pairs. Sort a few tiles locally
//! and merge their runs. For larger inputs count all byte positions once:
//! permuting keys changes tile histograms, but not the global digit bases.
//!
//! Subgroup ranking and prefix lookback adapted from AMD rocPRIM (MIT).
//! See THIRD_PARTY_NOTICES.md and LICENSE-ROCPRIM.
use super::{
    TILE,
    WORKGROUP_SIZE,
};
use crate::execution;
use crate::launch::Backend;
#[cfg(clumsy_host)]
use crate::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use crate::memory::{
    AtomicOp,
    Global,
    LaunchShared,
    Memory,
    ReadWrite,
    RelativeOffset::Elements32,
    Scope,
    WorkgroupScratch,
};
use crate::subgroup::{
    DEFAULT_LANES,
    SubgroupValue,
};
use crate::workgroup::{
    WorkItemDomain,
    Workgroup,
    shared_barrier,
};
use core::sync::atomic::Ordering::Relaxed;

pub const BITS: u32 = 8;
const BINS: usize = 1 << BITS;
const PLACES: usize = 32 / BITS as usize;
const ITEMS: usize = TILE / WORKGROUP_SIZE;
const WORKERS: WorkItemDomain = WorkItemDomain::Full(WORKGROUP_SIZE as u32);
const WAVES: usize = WORKGROUP_SIZE / DEFAULT_LANES;
const STRIPES: usize = 4;
const HIST: LaunchShared<u32> = LaunchShared::first(STRIPES * PLACES * BINS);
const SUMS: LaunchShared<u32> = LaunchShared::first(WORKGROUP_SIZE / 32);
// Reuse the wave counters for the sorted tile. Only the output bases survive.
const EXCHANGE: LaunchShared<u32> = LaunchShared::first(2 * TILE + BINS);
const _: () = {
    assert!(WORKGROUP_SIZE == BINS);
    assert!((WAVES + 1) * BINS + SUMS.len() <= 2 * TILE);
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct PairArgs {
    pub keys: Global<u32>,
    pub values: Global<u32>,
    pub out_keys: Global<u32, ReadWrite>,
    pub out_values: Global<u32, ReadWrite>,
    pub counts: Global<u32, ReadWrite>,
    pub len: u64,
    pub shift: u32,
    pub key_bits: u32,
}

// One ticket counter, 256 global bases, then a digit row per tile. Each
// byte owns its rows across launches; no clearing between passes is needed.
#[inline(always)]
fn stride(tiles: usize) -> usize {
    1 + BINS + tiles * BINS
}

/// Largest input sorted as independent runs and at most one merge. Each
/// key needs a search in every other run. At twelve tiles that work starts
/// to outweigh the launch savings on SM89. On gfx1201 the merge still
/// wins at sixteen tiles. CPU uses the shorter search bound.
pub const fn local_limit(backend: Option<Backend>) -> usize {
    match backend {
        Some(Backend::Hip) => 16 * TILE,
        _ => 11 * TILE,
    }
}

/// Scratch in u32 words sufficient for any width and owner. Use the
/// shorter merge limit so the same workspace also covers CUDA and CPU.
pub fn count_words(len: usize) -> usize {
    if len <= local_limit(None) {
        0
    } else {
        PLACES * stride(len.div_ceil(TILE))
    }
}

#[inline(always)]
fn mask(bits: u32, shift: u32) -> u32 {
    // A request for e.g. 9 bits compares 12, not 9 or 16.
    if bits <= shift + 4 { 15 } else { 255 }
}

#[clumsy_compute::kernel(plan)]
fn plan(args: &PairArgs, context: &LaunchContext<'_>, groups: u64, shared: usize, local: bool) -> PlanResult {
    if !(1..=32).contains(&args.key_bits) || args.shift >= args.key_bits || !args.shift.is_multiple_of(BITS) {
        return Err(LaunchError::InvalidWork("invalid pair sort digit"));
    }
    if args.len > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more pairs than 32-bit counts hold"));
    }
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if local != (args.len <= local_limit(Some(context.gpu.backend)) as u64) || (local && args.shift != 0) {
        return Err(LaunchError::InvalidWork("wrong pair sort schedule"));
    }
    if groups > u64::from(context.gpu.max_grid(0, WORKGROUP_SIZE as u32)) {
        return Err(LaunchError::InvalidGeometry("more groups than the grid allows"));
    }
    let config = LaunchConfig {
        workgroup_count: [groups as u32, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: shared,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: groups,
    }))
}

#[clumsy_compute::kernel(plan)]
pub fn histogram_plan(args: &PairArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(args, context, args.len.div_ceil(TILE as u64), HIST.end(), false)
}

#[clumsy_compute::kernel(plan)]
pub fn offsets_plan(args: &PairArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(
        args,
        context,
        u64::from(args.key_bits.div_ceil(BITS)),
        SUMS.end(),
        false,
    )
}

#[clumsy_compute::kernel(plan)]
pub fn sweep_plan(args: &PairArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(args, context, args.len.div_ceil(TILE as u64), EXCHANGE.end(), false)
}

#[clumsy_compute::kernel(plan)]
pub fn runs_plan(args: &PairArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(args, context, args.len.div_ceil(TILE as u64), EXCHANGE.end(), true)
}

#[clumsy_compute::kernel(plan)]
pub fn merge_plan(args: &PairArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(args, context, args.len.div_ceil(WORKGROUP_SIZE as u64), 0, true)
}

/// Count all active digits of each input tile in one traversal.
/// # Safety
/// Multiple tiles, `len` readable keys and `count_words(len)` disjoint writable
/// words. Launch with `histogram_plan`; all workers participate.
#[inline(always)]
pub unsafe fn histogram(args: &impl PairArgsView) {
    let len = args.len() as usize;
    let tiles = len.div_ceil(TILE);
    let places = args.key_bits().div_ceil(BITS) as usize;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < tiles {
        HIST.with_scratch::<{ HIST.len() }>(
            #[inline(always)]
            |bins| {
                WORKERS.for_each_item(|id| {
                    for j in 0..places * STRIPES {
                        bins.set(j * BINS + id as usize, 0);
                    }
                });
                shared_barrier();
                WORKERS.for_each_item(|id| {
                    let stripe = id % STRIPES as u32;
                    let base = tile * TILE;
                    let mut i = id as usize;
                    while i < (len - base).min(TILE) {
                        let key = args.keys().get(base + i);
                        #[rustc_unroll(full)]
                        for place in 0..PLACES {
                            if place < places {
                                let shift = place as u32 * BITS;
                                let digit = (key >> shift) & mask(args.key_bits(), shift);
                                let at = (place as u32 * BINS as u32 + digit) * STRIPES as u32 + stripe;
                                bins.offset_by(Elements32(at))
                                    .atomic_rmw(AtomicOp::Add, 1, Relaxed, Scope::Workgroup);
                            }
                        }
                        i += WORKGROUP_SIZE;
                    }
                });
                shared_barrier();
                WORKERS.for_each_item(|id| {
                    for place in 0..places {
                        let mut sum = 0;
                        for stripe in 0..STRIPES {
                            sum += bins.get((place * BINS + id as usize) * STRIPES + stripe);
                        }
                        args.counts()
                            .set(place * stride(tiles) + 1 + BINS + tile * BINS + id as usize, sum);
                    }
                });
            },
        );
        tile += execution::num_workgroups_x() as usize;
    }
}

#[derive(Clone, Copy)]
struct Lane<const N: usize> {
    keys: [u32; N],
    values: [u32; N],
    ranks: [u32; N],
    count: u32,
    start: u32,
}

impl<const N: usize> Lane<N> {
    const EMPTY: Self = Self {
        keys: [u32::MAX; N],
        values: [0; N],
        ranks: [0; N],
        count: 0,
        start: 0,
    };
}

// One lane per digit. Scan each 32-lane segment, then add its predecessors.
#[inline(always)]
unsafe fn scan<const N: usize>(workers: &mut Workgroup<Lane<N>, WORKGROUP_SIZE>, sums: WorkgroupScratch<u32>) {
    workers.subgroup(
        |s| s.count,
        #[inline(always)]
        |mut v| {
            #[rustc_unroll(full)]
            for bit in 0..5 {
                let step = 1 << bit;
                let prev = v.shuffle_up::<32>(SubgroupValue::full_mask(), SubgroupValue::splat(step));
                v = v + prev.zip(SubgroupValue::lanes(), |x, lane| if lane % 32 >= step { x } else { 0 });
            }
            v
        },
        |s, inclusive| s.start = inclusive - s.count,
    );
    workers.phase_linear(|id, s| {
        if id % 32 == 31 {
            sums.set(Elements32(id / 32), s.start + s.count);
        }
    });
    shared_barrier();
    workers.phase_linear(|id, s| {
        #[rustc_unroll(full)]
        for segment in 0..WORKGROUP_SIZE / 32 {
            let total = sums.get(segment);
            if segment < id as usize / 32 {
                s.start += total;
            }
        }
    });
}

/// One workgroup per byte position, one lane per digit.
/// # Safety
/// Launch with `offsets_plan` after `histogram`, with the same scratch and shape.
#[inline(always)]
pub unsafe fn offsets(args: &impl PairArgsView) {
    let tiles = (args.len() as usize).div_ceil(TILE);
    let mut place = execution::workgroup_id_x() as usize;
    while place < args.key_bits().div_ceil(BITS) as usize {
        let counts = args.counts().offset_elements(place * stride(tiles));
        if execution::local_id_x() == 0 {
            counts.set(0, 0);
        }
        let mut workers = Workgroup::<_, WORKGROUP_SIZE>::new(Lane::<0>::EMPTY);
        workers.phase_linear(|id, s| {
            for tile in 0..tiles {
                s.count += counts.get(1 + BINS + tile * BINS + id as usize);
            }
        });
        SUMS.with_scratch::<{ SUMS.len() }>(|sums| scan(&mut workers, sums));
        workers.phase_linear(|id, s| counts.set(1 + id as usize, s.start));
        place += execution::num_workgroups_x() as usize;
    }
}

// Within a wave, match just the eight digit bits. HIP's general match_any
// visits every active lane, whereas each ballot here eliminates all lanes
// differing at that bit. CUDA has a native match instruction.
#[inline(always)]
unsafe fn peers(digits: SubgroupValue<u32>) -> SubgroupValue<u32> {
    #[cfg(clumsy_hip)]
    let masks = {
        let mut masks = SubgroupValue::full_mask();
        #[rustc_unroll(full)]
        for bit in 0..BITS {
            let set = digits.map(|digit| digit & (1 << bit) != 0);
            let ones = set.ballot(SubgroupValue::full_mask());
            masks = masks & set.select(ones, !ones);
        }
        masks
    };
    #[cfg(not(clumsy_hip))]
    let masks = digits.match_any(SubgroupValue::full_mask());
    masks.zip(SubgroupValue::lanes(), |mask, lane| {
        let earlier = (mask & ((1 << lane) - 1)).count_ones();
        earlier | (mask.count_ones() << 16)
    })
}

#[inline(always)]
unsafe fn sync_counters() {
    #[cfg(clumsy_cuda)]
    crate::subgroup::sync(crate::subgroup::FULL_MASK);
    // On HIP order only LDS; a general subgroup fence orders global data too.
    #[cfg(not(clumsy_cuda))]
    shared_barrier();
}

// Pad the digit stride so adjacent digits don't all hit the same LDS banks.
#[inline(always)]
fn slot(digit: u32, wave: u32) -> crate::memory::RelativeOffset {
    Elements32(digit * (WAVES + 1) as u32 + wave)
}

#[inline(always)]
unsafe fn rank<const N: usize>(
    workers: &mut Workgroup<Lane<N>, WORKGROUP_SIZE>,
    scratch: WorkgroupScratch<u32>,
    shift: u32,
    mask: u32,
) {
    WORKERS.for_each_item(|id| {
        for wave in 0..WAVES {
            scratch.set(slot(id, wave as u32), 0);
        }
    });
    shared_barrier();
    #[rustc_unroll(full)]
    for item in 0..N {
        workers.subgroup(
            |s| (s.keys[item] >> shift) & mask,
            |d| peers(d),
            |s, p| s.ranks[item] = p,
        );
        workers.phase_linear(
            #[inline(always)]
            |id, s| {
                let digit = (s.keys[item] >> shift) & mask;
                let previous = scratch.get(slot(digit, id / DEFAULT_LANES as u32));
                let earlier = s.ranks[item] & 0xffff;
                s.count = if earlier == 0 {
                    previous + (s.ranks[item] >> 16)
                } else {
                    0
                };
                s.ranks[item] = previous + earlier;
            },
        );
        sync_counters();
        workers.phase_linear(
            #[inline(always)]
            |id, s| {
                if s.count != 0 {
                    let digit = (s.keys[item] >> shift) & mask;
                    scratch.set(slot(digit, id / DEFAULT_LANES as u32), s.count);
                }
            },
        );
        sync_counters();
    }
    shared_barrier();
    workers.phase_linear(|id, s| {
        s.count = 0;
        #[rustc_unroll(full)]
        for wave in 0..WAVES {
            let at = slot(id, wave as u32);
            let n = scratch.get(at);
            scratch.set(at, s.count);
            s.count += n;
        }
    });
    scan(workers, scratch.offset_elements((WAVES + 1) * BINS));
    workers.phase_linear(|id, s| {
        for wave in 0..WAVES {
            let at = slot(id, wave as u32);
            scratch.set(at, scratch.get(at) + s.start);
        }
    });
    shared_barrier();
    workers.phase_linear(
        #[inline(always)]
        |id, s| {
            #[rustc_unroll(full)]
            for item in 0..N {
                let digit = (s.keys[item] >> shift) & mask;
                s.ranks[item] += scratch.get(slot(digit, id / DEFAULT_LANES as u32));
            }
        },
    );
    shared_barrier();
}

// Original histogram words (0..=TILE) are empty lookback slots. Publish
// count and tag in *one* device atomic; no other memory is communicated.
const PARTIAL: u32 = TILE as u32 + 1;
const COMPLETE: u32 = PARTIAL * 2;

#[inline(always)]
unsafe fn lookback(
    rows: impl Memory<u32, Access: crate::memory::Writable>,
    tile: usize,
    digit: usize,
    count: u32,
) -> u32 {
    let here = rows.offset_elements(tile * BINS + digit);
    here.atomic_store(PARTIAL + count, Relaxed, Scope::Device);
    let mut before = 0;
    let mut previous = tile;
    while previous != 0 {
        previous -= 1;
        let slot = rows.offset_elements(previous * BINS + digit);
        let mut word = slot.atomic_load(Relaxed, Scope::Device);
        while word < PARTIAL {
            word = slot.atomic_load(Relaxed, Scope::Device);
        }
        if word >= COMPLETE {
            before += word - COMPLETE;
            break;
        }
        before += word - PARTIAL;
    }
    // Near u32::MAX there may be no room for the tag. The local count is
    // already published; a successor simply looks one row further back.
    if let Some(inclusive) = before.checked_add(COMPLETE + count) {
        here.atomic_store(inclusive, Relaxed, Scope::Device);
    }
    before
}

#[inline(always)]
fn striped<const N: usize>(id: u32, item: usize) -> u32 {
    let width = DEFAULT_LANES as u32;
    (id / width * N as u32 + item as u32) * width + id % width
}

#[inline(always)]
unsafe fn sort_tile<const N: usize, const LOCAL: bool>(
    args: &impl PairArgsView,
    scratch: WorkgroupScratch<u32>,
    tile: usize,
) {
    let base = tile * TILE;
    let valid = (args.len() as usize - base).min(TILE) as u32;
    let mut workers = Workgroup::<_, WORKGROUP_SIZE>::new(Lane::<N>::EMPTY);
    workers.phase_linear(
        #[inline(always)]
        |id, s| {
            #[rustc_unroll(full)]
            for i in 0..N {
                let at = striped::<N>(id, i);
                // Padding follows even real MAX keys by stability, on every pass.
                if at < valid {
                    s.keys[i] = args.keys().get(base + at as usize);
                    s.values[i] = args.values().get(base + at as usize);
                }
            }
        },
    );
    let mut shift = args.shift();
    loop {
        let digit_mask = mask(args.key_bits(), shift);
        rank(&mut workers, scratch, shift, digit_mask);
        workers.phase_linear(
            #[inline(always)]
            |_, s| {
                #[rustc_unroll(full)]
                for i in 0..N {
                    scratch.set(Elements32(s.ranks[i]), s.keys[i]);
                    scratch.set(Elements32(TILE as u32 + s.ranks[i]), s.values[i]);
                }
            },
        );
        if !LOCAL {
            let counts = args
                .counts()
                .offset_elements(shift as usize / 8 * stride((args.len() as usize).div_ceil(TILE)));
            workers.phase_linear(
                #[inline(always)]
                |id, s| {
                    let d = id as usize;
                    let prior = lookback(counts.offset_elements(1 + BINS), tile, d, s.count);
                    // The shared rank already includes the tile's smaller digits.
                    scratch.set(2 * TILE + d, (counts.get(1 + d) + prior).wrapping_sub(s.start));
                },
            );
        }
        shared_barrier();
        let done = !LOCAL || shift + BITS >= args.key_bits();
        workers.phase_linear(
            #[inline(always)]
            |id, s| {
                #[rustc_unroll(full)]
                for i in 0..N {
                    let pos = striped::<N>(id, i);
                    let key = scratch.get(Elements32(pos));
                    let value = scratch.get(Elements32(TILE as u32 + pos));
                    if !done {
                        s.keys[i] = key;
                        s.values[i] = value;
                    } else if pos < valid {
                        let dst = if LOCAL {
                            base as u32 + pos
                        } else {
                            let digit = (key >> shift) & digit_mask;
                            pos.wrapping_add(scratch.get(Elements32(2 * TILE as u32 + digit)))
                        };
                        args.out_keys().set(dst as usize, key);
                        args.out_values().set(dst as usize, value);
                    }
                }
            },
        );
        if done {
            break;
        }
        shared_barrier();
        shift += BITS;
    }
}

/// Sort each tile independently, retaining intermediate digits in the workgroup.
/// # Safety
/// Launch with `runs_plan`, `len` readable pairs and disjoint space for as
/// many output pairs. All work-items participate.
#[inline(always)]
pub unsafe fn runs(args: &impl PairArgsView) {
    let len = args.len() as usize;
    EXCHANGE.with_scratch::<{ EXCHANGE.len() }>(
        #[inline(always)]
        |scratch| {
            if len <= WORKGROUP_SIZE {
                sort_tile::<1, true>(args, scratch, 0);
                return;
            }
            let mut tile = execution::workgroup_id_x() as usize;
            while tile < len.div_ceil(TILE) {
                sort_tile::<ITEMS, true>(args, scratch, tile);
                tile += execution::num_workgroups_x() as usize;
            }
        },
    );
}

/// Rank each pair against all the other sorted tiles in parallel.
/// # Safety
/// Launch with `merge_plan` on the `len` pairs produced by `runs` for this
/// width, with disjoint output space for `len` pairs.
#[inline(always)]
pub unsafe fn merge(args: &impl PairArgsView) {
    let len = args.len() as u32;
    let mask = u32::MAX >> (32 - args.key_bits().next_multiple_of(4));
    let mut at = execution::global_id_x() as u32;
    while at < len {
        let key = args.keys().get(Elements32(at));
        let value = args.values().get(Elements32(at));
        let digit = key & mask;
        let own = at / TILE as u32 * TILE as u32;
        let mut rank = at - own;
        let mut first = 0;
        while first < len {
            if first != own {
                let mut low = first;
                let mut high = (first + TILE as u32).min(len);
                while low < high {
                    let mid = low + (high - low) / 2;
                    let peer = args.keys().get(Elements32(mid)) & mask;
                    // Equal keys precede us only if the run preceded ours.
                    if peer < digit || (first < own && peer == digit) {
                        low = mid + 1;
                    } else {
                        high = mid;
                    }
                }
                rank += low - first;
            }
            first += TILE as u32;
        }
        args.out_keys().set(Elements32(rank), key);
        args.out_values().set(Elements32(rank), value);
        at += execution::global_size_x() as u32;
    }
}

/// One stable digit pass with lookback across the grid.
/// # Safety
/// `len` pairs in each of two disjoint buffers, shift zero for the first
/// pass, then alternate buffers. `histogram` and `offsets`
/// must have initialized disjoint scratch for this sort, one use per byte.
/// All work-items participate using `sweep_plan`.
#[inline(always)]
pub unsafe fn sweep(args: &impl PairArgsView) {
    let len = args.len() as usize;
    let tiles = len.div_ceil(TILE);
    EXCHANGE.with_scratch::<{ EXCHANGE.len() }>(
        #[inline(always)]
        |scratch| {
            let ticket = args.counts().offset_elements(args.shift() as usize / 8 * stride(tiles));
            let mut group = execution::workgroup_id_x() as usize;
            while group < tiles {
                // Take a logical tile only once resident. Every predecessor has
                // started, independent of the scheduler's physical block order.
                if execution::local_id_x() == 0 {
                    scratch.set(0, ticket.atomic_rmw(AtomicOp::Add, 1, Relaxed, Scope::Device));
                }
                shared_barrier();
                let tile = scratch.get(0) as usize;
                shared_barrier();
                sort_tile::<ITEMS, false>(args, scratch, tile);
                group += execution::num_workgroups_x() as usize;
            }
        },
    );
}
