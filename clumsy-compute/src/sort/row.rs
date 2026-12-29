//! Packed row comparison network and register-blocked radix passes.
//! Native workgroups and CPU logical lanes execute the same stages. Packed
//! histogram fields bound each radix tile or sorted seed run to 4096 keys.
//! Barriers publish shared exchanges and protect scratch reuse. Each tile or run has one
//! workgroup owner; no phase consumes another work item's global-memory writes.
use super::SortKey;
use crate::subgroup::SubgroupValue;
use crate::{
    execution,
    memory::{
        Memory,
        RelativeOffset::{
            self,
            Elements32,
        },
        Writable,
    },
    workgroup::{
        self,
        WorkItem,
        Workgroup,
    },
};

/// A comparison tile packs whole power-of-two padded rows, two slots per worker.
pub const NETWORK_KEYS: u32 = 128;
pub const NETWORK_WORKERS: u32 = NETWORK_KEYS / 2;

/// Whether a row fits the comparison network or a register-blocked radix tile.
#[inline(always)]
pub fn tiled(cols: u64) -> bool {
    (2..=4096).contains(&cols)
}

/// Split the largest compact tile across twice as many workers. This keeps
/// the entry's register allocation bounded even when it runs a short network.
#[inline(always)]
pub fn radix_workers<T: SortKey>(cols: u64) -> u32 {
    if T::COMPACT_TILES && cols > 2048 { 256 } else { 128 }
}
/// Sorts dense tiled rows into column indices.
/// # Safety
/// `tiled(cols)` holds. The dense source and output are valid for `rows * cols`
/// elements, disjoint from each other and from the workgroup's launch-shared scratch.
/// Use the argsort tile plan's workgroup dimensions and shared bytes, with a 1-D
/// grid so each row has one owning workgroup. All work items in each workgroup must call
/// this function together with the same arguments; the tile uses workgroup barriers.
#[inline(always)]
pub unsafe fn argsort<T: SortKey>(
    source: impl Memory<T>,
    output: impl Memory<u32, Access: Writable>,
    rows: u64,
    cols: u64,
    flags: u32,
) {
    dispatch::<T, u32, true>(source, output, rows, cols, flags);
}
/// Sorts dense tiled rows into keys.
/// # Safety
/// The extent, disjointness, 1-D row ownership and full-workgroup participation
/// requirements of [`argsort`] apply. Use the keys-only tile plan's workgroup
/// dimensions and shared bytes.
#[inline(always)]
pub unsafe fn keys<T: SortKey>(
    source: impl Memory<T>,
    output: impl Memory<T, Access: Writable>,
    rows: u64,
    cols: u64,
    flags: u32,
) {
    dispatch::<T, T, false>(source, output, rows, cols, flags);
}
#[inline(always)]
unsafe fn dispatch<T: SortKey, U, const INDICES: bool>(
    src: impl Memory<T>,
    dst: impl Memory<U, Access: Writable>,
    row_count: u64,
    columns: u64,
    flags: u32,
) {
    match columns {
        n if n <= u64::from(NETWORK_KEYS) => small::<T, U, INDICES>(src, dst, row_count, columns, flags),
        ..=256 => sort::<T, U, INDICES, 128, 2>(src, dst, row_count, columns, flags),
        257..=512 => sort::<T, U, INDICES, 128, 4>(src, dst, row_count, columns, flags),
        513..=1024 => sort::<T, U, INDICES, 128, 8>(src, dst, row_count, columns, flags),
        1025..=2048 => sort::<T, U, INDICES, 128, 16>(src, dst, row_count, columns, flags),
        n if radix_workers::<T>(n) == 256 => sort::<T, U, INDICES, 256, 16>(src, dst, row_count, columns, flags),
        _ => sort::<T, U, INDICES, 128, 32>(src, dst, row_count, columns, flags),
    }
}
#[inline(always)]
fn padded(index: u32) -> RelativeOffset {
    Elements32(index + index / 32)
}

#[inline(always)]
fn rows() -> (usize, usize) {
    if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (
            execution::workgroup_id_x() as usize,
            execution::num_workgroups_x() as usize,
        )
    } else {
        (0, 1)
    }
}
#[derive(Clone, Copy)]
struct RadixState<B: Copy, const N: usize> {
    keys: [B; N],
    indices: [u32; N],
    ranks: [u32; N],
    segment: [u32; 9],
    total: u32,
    scan: u32,
    earlier: u32,
}

#[derive(Clone, Copy)]
struct NetworkLane<B> {
    slots: [(B, u32); 2],
    peer: (B, u32),
}

const WORKERS: usize = NETWORK_WORKERS as usize;

// Each stripe forms independent 32-column shuffle partitions. Their starting
// columns differ by 64, so all bits used for direction within a partition agree.
#[inline(always)]
unsafe fn network_prefix<T: SortKey, const INDICES: bool>(
    workers: &mut Workgroup<NetworkLane<T::Bits>, WORKERS>,
    capacity: u32,
) -> u32 {
    let mut group = 2;
    while T::COMPACT_TILES && group <= capacity.min(32) {
        let mut distance = group / 2;
        while distance != 0 {
            let members = SubgroupValue::full_mask();
            let mask = SubgroupValue::splat(distance);
            #[rustc_unroll(full)]
            for stripe in 0..2 {
                workers.subgroup(
                    |s| s.slots[stripe].0,
                    |keys| keys.shuffle_xor::<32>(members, mask),
                    |s, key| s.peer.0 = key,
                );
                if INDICES {
                    workers.subgroup(
                        |s| s.slots[stripe].1,
                        |indices| indices.shuffle_xor::<32>(members, mask),
                        |s, index| s.peer.1 = index,
                    );
                }
                workers.phase::<WORKERS>(|item, state| {
                    let reverse = item.index & (capacity - 1) & group != 0;
                    let take_max = reverse ^ (item.index & distance != 0);
                    if (state.slots[stripe] < state.peer) == take_max {
                        state.slots[stripe] = state.peer;
                    }
                });
            }
            distance /= 2;
        }
        group *= 2;
    }
    group
}
// Short rows retain the comparison network: radix histogram/scan setup costs
// more than the saved comparisons here, particularly for sixteen F64 passes.
#[inline(always)]
unsafe fn small<T: SortKey, U, const INDICES: bool>(
    src: impl Memory<T>,
    dst: impl Memory<U, Access: Writable>,
    row_count: u64,
    columns: u64,
    flags: u32,
) {
    let cols = columns as u32;
    let capacity = cols.next_power_of_two();
    let shift = capacity.trailing_zeros();
    let rows_per_group = (NETWORK_KEYS >> shift) as usize;
    let mut workers = Workgroup::<_, WORKERS>::new(NetworkLane {
        slots: [(T::PAD, 0); 2],
        peer: (T::PAD, 0),
    });
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let layout = crate::memory::LaunchShared::<T::Bits>::first(NETWORK_KEYS as usize);
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let (keys, indices) = (
        layout.view(),
        crate::memory::LaunchShared::<u32>::after(&layout, if INDICES { NETWORK_KEYS as usize } else { 0 }).view(),
    );
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let (mut key_storage, mut index_storage) = ([T::PAD; NETWORK_KEYS as usize], [0u32; NETWORK_KEYS as usize]);
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let (keys, indices) = (
        crate::memory::Global::new_mut(key_storage.as_mut_ptr()),
        crate::memory::Global::new_mut(index_storage.as_mut_ptr()),
    );
    let descending = flags & 1 != 0;
    let (batch, step) = rows();
    let mut row = batch * rows_per_group;
    while row < row_count as usize {
        let source = src.offset_elements(row * cols as usize);
        let output = dst.offset_elements(row * cols as usize);
        let live = (row_count as usize - row).min(rows_per_group) as u32;
        // Both directions skip column padding and unoccupied rows in the last batch.
        let position = |at: u32| {
            let local_row = at >> shift;
            let col = at & (capacity - 1);
            (local_row < live && col < cols).then_some((Elements32(local_row * cols + col), col))
        };
        workers.phase::<WORKERS>(|item, state| {
            #[rustc_unroll(full)]
            for stripe in 0..2 {
                let at = item.index + stripe as u32 * NETWORK_WORKERS;
                let (key, index) = match position(at) {
                    Some((offset, col)) => (T::key(source.get(offset), descending), col),
                    None => (T::PAD, u32::MAX),
                };
                state.slots[stripe] = (key, if INDICES { index } else { 0 });
            }
        });
        let mut group = network_prefix::<T, INDICES>(&mut workers, capacity);
        workers.phase::<WORKERS>(|item, state| {
            #[rustc_unroll(full)]
            for stripe in 0..2 {
                let at = Elements32(item.index + stripe as u32 * NETWORK_WORKERS);
                let (key, index) = state.slots[stripe];
                keys.set(at, key);
                if INDICES {
                    indices.set(at, index);
                }
            }
        });
        workgroup::shared_barrier();
        while group <= capacity {
            let mut distance = group / 2;
            while distance != 0 {
                workgroup::WorkItemDomain::Full(NETWORK_WORKERS).for_each_item(
                    #[inline(always)]
                    |local_id| {
                        // Distance stays within a row. Mask off its number too, or the
                        // final merge would sort every other row backwards.
                        let left = ((local_id & !(distance - 1)) << 1) | (local_id & (distance - 1));
                        let ascending = left & (capacity - 1) & group == 0;
                        let right = Elements32(left + distance);
                        let left = Elements32(left);
                        let a = keys.get(left);
                        let b = keys.get(right);
                        let ia = if INDICES { indices.get(left) } else { 0 };
                        let ib = if INDICES { indices.get(right) } else { 0 };
                        let after = a > b || (INDICES && a == b && ia > ib);
                        let before = a < b || (INDICES && a == b && ia < ib);
                        if if ascending { after } else { before } {
                            keys.set(left, b);
                            keys.set(right, a);
                            if INDICES {
                                indices.set(left, ib);
                                indices.set(right, ia);
                            }
                        }
                    },
                );
                workgroup::shared_barrier();
                distance /= 2;
            }
            group *= 2;
        }
        workgroup::WorkItemDomain::Full(NETWORK_WORKERS).for_each_item(
            #[inline(always)]
            |local_id| {
                for stripe in 0..2 {
                    let at = local_id + stripe * NETWORK_WORKERS;
                    if let Some((offset, _)) = position(at) {
                        if INDICES {
                            output.cast::<u32>().set(offset, indices.get(Elements32(at)));
                        } else {
                            output
                                .cast::<T>()
                                .set(offset, T::value(keys.get(Elements32(at)), descending));
                        }
                    }
                }
            },
        );
        workgroup::shared_barrier();
        row += step * rows_per_group;
    }
}

// Four-bit stable ranks combine this lane's earlier equal digits with earlier
// lanes' counts. Two 16-bit counters share each word; 4096 keys prevent carry.
// The ninth zero counter lane makes each nine-word scan segment bank-friendly.
#[inline(always)]
unsafe fn sort<T: SortKey, U, const INDICES: bool, const LANES: usize, const N: usize>(
    src: impl Memory<T>,
    dst: impl Memory<U, Access: Writable>,
    row_count: u64,
    columns: u64,
    flags: u32,
) {
    let cols = columns as usize;
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let capacity = LANES * N;
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let exchange = crate::memory::LaunchShared::<T::Bits>::first(capacity + capacity / 32).view();
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = [T::PAD; 4096 + 128];
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let exchange = crate::memory::Global::new_mut(storage.as_mut_ptr());
    let (mut row, step) = rows();
    while row < row_count as usize {
        radix_run::<T, U, INDICES, LANES, N>(
            src.offset_elements(row * cols),
            dst.offset_elements(row * cols),
            exchange,
            cols as u32,
            flags & 1 != 0,
            0,
            0,
        );
        row += step;
    }
}

// One sorted run. Global source/output regions are exclusive to this workgroup;
// the shared exchange may be reused only after the terminal barrier.
#[inline(always)]
unsafe fn radix_run<T: SortKey, U, const INDICES: bool, const LANES: usize, const N: usize>(
    source: impl Memory<T>,
    output: impl Memory<U, Access: Writable>,
    exchange: impl Memory<T::Bits, Access: Writable>,
    cols: u32,
    descending: bool,
    index_base: u32,
    key_bits: u32,
) {
    let counters = exchange.cast::<u32>();
    let lanes = LANES as u32;
    // Runs contain at most 4096 elements. Keep striped staging coordinates
    // bounded to one word, widening only at the memory-index boundary.
    workgroup::WorkItemDomain::Full(lanes).for_each_item(
        #[inline(always)]
        |local_id| {
            #[rustc_unroll(full)]
            for item in 0..N {
                let at = local_id + item as u32 * lanes;
                exchange.set(
                    padded(at),
                    if at < cols {
                        T::key(source.get(Elements32(at)), descending)
                    } else {
                        T::PAD
                    },
                );
            }
        },
    );
    workgroup::shared_barrier();
    let mut workgroup = Workgroup::<_, LANES>::new(RadixState {
        keys: [T::PAD; N],
        indices: [0; N],
        ranks: [0; N],
        segment: [0; 9],
        total: 0,
        scan: 0,
        earlier: 0,
    });
    workgroup.phase::<LANES>(
        #[inline(always)]
        |WorkItem { index: local_id, .. }, state| {
            #[rustc_unroll(full)]
            for item in 0..N {
                let at = local_id * N as u32 + item as u32;
                state.keys[item] = exchange.get(padded(at));
                if INDICES {
                    state.indices[item] = if at < cols { at } else { u32::MAX };
                }
            }
        },
    );
    workgroup::shared_barrier();
    let mut shift = 0;
    while shift < T::BITS {
        workgroup.phase::<LANES>(
            #[inline(always)]
            |WorkItem { index: local_id, .. }, state| {
                #[rustc_unroll(full)]
                for bucket in 0..9 {
                    counters.set(Elements32(bucket * lanes + local_id), 0u32);
                }
                #[rustc_unroll(full)]
                for item in 0..N {
                    let digit = T::digit(state.keys[item], shift);
                    let counter = counters
                        .cast::<u16>()
                        .offset_by(Elements32(((digit & 7) * lanes + local_id) * 2 + (digit >> 3)));
                    let previous = counter.load::<u16>();
                    state.ranks[item] = previous as u32;
                    counter.store(previous + 1);
                }
            },
        );
        workgroup::shared_barrier();
        workgroup.phase::<LANES>(
            #[inline(always)]
            |WorkItem { index: local_id, .. }, state| {
                state.total = 0;
                #[rustc_unroll(full)]
                for item in 0..9 {
                    state.segment[item] = counters.get(Elements32(local_id * 9 + item as u32));
                    state.total += state.segment[item];
                }
                state.scan = state.total;
            },
        );
        let mut distance = 1u32;
        #[rustc_unroll(full)]
        while distance < 32 {
            let members = SubgroupValue::full_mask();
            workgroup.subgroup(
                |state| state.scan,
                #[inline(always)]
                |values| values.shuffle_up::<32>(members, SubgroupValue::splat(distance)),
                |state, value| state.earlier = value,
            );
            workgroup.phase::<LANES>(
                #[inline(always)]
                |WorkItem { index: local_id, .. }, state| {
                    if local_id % 32 >= distance {
                        state.scan += state.earlier;
                    }
                },
            );
            distance *= 2;
        }
        workgroup.phase::<LANES>(
            #[inline(always)]
            |WorkItem { index: local_id, .. }, state| {
                if local_id % 32 == 31 {
                    counters.set(Elements32(9 * lanes + local_id / 32), state.scan);
                }
            },
        );
        workgroup::shared_barrier();
        workgroup.phase::<LANES>(
            #[inline(always)]
            |WorkItem { index: local_id, .. }, state| {
                let mut prefix = state.scan - state.total;
                let mut aggregate = 0u32;
                #[rustc_unroll(full)]
                for w in 0..lanes / 32 {
                    let sum = counters.get(Elements32(9 * lanes + w));
                    aggregate += sum;
                    if w < local_id / 32 {
                        prefix += sum;
                    }
                }
                // Digits 8..15 follow the total number of keys in digits 0..7.
                prefix += aggregate << 16;
                #[rustc_unroll(full)]
                #[allow(clippy::needless_range_loop, reason = "ordered packed-counter prefix emission")]
                for item in 0..9 {
                    counters.set(Elements32(local_id * 9 + item as u32), prefix);
                    prefix += state.segment[item];
                }
            },
        );
        workgroup::shared_barrier();
        workgroup.phase::<LANES>(
            #[inline(always)]
            |WorkItem { index: local_id, .. }, state| {
                #[rustc_unroll(full)]
                for item in 0..N {
                    let digit = T::digit(state.keys[item], shift);
                    state.ranks[item] += counters
                        .cast::<u16>()
                        .get(Elements32(((digit & 7) * lanes + local_id) * 2 + (digit >> 3)))
                        as u32;
                }
            },
        );
        workgroup::shared_barrier();
        workgroup.phase::<LANES>(
            #[inline(always)]
            |_, state| {
                #[rustc_unroll(full)]
                for item in 0..N {
                    exchange.set(padded(state.ranks[item]), state.keys[item]);
                }
            },
        );
        workgroup::shared_barrier();
        workgroup.phase::<LANES>(
            #[inline(always)]
            |WorkItem { index: local_id, .. }, state| {
                #[rustc_unroll(full)]
                #[allow(
                    clippy::needless_range_loop,
                    reason = "in-place phase state uses the padded exchange layout"
                )]
                for item in 0..N {
                    state.keys[item] = exchange.get(padded(local_id * N as u32 + item as u32));
                }
            },
        );
        workgroup::shared_barrier();
        if INDICES {
            workgroup.phase::<LANES>(
                #[inline(always)]
                |_, state| {
                    #[rustc_unroll(full)]
                    for item in 0..N {
                        exchange
                            .cast::<u32>()
                            .set(padded(state.ranks[item]), state.indices[item]);
                    }
                },
            );
            workgroup::shared_barrier();
            workgroup.phase::<LANES>(
                #[inline(always)]
                |WorkItem { index: local_id, .. }, state| {
                    #[rustc_unroll(full)]
                    #[allow(
                        clippy::needless_range_loop,
                        reason = "in-place phase state uses the padded exchange layout"
                    )]
                    for item in 0..N {
                        state.indices[item] = exchange.cast::<u32>().get(padded(local_id * N as u32 + item as u32));
                    }
                },
            );
            workgroup::shared_barrier();
        }
        shift += 4;
    }
    // Transpose blocked registers back to coalesced output. Padding starts
    // after real keys and remains after equal keys through every stable pass.
    workgroup.phase::<LANES>(
        #[inline(always)]
        |WorkItem { index: local_id, .. }, state| {
            #[rustc_unroll(full)]
            for item in 0..N {
                let at = padded(local_id * N as u32 + item as u32);
                if INDICES {
                    let mut index = state.indices[item];
                    if key_bits != 0 {
                        // The original column (including index_base) fits below the key.
                        index |= (state.keys[item].into() as u32) << (u32::BITS - key_bits);
                    }
                    exchange.cast::<u32>().set(at, index);
                } else {
                    exchange.set(at, state.keys[item]);
                }
            }
        },
    );
    workgroup::shared_barrier();
    workgroup::WorkItemDomain::Full(lanes).for_each_item(
        #[inline(always)]
        |local_id| {
            #[rustc_unroll(full)]
            for item in 0..N {
                let stripe = item as u32 * lanes;
                let at = local_id + stripe;
                if at < cols {
                    if INDICES {
                        let indices = exchange.cast::<u32>();
                        // At 32 keys per lane, keeping separate F64 key and U32 index
                        // addresses live can cause spills. F32 reuses the same addresses.
                        // A stripe spans four padding periods, so one lane base suffices.
                        let index = if N == 32 && T::BITS > u32::BITS {
                            indices.offset_by(padded(local_id)).get(padded(stripe))
                        } else {
                            indices.get(padded(at))
                        };
                        output.cast::<u32>().set(Elements32(at), index + index_base);
                    } else {
                        output
                            .cast::<T>()
                            .set(Elements32(at), T::value(exchange.get(padded(at)), descending));
                    }
                }
            }
        },
    );
    workgroup::shared_barrier();
}

/// High bits of each U32 argsort intermediate reserved for the ordered key.
/// Cache the whole key or none: a packed word compares directly, including ties.
#[inline(always)]
pub fn run_key_bits<T: SortKey>(columns: u64) -> u32 {
    let available = u32::BITS.saturating_sub(T::BITS);
    if available != 0 && columns <= 1u64 << available {
        T::BITS
    } else {
        0
    }
}

/// Sort independent runs of at most 4096 keys, retaining original row columns.
/// The high [`run_key_bits`] bits carry the ordered key, not part of the column.
/// # Safety
/// Source and output cover disjoint dense `row_count * columns` extents that
/// fit `isize`; `columns` is in `1..=u32::MAX`. Native launches use 128 convergent
/// work items and at least `4224 * size_of::<T::Bits>()` shared bytes. A 1-D
/// grid owns `(row, run)` jobs by workgroup stride. All source bits are initialized.
#[inline(always)]
pub unsafe fn argsort_runs<T: SortKey>(
    source: impl Memory<T>,
    output: impl Memory<u32, Access: Writable>,
    row_count: u64,
    columns: u64,
    flags: u32,
) {
    runs::<T, u32, true>(source, output, row_count, columns, flags);
}
/// Sort independent runs of at most 4096 keys without materializing indices.
/// # Safety
/// The extent, disjointness, shared allocation and participation contract of
/// [`argsort_runs`] applies, with an output element for each source element.
#[inline(always)]
pub unsafe fn keys_runs<T: SortKey>(
    source: impl Memory<T>,
    output: impl Memory<T, Access: Writable>,
    row_count: u64,
    columns: u64,
    flags: u32,
) {
    runs::<T, T, false>(source, output, row_count, columns, flags);
}
#[inline(always)]
unsafe fn runs<T: SortKey, U, const INDICES: bool>(
    source: impl Memory<T>,
    output: impl Memory<U, Access: Writable>,
    row_count: u64,
    columns: u64,
    flags: u32,
) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let exchange = crate::memory::LaunchShared::<T::Bits>::first(4224).view();
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = [T::PAD; 4224];
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let exchange = crate::memory::Global::new_mut(storage.as_mut_ptr());
    let cols = columns as usize;
    let runs = cols.div_ceil(4096);
    let (mut job, step) = rows();
    while job < row_count as usize * runs {
        let first = job % runs * 4096;
        let offset = job / runs * cols + first;
        radix_run::<T, U, INDICES, 128, 32>(
            source.offset_elements(offset),
            output.offset_elements(offset),
            exchange,
            (cols - first).min(4096) as u32,
            flags & 1 != 0,
            first as u32,
            run_key_bits::<T>(columns),
        );
        job += step;
    }
}
