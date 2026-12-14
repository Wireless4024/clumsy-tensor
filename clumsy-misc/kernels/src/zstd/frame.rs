//! The whole frame from one resident launch. A grid of `WORKGROUP_SIZE`-lane workgroups that
//! all stay resident runs the finder, the parse and the body over each segment
//! with a grid barrier between the phases, packs the blocks with their headers
//! into a ring, keeps the content checksum and delivers the frame to the output
//! until that is full or the content is finished. A cursor in device memory
//! carries the state from one launch to the next: the host submits the content
//! and an output buffer, reads the cursor back and launches again with a fresh
//! output buffer until the cursor says the frame is finished, or with more
//! content, whose blocks are encoded once the lookahead after them is present.
//! The CPU entry runs the same body as a grid of one workgroup, where every grid
//! barrier passes at once.
use super::block::{
    BlockArgs,
    HEADROOM,
    MAX_BLOCK,
    OPTIMAL,
    PRICE_WORDS,
    RAW,
    WORKGROUP_SIZE,
    each_lane,
    parse_blocks,
    sequence_slots,
    write_blocks,
};
use super::optimal::{
    ENTRY_WORDS,
    OPT_ENTRIES,
};
use crate::lz::{
    CandidateArgs,
    HashArgs,
    MIN_MATCH,
    SHORT_MATCH,
    SLOT_WORDS,
    candidates,
    hash_positions,
    prefix_ok,
};
use crate::sort::{
    CARRY,
    DIGIT_BITS,
    DIGITS,
    SortArgs,
    TILE,
    TILE_ORDER,
    count,
    scan,
    scatter,
};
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
    LaunchShared,
    Memory,
    MemoryInfo,
    ReadWrite,
    Scope,
    Writable,
    fence,
};
use core::sync::atomic::Ordering;

/// The frame magic number.
pub const MAGIC: u32 = 0xFD2F_B528;
/// Block type in the block header: the bytes as they are.
pub const BLOCK_RAW: u32 = 0;
/// Block type in the block header: literals and sequences.
pub const BLOCK_COMPRESSED: u32 = 2;
/// Longest frame header: magic, descriptor, window descriptor, eight-byte size.
pub const HEADER_BYTES: u64 = 14;
/// `content_size` when the header is to leave the size out.
pub const UNKNOWN_SIZE: u64 = u64::MAX;

/// Words of the cursor, by the indices below.
pub const CURSOR_WORDS: usize = 16;
/// Content bytes compressed into blocks so far.
pub const CONSUMED: usize = 0;
/// The ring's undelivered bytes, `RING_FROM..RING_TO`.
pub const RING_FROM: usize = 1;
pub const RING_TO: usize = 2;
/// Frame bytes delivered to outputs in all, and by the last launch.
pub const PRODUCED: usize = 3;
pub const DELIVERED: usize = 4;
/// `HEADER_WRITTEN`, `LAST_BLOCK` once the frame's last block is packed, and
/// `FINISHED` once every byte has been delivered.
pub const STATE: usize = 5;
/// The checksum's four lanes, the bytes they have taken, then up to 31 bytes
/// awaiting a full stripe with their count.
pub const HASH: usize = 6;
pub const HASH_LEN: usize = 10;
pub const TAIL: usize = 11;
pub const TAIL_LEN: usize = 15;
pub const HEADER_WRITTEN: u64 = 1;
pub const LAST_BLOCK: u64 = 2;
pub const FINISHED: u64 = 4;
/// Words of the barrier: arrivals, then the generation.
pub const BARRIER_WORDS: usize = 2;

/// Stripes of content staged through shared memory per checksum chunk.
const HASH_STRIPES: usize = 256;
pub const HASH_CHUNK: LaunchShared<u64> = LaunchShared::first(4 * HASH_STRIPES);
const fn larger(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}
/// Shared memory of a launch: the most any phase's regions need, since the
/// phases use it in turn.
pub const SHARED: usize = larger(
    larger(TILE_ORDER.end(), CARRY.end()),
    larger(PRICE_WORDS.end(), HASH_CHUNK.end()),
);
/// Nanoseconds a workgroup waits at a grid barrier before concluding the grid never
/// assembled and trapping rather than hanging the device. A cooperative launch
/// rules that out short of a defect; a device without them relies on the
/// occupancy count the grid was sized by. A wait lasts the imbalance between
/// the workgroups' shares of a phase plus the steps workgroup 0 takes alone, well under
/// this on any device. A target whose clock reads zero would wait unbounded;
/// the CPU, the one such target, runs a grid of one and never waits.
const WAIT_LIMIT: u64 = 60_000_000_000;

/// The content, the output of one launch, the scratch and the options.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct FrameArgs {
    pub cursor: Global<u64, ReadWrite>,
    pub barrier: Global<u32, ReadWrite>,
    /// Content bytes `content_base..content_base + len` of the frame. Those
    /// before the consumed position are context; keeping the whole window
    /// there reproduces `compress` exactly. Eight-byte alignment lets the
    /// checksum load whole words.
    pub input: Global<u8>,
    pub output: Global<u8, ReadWrite>,
    /// The packed blocks of a segment, `layout().ring` bytes.
    pub ring: Global<u8, ReadWrite>,
    pub keys: Global<u32, ReadWrite>,
    pub positions: Global<u32, ReadWrite>,
    pub sorted_keys: Global<u32, ReadWrite>,
    pub sorted_positions: Global<u32, ReadWrite>,
    pub counts: Global<u32, ReadWrite>,
    pub matches: Global<u32, ReadWrite>,
    pub sequences: Global<u64, ReadWrite>,
    pub literals: Global<u8, ReadWrite>,
    pub slots: Global<u8, ReadWrite>,
    pub sizes: Global<u32, ReadWrite>,
    pub opt: Global<u32, ReadWrite>,
    pub block_counts: Global<u32, ReadWrite>,
    /// Where each of a segment's blocks starts in the ring, one word more than blocks.
    pub offsets: Global<u32, ReadWrite>,
    pub len: u64,
    pub content_base: u64,
    pub capacity: u64,
    /// The frame's content size for the header, or `UNKNOWN_SIZE`.
    pub content_size: u64,
    /// Bytes encoded per pass over the phases, a multiple of the block size.
    pub segment_bytes: u64,
    /// Up to eight prefix lengths, one per byte from the low end, zero after the last.
    pub prefixes: u64,
    pub block_bytes: u32,
    pub window_log: u32,
    pub hash_bits: u32,
    pub long_hash_bits: u32,
    pub depth: u32,
    pub sufficient: u32,
    pub strategy: u32,
    pub passes: u32,
    pub min_match: u32,
    /// Nonzero: end the frame with the content checksum.
    pub checksum: u32,
    /// Nonzero: the content ends at `content_base + len`.
    pub final_input: u32,
    /// workgroups to launch, at most as many as the driver keeps resident at once,
    /// or zero for all of them.
    pub grid: u32,
}
/// Bytes of each buffer the entry needs for its options; `pairs` for each of
/// the four key and position buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub pairs: usize,
    pub counts: usize,
    pub matches: usize,
    pub sequences: usize,
    pub literals: usize,
    pub slots: usize,
    pub sizes: usize,
    pub block_counts: usize,
    pub offsets: usize,
    pub opt: usize,
    pub ring: usize,
}
impl FrameArgs {
    #[inline(always)]
    pub fn window(&self) -> u64 {
        1u64 << self.window_log
    }
    /// Prefix tiers in use.
    #[inline(always)]
    pub fn tiers(&self) -> usize {
        let mut count = 0;
        while count < 8 && self.prefix(count) != 0 {
            count += 1;
        }
        count
    }
    /// Prefix length of tier `tier`, below eight.
    #[inline(always)]
    pub fn prefix(&self, tier: usize) -> u32 {
        u32::from((self.prefixes >> (8 * tier)) as u8)
    }
    /// Bytes past a block the finder must see before the block is encoded, so
    /// its matches are what they would be in a longer segment.
    #[inline(always)]
    pub fn lookahead(&self) -> u64 {
        let tiers = self.tiers();
        let last = if tiers == 0 { 0 } else { self.prefix(tiers - 1) };
        u64::from(self.sufficient).max(u64::from(last.saturating_sub(1)))
    }
    /// Bytes a segment's finder may see: the window before it, the segment and the lookahead.
    pub fn span(&self) -> u64 {
        self.window() + self.segment_bytes + self.lookahead()
    }
    pub fn segment_blocks(&self) -> u64 {
        self.segment_bytes / u64::from(self.block_bytes.max(1))
    }
    #[inline(always)]
    pub fn slot_bytes(&self) -> u64 {
        u64::from(self.block_bytes) + HEADROOM as u64
    }
    /// Bytes the ring must hold: the header, a segment's blocks with their
    /// headers, an empty last block and the checksum.
    pub fn ring_bytes(&self) -> u64 {
        HEADER_BYTES + self.segment_blocks() * (u64::from(self.block_bytes) + 3) + 3 + 4
    }
    pub fn layout(&self) -> Layout {
        let span = self.span() as usize;
        let blocks = self.segment_blocks() as usize;
        Layout {
            pairs: span * size_of::<u32>(),
            counts: span.div_ceil(TILE) * DIGITS * size_of::<u32>(),
            matches: span * SLOT_WORDS * size_of::<u32>(),
            sequences: blocks * sequence_slots(self.block_bytes as usize) * size_of::<u64>(),
            literals: blocks * self.block_bytes as usize,
            slots: blocks * self.slot_bytes() as usize,
            sizes: blocks * size_of::<u32>(),
            block_counts: 2 * blocks * size_of::<u32>(),
            offsets: (blocks + 1) * size_of::<u32>(),
            opt: if self.strategy == OPTIMAL {
                blocks * OPT_ENTRIES * ENTRY_WORDS * size_of::<u32>()
            } else {
                0
            },
            ring: self.ring_bytes() as usize,
        }
    }
    /// The options' validity, as the plan and the host check it.
    pub fn check(&self) -> Result<(), LaunchError> {
        let block = u64::from(self.block_bytes);
        if block == 0 || block > MAX_BLOCK as u64 {
            return Err(LaunchError::InvalidWork(
                "block size must be between 1 byte and 128 KiB",
            ));
        }
        if !(10..=25).contains(&self.window_log) || !self.window().is_multiple_of(block) {
            return Err(LaunchError::InvalidWork(
                "the window log must be 10 to 25 and the window a multiple of the block size",
            ));
        }
        if self.segment_bytes == 0
            || !self.segment_bytes.is_multiple_of(block)
            || !self.content_base.is_multiple_of(block)
        {
            return Err(LaunchError::InvalidWork(
                "the segment and the content base must be multiples of the block size, the segment nonzero",
            ));
        }
        if self.strategy > OPTIMAL
            || self.passes == 0
            || !(SHORT_MATCH as u32..=MIN_MATCH as u32).contains(&self.min_match)
            || (self.sufficient as usize) < MIN_MATCH
        {
            return Err(LaunchError::InvalidWork(
                "unknown parse strategy, no passes, a shortest match outside 3 to 4 or a sufficient length below the minimum match",
            ));
        }
        if self.hash_bits == 0
            || self.hash_bits > u32::BITS
            || self.long_hash_bits == 0
            || self.long_hash_bits > u32::BITS
            || self.depth == 0
        {
            return Err(LaunchError::InvalidWork(
                "hash bits must be between 1 and 32 and the depth nonzero",
            ));
        }
        let tiers = self.tiers();
        if tiers == 0 {
            return Err(LaunchError::InvalidWork("at least one prefix tier is needed"));
        }
        let mut tier = 0;
        while tier < tiers {
            if !prefix_ok(self.prefix(tier)) || (tier > 0 && self.prefix(tier - 1) >= self.prefix(tier)) {
                return Err(LaunchError::InvalidWork(
                    "prefixes must be 3 or multiples of four from 4 to 32, increasing",
                ));
            }
            tier += 1;
        }
        if self.span() > u64::from(u32::MAX) {
            return Err(LaunchError::InvalidWork(
                "a segment with its window exceeds 32-bit positions",
            ));
        }
        Ok(())
    }
}

/// `WORKGROUP_SIZE`-lane workgroups launched cooperatively: the grid barrier needs every
/// workgroup resident at once, so the runtime sizes the grid from the driver's
/// occupancy count, `grid` asks for that many instead, and more is refused.
pub fn frame_plan(args: &FrameArgs, _: &(), _: &LaunchContext<'_>) -> PlanResult {
    args.check()?;
    let config = LaunchConfig {
        workgroup_count: [args.grid, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: SHARED,
        cooperative: true,
    };
    Ok(LaunchDecision::Run(LaunchPlan { config, work_items: 1 }))
}

#[inline(always)]
fn leader() -> bool {
    execution::workgroup_id_x() == 0 && execution::local_id_x() == 0
}

/// Every workgroup waits until all of them have arrived. The plan keeps the whole
/// grid resident, so the wait ends; a grid of one, the CPU, passes at once.
/// Workgroup barriers order each work-item's accesses with the device-scope
/// fences of local work-item zero. Writes before the grid barrier are visible
/// to every workgroup after it.
#[inline(always)]
#[cfg_attr(feature = "panic-messages", track_caller)]
unsafe fn grid_barrier(args: &FrameArgs) {
    clumsy_compute::workgroup::barrier();
    if execution::local_id_x() == 0 {
        let arrivals = args.barrier();
        let generation = arrivals.offset_elements(1);
        let before = generation.atomic_load(Ordering::Relaxed, Scope::Device);
        fence(Ordering::Release, Scope::Device);
        if arrivals.atomic_rmw(AtomicOp::Add, 1, Ordering::AcqRel, Scope::Device) + 1 == execution::num_workgroups_x() {
            arrivals.atomic_store(0, Ordering::Relaxed, Scope::Device);
            generation.atomic_store(before.wrapping_add(1), Ordering::Release, Scope::Device);
        } else {
            let since = execution::clock();
            while generation.atomic_load(Ordering::Acquire, Scope::Device) == before {
                if execution::clock().wrapping_sub(since) > WAIT_LIMIT {
                    #[cfg(feature = "panic-messages")]
                    panic!(
                        "frame grid timeout: before={} generation={} arrivals={} grid={} elapsed_ns={}",
                        before,
                        generation.atomic_load(Ordering::Acquire, Scope::Device),
                        arrivals.atomic_load(Ordering::Relaxed, Scope::Device),
                        execution::num_workgroups_x(),
                        execution::clock().wrapping_sub(since)
                    );
                    #[cfg(not(feature = "panic-messages"))]
                    panic!("the frame grid never assembled at a barrier");
                }
            }
        }
        fence(Ordering::Acquire, Scope::Device);
    }
    clumsy_compute::workgroup::barrier();
}

/// The cursor words every workgroup advances identically from the launch's inputs;
/// the leader writes them back at the end.
#[derive(Clone, Copy)]
struct Cursor {
    consumed: u64,
    ring_from: u64,
    ring_to: u64,
    produced: u64,
    delivered: u64,
    state: u64,
}
impl Cursor {
    #[inline(always)]
    unsafe fn load(args: &FrameArgs) -> Self {
        let cursor = args.cursor();
        let word = |index: usize| cursor.get(index);
        Self {
            consumed: word(CONSUMED),
            ring_from: word(RING_FROM),
            ring_to: word(RING_TO),
            produced: word(PRODUCED),
            delivered: 0,
            state: word(STATE),
        }
    }
    #[inline(always)]
    unsafe fn store(&self, args: &FrameArgs) {
        let cursor = args.cursor();
        let put = |index: usize, value: u64| cursor.set(index, value);
        put(CONSUMED, self.consumed);
        put(RING_FROM, self.ring_from);
        put(RING_TO, self.ring_to);
        put(PRODUCED, self.produced);
        put(DELIVERED, self.delivered);
        put(STATE, self.state);
    }
}

#[inline(always)]
unsafe fn put_le(target: &impl Memory<u8, Access: Writable>, at: usize, value: u64, bytes: usize) {
    let mut byte = 0;
    while byte < bytes {
        target.set(at + byte, (value >> (8 * byte)) as u8);
        byte += 1;
    }
}
#[inline(always)]
unsafe fn get_le(source: &impl Memory<u8>, at: usize, bytes: usize) -> u64 {
    let mut value = 0;
    let mut byte = 0;
    while byte < bytes {
        value |= u64::from(source.get(at + byte)) << (8 * byte);
        byte += 1;
    }
    value
}

/// Copy the ring's undelivered bytes into the output as far as it has room.
#[inline(always)]
unsafe fn deliver(args: &FrameArgs, cursor: &mut Cursor) {
    let count = (cursor.ring_to - cursor.ring_from).min(args.capacity - cursor.delivered) as usize;
    if count == 0 {
        return;
    }
    let ring = args.ring().offset_elements(cursor.ring_from as usize);
    let output = args.output().offset_elements(cursor.delivered as usize);
    let stride = execution::global_size_x();
    let mut at = execution::global_id_x();
    while at < count {
        output.set(at, ring.get(at));
        at += stride;
    }
    cursor.ring_from += count as u64;
    cursor.delivered += count as u64;
    cursor.produced += count as u64;
    grid_barrier(args);
}

/// The header `zstd::compress` writes: magic, descriptor, window descriptor
/// unless the whole known content fits the window, then the content size; the
/// checksum lanes start here too. Every workgroup computes the length; the leader writes.
#[inline(always)]
unsafe fn header(args: &FrameArgs, write: bool) -> u64 {
    let ring = args.ring();
    let put = |at: usize, value: u64, bytes: usize| {
        if write {
            put_le(&ring, at, value, bytes);
        }
    };
    let known = args.content_size != UNKNOWN_SIZE;
    let size = args.content_size;
    let single = known && args.window() >= size;
    let code = if known {
        u64::from(size >= 256) + u64::from(size >= 65536 + 256) + u64::from(size >= 0xFFFF_FFFF)
    } else {
        0
    };
    put(0, u64::from(MAGIC), 4);
    put(
        4,
        (code << 6) | (u64::from(single) << 5) | (u64::from(args.checksum != 0) << 2),
        1,
    );
    let mut at = 5;
    if !single {
        put(at, u64::from(args.window_log - 10) << 3, 1);
        at += 1;
    }
    match code {
        0 => {
            if single {
                put(at, size, 1);
                at += 1;
            }
        }
        1 => {
            put(at, size - 256, 2);
            at += 2;
        }
        2 => {
            put(at, size, 4);
            at += 4;
        }
        _ => {
            put(at, size, 8);
            at += 8;
        }
    }
    if write {
        let cursor = args.cursor();
        cursor.set(HASH, P1.wrapping_add(P2));
        cursor.set(HASH + 1, P2);
        cursor.set(HASH + 2, 0u64);
        cursor.set(HASH + 3, P1.wrapping_neg());
    }
    at as u64
}

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;
#[inline(always)]
fn mix(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

/// Take content bytes `from..end` into the checksum: workgroup zero stages the whole
/// stripes through shared memory, four lanes run their chains over them, and
/// bytes short of a stripe wait in the cursor's tail.
#[inline(always)]
unsafe fn hash_update(args: &FrameArgs, from: u64, end: u64) {
    let cursor = args.cursor();
    let tail = cursor.offset_elements(TAIL).cast::<u8>();
    let input = args.input();
    clumsy_compute::__cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let chunk = HASH_CHUNK.view();
        } else {
            let mut chunk_storage = core::mem::MaybeUninit::<[u64; HASH_CHUNK.len()]>::uninit();
            let chunk = chunk_storage.as_mut_ptr().cast::<u64>();
        }
    }
    let mut at = (from - args.content_base) as usize;
    let mut remaining = (end - from) as usize;
    let mut tail_len = cursor.get(TAIL_LEN) as usize;
    // Complete a waiting tail first.
    let fill = if tail_len > 0 {
        (32 - tail_len).min(remaining)
    } else {
        0
    };
    if execution::local_id_x() == 0 {
        let mut i = 0;
        while i < fill {
            tail.set(tail_len + i, input.get(at + i));
            i += 1;
        }
    }
    tail_len += fill;
    at += fill;
    remaining -= fill;
    clumsy_compute::workgroup::barrier();
    if tail_len == 32 {
        each_lane(|lane| {
            if lane < 4 {
                let lane = lane as usize;
                cursor.set(HASH + lane, mix(cursor.get(HASH + lane), cursor.get(TAIL + lane)));
            }
        });
        tail_len = 0;
        // The lanes read the tail words; the bytes stored into the tail below overwrite them.
        clumsy_compute::workgroup::barrier();
    }
    let stripes = remaining / 32;
    let aligned = input.offset_elements(at).is_aligned_by(8);
    let mut done = 0;
    while done < stripes {
        let count = (stripes - done).min(HASH_STRIPES);
        each_lane(|lane| {
            let mut word = lane as usize;
            while word < 4 * count {
                let source = input.offset_elements(at + 32 * done + 8 * word);
                chunk.set(
                    word,
                    if aligned {
                        source.load::<u64>()
                    } else {
                        source.load_unaligned::<u64>()
                    },
                );
                word += WORKGROUP_SIZE;
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        each_lane(|lane| {
            if lane < 4 {
                let lane = lane as usize;
                let mut value = cursor.get(HASH + lane);
                let mut stripe = 0;
                while stripe < count {
                    value = mix(value, chunk.get(4 * stripe + lane));
                    stripe += 1;
                }
                cursor.set(HASH + lane, value);
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        done += count;
    }
    at += 32 * stripes;
    remaining -= 32 * stripes;
    if execution::local_id_x() == 0 {
        let mut i = 0;
        while i < remaining {
            tail.set(tail_len + i, input.get(at + i));
            i += 1;
        }
        cursor.set(TAIL_LEN, (tail_len + remaining) as u64);
        cursor.set(HASH_LEN, cursor.get(HASH_LEN) + (end - from));
    }
    clumsy_compute::workgroup::barrier();
}
/// The checksum of everything taken so far, as `zstd::xxh64` computes it.
#[inline(always)]
unsafe fn hash_finish(args: &FrameArgs) -> u64 {
    let cursor = args.cursor();
    let total = cursor.get(HASH_LEN);
    let tail_len = cursor.get(TAIL_LEN) as usize;
    let tail = cursor.offset_elements(TAIL).cast::<u8>();
    let mut hash = if total < 32 {
        P5
    } else {
        let lane = |i: usize| cursor.get(HASH + i);
        let mut hash = lane(0)
            .rotate_left(1)
            .wrapping_add(lane(1).rotate_left(7))
            .wrapping_add(lane(2).rotate_left(12))
            .wrapping_add(lane(3).rotate_left(18));
        let mut i = 0;
        while i < 4 {
            hash = (hash ^ mix(0, lane(i))).wrapping_mul(P1).wrapping_add(P4);
            i += 1;
        }
        hash
    };
    hash = hash.wrapping_add(total);
    let mut at = 0;
    while tail_len - at >= 8 {
        hash = (hash ^ mix(0, get_le(&tail, at, 8)))
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
        at += 8;
    }
    if tail_len - at >= 4 {
        hash = (hash ^ get_le(&tail, at, 4).wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        at += 4;
    }
    while at < tail_len {
        hash = (hash ^ u64::from(tail.get(at)).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
        at += 1;
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(P2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(P3);
    hash ^ (hash >> 32)
}

/// The finder over `len` bytes of the input from `offset`: hash, sort and walk
/// per tier, merging the tiers, as `lz::match_buffers` launches them.
#[inline(always)]
unsafe fn find(args: &FrameArgs, offset: usize, len: usize) {
    let input = args.input.offset_elements(offset);
    let window = 1u32 << args.window_log;
    let tiers = args.tiers();
    let mut tier = 0;
    while tier < tiers {
        let prefix = args.prefix(tier);
        let entries = len.saturating_sub(prefix as usize - 1) as u64;
        let bits = if prefix as usize == MIN_MATCH {
            args.hash_bits
        } else {
            args.long_hash_bits
        };
        hash_positions(&HashArgs {
            input,
            keys: args.keys,
            positions: args.positions,
            len: len as u64,
            hash_bits: bits,
            prefix,
        });
        grid_barrier(args);
        let mut from = (args.keys, args.positions);
        let mut to = (args.sorted_keys, args.sorted_positions);
        let mut pass = 0;
        while pass < bits.div_ceil(DIGIT_BITS) {
            let sort = SortArgs {
                keys: from.0.read_only(),
                values: from.1.read_only(),
                out_keys: to.0,
                out_values: to.1,
                counts: args.counts,
                len: entries,
                shift: pass * DIGIT_BITS,
                reserved: [0; _],
            };
            count(&sort);
            grid_barrier(args);
            if execution::workgroup_id_x() == 0 {
                scan(&sort);
            }
            grid_barrier(args);
            scatter(&sort);
            grid_barrier(args);
            core::mem::swap(&mut from, &mut to);
            pass += 1;
        }
        candidates(&CandidateArgs {
            input,
            keys: from.0.read_only(),
            positions: from.1.read_only(),
            matches: args.matches,
            len: len as u64,
            entries,
            window,
            depth: args.depth,
            sufficient: args.sufficient,
            prefix,
            merge: u32::from(tier > 0),
        });
        grid_barrier(args);
        tier += 1;
    }
}

/// Write the segment's blocks with their headers into the ring, after taking
/// the segment's bytes into the checksum and, after the last block, writing
/// the checksum; returns the bytes packed.
#[inline(always)]
unsafe fn pack(args: &FrameArgs, start: u64, end: u64, last: bool) -> u64 {
    let block_bytes = args.block_bytes as usize;
    let encoded = (end - start).div_ceil(block_bytes as u64) as usize;
    let offsets = args.offsets();
    let sizes = args.sizes();
    let ring = args.ring();
    let input = args.input();
    let slots = args.slots();
    let trailer = if last && args.checksum != 0 { 4 } else { 0 };
    if execution::workgroup_id_x() == 0 {
        if execution::local_id_x() == 0 {
            let mut at = 0u32;
            let mut slot = 0;
            while slot < encoded {
                offsets.set(slot, at);
                at += 3 + (sizes.get(slot) & !RAW);
                slot += 1;
            }
            offsets.set(encoded, at);
        }
        if args.checksum != 0 {
            hash_update(args, start, end);
            if last && execution::local_id_x() == 0 {
                put_le(&ring, offsets.get(encoded) as usize, hash_finish(args), 4);
            }
        }
    }
    grid_barrier(args);
    // Each block's header, then its bytes from the slot, or from the content when it is stored raw.
    let slot_bytes = args.slot_bytes() as usize;
    let content = (start - args.content_base) as usize;
    let mut slot = execution::workgroup_id_x() as usize;
    while slot < encoded {
        let at = offsets.get(slot) as usize;
        let size = sizes.get(slot);
        let raw = size & RAW != 0;
        let payload = (size & !RAW) as usize;
        if execution::local_id_x() == 0 {
            let kind = if raw { BLOCK_RAW } else { BLOCK_COMPRESSED };
            put_le(
                &ring,
                at,
                u64::from(u32::from(last && slot + 1 == encoded) | (kind << 1) | ((payload as u32) << 3)),
                3,
            );
        }
        each_lane(|lane| {
            let mut byte = lane as usize;
            while byte < payload {
                let value = if raw {
                    input.get(content + slot * block_bytes + byte)
                } else {
                    slots.get(slot * slot_bytes + byte)
                };
                ring.set(at + 3 + byte, value);
                byte += WORKGROUP_SIZE;
            }
        });
        slot += execution::num_workgroups_x() as usize;
    }
    grid_barrier(args);
    u64::from(offsets.get(encoded)) + trailer
}

/// One launch: deliver what the ring holds, then while the output has room,
/// encode the next segment of ready blocks and deliver it, ending the frame
/// after the last block. The leader writes the cursor back.
/// # Safety
/// Every pointer addresses the extent `layout()` gives it, `cursor` and
/// `barrier` their words, zero before a frame's first launch, `input` `len`
/// bytes and `output` `capacity` bytes, all disjoint and live for the launch;
/// `check()` passed; every work item of every workgroup reaches the barriers; the launch
/// sized shared memory to `SHARED` and is cooperative, as `frame_plan` asks,
/// so the whole grid is resident at once: a grid that still cannot assemble
/// traps `WAIT_LIMIT` nanoseconds into its first barrier rather than hanging.
#[inline(always)]
pub unsafe fn round(args: &FrameArgs) {
    let block_bytes = u64::from(args.block_bytes);
    let end_of_input = args.content_base + args.len;
    let final_input = args.final_input != 0;
    let lookahead = args.lookahead();
    let mut cursor = Cursor::load(args);
    loop {
        deliver(args, &mut cursor);
        if cursor.ring_from < cursor.ring_to {
            break;
        }
        if cursor.state & LAST_BLOCK != 0 {
            cursor.state |= FINISHED;
            break;
        }
        if cursor.state & HEADER_WRITTEN == 0 {
            cursor.ring_to = header(args, leader());
            cursor.ring_from = 0;
            cursor.state |= HEADER_WRITTEN;
            grid_barrier(args);
            continue;
        }
        // Blocks with their lookahead present are ready; the end of the content makes every block ready.
        let ready = if final_input {
            end_of_input
        } else {
            end_of_input.saturating_sub(lookahead) / block_bytes * block_bytes
        };
        let start = cursor.consumed;
        if start >= ready {
            if !final_input {
                break;
            }
            // No block carried the last flag: an empty raw block ends the frame, then the checksum.
            let trailer = if args.checksum != 0 { 4 } else { 0 };
            if leader() {
                let ring = args.ring();
                put_le(&ring, 0, u64::from(1 | (BLOCK_RAW << 1)), 3);
                if args.checksum != 0 {
                    put_le(&ring, 3, hash_finish(args), 4);
                }
            }
            cursor.ring_from = 0;
            cursor.ring_to = 3 + trailer;
            cursor.state |= LAST_BLOCK;
            grid_barrier(args);
            continue;
        }
        let end = (start + args.segment_bytes).min(ready);
        let last = final_input && end == end_of_input;
        let scan_end = (end + lookahead).min(end_of_input);
        let base = (start.saturating_sub(args.window()) / block_bytes * block_bytes).max(args.content_base);
        let offset = (base - args.content_base) as usize;
        find(args, offset, (scan_end - base) as usize);
        let block = BlockArgs {
            input: args.input.offset_elements(offset),
            matches: args.matches.read_only(),
            sequences: args.sequences,
            literals: args.literals,
            output: args.slots,
            sizes: args.sizes,
            opt: args.opt,
            counts: args.block_counts,
            len: end - base,
            frame_base: base,
            block_bytes: args.block_bytes,
            context_blocks: ((start - base) / block_bytes) as u32,
            strategy: args.strategy,
            sufficient: args.sufficient,
            passes: args.passes,
            min_match: args.min_match,
        };
        parse_blocks(&block);
        grid_barrier(args);
        write_blocks(&block);
        grid_barrier(args);
        cursor.ring_to = pack(args, start, end, last);
        cursor.ring_from = 0;
        cursor.consumed = end;
        if last {
            cursor.state |= LAST_BLOCK;
        }
    }
    if leader() {
        cursor.store(args);
    }
}

#[clumsy_compute::kernel(launch = frame_plan)]
/// # Safety
/// `round`'s contract.
pub unsafe fn clumsy_zstd_frame(args: FrameArgs) {
    round(&args);
}
