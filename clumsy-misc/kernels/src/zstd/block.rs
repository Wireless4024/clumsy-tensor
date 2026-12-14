//! One block per workgroup, in two entries: parse the block's matches into sequences
//! and literals, greedily, lazily or optimally, repeat offsets included; then
//! write the compressed block body, Huffman or raw literals and sequences over
//! the tables the block's counts call for, into the block's output slot. A body
//! that is not smaller than the block marks the block raw.
//! The optimal parse is a workgroup's cooperative work; the greedy and lazy parses
//! and the body run on one work item per block, so the body entry's workgroups are
//! single work items and do not hold the parse's registers.
//! <https://www.rfc-editor.org/rfc/rfc8878#section-3.1.1.3>
//!
//! Sequence bitstream writing, lazy gain scoring and the short-table compatibility
//! fallback adapt Zstandard under BSD-3-Clause.
//! Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
//! See `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` for terms, source mapping and
//! local changes.
use super::bits::Writer;
use super::fse::{
    LL_BITS,
    MAX_LL,
    MAX_ML,
    MAX_OF,
    ML_BITS,
    State,
    ll_code,
    ml_code,
    of_code,
};
use super::sequences::{
    COMPRESSED,
    Counted,
    LL_DEFAULTS,
    ML_DEFAULTS,
    OF_DEFAULTS,
    choose,
};
use crate::lz::{
    CANDIDATES,
    MAX_MATCH,
    MIN_MATCH,
    SHORT_MATCH,
    SLOT_WORDS,
    common_length,
};
use clumsy_compute::execution;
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
};

/// The format's largest block.
pub const MAX_BLOCK: usize = 1 << 17;
/// Bytes each output slot holds beyond its block, for the section headers.
pub const HEADROOM: usize = 32;
/// Set in a block's size word when its body did not get smaller: the block is stored raw.
pub const RAW: u32 = 1 << 31;
/// The format's offset bias: offset values below it are repeat codes.
pub const OFFSET_BASE: u32 = 3;
/// The format's match length bias.
pub const MATCH_BASE: u32 = 3;
/// Lanes of the workgroup a block is encoded by, the work items `each_lane` runs.
pub const WORKGROUP_SIZE: usize = 64;
/// The block's literal histogram and the optimal parse's literal frequencies.
pub const LIT_BINS: LaunchShared<u32> = LaunchShared::first(256);
/// The optimal parse's code statistics.
pub const PRICE_WORDS: LaunchShared<u32> = LaunchShared::after(&LIT_BINS, super::optimal::PRICE_LEN);

/// Run `body` for every lane of the workgroup: once per real work item on a GPU, for
/// each of `WORKGROUP_SIZE` in turn on the CPU, which keeps one CPU thread the
/// reference for a workgroup as long as the bodies only share data across barriers.
#[inline(always)]
pub(super) fn each_lane(body: impl FnMut(u32)) {
    clumsy_compute::workgroup::WorkItemDomain::Virtual(WORKGROUP_SIZE as u32).for_each_item(body);
}

/// Sequence `n` of block `b` sits at `b * sequence_capacity + n`, packed as
/// literal length, match length (18 bits each) and offset value (28 bits): a
/// repeat code 1 to 3, or the offset plus `OFFSET_BASE`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct BlockArgs {
    pub input: Global<u8>,
    /// Every position's matches as the finder lays them out, `SLOT_WORDS` each.
    pub matches: Global<u32>,
    pub sequences: Global<u64, ReadWrite>,
    pub literals: Global<u8, ReadWrite>,
    pub output: Global<u8, ReadWrite>,
    pub sizes: Global<u32, ReadWrite>,
    /// `super::optimal::OPT_ENTRIES * ENTRY_WORDS` words per block for the optimal parse.
    pub opt: Global<u32, ReadWrite>,
    /// Two words per block from the parse to the body: its sequence and literal counts.
    pub counts: Global<u32, ReadWrite>,
    pub len: u64,
    /// Frame position of the input's first byte: the input may be a segment of
    /// the frame preceded by window context, whose own blocks are not encoded.
    pub frame_base: u64,
    pub block_bytes: u32,
    /// Leading blocks of the input that are context only; block `context_blocks + n`
    /// of the input is output slot `n`.
    pub context_blocks: u32,
    /// `GREEDY`, `LAZY` or `OPTIMAL`.
    pub strategy: u32,
    /// The finder's verification cap, which the optimal parse ends a stretch at.
    pub sufficient: u32,
    /// Times the optimal parse runs over a block, each after the first starting
    /// from the statistics the previous one ended with, scaled down.
    pub passes: u32,
    /// Shortest match the optimal parse takes, `SHORT_MATCH` to `MIN_MATCH`;
    /// the finder's shortest tier supplies the shorter ones.
    pub min_match: u32,
}
/// Take every match at once.
pub const GREEDY: u32 = 0;
/// Defer to the next position's match when it gains more than a literal's worth.
pub const LAZY: u32 = 1;
/// Price every path over a stretch of positions and take the cheapest.
pub const OPTIMAL: u32 = 2;
impl BlockArgs {
    /// Blocks of the input, context included.
    pub fn blocks(&self) -> u64 {
        self.len.div_ceil(u64::from(self.block_bytes.max(1)))
    }
    /// Blocks the entry encodes and writes sizes and slots for.
    pub fn encoded_blocks(&self) -> u64 {
        self.blocks().saturating_sub(u64::from(self.context_blocks))
    }
    /// Sequences a block can hold: every match consumes at least `SHORT_MATCH` bytes.
    pub fn sequence_capacity(&self) -> usize {
        sequence_slots(self.block_bytes as usize)
    }
    pub fn slot_bytes(&self) -> usize {
        self.block_bytes as usize + HEADROOM
    }
    /// Words of `opt` every block needs.
    pub fn opt_words(&self) -> usize {
        super::optimal::OPT_ENTRIES * super::optimal::ENTRY_WORDS
    }
}

/// Sequences a block of `block_bytes` can hold.
#[inline(always)]
pub fn sequence_slots(block_bytes: usize) -> usize {
    block_bytes / SHORT_MATCH + 1
}

// One workgroup of `lanes` per encoded block, or a skip when there is none.
fn plan(args: &BlockArgs, gpu: &Gpu, lanes: u32, shared: usize) -> PlanResult {
    if args.block_bytes == 0 || args.block_bytes as usize > MAX_BLOCK {
        return Err(LaunchError::InvalidWork(
            "block size must be between 1 byte and 128 KiB",
        ));
    }
    if args.strategy > OPTIMAL || (args.sufficient as usize) < MIN_MATCH || args.passes == 0 {
        return Err(LaunchError::InvalidWork(
            "unknown parse strategy, a sufficient length below the minimum match or no passes",
        ));
    }
    if !(SHORT_MATCH as u32..=MIN_MATCH as u32).contains(&args.min_match) {
        return Err(LaunchError::InvalidWork("the shortest match must be 3 or 4"));
    }
    if !(args.frame_base as usize).is_multiple_of(args.block_bytes as usize) {
        return Err(LaunchError::InvalidWork("the frame base must sit on a block boundary"));
    }
    let blocks = args.encoded_blocks();
    if blocks == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if blocks > u64::from(gpu.max_grid(0, lanes)) {
        return Err(LaunchError::InvalidGeometry("more blocks than the grid allows"));
    }
    let config = LaunchConfig {
        workgroup_count: [blocks as u32, 1, 1],
        workgroup_size: [lanes, 1, 1],
        dynamic_shared_bytes: shared,
        cooperative: false,
    };
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: blocks,
    }))
}
/// The optimal parse takes a workgroup of `WORKGROUP_SIZE` lanes with the price region; the
/// greedy and lazy parses run on one work item and need neither.
pub fn parse_plan(args: &BlockArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if args.strategy == OPTIMAL {
        plan(args, gpu, WORKGROUP_SIZE as u32, PRICE_WORDS.end())
    } else {
        plan(args, gpu, 1, 0)
    }
}
pub fn body_plan(args: &BlockArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    plan(args, gpu, 1, 0)
}

#[inline(always)]
unsafe fn copy(
    source: &impl Memory<u8>,
    from: usize,
    target: &impl Memory<u8, Access: clumsy_compute::memory::Writable>,
    to: usize,
    count: usize,
) {
    let mut byte = 0;
    while byte < count {
        target.set(to + byte, source.get(from + byte));
        byte += 1;
    }
}
#[inline(always)]
unsafe fn store_le(
    target: &impl Memory<u8, Access: clumsy_compute::memory::Writable>,
    at: usize,
    value: u32,
    bytes: usize,
) {
    let mut byte = 0;
    while byte < bytes {
        target.set(at + byte, (value >> (8 * byte)) as u8);
        byte += 1;
    }
}
/// The `count` bytes at `at`, up to four, as one word.
#[inline(always)]
pub(super) unsafe fn prefix(input: &impl Memory<u8>, at: usize, count: usize) -> u32 {
    let mut prefix = 0;
    let mut i = 0;
    while i < count {
        prefix |= u32::from(input.get(at + i)) << (8 * i);
        i += 1;
    }
    prefix
}
#[inline(always)]
pub(super) fn pack(literal_length: usize, match_length: usize, offset: usize) -> u64 {
    literal_length as u64 | ((match_length as u64) << 18) | ((offset as u64) << 36)
}
#[inline(always)]
fn unpack(sequence: u64) -> (u32, u32, u32) {
    (
        (sequence & 0x3FFFF) as u32,
        ((sequence >> 18) & 0x3FFFF) as u32,
        (sequence >> 36) as u32,
    )
}

// The three most recent offsets as the decoder tracks them, with how many of
// them this block has established: blocks encode in parallel, so a block other
// than the first inherits an unknown history and may only reuse offsets it set
// itself. Values 1 to 3 in a sequence name a repeat; explicit offsets carry
// `OFFSET_BASE` added.
struct Repeats {
    recent: [usize; 3],
    known: usize,
}
impl Repeats {
    #[inline(always)]
    fn start(first_of_frame: bool) -> Self {
        if first_of_frame {
            Self {
                recent: [1, 4, 8],
                known: 3,
            }
        } else {
            Self {
                recent: [0; 3],
                known: 0,
            }
        }
    }
    // The offset a repeat value 1 would name after `literal_length` literals, if known.
    #[inline(always)]
    fn first(&self, literal_length: usize) -> Option<usize> {
        let index = usize::from(literal_length == 0);
        (self.known > index).then_some(self.recent[index])
    }
    // The value coding `offset` after `literal_length` literals: a repeat when
    // the decoder would resolve one to it, else the explicit form.
    #[inline(always)]
    fn value(&self, offset: usize, literal_length: usize) -> usize {
        let shifted = usize::from(literal_length == 0);
        for value in 1..=3usize {
            let index = value - 1 + shifted;
            if index < 3 {
                if index < self.known && self.recent[index] == offset {
                    return value;
                }
            } else if self.known > 0 && self.recent[0] > 1 && self.recent[0] - 1 == offset {
                return 3;
            }
        }
        offset + OFFSET_BASE as usize
    }
    // Apply the decoder's update for `value` after `literal_length` literals.
    #[inline(always)]
    fn update(&mut self, value: usize, literal_length: usize, offset: usize) {
        let shifted = usize::from(literal_length == 0);
        let [r0, r1, r2] = self.recent;
        self.recent = match value {
            1 if shifted == 0 => [r0, r1, r2],
            1 => [r1, r0, r2],
            2 if shifted == 0 => [r1, r0, r2],
            2 => [r2, r0, r1],
            3 if shifted == 0 => [r2, r0, r1],
            _ => {
                self.known = (self.known + 1).min(3);
                [offset, r0, r1]
            }
        };
    }
}

#[inline(always)]
fn highbit(value: usize) -> u32 {
    usize::BITS - 1 - value.leading_zeros()
}

// Parse block `block` into its sequences and literals; the counts of each.
// Each position weighs the finder's match against a repeat of the most recent
// offset by libzstd's lazy gain, four per matched byte less the offset's bits,
// and defers to the next position when its match gains more by over a literal.
#[inline(always)]
unsafe fn parse(args: &impl BlockArgsView, block: usize, slot: usize) -> (usize, usize) {
    let len = args.len() as usize;
    let block_bytes = args.block_bytes() as usize;
    let start = block * block_bytes;
    let end = (start + block_bytes).min(len);
    let sequences = args.sequences().offset_elements(slot * sequence_slots(block_bytes));
    let literals = args.literals().offset_elements(slot * block_bytes);
    let input = args.input();
    let lazy = args.strategy() == LAZY;
    let mut repeats = Repeats::start(args.frame_base() == 0 && block == 0);
    let (mut count, mut literal_count) = (0usize, 0usize);
    let mut position = start;
    let mut literal_start = start;
    // The finder's longest match at `at`, capped to the block, as (length, offset value) with its gain.
    let found = |at: usize, literal_start: usize, repeats: &Repeats| -> (usize, usize, i64) {
        let mut slot = CANDIDATES - 1;
        while slot > 0 && args.matches().get(at * SLOT_WORDS + slot) == 0 {
            slot -= 1;
        }
        let length = (args.matches().get(at * SLOT_WORDS + slot) as usize).min(end - at);
        if length < MIN_MATCH {
            return (0, 0, i64::MIN);
        }
        let value = repeats.value(
            args.matches().get(at * SLOT_WORDS + CANDIDATES + slot) as usize,
            at - literal_start,
        );
        (length, value, 4 * length as i64 - i64::from(highbit(value)))
    };
    while position < end {
        let (mut length, mut value, gain) = found(position, literal_start, &repeats);
        // A repeat of the most recent offset is nearly free: take it when at least as long.
        if let Some(recent) = repeats
            .first(position - literal_start)
            .filter(|&recent| recent <= position)
        {
            // Only a repeat of at least the minimum match counts; most fail within those bytes.
            let limit = (end - position).min(MAX_MATCH as usize);
            if limit >= MIN_MATCH && prefix(&input, position, MIN_MATCH) == prefix(&input, position - recent, MIN_MATCH)
            {
                let repeat_length = common_length(&input, position, recent, MIN_MATCH, limit);
                if 4 * repeat_length as i64 >= gain {
                    length = repeat_length;
                    value = 1;
                }
            }
        }
        if length < MIN_MATCH {
            position += 1;
            continue;
        }
        if lazy && position + 1 < end {
            let (next_length, _, next_gain) = found(position + 1, literal_start, &repeats);
            if next_length >= MIN_MATCH && next_gain > 4 * length as i64 - i64::from(highbit(value)) + 4 {
                position += 1;
                continue;
            }
        }
        let offset = if value > 3 {
            value - OFFSET_BASE as usize
        } else {
            // Resolve the repeat as the decoder will, then extend the match within the block.
            let shifted = usize::from(position == literal_start);
            if value + shifted <= 3 {
                repeats.recent[value - 1 + shifted]
            } else {
                repeats.recent[0] - 1
            }
        };
        length = common_length(
            &input,
            position,
            offset,
            length,
            (end - position).min(MAX_MATCH as usize),
        );
        let literal_length = position - literal_start;
        copy(&input, literal_start, &literals, literal_count, literal_length);
        literal_count += literal_length;
        sequences.set(count, pack(literal_length, length, value));
        count += 1;
        repeats.update(value, literal_length, offset);
        position += length;
        literal_start = position;
    }
    copy(&input, literal_start, &literals, literal_count, end - literal_start);
    (count, literal_count + end - literal_start)
}

// Write block `block`'s body into its slot; its byte length, or None when it did not fit or shrink.
#[inline(always)]
unsafe fn write_body(
    args: &impl BlockArgsView,
    block: usize,
    slot: usize,
    count: usize,
    literal_count: usize,
) -> Option<usize> {
    let block_bytes = args.block_bytes() as usize;
    let size = block_bytes.min(args.len() as usize - block * block_bytes);
    let capacity = block_bytes + HEADROOM;
    let out = args.output().offset_elements(slot * capacity);
    let sequences = args.sequences().offset_elements(slot * sequence_slots(block_bytes));
    let literals = args.literals().offset_elements(slot * block_bytes);
    let raw_header = 1 + usize::from(literal_count > 31) + usize::from(literal_count > 4095);
    let mut at =
        match super::huffman::write_section(&literals, literal_count, &out, 0, capacity, raw_header + literal_count) {
            Some(written) => written,
            None => {
                let mut at = 0;
                // Raw literals: Literals_Block_Type 0 with the size in 5, 12 or 20 bits.
                if literal_count <= 31 {
                    store_le(&out, at, (literal_count as u32) << 3, 1);
                    at += 1;
                } else if literal_count <= 4095 {
                    store_le(&out, at, (1 << 2) | ((literal_count as u32) << 4), 2);
                    at += 2;
                } else {
                    store_le(&out, at, (3 << 2) | ((literal_count as u32) << 4), 3);
                    at += 3;
                }
                copy(&literals, 0, &out, at, literal_count);
                at + literal_count
            }
        };
    if count < 128 {
        store_le(&out, at, count as u32, 1);
        at += 1;
    } else if count < 0x7F00 {
        store_le(&out, at, ((count as u32 >> 8) + 0x80) | ((count as u32 & 0xFF) << 8), 2);
        at += 2;
    } else {
        store_le(&out, at, 0xFF | ((count as u32 - 0x7F00) << 8), 3);
        at += 3;
    }
    if count != 0 {
        // Choose each field's coding from the block's own code counts.
        let mut ll_counts = [0u32; MAX_LL + 1];
        let mut of_counts = [0u32; MAX_OF + 1];
        let mut ml_counts = [0u32; MAX_ML + 1];
        let mut n = 0;
        while n < count {
            let (ll, ml, off_base) = unpack(sequences.get(n));
            ll_counts[ll_code(ll) as usize] += 1;
            of_counts[of_code(off_base) as usize] += 1;
            ml_counts[ml_code(ml - MATCH_BASE) as usize] += 1;
            n += 1;
        }
        let (last_ll, last_ml, last_off) = unpack(sequences.get(count - 1));
        let modes_at = at;
        at += 1;
        let mut last_count_size = 0;
        let (written, ll_field) = choose(
            &LL_DEFAULTS,
            &Counted {
                counts: ll_counts,
                nb_seq: count as u32,
                last: ll_code(last_ll) as usize,
            },
            &out,
            at,
            capacity.saturating_sub(at),
        )?;
        if ll_field.mode == COMPRESSED {
            last_count_size = written;
        }
        at += written;
        let (written, of_field) = choose(
            &OF_DEFAULTS,
            &Counted {
                counts: of_counts,
                nb_seq: count as u32,
                last: of_code(last_off) as usize,
            },
            &out,
            at,
            capacity.saturating_sub(at),
        )?;
        if of_field.mode == COMPRESSED {
            last_count_size = written;
        }
        at += written;
        let (written, ml_field) = choose(
            &ML_DEFAULTS,
            &Counted {
                counts: ml_counts,
                nb_seq: count as u32,
                last: ml_code(last_ml - MATCH_BASE) as usize,
            },
            &out,
            at,
            capacity.saturating_sub(at),
        )?;
        if ml_field.mode == COMPRESSED {
            last_count_size = written;
        }
        at += written;
        store_le(
            &out,
            modes_at,
            (ll_field.mode << 6) | (of_field.mode << 4) | (ml_field.mode << 2),
            1,
        );
        if capacity - at <= size_of::<u64>() {
            return None;
        }
        let mut bits = Writer::new(out.offset_elements(at), capacity - at);
        let ml_base = last_ml - MATCH_BASE;
        let (llc, mlc, ofc) = (
            ll_code(last_ll) as usize,
            ml_code(ml_base) as usize,
            of_code(last_off) as usize,
        );
        let mut ml_state = State::start(&ml_field.table, mlc);
        let mut of_state = State::start(&of_field.table, ofc);
        let mut ll_state = State::start(&ll_field.table, llc);
        bits.add(u64::from(last_ll), u32::from(LL_BITS[llc]));
        bits.add(u64::from(ml_base), u32::from(ML_BITS[mlc]));
        bits.add(u64::from(last_off), ofc as u32);
        bits.flush();
        let mut n = count - 1;
        while n > 0 {
            n -= 1;
            let (ll, ml, off_base) = unpack(sequences.get(n));
            let ml_base = ml - MATCH_BASE;
            let (llc, mlc, ofc) = (
                ll_code(ll) as usize,
                ml_code(ml_base) as usize,
                of_code(off_base) as usize,
            );
            let (ll_bits, ml_bits, of_bits) = (u32::from(LL_BITS[llc]), u32::from(ML_BITS[mlc]), ofc as u32);
            of_state.encode(&mut bits, &of_field.table, ofc);
            ml_state.encode(&mut bits, &ml_field.table, mlc);
            ll_state.encode(&mut bits, &ll_field.table, llc);
            if of_bits + ml_bits + ll_bits >= 64 - 7 - (9 + 9 + 8) {
                bits.flush();
            }
            bits.add(u64::from(ll), ll_bits);
            bits.add(u64::from(ml_base), ml_bits);
            if of_bits + ml_bits + ll_bits > 56 {
                bits.flush();
            }
            bits.add(u64::from(off_base), of_bits);
            bits.flush();
        }
        ml_state.finish(&mut bits);
        of_state.finish(&mut bits);
        ll_state.finish(&mut bits);
        let stream = bits.close();
        if stream == 0 {
            return None;
        }
        // Decoders through zstd 1.3.4 reject a table description that, with the stream, is under four bytes.
        if last_count_size != 0 && last_count_size + stream < 4 {
            return None;
        }
        at += stream;
    }
    if at >= size { None } else { Some(at) }
}

/// Parse every encoded block into its slot's sequences and literals and record
/// their counts.
/// # Safety
/// `input` addresses `len` readable bytes and `matches` `len * SLOT_WORDS`
/// words of matches within the input; for the
/// `encoded_blocks` past the context, `sequences` addresses
/// `encoded_blocks * sequence_capacity` words, `literals` `encoded_blocks *
/// block_bytes` bytes, `counts` `2 * encoded_blocks` words and `opt`
/// `encoded_blocks * opt_words` words, all writable and disjoint. For the
/// optimal parse, every lane of a workgroup of `WORKGROUP_SIZE` reaches the barriers and the
/// launch sized shared memory to `PRICE_WORDS.end()`; the other parses use one
/// work item of each workgroup.
#[inline(always)]
pub unsafe fn parse_blocks(args: &impl BlockArgsView) {
    let block_bytes = args.block_bytes() as usize;
    if block_bytes == 0 {
        return;
    }
    let blocks = (args.len() as usize).div_ceil(block_bytes);
    let context = args.context_blocks() as usize;
    let lane = execution::local_id_x();
    let mut slot = execution::workgroup_id_x() as usize;
    while context + slot < blocks {
        let block = context + slot;
        let (count, literal_count) = if args.strategy() == OPTIMAL {
            super::optimal::parse(
                args,
                block,
                slot,
                &args
                    .opt()
                    .offset_elements(slot * super::optimal::OPT_ENTRIES * super::optimal::ENTRY_WORDS),
            )
        } else if lane == 0 {
            parse(args, block, slot)
        } else {
            (0, 0)
        };
        if lane == 0 {
            args.counts().set(2 * slot, count as u32);
            args.counts().set(2 * slot + 1, literal_count as u32);
        }
        slot += execution::num_workgroups_x() as usize;
    }
}

/// Write every parsed block's body into its slot and its size, or its raw size
/// flagged `RAW`, into `sizes`.
/// # Safety
/// `parse_blocks`' contract after it ran over the same arguments, with `output`
/// addressing `encoded_blocks * slot_bytes` bytes and `sizes` `encoded_blocks`
/// words, writable and disjoint from the rest. Work item zero of every workgroup does the work.
#[inline(always)]
pub unsafe fn write_blocks(args: &impl BlockArgsView) {
    let block_bytes = args.block_bytes() as usize;
    if block_bytes == 0 || execution::local_id_x() != 0 {
        return;
    }
    let blocks = (args.len() as usize).div_ceil(block_bytes);
    let context = args.context_blocks() as usize;
    let mut slot = execution::workgroup_id_x() as usize;
    while context + slot < blocks {
        let block = context + slot;
        let count = args.counts().get(2 * slot) as usize;
        let literal_count = args.counts().get(2 * slot + 1) as usize;
        let size = match write_body(args, block, slot, count, literal_count) {
            Some(size) => size as u32,
            None => (block_bytes.min(args.len() as usize - block * block_bytes) as u32) | RAW,
        };
        args.sizes().set(slot, size);
        slot += execution::num_workgroups_x() as usize;
    }
}

#[clumsy_compute::kernel(launch = parse_plan)]
/// # Safety
/// `parse_blocks`' contract.
pub unsafe fn clumsy_zstd_parse(args: BlockArgs) {
    parse_blocks(&args);
}

#[clumsy_compute::kernel(launch = body_plan)]
/// # Safety
/// `write_blocks`' contract.
pub unsafe fn clumsy_zstd_body(args: BlockArgs) {
    write_blocks(&args);
}
