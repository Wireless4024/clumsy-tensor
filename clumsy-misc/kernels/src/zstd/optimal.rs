//! Price-driven parsing of a block following libzstd's ultra-level algorithm
//! (`ZSTD_compressBlock_opt_generic`, compress/zstd_opt.c) over this crate's
//! candidates, run by a whole workgroup. Prices are fractional bits from adaptive
//! symbol statistics kept in shared memory; a stretch of positions is searched
//! forward until no match reaches further, then its cheapest path is emitted
//! backwards and the statistics updated. A further pass over the block starts
//! from the statistics the previous one ended with, scaled down as libzstd
//! carries them into its next block, so its early choices are priced as well as
//! its late ones.
//!
//! Parsing and price estimates are adapted from Zstandard under BSD-3-Clause.
//! Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
//! See `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` for terms, source mapping and
//! local changes.
//!
//! Every lane runs the search's control flow on the same data and so holds the
//! same scalars; lane zero performs the scalar stores, and the work of a
//! position, pricing every candidate length, is split across the lanes. A
//! barrier separates the lanes' reads of a position from lane zero's stores to
//! it, and each phase's stores from the next phase's reads.
use super::block::{
    LIT_BINS,
    PRICE_WORDS,
    WORKGROUP_SIZE,
    each_lane,
    prefix,
    sequence_slots,
};
use super::fse::{
    LL_BITS,
    MAX_LL,
    MAX_ML,
    MAX_OF,
    ML_BITS,
    ll_code,
    ml_code,
};
use crate::lz::{
    CANDIDATES,
    MIN_MATCH,
    SHORT_MATCH,
    SLOT_WORDS,
    common_length,
};
use clumsy_compute::execution;
use clumsy_compute::memory::{
    AtomicOp,
    Memory,
    RelativeOffset::Elements32,
    Scope,
    Writable,
};
use clumsy_compute::workgroup::barrier;
use core::sync::atomic::Ordering;

/// Longest stretch searched at once; a match reaching this far ends the stretch.
pub const OPT_NUM: usize = 1 << 12;
/// Entries each block's scratch holds.
pub const OPT_ENTRIES: usize = OPT_NUM + 3;
/// Words per entry in the scratch.
pub const ENTRY_WORDS: usize = 8;
const ACCURACY: u32 = 8;
const MULTIPLIER: i32 = 1 << ACCURACY;
const MAX_PRICE: i32 = 1 << 30;
const LITERAL_ADD: u32 = 2;

#[inline(always)]
fn highbit(value: u32) -> u32 {
    31 - value.leading_zeros()
}
// Fractional bit cost of a statistic, linearly interpolated between powers of two.
#[inline(always)]
fn weight(stat: u32) -> i32 {
    let stat = stat + 1;
    let hb = highbit(stat);
    ((hb << ACCURACY) + ((stat << ACCURACY) >> hb)) as i32
}

// The shared price region: code frequencies, their sums with the literals',
// the base prices derived from the sums, a broadcast word, then the prices of
// every literal and code as the statistics last stood.
const LL_AT: usize = 0;
const ML_AT: usize = LL_AT + MAX_LL + 1;
const OF_AT: usize = ML_AT + MAX_ML + 1;
const SUMS_AT: usize = OF_AT + MAX_OF + 1;
const BASES_AT: usize = SUMS_AT + 4;
const BROADCAST_AT: usize = BASES_AT + 4;
const LIT_PRICE_AT: usize = BROADCAST_AT + 1;
const LL_PRICE_AT: usize = LIT_PRICE_AT + 256;
const ML_PRICE_AT: usize = LL_PRICE_AT + MAX_LL + 1;
const OF_PRICE_AT: usize = ML_PRICE_AT + MAX_ML + 1;
/// Words of the shared price region.
pub const PRICE_LEN: usize = OF_PRICE_AT + MAX_OF + 1;

/// Adaptive statistics in shared memory: literal frequencies in `lit`, the rest
/// in `rest`. Every lane reads them; lane zero or the lanes between barriers
/// write them, and `tabulate` turns them into the prices the search reads.
struct Prices<M: Memory<u32, Access: Writable>> {
    lit: M,
    rest: M,
}
impl<M: Memory<u32, Access: Writable>> Prices<M> {
    #[inline(always)]
    unsafe fn word(&self, at: usize) -> u32 {
        self.rest.get(at)
    }
    #[inline(always)]
    unsafe fn set_word(&self, at: usize, value: u32) {
        self.rest.set(at, value);
    }
    #[inline(always)]
    unsafe fn add_word(&self, at: usize, value: u32) {
        self.set_word(at, self.word(at) + value);
    }
    #[inline(always)]
    unsafe fn price(&self, at: usize) -> i32 {
        self.word(at) as i32
    }
    // First-block statistics: the block's byte histogram, already counted into
    // `lit` with its sum word zeroed, scaled; libzstd's base code frequencies.
    // Lane `t` of the workgroup, between barriers.
    #[inline(always)]
    unsafe fn init(&self, t: u32) {
        let mut symbol = t;
        while symbol < 256 {
            let count = self.lit.get(Elements32(symbol));
            let scaled = u32::from(count > 0) + (count >> 8);
            self.lit.set(Elements32(symbol), scaled);
            self.rest
                .offset_elements(SUMS_AT)
                .atomic_rmw(AtomicOp::Add, scaled, Ordering::Relaxed, Scope::Workgroup);
            symbol += WORKGROUP_SIZE as u32;
        }
        let mut code = t;
        while code <= MAX_LL as u32 {
            self.set_word(
                LL_AT + code as usize,
                match code {
                    0 => 4,
                    1 => 2,
                    _ => 1,
                },
            );
            code += WORKGROUP_SIZE as u32;
        }
        let mut code = t;
        while code <= MAX_ML as u32 {
            self.set_word(ML_AT + code as usize, 1);
            code += WORKGROUP_SIZE as u32;
        }
        let mut code = t;
        while code <= MAX_OF as u32 {
            self.set_word(
                OF_AT + code as usize,
                match code {
                    0 => 6,
                    1 | 4 | 10 => 2,
                    5 | 9 => 3,
                    6..=8 => 4,
                    _ => 1,
                },
            );
            code += WORKGROUP_SIZE as u32;
        }
        if t == 0 {
            self.set_word(SUMS_AT + 1, 4 + 2 + MAX_LL as u32 - 1);
            self.set_word(SUMS_AT + 2, MAX_ML as u32 + 1);
            self.set_word(SUMS_AT + 3, 6 + 2 + 2 + 3 + 4 + 4 + 4 + 3 + 2 + (MAX_OF as u32 + 1 - 9));
        }
    }
    // Scale a table down when its sum passes `1 << log_target`, as
    // `ZSTD_scaleStats`, keeping every entry at least one; the new sum.
    #[inline(always)]
    unsafe fn scale(&self, at: usize, count: usize, sum: u32, log_target: u32) -> u32 {
        let factor = sum >> log_target;
        if factor <= 1 {
            return sum;
        }
        let shift = highbit(factor);
        let mut sum = 0;
        let mut i = 0;
        while i < count {
            let scaled = 1 + (self.word(at + i) >> shift);
            self.set_word(at + i, scaled);
            sum += scaled;
            i += 1;
        }
        sum
    }
    // Scale every table and its sum for a further pass; lane zero, between barriers.
    #[inline(always)]
    unsafe fn rescale(&self) {
        let mut symbol = 0;
        let mut sum = 0;
        let factor = self.word(SUMS_AT) >> 12;
        let shift = if factor <= 1 { 0 } else { highbit(factor) };
        while symbol < 256 {
            let count = self.lit.get(symbol);
            let scaled = if shift == 0 { count } else { 1 + (count >> shift) };
            self.lit.set(symbol, scaled);
            sum += scaled;
            symbol += 1;
        }
        self.set_word(SUMS_AT, sum);
        self.set_word(SUMS_AT + 1, self.scale(LL_AT, MAX_LL + 1, self.word(SUMS_AT + 1), 11));
        self.set_word(SUMS_AT + 2, self.scale(ML_AT, MAX_ML + 1, self.word(SUMS_AT + 2), 11));
        self.set_word(SUMS_AT + 3, self.scale(OF_AT, MAX_OF + 1, self.word(SUMS_AT + 3), 11));
    }
    // Base prices from the sums; lane zero, between barriers.
    #[inline(always)]
    unsafe fn set_base(&self) {
        let mut which = 0;
        while which < 4 {
            self.set_word(BASES_AT + which, weight(self.word(SUMS_AT + which)) as u32);
            which += 1;
        }
    }
    // The price of every literal and code from the frequencies and bases; lane `t`, between barriers.
    #[inline(always)]
    unsafe fn tabulate(&self, t: u32) {
        let base = |which: usize| self.word(BASES_AT + which) as i32;
        let mut symbol = t;
        while symbol < 256 {
            let price = base(0) - weight(self.lit.get(Elements32(symbol))).min(base(0) - MULTIPLIER);
            self.set_word(LIT_PRICE_AT + symbol as usize, price as u32);
            symbol += WORKGROUP_SIZE as u32;
        }
        let mut code = t;
        while code <= MAX_LL as u32 {
            self.set_word(
                LL_PRICE_AT + code as usize,
                (i32::from(LL_BITS[code as usize]) * MULTIPLIER + base(1) - weight(self.word(LL_AT + code as usize)))
                    as u32,
            );
            code += WORKGROUP_SIZE as u32;
        }
        let mut code = t;
        while code <= MAX_ML as u32 {
            self.set_word(
                ML_PRICE_AT + code as usize,
                (i32::from(ML_BITS[code as usize]) * MULTIPLIER + base(2) - weight(self.word(ML_AT + code as usize)))
                    as u32,
            );
            code += WORKGROUP_SIZE as u32;
        }
        let mut code = t;
        while code <= MAX_OF as u32 {
            self.set_word(
                OF_PRICE_AT + code as usize,
                (code as i32 * MULTIPLIER + (base(3) - weight(self.word(OF_AT + code as usize)))) as u32,
            );
            code += WORKGROUP_SIZE as u32;
        }
    }
    #[inline(always)]
    unsafe fn literal(&self, byte: u8) -> i32 {
        self.price(LIT_PRICE_AT + byte as usize)
    }
    #[inline(always)]
    unsafe fn literal_length(&self, length: u32) -> i32 {
        // A whole block of literals has no code of its own; price it one bit over the longest.
        let (length, extra) = if length as usize == super::block::MAX_BLOCK {
            (length - 1, MULTIPLIER)
        } else {
            (length, 0)
        };
        extra + self.price(LL_PRICE_AT + ll_code(length) as usize)
    }
    #[inline(always)]
    unsafe fn literal_length_increment(&self, length: u32) -> i32 {
        self.literal_length(length) - self.literal_length(length - 1)
    }
    #[inline(always)]
    unsafe fn matched(&self, off_base: u32, length: u32) -> i32 {
        self.price(OF_PRICE_AT + highbit(off_base) as usize)
            + self.price(ML_PRICE_AT + ml_code(length - super::block::MATCH_BASE) as usize)
            + MULTIPLIER / 5
    }
    // Count a sequence's codes into the statistics; lane zero. Its literals are
    // counted by `update_literals`.
    #[inline(always)]
    unsafe fn update(&self, literal_length: u32, off_base: u32, length: u32) {
        self.add_word(SUMS_AT, literal_length * LITERAL_ADD);
        self.add_word(LL_AT + ll_code(literal_length) as usize, 1);
        self.add_word(SUMS_AT + 1, 1);
        self.add_word(OF_AT + highbit(off_base) as usize, 1);
        self.add_word(SUMS_AT + 3, 1);
        self.add_word(ML_AT + ml_code(length - super::block::MATCH_BASE) as usize, 1);
        self.add_word(SUMS_AT + 2, 1);
    }
    #[inline(always)]
    unsafe fn update_literals(&self, input: &impl Memory<u8>, anchor: usize, literal_length: u32, t: u32) {
        let mut at = t as usize;
        while at < literal_length as usize {
            let symbol = input.get(anchor + at) as usize;
            self.lit.offset_elements(symbol).atomic_rmw(
                AtomicOp::Add,
                LITERAL_ADD,
                Ordering::Relaxed,
                Scope::Workgroup,
            );
            at += WORKGROUP_SIZE;
        }
    }
}

/// One position of the search: the cheapest way to reach it. Stored as four
/// 64-bit words: price and offset value, match and literal lengths, two repeat
/// offsets, the third.
#[derive(Clone, Copy)]
struct Entry {
    price: i32,
    off: u32,
    mlen: u32,
    litlen: u32,
    rep: [u32; 3],
}
const EMPTY: Entry = Entry {
    price: MAX_PRICE,
    off: 0,
    mlen: 0,
    litlen: 0,
    rep: [0; 3],
};
#[inline(always)]
fn pair(low: u32, high: u32) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}
#[inline(always)]
unsafe fn load(opt: &impl Memory<u32>, index: usize) -> Entry {
    let base = opt.offset_elements(index * ENTRY_WORDS);
    let word = |i: usize| base.offset_elements(2 * i).load::<u64>();
    let (w0, w1, w2, w3) = (word(0), word(1), word(2), word(3));
    Entry {
        price: w0 as u32 as i32,
        off: (w0 >> 32) as u32,
        mlen: w1 as u32,
        litlen: (w1 >> 32) as u32,
        rep: [w2 as u32, (w2 >> 32) as u32, w3 as u32],
    }
}
#[inline(always)]
unsafe fn load_price(opt: &impl Memory<u32>, index: usize) -> i32 {
    opt.get(index * ENTRY_WORDS) as i32
}
#[inline(always)]
unsafe fn store(opt: &impl Memory<u32, Access: Writable>, index: usize, entry: Entry) {
    let base = opt.offset_elements(index * ENTRY_WORDS);
    base.offset_elements(0).store(pair(entry.price as u32, entry.off));
    base.offset_elements(2).store(pair(entry.mlen, entry.litlen));
    base.offset_elements(4).store(pair(entry.rep[0], entry.rep[1]));
    base.offset_elements(6).store(pair(entry.rep[2], 0));
}
// A match entry's price, offset value and lengths; its repeats are resolved when the search reaches it.
#[inline(always)]
unsafe fn store_match(opt: &impl Memory<u32, Access: Writable>, index: usize, price: i32, off: u32, mlen: u32) {
    let base = opt.offset_elements(index * ENTRY_WORDS);
    base.offset_elements(0).store(pair(price as u32, off));
    base.offset_elements(2).store(pair(mlen, 0));
}
#[inline(always)]
unsafe fn store_price(opt: &impl Memory<u32, Access: Writable>, index: usize, price: i32) {
    opt.set(index * ENTRY_WORDS, price as u32);
}
#[inline(always)]
unsafe fn store_litlen(opt: &impl Memory<u32, Access: Writable>, index: usize, litlen: u32) {
    opt.set(index * ENTRY_WORDS + 3, litlen);
}

// The decoder's repeat-history update for an offset value after `ll0` literals.
#[inline(always)]
fn new_rep(rep: [u32; 3], off_base: u32, ll0: bool) -> [u32; 3] {
    if off_base > 3 {
        return [off_base - super::block::OFFSET_BASE, rep[0], rep[1]];
    }
    match off_base - 1 + u32::from(ll0) {
        0 => rep,
        1 => [rep[1], rep[0], rep[2]],
        2 => [rep[2], rep[0], rep[1]],
        _ => [rep[0].wrapping_sub(1), rep[0], rep[1]],
    }
}

/// Candidates at a position, one slot per source in increasing length: the
/// three repeat values, then the finder's slots. A source that offers no
/// candidate has length zero. Slots are indexed by constants so they live in
/// registers, not local memory.
const SOURCES: usize = 3 + CANDIDATES;
#[derive(Clone, Copy)]
struct Found {
    len: [u32; SOURCES],
    off: [u32; SOURCES],
}
impl Found {
    #[inline(always)]
    fn longest(&self) -> (u32, u32) {
        let (mut len, mut off) = (0, 0);
        let mut k = 0;
        while k < SOURCES {
            if self.len[k] != 0 {
                len = self.len[k];
                off = self.off[k];
            }
            k += 1;
        }
        (len, off)
    }
    // The offset value of the shortest candidate at least `length` long.
    #[inline(always)]
    fn covering(&self, length: u32) -> u32 {
        let mut off = 0;
        let mut k = SOURCES;
        while k > 0 {
            k -= 1;
            if self.len[k] != 0 && self.len[k] >= length {
                off = self.off[k];
            }
        }
        off
    }
}
/// The finder's candidates at a position, loaded ahead of the compares that need them.
#[derive(Clone, Copy)]
struct Slots {
    len: [u32; CANDIDATES],
    off: [u32; CANDIDATES],
}
/// A position being gathered at: how far a match may reach, its first bytes,
/// and the repeat history and literal state it is reached with.
struct Position {
    at: usize,
    limit: usize,
    here: u32,
    rep: [u32; 3],
    ll0: bool,
}
/// The gather's progress: the longest length so far, whether a match ended the
/// search, and the candidates found.
struct Pick {
    best: u32,
    done: bool,
    found: Found,
}
/// Where the bytes at the last few compared offsets stopped matching: the bytes
/// from `from` to `end` match those `offset` before them and the byte at `end`
/// does not, so a compare from any position between them ends at `end`.
/// Entries are kept most recent first by shifting, so every index is a constant.
const MEMO: usize = 4;
#[derive(Clone, Copy)]
struct Memo {
    offset: [u32; MEMO],
    from: [u32; MEMO],
    end: [u32; MEMO],
}
impl Memo {
    const EMPTY: Memo = Memo {
        offset: [0; MEMO],
        from: [0; MEMO],
        end: [0; MEMO],
    };
    #[inline(always)]
    fn lookup(&self, offset: usize, at: usize) -> Option<usize> {
        let mut end = None;
        let mut k = MEMO;
        while k > 0 {
            k -= 1;
            if self.offset[k] == offset as u32 && self.from[k] as usize <= at && self.end[k] as usize >= at {
                end = Some(self.end[k] as usize);
            }
        }
        end
    }
    #[inline(always)]
    fn insert(&mut self, offset: usize, from: usize, end: usize) {
        let mut k = MEMO - 1;
        while k > 0 {
            self.offset[k] = self.offset[k - 1];
            self.from[k] = self.from[k - 1];
            self.end[k] = self.end[k - 1];
            k -= 1;
        }
        self.offset[0] = offset as u32;
        self.from[0] = from as u32;
        self.end[0] = end as u32;
    }
}
/// The block's bytes and the finder's matches, read while parsing; matches
/// count from `min_match` bytes.
struct Source<I, M> {
    input: I,
    matches: M,
    end: usize,
    sufficient: u32,
    min_match: usize,
    memo: Memo,
}
impl<I: Memory<u8>, M: Memory<u32>> Source<I, M> {
    // Bytes from `at` equal to those `offset` before it, at most `limit`, the
    // first `from` known equal, through the memo.
    #[inline(always)]
    unsafe fn count(&mut self, at: usize, offset: usize, from: usize, limit: usize) -> usize {
        if let Some(end) = self.memo.lookup(offset, at) {
            return (end - at).min(limit);
        }
        let length = common_length(&self.input, at, offset, from, limit);
        if length < limit {
            self.memo.insert(offset, at, at + length);
        }
        length
    }
    #[inline(always)]
    unsafe fn slots(&self, at: usize) -> Slots {
        let mut slots = Slots {
            len: [0; CANDIDATES],
            off: [0; CANDIDATES],
        };
        let mut slot = 0;
        while slot < CANDIDATES {
            slots.len[slot] = self.matches.get(at * SLOT_WORDS + slot);
            slots.off[slot] = self.matches.get(at * SLOT_WORDS + CANDIDATES + slot);
            slot += 1;
        }
        slots
    }
    // The shortest match's worth of bytes at `at`, the count a constant on either path so the loads unroll.
    #[inline(always)]
    unsafe fn head(&self, at: usize) -> u32 {
        if self.min_match == SHORT_MATCH {
            prefix(&self.input, at, SHORT_MATCH)
        } else {
            prefix(&self.input, at, MIN_MATCH)
        }
    }
    // Repeat value `value` at `at`, when its offset is usable and it reaches the minimum match.
    #[inline(always)]
    unsafe fn repeat(&mut self, at: &Position, value: usize, pick: &mut Pick) {
        if pick.done {
            return;
        }
        let (rep, ll0) = (at.rep, at.ll0);
        let offset = match (value, ll0) {
            (1, false) => rep[0],
            (1, true) | (2, false) => rep[1],
            (2, true) | (3, false) => rep[2],
            _ => rep[0].wrapping_sub(1),
        } as usize;
        if offset == 0 || offset > at.at || at.limit < self.min_match {
            return;
        }
        let length = match self.memo.lookup(offset, at.at) {
            Some(end) => (end - at.at).min(at.limit),
            None => {
                // Most repeats fail within the prefix; the mismatch there is exact too.
                let differ = self.head(at.at - offset) ^ at.here;
                let length = if differ != 0 {
                    (differ.trailing_zeros() / 8) as usize
                } else {
                    common_length(&self.input, at.at, offset, self.min_match, at.limit)
                };
                if length < at.limit {
                    self.memo.insert(offset, at.at, at.at + length);
                }
                length
            }
        } as u32;
        if length > pick.best {
            pick.best = length;
            pick.found.len[value - 1] = length;
            pick.found.off[value - 1] = value as u32;
            if length > self.sufficient || at.at + length as usize == self.end {
                pick.done = true;
            }
        }
    }
    // The finder's slot `slot`, when longer than every candidate so far.
    #[inline(always)]
    unsafe fn candidate(&mut self, at: &Position, slots: &Slots, slot: usize, pick: &mut Pick) {
        if pick.done {
            return;
        }
        let mut length = slots.len[slot].min(at.limit as u32);
        if length > pick.best && length as usize >= self.min_match {
            let offset = slots.off[slot];
            // The finder stopped comparing at the sufficient length; a match that reached it may go on.
            if length >= self.sufficient {
                length = self.count(at.at, offset as usize, length as usize, at.limit) as u32;
            }
            pick.best = length;
            pick.found.len[3 + slot] = length;
            pick.found.off[3 + slot] = offset + super::block::OFFSET_BASE;
        }
    }
    #[inline(always)]
    unsafe fn gather(&mut self, at: usize, rep: [u32; 3], ll0: bool, slots: Slots) -> Found {
        let limit = self.end - at;
        // A repeat shorter than the minimum match never beats `best`; most fail within the prefix.
        let here = if limit >= self.min_match { self.head(at) } else { 0 };
        let at = Position {
            at,
            limit,
            here,
            rep,
            ll0,
        };
        let mut pick = Pick {
            best: self.min_match as u32 - 1,
            done: false,
            found: Found {
                len: [0; SOURCES],
                off: [0; SOURCES],
            },
        };
        self.repeat(&at, 1, &mut pick);
        self.repeat(&at, 2, &mut pick);
        self.repeat(&at, 3, &mut pick);
        self.candidate(&at, &slots, 0, &mut pick);
        self.candidate(&at, &slots, 1, &mut pick);
        self.candidate(&at, &slots, 2, &mut pick);
        pick.found
    }
}

/// Parse block `block` of `args` optimally into output slot `slot`'s sequences
/// and literals, as `block::parse` lays them out; the counts of each, the same
/// on every lane.
/// # Safety
/// `block::parse`'s contract, `opt` addresses `OPT_ENTRIES * ENTRY_WORDS`
/// writable words for this block starting 8-byte aligned, every lane of the workgroup
/// calls this together and the launch sized shared memory to `PRICE_WORDS.end()`.
#[inline(always)]
pub unsafe fn parse(
    args: &impl super::block::BlockArgsView,
    block: usize,
    slot: usize,
    opt: &impl Memory<u32, Access: Writable>,
) -> (usize, usize) {
    let lane = execution::local_id_x();
    let len = args.len() as usize;
    let block_bytes = args.block_bytes() as usize;
    let start = block * block_bytes;
    let end = (start + block_bytes).min(len);
    let sequences = args.sequences().offset_elements(slot * sequence_slots(block_bytes));
    let literals = args.literals().offset_elements(slot * block_bytes);
    let input = args.input();
    let sufficient = args.sufficient().min(OPT_NUM as u32 - 1);
    let min_match = args.min_match() as usize;
    let mut source = Source {
        input: args.input(),
        matches: args.matches(),
        end,
        sufficient,
        min_match,
        memo: Memo::EMPTY,
    };
    clumsy_compute::__cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let prices = Prices {
                lit: LIT_BINS.view(),
                rest: PRICE_WORDS.view(),
            };
        } else {
            let mut lit_storage = core::mem::MaybeUninit::<[u32; LIT_BINS.len()]>::uninit();
            let mut rest_storage = core::mem::MaybeUninit::<[u32; PRICE_WORDS.len()]>::uninit();
            let prices = Prices {
                lit: lit_storage.as_mut_ptr().cast::<u32>(),
                rest: rest_storage.as_mut_ptr().cast::<u32>(),
            };
        }
    }
    // The block's byte histogram, counted by every lane, seeds the literal prices.
    each_lane(|t| {
        let mut bin = t;
        while bin < 256 {
            prices.lit.set(Elements32(bin), 0u32);
            bin += WORKGROUP_SIZE as u32;
        }
    });
    if lane == 0 {
        prices.set_word(SUMS_AT, 0);
    }
    clumsy_compute::workgroup::shared_barrier();
    each_lane(|t| {
        let mut at = start + t as usize;
        while at < end {
            prices.lit.offset_elements(input.get(at) as usize).atomic_rmw(
                AtomicOp::Add,
                1,
                Ordering::Relaxed,
                Scope::Workgroup,
            );
            at += WORKGROUP_SIZE;
        }
    });
    clumsy_compute::workgroup::shared_barrier();
    each_lane(|t| prices.init(t));
    clumsy_compute::workgroup::shared_barrier();
    if lane == 0 {
        prices.set_base();
    }
    clumsy_compute::workgroup::shared_barrier();
    each_lane(|t| prices.tabulate(t));
    clumsy_compute::workgroup::shared_barrier();
    let ilimit = end.saturating_sub(min_match);
    let mut pass = 0;
    loop {
        source.memo = Memo::EMPTY;
        let (mut count, mut literal_count) = (0usize, 0usize);
        let mut rep: [u32; 3] = if args.frame_base() == 0 && block == 0 {
            [1, 4, 8]
        } else {
            [0; 3]
        };
        let mut ip = start;
        let mut anchor = start;
        while ip < ilimit {
            let mut cur;
            let mut last_pos;
            let mut last_stretch;
            let litlen = (ip - anchor) as u32;
            let found = source.gather(ip, rep, litlen == 0, source.slots(ip));
            let (max_ml, max_off) = found.longest();
            if max_ml == 0 {
                ip += 1;
                continue;
            }
            let first = Entry {
                price: prices.literal_length(litlen),
                off: 0,
                mlen: 0,
                litlen,
                rep,
            };
            if lane == 0 {
                store(opt, 0, first);
            }
            if max_ml > sufficient {
                last_stretch = Entry {
                    price: 0,
                    off: max_off,
                    mlen: max_ml,
                    litlen: 0,
                    rep: [0; 3],
                };
                cur = 0;
                last_pos = max_ml as usize;
                barrier();
            } else {
                // Entries for the first position's lengths, one lane per length.
                let ll_zero = prices.literal_length(0);
                each_lane(|t| {
                    let mut pos = (1 + t) as usize;
                    while pos <= max_ml as usize {
                        if pos < min_match {
                            store(
                                opt,
                                pos,
                                Entry {
                                    price: MAX_PRICE,
                                    off: 0,
                                    mlen: 0,
                                    litlen: litlen + pos as u32,
                                    rep: [0; 3],
                                },
                            );
                        } else {
                            let off_base = found.covering(pos as u32);
                            store_match(
                                opt,
                                pos,
                                first.price + prices.matched(off_base, pos as u32) + ll_zero,
                                off_base,
                                pos as u32,
                            );
                        }
                        pos += WORKGROUP_SIZE;
                    }
                });
                last_pos = max_ml as usize;
                if lane == 0 {
                    store_price(opt, last_pos + 1, MAX_PRICE);
                }
                barrier();
                cur = 1;
                last_stretch = EMPTY;
                let mut finished_by_match = false;
                while cur <= last_pos {
                    // Every lane reads the position and decides its literal extension alike;
                    // the finder's candidates load alongside, ahead of their use, only where a
                    // search can follow: the search may stand at the block's end, past the
                    // last position with slots. The price one past the position may be stale
                    // when nothing reached that far, in which case the refinement that reads
                    // it cannot apply.
                    let previous = load(opt, cur - 1);
                    let mut current = load(opt, cur);
                    let next_price = load_price(opt, cur + 1);
                    let slots = if ip + cur <= ilimit {
                        source.slots(ip + cur)
                    } else {
                        Slots {
                            len: [0; CANDIDATES],
                            off: [0; CANDIDATES],
                        }
                    };
                    let mut with_one_entry = None;
                    {
                        let litlen = previous.litlen + 1;
                        let price = previous.price
                            + prices.literal(input.get(ip + cur - 1))
                            + prices.literal_length_increment(litlen);
                        if price <= current.price {
                            let previous_match = current;
                            current = Entry {
                                litlen,
                                price,
                                ..previous
                            };
                            if previous_match.litlen == 0 && prices.literal_length_increment(1) < 0 && ip + cur < end {
                                let literal = prices.literal(input.get(ip + cur));
                                let with_one = previous_match.price + literal + prices.literal_length_increment(1);
                                let with_more = price + literal + prices.literal_length_increment(litlen + 1);
                                if with_one < with_more && with_one < next_price {
                                    let before = load(opt, cur - previous_match.mlen as usize);
                                    with_one_entry = Some(Entry {
                                        litlen: 1,
                                        price: with_one,
                                        rep: new_rep(before.rep, previous_match.off, before.litlen == 0),
                                        ..previous_match
                                    });
                                    if last_pos < cur + 1 {
                                        last_pos = cur + 1;
                                    }
                                }
                            }
                        }
                    }
                    if current.litlen == 0 {
                        let before = load(opt, cur - current.mlen as usize);
                        current.rep = new_rep(before.rep, current.off, before.litlen == 0);
                    }
                    // The reads are done: lane zero stores the position while the lanes price
                    // its matches, which reach positions no lane reads in this iteration.
                    barrier();
                    if lane == 0 {
                        store(opt, cur, current);
                        if let Some(entry) = with_one_entry {
                            store(opt, cur + 1, entry);
                        }
                    }
                    if ip + cur <= ilimit && cur != last_pos {
                        let found = source.gather(ip + cur, current.rep, current.litlen == 0, slots);
                        let (longest, longest_off) = found.longest();
                        let longest = longest as usize;
                        if longest != 0 {
                            if longest as u32 > sufficient || cur + longest >= OPT_NUM || ip + cur + longest >= end {
                                last_stretch = Entry {
                                    price: 0,
                                    off: longest_off,
                                    mlen: longest as u32,
                                    litlen: 0,
                                    rep: [0; 3],
                                };
                                last_pos = cur + longest;
                                finished_by_match = true;
                                barrier();
                                break;
                            }
                            let base_price = current.price + ll_zero;
                            let reach = cur + longest;
                            each_lane(|t| {
                                // Positions reached for the first time below the shortest match start
                                // empty, not an end of match; every length then prices its position.
                                let mut pos = last_pos + 1 + t as usize;
                                while pos < cur + min_match && pos <= reach {
                                    store_price(opt, pos, MAX_PRICE);
                                    store_litlen(opt, pos, 1);
                                    pos += WORKGROUP_SIZE;
                                }
                                let mut mlen = min_match + t as usize;
                                while mlen <= longest {
                                    let pos = cur + mlen;
                                    let off_base = found.covering(mlen as u32);
                                    let price = base_price + prices.matched(off_base, mlen as u32);
                                    if pos > last_pos || price < load_price(opt, pos) {
                                        store_match(opt, pos, price, off_base, mlen as u32);
                                    }
                                    mlen += WORKGROUP_SIZE;
                                }
                            });
                            if reach > last_pos {
                                last_pos = reach;
                            }
                            if lane == 0 {
                                store_price(opt, last_pos + 1, MAX_PRICE);
                            }
                        }
                    }
                    barrier();
                    if cur == last_pos {
                        break;
                    }
                    cur += 1;
                }
                if !finished_by_match {
                    last_stretch = load(opt, last_pos);
                    cur = last_pos - last_stretch.mlen as usize;
                }
            }
            // The shortest path: resolve the stretch's end, then walk it back and emit forwards.
            if last_stretch.mlen == 0 {
                barrier();
                ip += last_pos;
                continue;
            }
            if last_stretch.litlen == 0 {
                let at = load(opt, cur);
                rep = new_rep(at.rep, last_stretch.off, at.litlen == 0);
            } else {
                rep = last_stretch.rep;
                cur -= last_stretch.litlen as usize;
            }
            // Lane zero stacks the path's sequences above the stretch, overwriting
            // positions the lanes may still be reading, and publishes where it starts.
            // Literals after the last match are not emitted: the next stretch starts
            // at that match's end and searches them again, as libzstd does.
            let store_end = cur + 2;
            barrier();
            if lane == 0 {
                let mut store_start = store_end;
                let mut stretch_pos = cur;
                store(opt, store_end, last_stretch);
                loop {
                    let next = load(opt, stretch_pos);
                    store_litlen(opt, store_start, next.litlen);
                    if next.mlen == 0 {
                        break;
                    }
                    store_start -= 1;
                    store(opt, store_start, next);
                    stretch_pos -= (next.litlen + next.mlen) as usize;
                }
                prices.set_word(BROADCAST_AT, store_start as u32);
            }
            barrier();
            let mut store_pos = prices.word(BROADCAST_AT) as usize;
            while store_pos <= store_end {
                let entry = load(opt, store_pos);
                store_pos += 1;
                if lane == 0 {
                    prices.update(entry.litlen, entry.off, entry.mlen);
                }
                each_lane(|t| {
                    prices.update_literals(&input, anchor, entry.litlen, t);
                    let mut byte = t as usize;
                    while byte < entry.litlen as usize {
                        literals.set(literal_count + byte, input.get(anchor + byte));
                        byte += WORKGROUP_SIZE;
                    }
                });
                literal_count += entry.litlen as usize;
                if lane == 0 {
                    sequences.set(
                        count,
                        super::block::pack(entry.litlen as usize, entry.mlen as usize, entry.off as usize),
                    );
                }
                count += 1;
                anchor += (entry.litlen + entry.mlen) as usize;
                ip = anchor;
            }
            // Lane zero alone wrote the sums it reads; the barrier orders every lane's
            // literal counts before the tables are rebuilt from them.
            if lane == 0 {
                prices.set_base();
            }
            barrier();
            each_lane(|t| prices.tabulate(t));
            clumsy_compute::workgroup::shared_barrier();
        }
        each_lane(|t| {
            let mut byte = t as usize;
            while byte < end - anchor {
                literals.set(literal_count + byte, input.get(anchor + byte));
                byte += WORKGROUP_SIZE;
            }
        });
        barrier();
        pass += 1;
        if pass >= args.passes() {
            return (count, literal_count + end - anchor);
        }
        // The next pass overwrites this one's sequences and literals, priced from its statistics.
        if lane == 0 {
            prices.rescale();
            prices.set_base();
        }
        clumsy_compute::workgroup::shared_barrier();
        each_lane(|t| prices.tabulate(t));
        clumsy_compute::workgroup::shared_barrier();
    }
}
