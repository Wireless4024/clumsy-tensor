//! Match finding over a window, in tiers of prefix length. Every position
//! hashes its first `prefix` bytes; the host sorts (hash, position) pairs with
//! the `sort` module so each bucket lists its positions in order; then every
//! position walks the nearest `depth` earlier positions of its bucket within
//! the window, keeping the first match met and the last `CANDIDATES - 1`
//! improvements on it, so a parser can weigh shorter matches at nearer offsets
//! against longer ones further back. A tier of a longer prefix walks a sparser
//! bucket, so its `depth` nearest members reach much further back for long
//! matches; its candidates merge with the tiers before it. Matches are verified
//! only up to a sufficient length, so a long run costs no more than any other
//! position; the parser extends the match it takes. A tier of the format's
//! shortest prefix, three bytes, takes only the nearest occurrence within a
//! short distance, as libzstd's `hash3` does.
use clumsy_compute::execution;
use clumsy_compute::launch::{
    LaunchContext,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::memory::{
    Global,
    Memory,
    ReadWrite,
};

/// Bytes a match needs in every tier but the shortest, and that tier's prefix.
pub const MIN_MATCH: usize = 4;
/// The format's shortest match, and the prefix of the tier that finds them.
pub const SHORT_MATCH: usize = 3;
/// Furthest back the `SHORT_MATCH` tier looks: a longer distance costs more than three bytes save.
pub const SHORT_WINDOW: u32 = 1 << 18;
/// Longest prefix a tier may hash.
pub const MAX_PREFIX: usize = 32;
/// Longest match a parser may extend to, within what the format's match-length codes reach.
pub const MAX_MATCH: u32 = 1 << 17;
/// Matches kept per position, in increasing length and offset; unused slots are zero.
pub const CANDIDATES: usize = 3;
/// Words a position's matches occupy: its `CANDIDATES` lengths, then its
/// offsets, padded to a power of two so a position's words share one 32-byte
/// sector, as they are written and read by position in no particular order.
pub const SLOT_WORDS: usize = (2 * CANDIDATES).next_power_of_two();

/// Hashes of every position with a full prefix: `entries()` keys and positions.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct HashArgs {
    pub input: Global<u8>,
    pub keys: Global<u32, ReadWrite>,
    pub positions: Global<u32, ReadWrite>,
    pub len: u64,
    /// Hash width in bits, 1 to 32; the sort consumes that many bits.
    pub hash_bits: u32,
    /// Bytes hashed: `SHORT_MATCH`, or a multiple of four from `MIN_MATCH` to `MAX_PREFIX`.
    pub prefix: u32,
}
impl HashArgs {
    pub fn entries(&self) -> u64 {
        self.len.saturating_sub(u64::from(self.prefix) - 1)
    }
}
/// Best matches of every position from the sorted pairs: words
/// `p * SLOT_WORDS ..` of `matches` hold the position's `CANDIDATES` lengths in
/// increasing order, each at least `MIN_MATCH` (`SHORT_MATCH` from that tier)
/// and at most `sufficient`, then their distances back, 1 to `window`; zero
/// lengths fill unused slots.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct CandidateArgs {
    pub input: Global<u8>,
    pub keys: Global<u32>,
    pub positions: Global<u32>,
    pub matches: Global<u32, ReadWrite>,
    pub len: u64,
    pub entries: u64,
    pub window: u32,
    /// Earlier bucket members examined per position.
    pub depth: u32,
    /// Match length beyond which candidates are not compared further.
    pub sufficient: u32,
    /// Bytes the sorted pairs hashed; `entries` is `len - prefix + 1`.
    pub prefix: u32,
    /// Nonzero: combine with the slots already written by an earlier tier
    /// instead of replacing them.
    pub merge: u32,
}

/// Knuth's multiplicative hash of the little-endian prefix, keeping the top `bits` bits, 1 to 32.
#[inline(always)]
pub fn hash(prefix: u32, bits: u32) -> u32 {
    prefix.wrapping_mul(0x9E37_79B1) >> (u32::BITS - bits)
}
/// `hash` of a longer prefix given as little-endian words: each word is folded
/// into the hash of the words before it, so one word hashes as `hash` does.
#[inline(always)]
pub fn hash_words(words: &[u32], bits: u32) -> u32 {
    let mut mixed = 0u32;
    let mut i = 0;
    while i < words.len() {
        mixed = (mixed ^ words[i]).wrapping_mul(0x9E37_79B1);
        i += 1;
    }
    mixed >> (u32::BITS - bits)
}

// The `count` bytes at `at`, up to four, as a little-endian word.
#[inline(always)]
unsafe fn word(input: &impl Memory<u8>, at: usize, count: usize) -> u32 {
    let mut value = 0u32;
    let mut byte = 0;
    while byte < count {
        value |= u32::from(input.get(at + byte)) << (8 * byte);
        byte += 1;
    }
    value
}
// `hash_words` of the `prefix` bytes at `at`: whole words, or the short prefix padded with zeros.
#[inline(always)]
unsafe fn hash_prefix(input: &impl Memory<u8>, at: usize, prefix: usize, bits: u32) -> u32 {
    if prefix == SHORT_MATCH {
        return hash(word(input, at, SHORT_MATCH), bits);
    }
    let mut mixed = 0u32;
    let mut byte = 0;
    while byte < prefix {
        mixed = (mixed ^ word(input, at + byte, 4)).wrapping_mul(0x9E37_79B1);
        byte += 4;
    }
    mixed >> (u32::BITS - bits)
}

pub(crate) fn prefix_ok(prefix: u32) -> bool {
    prefix as usize == SHORT_MATCH
        || (prefix as usize >= MIN_MATCH && prefix as usize <= MAX_PREFIX && prefix.is_multiple_of(4))
}

pub fn hash_plan(args: &HashArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.hash_bits == 0 || args.hash_bits > u32::BITS || !prefix_ok(args.prefix) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "hash bits must be between 1 and 32 and the prefix 3 or a multiple of four from 4 to 32",
        ));
    }
    LaunchPlan::linear(args.entries(), 256, 8, context)
}
/// # Safety
/// `input` addresses `len` readable bytes; `keys` and `positions` address
/// `entries()` writable words each, disjoint from it.
#[inline(always)]
pub unsafe fn hash_positions(args: &impl HashArgsView) {
    let prefix = args.prefix() as usize;
    let entries = (args.len() as usize).saturating_sub(prefix - 1);
    let bits = args.hash_bits();
    let stride = execution::global_size_x();
    let mut at = execution::global_id_x();
    while at < entries {
        args.keys().set(at, hash_prefix(&args.input(), at, prefix, bits));
        args.positions().set(at, at as u32);
        at += stride;
    }
}

pub fn candidate_plan(args: &CandidateArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.window == 0 || args.depth == 0 || (args.sufficient as usize) < MIN_MATCH || !prefix_ok(args.prefix) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "window and depth must be nonzero, the sufficient length at least the minimum match and the prefix 3 or a multiple of four from 4 to 32",
        ));
    }
    if args.entries != args.len.saturating_sub(u64::from(args.prefix) - 1) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "entries disagree with the length and prefix",
        ));
    }
    LaunchPlan::linear(args.len, 256, 8, context)
}
/// Bytes from `at` equal to those `offset` before it, the first `from` already
/// known equal, at most `limit`: eight independent byte loads per step keep the
/// compare from waiting on one load per byte.
/// # Safety
/// `input` addresses `at + limit` readable bytes and `offset` is at most `at`.
#[inline(always)]
pub unsafe fn common_length(input: &impl Memory<u8>, at: usize, offset: usize, from: usize, limit: usize) -> usize {
    let mut length = from;
    while length + 8 <= limit {
        let (mut here, mut there) = (0u64, 0u64);
        let mut i = 0;
        while i < 8 {
            here |= u64::from(input.get(at + length + i)) << (8 * i);
            there |= u64::from(input.get(at - offset + length + i)) << (8 * i);
            i += 1;
        }
        let differ = here ^ there;
        if differ != 0 {
            return length + (differ.trailing_zeros() / 8) as usize;
        }
        length += 8;
    }
    while length < limit && input.get(at + length) == input.get(at - offset + length) {
        length += 1;
    }
    length
}

// Set element `i` of a small array as a select over every slot: a dynamic
// index would move the array to local memory.
#[inline(always)]
fn set<const N: usize>(array: &mut [u32; N], i: usize, value: u32) {
    let mut k = 0;
    while k < N {
        if k == i {
            array[k] = value;
        }
        k += 1;
    }
}

/// A position's matches in increasing length and offset, as the slots hold them.
#[derive(Clone, Copy)]
pub struct Kept {
    pub len: [u32; CANDIDATES],
    pub off: [u32; CANDIDATES],
    pub count: usize,
}
impl Kept {
    pub const EMPTY: Kept = Kept {
        len: [0; CANDIDATES],
        off: [0; CANDIDATES],
        count: 0,
    };
    /// Record an improvement met on a nearest-first walk: the first stays in
    /// slot zero, the slots after it hold the last ones met.
    #[inline(always)]
    pub fn push(&mut self, len: u32, off: u32) {
        if self.count == CANDIDATES {
            let mut slot = 1;
            while slot + 1 < CANDIDATES {
                self.len[slot] = self.len[slot + 1];
                self.off[slot] = self.off[slot + 1];
                slot += 1;
            }
            self.count -= 1;
        }
        set(&mut self.len, self.count, len);
        set(&mut self.off, self.count, off);
        self.count += 1;
    }
    /// Combine two positions' slot sets: of every match either holds, those no
    /// other beats on both length and offset, in increasing order, then the
    /// nearest and the longest `CANDIDATES - 1` of them.
    #[inline(always)]
    pub fn merge(&self, other: &Kept) -> Kept {
        // The union, unused slots included as zero lengths, sorted by length then
        // decreasing offset with a fixed network of exchanges.
        let mut len = [0u32; 2 * CANDIDATES];
        let mut off = [0u32; 2 * CANDIDATES];
        let mut k = 0;
        while k < CANDIDATES {
            len[k] = self.len[k];
            off[k] = self.off[k];
            len[CANDIDATES + k] = other.len[k];
            off[CANDIDATES + k] = other.off[k];
            k += 1;
        }
        let mut pass = 0;
        while pass < 2 * CANDIDATES {
            let mut i = 0;
            while i + 1 < 2 * CANDIDATES {
                if len[i] > len[i + 1] || (len[i] == len[i + 1] && off[i] < off[i + 1]) {
                    let (l, o) = (len[i], off[i]);
                    len[i] = len[i + 1];
                    off[i] = off[i + 1];
                    len[i + 1] = l;
                    off[i + 1] = o;
                }
                i += 1;
            }
            pass += 1;
        }
        // From the longest down, a match stays only if nearer than every longer one.
        let mut frontier = [false; 2 * CANDIDATES];
        let mut nearest = u32::MAX;
        let mut kept = 0;
        let mut k = 2 * CANDIDATES;
        while k > 0 {
            k -= 1;
            if len[k] != 0 && off[k] < nearest {
                nearest = off[k];
                frontier[k] = true;
                kept += 1;
            }
        }
        let mut out = Kept::EMPTY;
        let mut rank = 0;
        let mut k = 0;
        while k < 2 * CANDIDATES {
            if frontier[k] {
                if rank == 0 || rank + (CANDIDATES - 1) >= kept {
                    set(&mut out.len, out.count, len[k]);
                    set(&mut out.off, out.count, off[k]);
                    out.count += 1;
                }
                rank += 1;
            }
            k += 1;
        }
        out
    }
}

/// Position `p`'s slots from a `matches` array.
/// # Safety
/// `matches` addresses `(p + 1) * SLOT_WORDS` readable words.
#[inline(always)]
pub unsafe fn load_slots(matches: &impl Memory<u32>, p: usize) -> Kept {
    let mut kept = Kept::EMPTY;
    let mut slot = 0;
    while slot < CANDIDATES {
        kept.len[slot] = matches.get(p * SLOT_WORDS + slot);
        kept.off[slot] = matches.get(p * SLOT_WORDS + CANDIDATES + slot);
        if kept.len[slot] != 0 {
            kept.count += 1;
        }
        slot += 1;
    }
    kept
}
/// # Safety
/// `matches` addresses `(p + 1) * SLOT_WORDS` writable words.
#[inline(always)]
unsafe fn store_slots(matches: &impl Memory<u32, Access: clumsy_compute::memory::Writable>, p: usize, kept: &Kept) {
    let mut word = 0;
    while word < SLOT_WORDS {
        let value = if word < CANDIDATES {
            kept.len[word]
        } else if word < 2 * CANDIDATES {
            kept.off[word - CANDIDATES]
        } else {
            0
        };
        matches.set(p * SLOT_WORDS + word, value);
        word += 1;
    }
}

/// Work item `i` below `entries` is sorted index `i`; items from `entries` to
/// `len` are the positions without a full prefix, which this tier leaves alone
/// or, when not merging, clears. The `SHORT_MATCH` tier walks one member
/// within `SHORT_WINDOW` and accepts matches from its own length.
/// # Safety
/// `input` addresses `len` readable bytes; `keys`/`positions` the sorted
/// `entries` pairs, each position below `entries`; `matches` addresses
/// `len * SLOT_WORDS` writable words disjoint from everything else, holding an
/// earlier tier's slots when merging.
#[inline(always)]
pub unsafe fn candidates(args: &impl CandidateArgsView) {
    let len = args.len() as usize;
    let entries = args.entries() as usize;
    let short = args.prefix() as usize == SHORT_MATCH;
    let window = if short {
        (args.window() as usize).min(SHORT_WINDOW as usize)
    } else {
        args.window() as usize
    };
    let depth = if short { 1 } else { args.depth() };
    let min_match = if short { SHORT_MATCH } else { MIN_MATCH };
    let sufficient = args.sufficient() as usize;
    let merge = args.merge() != 0;
    let stride = execution::global_size_x();
    let mut item = execution::global_id_x();
    while item < len {
        if item >= entries {
            if !merge {
                store_slots(&args.matches(), item, &Kept::EMPTY);
            }
            item += stride;
            continue;
        }
        let position = args.positions().get(item) as usize;
        let key = args.keys().get(item);
        let limit = (len - position).min(sufficient);
        let mut kept = Kept::EMPTY;
        let mut best_len = 0usize;
        let mut index = item;
        let mut tried = 0;
        // Nothing beats a match reaching the limit, and a longer match than the
        // best must agree at the byte just past it; neither check changes the result.
        while index > 0 && tried < depth && best_len < limit {
            index -= 1;
            if args.keys().get(index) != key {
                break;
            }
            let earlier = args.positions().get(index) as usize;
            let offset = position - earlier;
            if offset > window {
                break;
            }
            tried += 1;
            if best_len != 0 && args.input().get(position + best_len) != args.input().get(earlier + best_len) {
                continue;
            }
            let length = common_length(&args.input(), position, offset, 0, limit);
            if length >= min_match && length > best_len {
                best_len = length;
                kept.push(length as u32, offset as u32);
            }
        }
        if merge {
            kept = load_slots(&args.matches(), position).merge(&kept);
        }
        store_slots(&args.matches(), position, &kept);
        item += stride;
    }
}

#[clumsy_compute::kernel(launch = hash_plan)]
/// # Safety
/// `hash_positions`' contract.
pub unsafe fn clumsy_lz_hash(args: HashArgs) {
    hash_positions(&args);
}
#[clumsy_compute::kernel(launch = candidate_plan)]
/// # Safety
/// `candidates`' contract.
pub unsafe fn clumsy_lz_candidates(args: CandidateArgs) {
    candidates(&args);
}
