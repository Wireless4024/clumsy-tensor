//! Byte-level byte-pair encoding on any owner. The bytes split into chunks
//! (`chunk_start`), merges never cross a chunk or a `PIECE`-byte boundary
//! within one, and a chunk's tokens stay in its byte slots, packed to the
//! front with `END` after them, so one work item rewrites a chunk in place. Ids
//! are stored at one of two widths (`Token`): 16 bits for vocabularies up to
//! 65535 tokens, 24 bits beyond; every entry that touches ids comes in both.
//! Training repeats three entries per merge: count every adjacent pair into a
//! hash table, pick the best (most frequent, then smallest key) by reducing
//! each workgroup's share of the table to one candidate and letting the last workgroup
//! to finish reduce the candidates, and rewrite every piece holding it.
//! Encoding applies the merges by rank to each piece and packs the tokens;
//! decoding expands tokens through the vocabulary's byte strings, built here
//! too. The scans between those steps are the `scan` module's.
use crate::scan::{
    WORKGROUP_SIZE,
    for_each_item,
};
use clumsy_compute::U24;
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
    AtomicValue,
    Global,
    LaunchShared,
    Memory,
    MemoryValue,
    ReadWrite,
    RelativeOffset::Elements32,
    Scope,
    Writable,
    fence,
};
use core::sync::atomic::Ordering;

/// Longest run of bytes a merge can span: a chunk splits into pieces of this many.
pub const PIECE: usize = 64;
/// The base vocabulary, one token per byte.
pub const BASE: u32 = 256;
/// A merge that never happened, and a rank that is none.
pub const NONE: u32 = u32::MAX;
/// A merge slot that never got one; a merge is `a << 32 | b` (`record`).
pub const NO_MERGE: u64 = u64::MAX;
/// The record of a merge of `a` and `b`.
#[inline(always)]
pub const fn record(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}
/// The ids a merge record pairs.
#[inline(always)]
pub const fn recorded(record: u64) -> (u32, u32) {
    ((record >> 32) as u32, record as u32)
}
/// Probes before a table counts as full.
pub const PROBES: usize = 1024;
/// Table widths that keep the slot index and the probe limit sensible.
pub const TABLE_BITS: core::ops::RangeInclusive<u32> = 10..=28;
/// workgroups the best entry runs at most, one candidate each.
pub const CANDIDATES: usize = 1024;
/// The training state, in 64-bit words: the best pair's count and key, the
/// count of workgroups done with their candidates, the full-table flag, then two
/// words per candidate.
pub const STATE_COUNT: usize = 0;
pub const STATE_KEY: usize = 1;
pub const STATE_DONE: usize = 2;
pub const STATE_FULL: usize = 3;
pub const STATE_CANDIDATES: usize = 4;
pub const STATE_WORDS: usize = STATE_CANDIDATES + 2 * CANDIDATES;

/// How ids are stored: the width of one and of a pair of them, the table's key.
pub trait Token: Copy + 'static {
    /// One id in memory.
    type Id: MemoryValue + PartialEq;
    /// A pair of ids.
    type Key: MemoryValue + AtomicValue + Ord;
    /// Tokens at most: every id is below `END`.
    const MAX_VOCAB: u32;
    /// The slot after a piece's last token.
    const END: Self::Id;
    /// A free table slot; no pair of ids is this key.
    const EMPTY: Self::Key;
    /// The id of a value below `MAX_VOCAB`.
    fn id(value: u32) -> Self::Id;
    /// The value of an id, `END` included.
    fn value(id: Self::Id) -> u32;
    /// The key of two values below `MAX_VOCAB`.
    fn key(a: u32, b: u32) -> Self::Key;
    /// The values a key pairs.
    fn pair(key: Self::Key) -> (u32, u32);
    /// The key's bits, as the candidates record them.
    fn bits(key: Self::Key) -> u64;
    /// The key whose bits these are.
    fn from_bits(bits: u64) -> Self::Key;
    /// The key's first slot in a table of `1 << bits`.
    fn slot(key: Self::Key, bits: u32) -> usize;
}
/// Ids of 16 bits: vocabularies up to 65535 tokens, keys of 32 bits.
#[derive(Clone, Copy)]
pub struct Narrow;
/// Ids of 24 bits: vocabularies up to 16777215 tokens, keys of 64 bits.
#[derive(Clone, Copy)]
pub struct Wide;
impl Token for Narrow {
    type Id = u16;
    type Key = u32;
    const MAX_VOCAB: u32 = u16::MAX as u32;
    const END: u16 = u16::MAX;
    const EMPTY: u32 = u32::MAX;
    #[inline(always)]
    fn id(value: u32) -> u16 {
        value as u16
    }
    #[inline(always)]
    fn value(id: u16) -> u32 {
        u32::from(id)
    }
    #[inline(always)]
    fn key(a: u32, b: u32) -> u32 {
        (a << 16) | b
    }
    #[inline(always)]
    fn pair(key: u32) -> (u32, u32) {
        (key >> 16, key & 0xffff)
    }
    #[inline(always)]
    fn bits(key: u32) -> u64 {
        u64::from(key)
    }
    #[inline(always)]
    fn from_bits(bits: u64) -> u32 {
        bits as u32
    }
    #[inline(always)]
    fn slot(key: u32, bits: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) >> (u32::BITS - bits)) as usize
    }
}
impl Token for Wide {
    type Id = U24;
    type Key = u64;
    const MAX_VOCAB: u32 = U24::MAX;
    const END: U24 = U24::new(U24::MAX);
    const EMPTY: u64 = u64::MAX;
    #[inline(always)]
    fn id(value: u32) -> U24 {
        U24::new(value)
    }
    #[inline(always)]
    fn value(id: U24) -> u32 {
        id.get()
    }
    #[inline(always)]
    fn key(a: u32, b: u32) -> u64 {
        (u64::from(a) << 24) | u64::from(b)
    }
    #[inline(always)]
    fn pair(key: u64) -> (u32, u32) {
        ((key >> 24) as u32, (key as u32) & U24::MAX)
    }
    #[inline(always)]
    fn bits(key: u64) -> u64 {
        key
    }
    #[inline(always)]
    fn from_bits(bits: u64) -> u64 {
        bits
    }
    #[inline(always)]
    fn slot(key: u64, bits: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (u64::BITS - bits)) as usize
    }
}

const SPACE: u8 = 0;
const LETTER: u8 = 1;
const DIGIT: u8 = 2;
const OTHER: u8 = 3;
#[inline(always)]
fn class(byte: u8) -> u8 {
    match byte {
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => SPACE,
        b'0'..=b'9' => DIGIT,
        b'A'..=b'Z' | b'a'..=b'z' | 0x80..=0xff => LETTER,
        _ => OTHER,
    }
}
/// Whether a chunk starts at a byte, from its neighbours: at the first byte,
/// where the class (whitespace, letter or any byte above ASCII, digit, other)
/// changes, at the last whitespace byte before a non-whitespace one, and not
/// at a non-whitespace byte after a space, which attaches to it: `" the"`,
/// `"  "`, `"\n"`, `"12"`, `" ."` as GPT-2's pattern splits them.
#[inline(always)]
pub fn chunk_start(prev: Option<u8>, byte: u8, next: Option<u8>) -> bool {
    let Some(prev) = prev else { return true };
    if class(byte) == SPACE {
        class(prev) != SPACE || next.is_some_and(|next| class(next) != SPACE)
    } else {
        prev != b' ' && class(prev) != class(byte)
    }
}
#[inline(always)]
fn leader() -> bool {
    execution::workgroup_id_x() == 0 && execution::local_id_x() == 0
}
// Run `body` for every index below `count`, grid-stride.
#[inline(always)]
fn each(count: usize, mut body: impl FnMut(usize)) {
    let stride = execution::global_size_x();
    let mut at = execution::global_id_x();
    while at < count {
        body(at);
        at += stride;
    }
}
// Run `body` over every piece of a chunk: its first slot and the slot after its last.
#[inline(always)]
unsafe fn each_piece(starts: &impl Memory<u32>, chunk: usize, mut body: impl FnMut(usize, usize)) {
    let start = starts.get(chunk) as usize;
    let end = starts.get(chunk + 1) as usize;
    let mut at = start;
    while at < end {
        body(at, (at + PIECE).min(end));
        at += PIECE;
    }
}
fn linear(work: u64, workgroups_per_compute_unit: u32, context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(work, 256, workgroups_per_compute_unit, context)
}
// Whether a pair beats another: more frequent, or as frequent with the smaller key.
#[inline(always)]
fn better(count: u32, key: u64, than_count: u32, than_key: u64) -> bool {
    count > than_count || (count == than_count && count != 0 && key < than_key)
}

/// The bytes, their chunk-start flags and their initial tokens.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct FlagArgs<T: Token> {
    pub input: Global<u8>,
    pub flags: Global<u32, ReadWrite>,
    pub tokens: Global<T::Id, ReadWrite>,
    pub len: u64,
}
pub fn flags_plan<T: Token>(args: &FlagArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.len > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more bytes than 32-bit positions"));
    }
    linear(args.len, 8, context)
}
/// # Safety
/// `input` addresses `len` readable bytes, `flags` `len` writable words and
/// `tokens` `len` writable ids, all disjoint.
#[inline(always)]
pub unsafe fn flags<T: Token>(args: &impl FlagArgsView<T>) {
    let len = args.len() as usize;
    each(len, |at| {
        let byte = args.input().get(at);
        let prev = if at > 0 { Some(args.input().get(at - 1)) } else { None };
        let next = if at + 1 < len {
            Some(args.input().get(at + 1))
        } else {
            None
        };
        args.flags().set(at, u32::from(chunk_start(prev, byte, next)));
        args.tokens().set(at, T::id(u32::from(byte)));
    });
}

/// The bytes, their scanned flags, and the chunk starts to fill: `chunks` of
/// them and the byte count after.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct ChunkArgs {
    pub input: Global<u8>,
    pub flags: Global<u32>,
    pub starts: Global<u32, ReadWrite>,
    pub len: u64,
    pub chunks: u64,
}
pub fn chunks_plan(args: &ChunkArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.len > u64::from(u32::MAX) || args.chunks > args.len {
        return Err(LaunchError::InvalidWork("chunks beyond the 32-bit byte count"));
    }
    linear(args.len, 8, context)
}
/// # Safety
/// `input` addresses `len` readable bytes, `flags` their exclusive scan,
/// `starts` `chunks + 1` writable words.
#[inline(always)]
pub unsafe fn chunks(args: &impl ChunkArgsView) {
    let len = args.len() as usize;
    each(len, |at| {
        let byte = args.input().get(at);
        let prev = if at > 0 { Some(args.input().get(at - 1)) } else { None };
        let next = if at + 1 < len {
            Some(args.input().get(at + 1))
        } else {
            None
        };
        if chunk_start(prev, byte, next) {
            args.starts().set(args.flags().get(at) as usize, at as u32);
        }
        if at == 0 {
            args.starts().set(args.chunks() as usize, len as u32);
        }
    });
}

/// One training step's record: the chunks' tokens and starts, the pair table
/// (`1 << table_bits` keys and counts), the state (`STATE_WORDS`), and the
/// merges and vocabulary byte lengths filled as merges happen.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct TrainArgs<T: Token> {
    pub tokens: Global<T::Id, ReadWrite>,
    pub starts: Global<u32>,
    pub keys: Global<T::Key, ReadWrite>,
    pub counts: Global<u32, ReadWrite>,
    pub state: Global<u64, ReadWrite>,
    pub merges: Global<u64, ReadWrite>,
    pub lengths: Global<u32, ReadWrite>,
    pub chunks: u64,
    pub table_bits: u32,
    pub merge: u32,
}
fn train_check<T: Token>(args: &TrainArgs<T>) -> Result<(), LaunchError> {
    if !TABLE_BITS.contains(&args.table_bits) {
        return Err(LaunchError::InvalidWork("table bits outside TABLE_BITS"));
    }
    if args.chunks > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more chunks than 32-bit starts"));
    }
    if args.merge >= T::MAX_VOCAB - BASE {
        return Err(LaunchError::InvalidWork("merge beyond the width's vocabulary"));
    }
    Ok(())
}
/// One work item per chunk.
pub fn count_plan<T: Token>(args: &TrainArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    train_check(args)?;
    linear(args.chunks, 8, context)
}
/// At most `CANDIDATES` workgroups of `WORKGROUP_SIZE` over the table, with the reduction's
/// shared memory; a work item reduces many slots before the workgroup reduces its work items.
pub fn best_plan<T: Token>(args: &TrainArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    train_check(args)?;
    let slots = 1u64 << args.table_bits;
    let grid = slots
        .div_ceil(WORKGROUP_SIZE as u64)
        .min(u64::from(gpu.compute_unit_count) * 4)
        .min(CANDIDATES as u64)
        .max(1);
    let config = LaunchConfig {
        workgroup_count: [grid as u32, 1, 1],
        workgroup_size: [WORKGROUP_SIZE as u32, 1, 1],
        dynamic_shared_bytes: BEST_SHARED,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: slots,
    }))
}
/// One work item per chunk.
pub fn merge_plan<T: Token>(args: &TrainArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    train_check(args)?;
    linear(args.chunks, 8, context)
}

// Add one to the key's count, claiming a slot for it on first sight.
#[inline(always)]
unsafe fn tally<T: Token>(args: &impl TrainArgsView<T>, key: T::Key) {
    let bits = args.table_bits();
    let mask = (1usize << bits) - 1;
    let mut at = T::slot(key, bits);
    let mut probes = 0;
    loop {
        let slot = args.keys().offset_elements(at);
        let found = slot.atomic_load(Ordering::Relaxed, Scope::Device);
        let holder = if found == T::EMPTY {
            slot.atomic_compare_exchange(T::EMPTY, key, Ordering::Relaxed, Scope::Device)
        } else {
            found
        };
        if holder == T::EMPTY || holder == key {
            args.counts()
                .offset_elements(at)
                .atomic_rmw(AtomicOp::Add, 1, Ordering::Relaxed, Scope::Device);
            return;
        }
        probes += 1;
        if probes == PROBES {
            args.state()
                .offset_elements(STATE_FULL)
                .atomic_store(1, Ordering::Relaxed, Scope::Device);
            return;
        }
        at = (at + 1) & mask;
    }
}
/// # Safety
/// `tokens` addresses the chunks' slots, `starts` `chunks + 1` words, `keys`
/// and `counts` `1 << table_bits` entries each with every free key `EMPTY` and
/// every count zero, `state` `STATE_WORDS` words.
#[inline(always)]
pub unsafe fn count<T: Token>(args: &impl TrainArgsView<T>) {
    each(args.chunks() as usize, |chunk| {
        each_piece(&args.starts(), chunk, |from, to| {
            let mut prev = T::value(args.tokens().get(from));
            let mut at = from + 1;
            while at < to {
                let next = args.tokens().get(at);
                if next == T::END {
                    break;
                }
                let next = T::value(next);
                tally(args, T::key(prev, next));
                prev = next;
                at += 1;
            }
        })
    });
}

/// The best entry's per-work-item candidates.
pub const BEST_COUNTS: LaunchShared<u32> = LaunchShared::first(WORKGROUP_SIZE);
pub const BEST_KEYS: LaunchShared<u64> = LaunchShared::after(&BEST_COUNTS, WORKGROUP_SIZE);
/// Shared memory the best entry needs.
pub const BEST_SHARED: usize = BEST_KEYS.end();

/// The most frequent pair, the smallest key among equals, into the state's
/// count and key words: each work item reduces its slots (leaving them empty for
/// the next step), the workgroup its work items, and the last workgroup to record its
/// candidate the candidates. A count of zero means no pair.
/// # Safety
/// `keys` and `counts` address `1 << table_bits` entries, `state`
/// `STATE_WORDS` words with the done count zero; the grid has at most
/// `CANDIDATES` workgroups, every work item of a workgroup reaches the barriers, and the
/// launch sized shared memory to `BEST_SHARED`.
#[inline(always)]
pub unsafe fn best<T: Token>(args: &impl TrainArgsView<T>) {
    let slots = 1usize << args.table_bits();
    clumsy_compute::__cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            let counts = BEST_COUNTS.view();
            let keys = BEST_KEYS.view();
        } else {
            let mut counts_storage = core::mem::MaybeUninit::<[u32; BEST_COUNTS.len()]>::uninit();
            let mut keys_storage = core::mem::MaybeUninit::<[u64; BEST_KEYS.len()]>::uninit();
            let counts = counts_storage.as_mut_ptr().cast::<u32>();
            let keys = keys_storage.as_mut_ptr().cast::<u64>();
        }
    }
    let workgroup_id = execution::workgroup_id_x() as usize;
    let workgroup_count = execution::num_workgroups_x() as usize;
    for_each_item(|local_id| {
        let mut top_count = 0u32;
        let mut top_key = 0u64;
        let mut at = workgroup_id * WORKGROUP_SIZE + local_id as usize;
        while at < slots {
            let count = args.counts().get(at);
            if count != 0 {
                let key = T::bits(args.keys().get(at));
                if better(count, key, top_count, top_key) {
                    top_count = count;
                    top_key = key;
                }
                args.counts().set(at, 0u32);
                args.keys().set(at, T::EMPTY);
            }
            at += workgroup_count * WORKGROUP_SIZE;
        }
        counts.set(Elements32(local_id), top_count);
        keys.set(Elements32(local_id), top_key);
    });
    clumsy_compute::workgroup::shared_barrier();
    let mut half = WORKGROUP_SIZE as u32 / 2;
    while half > 0 {
        for_each_item(|local_id| {
            if local_id < half {
                let own = Elements32(local_id);
                let peer = Elements32(local_id + half);
                let (count, key) = (counts.get(peer), keys.get(peer));
                if better(count, key, counts.get(own), keys.get(own)) {
                    counts.set(own, count);
                    keys.set(own, key);
                }
            }
        });
        clumsy_compute::workgroup::shared_barrier();
        half /= 2;
    }
    for_each_item(|local_id| {
        if local_id != 0 {
            return;
        }
        let state = args.state();
        state.set(STATE_CANDIDATES + 2 * workgroup_id, u64::from(counts.get(0)));
        state.set(STATE_CANDIDATES + 2 * workgroup_id + 1, keys.get(0));
        fence(Ordering::Release, Scope::Device);
        let done = state
            .offset_elements(STATE_DONE)
            .atomic_rmw(AtomicOp::Add, 1, Ordering::AcqRel, Scope::Device);
        if done + 1 == workgroup_count as u64 {
            fence(Ordering::Acquire, Scope::Device);
            let mut top_count = 0u32;
            let mut top_key = 0u64;
            let mut other = 0;
            while other < workgroup_count {
                let count = state.get(STATE_CANDIDATES + 2 * other) as u32;
                let key = state.get(STATE_CANDIDATES + 2 * other + 1);
                if better(count, key, top_count, top_key) {
                    top_count = count;
                    top_key = key;
                }
                other += 1;
            }
            state.set(STATE_COUNT, u64::from(top_count));
            state.set(STATE_KEY, top_key);
            state.set(STATE_DONE, 0u64);
        }
    });
}

// Replace every `a, b` in the piece with `new`, left to right, and mark the freed slots.
#[inline(always)]
unsafe fn rewrite<T: Token>(
    tokens: &impl Memory<T::Id, Access: Writable>,
    from: usize,
    to: usize,
    a: T::Id,
    b: T::Id,
    new: T::Id,
) {
    let mut read = from;
    let mut write = from;
    while read < to {
        let token = tokens.get(read);
        if token == T::END {
            break;
        }
        if token == a && read + 1 < to && tokens.get(read + 1) == b {
            tokens.set(write, new);
            read += 2;
        } else {
            if write != read {
                tokens.set(write, token);
            }
            read += 1;
        }
        write += 1;
    }
    while write < read {
        tokens.set(write, T::END);
        write += 1;
    }
}
/// Apply the step's best pair as token `BASE + merge` everywhere and record
/// it; a step without a pair records nothing.
/// # Safety
/// `count`'s contract, the state's count and key the step's best, `merges`
/// `merge + 1` and `lengths` `BASE + merge + 1` writable words with the base
/// lengths one.
#[inline(always)]
pub unsafe fn merge<T: Token>(args: &impl TrainArgsView<T>) {
    let step = args.merge();
    let count = args.state().get(STATE_COUNT);
    if count == 0 {
        return;
    }
    let key = T::from_bits(args.state().get(STATE_KEY));
    let (a, b) = T::pair(key);
    let new = BASE + step;
    if leader() {
        args.merges().set(step as usize, record(a, b));
        let length = args.lengths().get(a as usize) + args.lengths().get(b as usize);
        args.lengths().set(new as usize, length);
    }
    let (a, b, new) = (T::id(a), T::id(b), T::id(new));
    each(args.chunks() as usize, |chunk| {
        each_piece(&args.starts(), chunk, |from, to| {
            rewrite::<T>(&args.tokens(), from, to, a, b, new)
        })
    });
}

/// The vocabulary's byte strings: every token's bytes at its offset.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct VocabArgs {
    pub merges: Global<u64>,
    pub offsets: Global<u32>,
    pub bytes: Global<u8, ReadWrite>,
    pub vocab: u64,
}
pub fn vocab_plan(args: &VocabArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.vocab < u64::from(BASE) || args.vocab > u64::from(Wide::MAX_VOCAB) {
        return Err(LaunchError::InvalidWork("vocabulary outside BASE..=MAX_VOCAB"));
    }
    linear(args.vocab, 8, context)
}
/// # Safety
/// `merges` addresses `vocab - BASE` records of earlier tokens, `offsets` the
/// scanned byte lengths of `vocab` tokens, `bytes` their total.
#[inline(always)]
pub unsafe fn vocab(args: &impl VocabArgsView) {
    each(args.vocab() as usize, |token| {
        let mut at = args.offsets().get(token) as usize;
        // Pending subtrees, leftmost on top; they hold at most the token's bytes.
        let mut stack = [0u32; PIECE];
        stack[0] = token as u32;
        let mut depth = 1;
        while depth > 0 {
            depth -= 1;
            let pending = stack[depth];
            if pending < BASE {
                args.bytes().set(at, pending as u8);
                at += 1;
            } else {
                let (a, b) = recorded(args.merges().get((pending - BASE) as usize));
                stack[depth] = b;
                stack[depth + 1] = a;
                depth += 2;
            }
        }
    });
}

/// Encoding's record: the chunks' tokens and starts, the merges as keys sorted
/// ascending with their ranks, and each chunk's token count to fill.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct EncodeArgs<T: Token> {
    pub tokens: Global<T::Id, ReadWrite>,
    pub starts: Global<u32>,
    pub keys: Global<T::Key>,
    pub ranks: Global<u32>,
    pub counts: Global<u32, ReadWrite>,
    pub chunks: u64,
    pub merges: u64,
}
pub fn encode_plan<T: Token>(args: &EncodeArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.chunks > u64::from(u32::MAX) || args.merges > u64::from(T::MAX_VOCAB - BASE) {
        return Err(LaunchError::InvalidWork("chunks or merges beyond their limits"));
    }
    linear(args.chunks, 8, context)
}
// The rank of a key among the sorted merges, `NONE` when it is none of them.
#[inline(always)]
unsafe fn rank<T: Token>(args: &impl EncodeArgsView<T>, key: T::Key) -> u32 {
    let mut low = 0usize;
    let mut high = args.merges() as usize;
    while low < high {
        let mid = low + (high - low) / 2;
        let found = args.keys().get(mid);
        if found < key {
            low = mid + 1;
        } else if found > key {
            high = mid;
        } else {
            return args.ranks().get(mid);
        }
    }
    NONE
}
/// # Safety
/// `tokens` addresses the chunks' byte slots holding their bytes, `starts`
/// `chunks + 1` words, `keys` and `ranks` `merges` entries, `counts` `chunks`
/// writable words.
#[inline(always)]
pub unsafe fn encode<T: Token>(args: &impl EncodeArgsView<T>) {
    each(args.chunks() as usize, |chunk| {
        let mut total = 0usize;
        each_piece(&args.starts(), chunk, |from, to| {
            loop {
                let mut lowest = NONE;
                let mut found = T::EMPTY;
                let mut prev = T::value(args.tokens().get(from));
                let mut at = from + 1;
                while at < to {
                    let next = args.tokens().get(at);
                    if next == T::END {
                        break;
                    }
                    let next = T::value(next);
                    let key = T::key(prev, next);
                    let rank = rank(args, key);
                    if rank < lowest {
                        lowest = rank;
                        found = key;
                    }
                    prev = next;
                    at += 1;
                }
                if lowest == NONE {
                    total += at - from;
                    break;
                }
                let (a, b) = T::pair(found);
                rewrite::<T>(&args.tokens(), from, to, T::id(a), T::id(b), T::id(BASE + lowest));
            }
        });
        args.counts().set(chunk, total as u32);
    });
}

/// Packing's record: the chunks' tokens and starts, the scanned counts, the output.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct GatherArgs<T: Token> {
    pub tokens: Global<T::Id>,
    pub starts: Global<u32>,
    pub offsets: Global<u32>,
    pub out: Global<u32, ReadWrite>,
    pub chunks: u64,
}
pub fn gather_plan<T: Token>(args: &GatherArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.chunks > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more chunks than 32-bit starts"));
    }
    linear(args.chunks, 8, context)
}
/// # Safety
/// `tokens` addresses the chunks' slots, `starts` `chunks + 1` words,
/// `offsets` the scanned token counts, `out` their total.
#[inline(always)]
pub unsafe fn gather<T: Token>(args: &impl GatherArgsView<T>) {
    each(args.chunks() as usize, |chunk| {
        let mut out = args.offsets().get(chunk) as usize;
        each_piece(&args.starts(), chunk, |from, to| {
            let mut at = from;
            while at < to {
                let token = args.tokens().get(at);
                if token == T::END {
                    break;
                }
                args.out().set(out, T::value(token));
                out += 1;
                at += 1;
            }
        });
    });
}

/// Decoding's record: the tokens, the vocabulary's byte lengths, offsets and
/// bytes, each token's size to fill (its scan then places it) and the output.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct DecodeArgs {
    pub tokens: Global<u32>,
    pub lengths: Global<u32>,
    pub offsets: Global<u32>,
    pub bytes: Global<u8>,
    pub sizes: Global<u32, ReadWrite>,
    pub out: Global<u8, ReadWrite>,
    pub len: u64,
    pub vocab: u64,
}
fn decode_check(args: &DecodeArgs) -> Result<(), LaunchError> {
    if args.len > u64::from(u32::MAX) {
        return Err(LaunchError::InvalidWork("more tokens than 32-bit positions"));
    }
    if args.vocab < u64::from(BASE) || args.vocab > u64::from(Wide::MAX_VOCAB) {
        return Err(LaunchError::InvalidWork("vocabulary outside BASE..=MAX_VOCAB"));
    }
    Ok(())
}
pub fn sizes_plan(args: &DecodeArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    decode_check(args)?;
    linear(args.len, 8, context)
}
pub fn expand_plan(args: &DecodeArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    decode_check(args)?;
    linear(args.len, 8, context)
}
/// Each token's byte length; an id outside the vocabulary, which the host
/// rejects before launching, has none.
/// # Safety
/// `tokens` addresses `len` readable words, `lengths` `vocab` words, `sizes`
/// `len` writable words.
#[inline(always)]
pub unsafe fn sizes(args: &impl DecodeArgsView) {
    let vocab = args.vocab() as usize;
    each(args.len() as usize, |at| {
        let token = args.tokens().get(at) as usize;
        let size = if token < vocab { args.lengths().get(token) } else { 0 };
        args.sizes().set(at, size);
    });
}
/// # Safety
/// `sizes`'s contract with `sizes` scanned, `offsets` and `bytes` the
/// vocabulary's, `out` the total of the sizes.
#[inline(always)]
pub unsafe fn expand(args: &impl DecodeArgsView) {
    let vocab = args.vocab() as usize;
    each(args.len() as usize, |at| {
        let token = args.tokens().get(at) as usize;
        if token >= vocab {
            return;
        }
        let length = args.lengths().get(token) as usize;
        let source = args.offsets().get(token) as usize;
        let target = args.sizes().get(at) as usize;
        let mut byte = 0;
        while byte < length {
            args.out().set(target + byte, args.bytes().get(source + byte));
            byte += 1;
        }
    });
}

macro_rules! entries {
    ($token:ty, $flags:ident, $count:ident, $best:ident, $merge:ident, $encode:ident, $gather:ident) => {
        #[clumsy_compute::kernel(launch = flags_plan::<$token>)]
        /// # Safety
        /// `flags`'s contract.
        pub unsafe fn $flags(args: FlagArgs<$token>) {
            flags::<$token>(&args);
        }
        #[clumsy_compute::kernel(launch = count_plan::<$token>)]
        /// # Safety
        /// `count`'s contract.
        pub unsafe fn $count(args: TrainArgs<$token>) {
            count::<$token>(&args);
        }
        #[clumsy_compute::kernel(launch = best_plan::<$token>)]
        /// # Safety
        /// `best`'s contract.
        pub unsafe fn $best(args: TrainArgs<$token>) {
            best::<$token>(&args);
        }
        #[clumsy_compute::kernel(launch = merge_plan::<$token>)]
        /// # Safety
        /// `merge`'s contract.
        pub unsafe fn $merge(args: TrainArgs<$token>) {
            merge::<$token>(&args);
        }
        #[clumsy_compute::kernel(launch = encode_plan::<$token>)]
        /// # Safety
        /// `encode`'s contract.
        pub unsafe fn $encode(args: EncodeArgs<$token>) {
            encode::<$token>(&args);
        }
        #[clumsy_compute::kernel(launch = gather_plan::<$token>)]
        /// # Safety
        /// `gather`'s contract.
        pub unsafe fn $gather(args: GatherArgs<$token>) {
            gather::<$token>(&args);
        }
    };
}
entries!(
    Narrow,
    clumsy_bpe_flags16,
    clumsy_bpe_count16,
    clumsy_bpe_best16,
    clumsy_bpe_merge16,
    clumsy_bpe_encode16,
    clumsy_bpe_gather16
);
entries!(
    Wide,
    clumsy_bpe_flags24,
    clumsy_bpe_count24,
    clumsy_bpe_best24,
    clumsy_bpe_merge24,
    clumsy_bpe_encode24,
    clumsy_bpe_gather24
);

#[clumsy_compute::kernel(launch = chunks_plan)]
/// # Safety
/// `chunks`'s contract.
pub unsafe fn clumsy_bpe_chunks(args: ChunkArgs) {
    chunks(&args);
}
#[clumsy_compute::kernel(launch = vocab_plan)]
/// # Safety
/// `vocab`'s contract.
pub unsafe fn clumsy_bpe_vocab(args: VocabArgs) {
    vocab(&args);
}
#[clumsy_compute::kernel(launch = sizes_plan)]
/// # Safety
/// `sizes`'s contract.
pub unsafe fn clumsy_bpe_sizes(args: DecodeArgs) {
    sizes(&args);
}
#[clumsy_compute::kernel(launch = expand_plan)]
/// # Safety
/// `expand`'s contract.
pub unsafe fn clumsy_bpe_expand(args: DecodeArgs) {
    expand(&args);
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr::{
        null,
        null_mut,
    };

    #[test]
    fn best_breaks_ties_across_items_and_clears_every_stride() {
        fn check<T: Token>() {
            let mut keys = [T::EMPTY; 1024];
            let mut counts = [0u32; 1024];
            let mut state = [0u64; STATE_WORDS];
            let winner = T::key(300, 7);
            for (slot, count, key) in [(0, 9, T::key(301, 2)), (255, 8, T::key(1, 2)), (1023, 9, winner)] {
                keys[slot] = key;
                counts[slot] = count;
            }
            let args = TrainArgs::<T> {
                keys: Global::new_mut(keys.as_mut_ptr()),
                counts: Global::new_mut(counts.as_mut_ptr()),
                state: Global::new_mut(state.as_mut_ptr()),
                table_bits: 10,
                tokens: Global::new_mut(null_mut()),
                starts: Global::new(null()),
                merges: Global::new_mut(null_mut()),
                lengths: Global::new_mut(null_mut()),
                chunks: 0,
                merge: 0,
            };
            // SAFETY: best accesses only the full table and the zeroed state.
            unsafe { best::<T>(&args) };
            assert_eq!(state[STATE_COUNT], 9);
            assert_eq!(state[STATE_KEY], T::bits(winner));
            assert_eq!(state[STATE_DONE], 0);
            assert!(counts.iter().all(|&count| count == 0));
            assert!(keys.iter().all(|&key| key == T::EMPTY));
        }
        check::<Narrow>();
        check::<Wide>();
    }
}
