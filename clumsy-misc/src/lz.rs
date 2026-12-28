//! Match finding on any owner: for each tier of prefix length, hash every
//! position, sort the pairs, then walk each position's bucket for candidates,
//! merged across tiers. The input is one window-addressed segment of at most
//! 32-bit positions; `zstd::compress` feeds it segments with their window.
use crate::sort::{
    count_words,
    sort_host,
};
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_misc_kernels::lz::{
    CANDIDATES,
    CandidateArgs,
    HashArgs,
    MAX_PREFIX,
    MIN_MATCH,
    SHORT_MATCH,
    SLOT_WORDS,
    clumsy_lz_candidates,
    clumsy_lz_hash,
};
use clumsy_tensor::{
    Device,
    Result,
};

/// Tiers of prefix length the finder may run.
pub const TIERS: usize = 5;

/// How far and how hard to look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchOptions {
    /// Matches reach back at most `1 << window_log` bytes; 23 is zstd's `--long=23`.
    pub window_log: u32,
    /// Hash width of the `MIN_MATCH`-byte tier: buckets are `1 << hash_bits`,
    /// and the standalone sort consumes up to eight bits per pass.
    pub hash_bits: u32,
    /// Hash width of every other tier: the longer prefixes' keys are rarer, so
    /// more bits keep distinct prefixes out of each other's buckets, and 24 bits
    /// cover the 3-byte tier's whole key.
    pub long_hash_bits: u32,
    /// Earlier bucket members examined per position in every tier.
    pub depth: u32,
    /// Match length beyond which candidates are not compared further; the parser
    /// extends the match it takes. 256 is libzstd's target length at level 19.
    pub sufficient: u32,
    /// Prefix lengths hashed, increasing: `SHORT_MATCH` for the format's
    /// shortest matches at short distances, then multiples of four from
    /// `MIN_MATCH`, zero after the last. A longer prefix's buckets are sparser,
    /// so the same depth reaches further back for long matches; each tier costs
    /// a sort.
    pub prefixes: [u32; TIERS],
}
impl Default for MatchOptions {
    fn default() -> Self {
        Self {
            window_log: 23,
            hash_bits: 20,
            long_hash_bits: 24,
            depth: 32,
            sufficient: 256,
            prefixes: [3, 4, 8, 16, 32],
        }
    }
}
impl MatchOptions {
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(
            (1..=31).contains(&self.window_log),
            "window log must be between 1 and 31, not {}",
            self.window_log
        );
        ensure!(
            (1..=u32::BITS).contains(&self.hash_bits) && (1..=u32::BITS).contains(&self.long_hash_bits),
            "hash bits must be between 1 and 32, not {} and {}",
            self.hash_bits,
            self.long_hash_bits
        );
        ensure!(self.depth != 0, "depth must be nonzero");
        ensure!(
            self.sufficient as usize >= MIN_MATCH,
            "the sufficient length must be at least {MIN_MATCH}"
        );
        let tiers = self.tiers();
        ensure!(!tiers.is_empty(), "at least one prefix tier is needed");
        ensure!(
            self.prefixes[tiers.len()..].iter().all(|&prefix| prefix == 0),
            "prefixes end at the first zero: {:?}",
            self.prefixes
        );
        for (i, &prefix) in tiers.iter().enumerate() {
            ensure!(
                prefix as usize == SHORT_MATCH
                    || ((MIN_MATCH..=MAX_PREFIX).contains(&(prefix as usize)) && prefix.is_multiple_of(4)),
                "prefix {prefix} is not {SHORT_MATCH} or a multiple of four from {MIN_MATCH} to {MAX_PREFIX}"
            );
            ensure!(
                i == 0 || tiers[i - 1] < prefix,
                "prefixes must increase: {:?}",
                self.prefixes
            );
        }
        Ok(())
    }
    /// The prefix lengths in use.
    pub fn tiers(&self) -> &[u32] {
        let count = self.prefixes.iter().position(|&prefix| prefix == 0).unwrap_or(TIERS);
        &self.prefixes[..count]
    }
    fn bits(&self, prefix: u32) -> u32 {
        if prefix as usize == MIN_MATCH {
            self.hash_bits
        } else {
            self.long_hash_bits
        }
    }
}

/// Per position, up to `CANDIDATES` matches within the window, compared up to
/// `sufficient` bytes: in each tier, walking the nearest `depth` earlier
/// positions sharing the hashed prefix (the nearest one within `SHORT_WINDOW`
/// for the `SHORT_MATCH` tier), every match longer than those before it is an
/// improvement, and the first improvement with the last `CANDIDATES - 1` are
/// kept; the tiers' matches combine into those no other beats on both length
/// and offset, again the nearest and the longest. Words `p * SLOT_WORDS ..` hold
/// position `p`'s increasing lengths (each at least its tier's prefix), then
/// their distances back, zero lengths filling unused slots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Matches {
    pub words: Vec<u32>,
}
impl Matches {
    /// The length and offset in slot `slot` of `position`, zero when unused.
    pub fn slot(&self, position: usize, slot: usize) -> (u32, u32) {
        let base = position * SLOT_WORDS;
        (self.words[base + slot], self.words[base + CANDIDATES + slot])
    }
    /// The longest match at `position`: its length and offset, zero when none.
    pub fn longest(&self, position: usize) -> (u32, u32) {
        (0..CANDIDATES)
            .rev()
            .map(|slot| self.slot(position, slot))
            .find(|(len, _)| *len != 0)
            .unwrap_or((0, 0))
    }
}

pub fn find_matches(device: &Device, input: &[u8], options: &MatchOptions) -> Result<Matches> {
    options.check()?;
    ensure!(
        input.len() <= u32::MAX as usize,
        "{} bytes exceed the 32-bit positions of one segment",
        input.len()
    );
    let len = input.len();
    if len == 0 {
        return Ok(Matches::default());
    }
    let window = 1u32 << options.window_log;
    match device {
        Device::Cpu => {
            let mut matches = Matches {
                words: vec![0u32; len * SLOT_WORDS],
            };
            for (tier, &prefix) in options.tiers().iter().enumerate() {
                let entries = len.saturating_sub(prefix as usize - 1);
                let bits = options.bits(prefix);
                let mut pairs = (vec![0u32; entries], vec![0u32; entries]);
                let hashing = HashArgs {
                    input: Global::from(input),
                    keys: Global::from(&mut pairs.0[..]),
                    positions: Global::from(&mut pairs.1[..]),
                    len: len as u64,
                    hash_bits: bits,
                    prefix,
                };
                // Every pointee is a live vector or the input slice, of exactly the extents the entries use.
                unsafe { clumsy_lz_hash::TYPED.dispatch(hashing) };
                let mut scratch = (vec![0u32; entries], vec![0u32; entries]);
                let mut counts = vec![0u32; count_words(entries)];
                sort_host(&mut pairs, &mut scratch, &mut counts, bits)?;
                let candidates = CandidateArgs {
                    input: Global::from(input),
                    keys: Global::from(&pairs.0[..]),
                    positions: Global::from(&pairs.1[..]),
                    matches: Global::from(&mut matches.words[..]),
                    len: len as u64,
                    entries: entries as u64,
                    window,
                    depth: options.depth,
                    sufficient: options.sufficient,
                    prefix,
                    merge: u32::from(tier > 0),
                };
                unsafe { clumsy_lz_candidates::TYPED.dispatch(candidates) };
            }
            Ok(matches)
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        device => {
            use crate::sort::words_of;
            let source = crate::buffer::Buffer::upload(device, input)?;
            let matches = match_buffers(device, &source, 0, len, options)?;
            // The candidate entry wrote every slot.
            Ok(Matches {
                words: words_of(&unsafe { matches.download()? }, len * SLOT_WORDS)?,
            })
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        other => crate::words::unsupported(other),
    }
}

/// What the matches say about an input.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MatchSummary {
    pub positions: usize,
    pub matched: usize,
    pub mean_len: f64,
    pub max_len: u32,
    /// Mean of log2(offset) over matched positions: how far back the matches reach.
    pub mean_log2_off: f64,
}
pub fn summarize(matches: &Matches) -> MatchSummary {
    let positions = matches.words.len() / SLOT_WORDS;
    let matched: Vec<(u32, u32)> = (0..positions)
        .map(|position| matches.longest(position))
        .filter(|(len, _)| *len != 0)
        .collect();
    let count = matched.len();
    MatchSummary {
        positions,
        matched: count,
        mean_len: if count == 0 {
            0.0
        } else {
            matched.iter().map(|(len, _)| f64::from(*len)).sum::<f64>() / count as f64
        },
        max_len: matched.iter().map(|(len, _)| *len).max().unwrap_or(0),
        mean_log2_off: if count == 0 {
            0.0
        } else {
            matched.iter().map(|(_, off)| f64::from(*off).log2()).sum::<f64>() / count as f64
        },
    }
}

/// `find_matches` for the `len` bytes at `offset` of `source`, already on
/// `device`, leaving the matches in a device buffer of `len * SLOT_WORDS`
/// words, written on the device's stream. The options are validated as by
/// `find_matches`.
#[cfg(any(feature = "cuda", feature = "hip"))]
pub fn match_buffers(
    device: &Device,
    source: &crate::buffer::Buffer,
    offset: usize,
    len: usize,
    options: &MatchOptions,
) -> Result<crate::buffer::Buffer> {
    use crate::buffer::Buffer;
    use crate::sort::sort_device;
    use clumsy_compute::launch::LaunchDecision;
    options.check()?;
    ensure!(
        source.len() >= offset + len && len <= u32::MAX as usize,
        "{len} bytes at {offset} do not fit the source buffer or the 32-bit positions of one segment"
    );
    let window = 1u32 << options.window_log;
    // The shortest prefix has the most entries; every tier fits its buffers.
    let most = len.saturating_sub(SHORT_MATCH - 1);
    let words = most * size_of::<u32>();
    let mut pairs = (Buffer::new(device, words)?, Buffer::new(device, words)?);
    let mut scratch = (Buffer::new(device, words)?, Buffer::new(device, words)?);
    let mut counts = Buffer::new(device, count_words(most) * size_of::<u32>())?;
    let mut matches = Buffer::new(device, len * SLOT_WORDS * size_of::<u32>())?;
    if len == 0 {
        return Ok(matches);
    }
    for (tier, &prefix) in options.tiers().iter().enumerate() {
        let entries = len.saturating_sub(prefix as usize - 1);
        let bits = options.bits(prefix);
        {
            let (input, _input) = source.read();
            let (keys, _keys) = pairs.0.write();
            let (positions, _positions) = pairs.1.write();
            let hashing = HashArgs {
                input: Global::new((input as *const u8).wrapping_add(offset)),
                keys: Global::new_mut(keys as *mut u32),
                positions: Global::new_mut(positions as *mut u32),
                len: len as u64,
                hash_bits: bits,
                prefix,
            };
            // The addresses belong to `device` and their guards live through the submission.
            let decision = unsafe { device.launch(&crate::MISC, &clumsy_lz_hash::TYPED, &hashing, &())? };
            ensure!(
                entries == 0 || matches!(decision, LaunchDecision::Run(_)),
                "hashing was skipped for {len} bytes"
            );
        }
        sort_device(device, &mut pairs, &mut scratch, &mut counts, entries, bits)?;
        {
            let (input, _input) = source.read();
            let (keys, _keys) = pairs.0.read();
            let (positions, _positions) = pairs.1.read();
            let (slots, _slots) = matches.write();
            let candidates = CandidateArgs {
                input: Global::new((input as *const u8).wrapping_add(offset)),
                keys: Global::new(keys as *const u32),
                positions: Global::new(positions as *const u32),
                matches: Global::new_mut(slots as *mut u32),
                len: len as u64,
                entries: entries as u64,
                window,
                depth: options.depth,
                sufficient: options.sufficient,
                prefix,
                merge: u32::from(tier > 0),
            };
            let decision = unsafe { device.launch(&crate::MISC, &clumsy_lz_candidates::TYPED, &candidates, &())? };
            ensure!(
                matches!(decision, LaunchDecision::Run(_)),
                "candidate search was skipped for {len} bytes"
            );
        }
    }
    Ok(matches)
}
