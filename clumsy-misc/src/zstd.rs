//! Host side of the zstd showcase: per-block byte histograms, and `compress`,
//! which runs the match finder, the block parse and the block body entries over
//! an input and assembles the frame.
use anyhow::ensure;
use clumsy_compute::TypedKernel;
use clumsy_compute::memory::Global;
use clumsy_misc_kernels::zstd::frame::{
    BLOCK_COMPRESSED,
    BLOCK_RAW,
    MAGIC,
};
use clumsy_misc_kernels::zstd::{
    BINS,
    HistogramArgs,
    MAX_BLOCK_BYTES,
    clumsy_zstd_histogram,
    shared,
};
use clumsy_tensor::{
    Device,
    Result,
};

pub mod frame;
pub use frame::{
    Encoder,
    Round,
    compress_resident,
    compress_resident_with,
};

/// The largest block the format allows, and the usual choice for large inputs.
pub const DEFAULT_BLOCK_BYTES: u32 = MAX_BLOCK_BYTES;

/// Which entry counts; both produce the same counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Histogram {
    /// Bins in the shared memory the launch sizes, published to the row once per block.
    #[default]
    Shared,
    /// Block-scope atomics straight into the block's row in global memory.
    Global,
}
impl Histogram {
    pub fn kernel(self) -> TypedKernel<HistogramArgs> {
        match self {
            Self::Shared => shared::clumsy_zstd_histogram_shared::TYPED,
            Self::Global => clumsy_zstd_histogram::TYPED,
        }
    }
}

/// Byte counts of every `block_bytes` block of `input` through the shared-bins
/// entry; the last block is shorter when the length does not divide. The CPU
/// owner runs the same entry on the host.
pub fn block_histograms(device: &Device, input: &[u8], block_bytes: u32) -> Result<Vec<[u32; BINS]>> {
    block_histograms_with(device, input, block_bytes, Histogram::Shared)
}

/// `block_histograms` through the chosen entry.
pub fn block_histograms_with(
    device: &Device,
    input: &[u8],
    block_bytes: u32,
    kernel: Histogram,
) -> Result<Vec<[u32; BINS]>> {
    ensure!(
        (1..=MAX_BLOCK_BYTES).contains(&block_bytes),
        "block size must be between 1 byte and 128 KiB, not {block_bytes}"
    );
    let kernel = kernel.kernel();
    let blocks = input.len().div_ceil(block_bytes as usize);
    let len = input.len() as u64;
    match device {
        Device::Cpu => {
            let mut counts = vec![[0u32; BINS]; blocks];
            let args = HistogramArgs {
                input: Global::from(input),
                histograms: Global::new_mut(counts.as_mut_ptr().cast()),
                len,
                block_bytes,
            };
            // Both pointees are the live slices above, of exactly the extents the entry reads and writes.
            unsafe { kernel.dispatch(args) };
            Ok(counts)
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        device => {
            if blocks == 0 {
                return Ok(Vec::new());
            }
            let source = crate::buffer::Buffer::upload(device, input)?;
            let mut output = crate::buffer::Buffer::new(device, blocks * BINS * size_of::<u32>())?;
            let (input_address, input_guard) = source.read();
            let (output_address, output_guard) = output.write();
            let args = HistogramArgs {
                input: Global::new(input_address as *const u8),
                histograms: Global::new_mut(output_address as *mut u32),
                len,
                block_bytes,
            };
            // The addresses belong to `device` and their guards live through submission.
            let decision = unsafe { device.launch(&crate::MISC, &kernel, &args, &())? };
            drop((input_guard, output_guard));
            ensure!(
                matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                "the histogram launch was skipped for a nonempty input"
            );
            // The launch wrote every count.
            let bytes = unsafe { output.download()? };
            let (rows, rest) = bytes.as_chunks::<{ BINS * size_of::<u32>() }>();
            ensure!(
                rest.is_empty() && rows.len() == blocks,
                "the histogram download has {} bytes for {blocks} blocks",
                bytes.len()
            );
            Ok(rows
                .iter()
                .map(|row| {
                    let mut counts = [0u32; BINS];
                    for (count, word) in counts.iter_mut().zip(row.as_chunks::<{ size_of::<u32>() }>().0) {
                        *count = u32::from_ne_bytes(*word);
                    }
                    counts
                })
                .collect())
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        other => crate::words::unsupported(other),
    }
}

/// What one block's histogram says about its literals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub bytes: u64,
    /// Byte values that occur at least once.
    pub distinct: usize,
    /// Zero-order entropy in bits per byte: the bound a Huffman table of these
    /// literals approaches, before any match replaces them.
    pub entropy_bits: f64,
}
pub fn summarize(counts: &[u32; BINS]) -> Summary {
    let bytes: u64 = counts.iter().map(|&count| u64::from(count)).sum();
    let distinct = counts.iter().filter(|&&count| count != 0).count();
    let entropy_bits = if bytes == 0 {
        0.0
    } else {
        counts
            .iter()
            .filter(|&&count| count != 0)
            .map(|&count| {
                let probability = count as f64 / bytes as f64;
                -probability * probability.log2()
            })
            .sum()
    };
    Summary {
        bytes,
        distinct,
        entropy_bits,
    }
}

/// How a block's matches become sequences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Parse {
    /// Take every match at once.
    Greedy,
    /// Defer to the next position's match when it gains more than a literal's worth.
    Lazy,
    /// Price every path over a stretch of positions and take the cheapest, as libzstd's ultra levels do.
    #[default]
    Optimal,
}

/// How a frame is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressOptions {
    /// Blocks are `1 << block_log` bytes, at most the format's 17.
    pub block_log: u32,
    pub matches: crate::lz::MatchOptions,
    pub parse: Parse,
    /// The input is processed `1 << segment_log` bytes at a time, each segment
    /// with a window of context before it, so device memory scales with the
    /// segment rather than the input.
    pub segment_log: u32,
    /// Passes of the optimal parse over each block; every pass after the first
    /// starts from the statistics the previous one gathered, at its cost again,
    /// for a few tenths of a percent. The other parses run once.
    pub passes: u32,
    /// Shortest match the optimal parse takes, 3 or 4; three-byte matches come
    /// from the finder's 3-byte tier and from repeats.
    pub min_match: u32,
    /// End the frame with the content checksum, as the `zstd` command does.
    pub checksum: bool,
}
impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            block_log: 17,
            matches: crate::lz::MatchOptions::default(),
            parse: Parse::Optimal,
            segment_log: 25,
            passes: 1,
            min_match: 3,
            checksum: true,
        }
    }
}
impl CompressOptions {
    /// Validate, and return the finder's options as the entries take them: a
    /// parse from four bytes cannot use the 3-byte tier, whose candidates would
    /// only crowd out nearer four-byte ones.
    pub(crate) fn check(&self) -> Result<crate::lz::MatchOptions> {
        ensure!(
            (1..=17).contains(&self.block_log),
            "block log must be between 1 and 17, not {}",
            self.block_log
        );
        ensure!(
            (10..=25).contains(&self.matches.window_log),
            "window log must be between 10 and 25, not {}",
            self.matches.window_log
        );
        ensure!(
            self.block_log <= self.matches.window_log,
            "blocks of 1 << {} bytes exceed the window of 1 << {}",
            self.block_log,
            self.matches.window_log
        );
        ensure!(
            (self.block_log..=31).contains(&self.segment_log),
            "segment log must be between the block log and 31, not {}",
            self.segment_log
        );
        ensure!(self.passes >= 1, "at least one parse pass is needed");
        ensure!(
            (3..=4).contains(&self.min_match),
            "the shortest match must be 3 or 4, not {}",
            self.min_match
        );
        self.matches.check()?;
        let mut finder = self.matches;
        if self.min_match > 3 && finder.prefixes[0] == 3 {
            finder.prefixes.copy_within(1.., 0);
            finder.prefixes[crate::lz::TIERS - 1] = 0;
        }
        Ok(finder)
    }
}

/// The input as one zstd frame: a frame header carrying the content size and
/// the window, then the blocks, each compressed when that is smaller and raw
/// otherwise. Segments are matched and encoded in turn; a segment's finder sees
/// the window before it, so matches reach across segments and the output does
/// not depend on the segment size. The window log stays at or below 25 so no
/// decoder needs the long-offset mode. The CPU owner runs the same entries on the host.
pub fn compress(device: &Device, input: &[u8], options: &CompressOptions) -> Result<Vec<u8>> {
    use clumsy_misc_kernels::zstd::block::{
        BlockArgs,
        GREEDY,
        LAZY,
        MAX_BLOCK,
        OPTIMAL,
        RAW,
        clumsy_zstd_body,
        clumsy_zstd_parse,
    };
    let finder = options.check()?;
    let block_bytes = 1usize << options.block_log;
    debug_assert!(block_bytes <= MAX_BLOCK);
    let (segment, window) = (1usize << options.segment_log, 1usize << options.matches.window_log);
    let len = input.len();
    let blocks = len.div_ceil(block_bytes);
    let mut frame = frame_header(len as u64, options.matches.window_log, options.checksum);
    let checksum = |frame: &mut Vec<u8>| {
        if options.checksum {
            frame.extend_from_slice(&(xxh64(input) as u32).to_le_bytes());
        }
    };
    if len == 0 {
        frame.extend_from_slice(&block_header(true, BLOCK_RAW, 0));
        checksum(&mut frame);
        return Ok(frame);
    }
    let strategy = match options.parse {
        Parse::Greedy => GREEDY,
        Parse::Lazy => LAZY,
        Parse::Optimal => OPTIMAL,
    };
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let source = match device {
        Device::Cpu => None,
        _ => Some(crate::buffer::Buffer::upload(device, input)?),
    };
    let mut first_block = 0;
    while first_block < blocks {
        // The segment's blocks, and the whole blocks of window before them as context.
        // The finder also reads past the end as far as a compare or the longest
        // prefix can, so the matches of the last positions are what they would be
        // in a longer segment.
        let start = first_block * block_bytes;
        let end = (start + segment).min(len);
        let lookahead =
            (finder.sufficient as usize).max(finder.tiers().last().map_or(0, |&prefix| prefix as usize - 1));
        let scan_end = (end + lookahead).min(len);
        let base = start.saturating_sub(window) / block_bytes * block_bytes;
        let context_blocks = (start - base) / block_bytes;
        let encoded = (end - start).div_ceil(block_bytes);
        let args = |input: *const u8,
                    matches: *const u32,
                    sequences: *mut u64,
                    literals: *mut u8,
                    output: *mut u8,
                    sizes: *mut u32,
                    opt: *mut u32,
                    counts: *mut u32| BlockArgs {
            input: Global::new(input),
            matches: Global::new(matches),
            sequences: Global::new_mut(sequences),
            literals: Global::new_mut(literals),
            output: Global::new_mut(output),
            sizes: Global::new_mut(sizes),
            opt: Global::new_mut(opt),
            counts: Global::new_mut(counts),
            len: (end - base) as u64,
            frame_base: base as u64,
            block_bytes: block_bytes as u32,
            context_blocks: context_blocks as u32,
            strategy,
            sufficient: options.matches.sufficient,
            passes: options.passes,
            min_match: options.min_match,
        };
        let probe = args(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        debug_assert_eq!(probe.encoded_blocks() as usize, encoded);
        let (sequence_words, slot_bytes) = (probe.sequence_capacity() * encoded, probe.slot_bytes());
        let opt_words = if options.parse == Parse::Optimal {
            probe.opt_words() * encoded
        } else {
            0
        };
        let (output, sizes): (Vec<u8>, Vec<u32>) = match device {
            Device::Cpu => {
                let matches = crate::lz::find_matches(device, &input[base..scan_end], &finder)?;
                let mut sequences = vec![0u64; sequence_words];
                let mut literals = vec![0u8; encoded * block_bytes];
                let mut output = vec![0u8; encoded * slot_bytes];
                let mut sizes = vec![0u32; encoded];
                let mut opt = vec![0u32; opt_words];
                let mut counts = vec![0u32; 2 * encoded];
                let args = args(
                    input[base..].as_ptr(),
                    matches.words.as_ptr(),
                    sequences.as_mut_ptr(),
                    literals.as_mut_ptr(),
                    output.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    opt.as_mut_ptr(),
                    counts.as_mut_ptr(),
                );
                // Every pointee is a live vector or the input, of exactly the extents the entries use.
                unsafe { clumsy_zstd_parse::TYPED.dispatch(args) };
                unsafe { clumsy_zstd_body::TYPED.dispatch(args) };
                (output, sizes)
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => {
                use crate::buffer::Buffer;
                let source = source.as_ref().expect("a GPU owner uploaded the input");
                let matches = crate::lz::match_buffers(device, source, base, scan_end - base, &finder)?;
                let mut sequences = Buffer::new(device, sequence_words * size_of::<u64>())?;
                let mut literals = Buffer::new(device, encoded * block_bytes)?;
                // We download whole slots, but the encoder only guarantees a compressed
                // prefix and may abandon a slot entirely when the block is stored raw.
                let mut output = Buffer::zeroed(device, encoded * slot_bytes)?;
                let mut sizes = Buffer::new(device, encoded * size_of::<u32>())?;
                let mut opt = Buffer::new(device, opt_words * size_of::<u32>())?;
                let mut counts = Buffer::new(device, 2 * encoded * size_of::<u32>())?;
                {
                    let (address, _input) = source.read();
                    let (slots, _slots) = matches.read();
                    let (sequence, _sequence) = sequences.write();
                    let (literal, _literal) = literals.write();
                    let (out, _out) = output.write();
                    let (size, _size) = sizes.write();
                    let (scratch, _scratch) = opt.write();
                    let (count, _count) = counts.write();
                    let args = args(
                        (address as *const u8).wrapping_add(base),
                        slots as *const u32,
                        sequence as *mut u64,
                        literal as *mut u8,
                        out as *mut u8,
                        size as *mut u32,
                        scratch as *mut u32,
                        count as *mut u32,
                    );
                    // The addresses belong to `device` and their guards live through both submissions.
                    let decision = unsafe { device.launch(&crate::MISC, &clumsy_zstd_parse::TYPED, &args, &())? };
                    ensure!(
                        matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                        "block parsing was skipped for {} bytes",
                        end - start
                    );
                    let decision = unsafe { device.launch(&crate::MISC, &clumsy_zstd_body::TYPED, &args, &())? };
                    ensure!(
                        matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                        "block encoding was skipped for {} bytes",
                        end - start
                    );
                }
                // Every slot was initialized before encoding, and the entry wrote every size.
                (unsafe { output.download()? }, unsafe { sizes.download_words(encoded)? })
            }
            #[cfg(not(any(feature = "cuda", feature = "hip")))]
            other => return crate::words::unsupported(other),
        };
        for slot in 0..encoded {
            let block = first_block + slot;
            let last = block + 1 == blocks;
            let block_start = block * block_bytes;
            let size = sizes[slot];
            if size & RAW != 0 {
                let raw = &input[block_start..(block_start + block_bytes).min(len)];
                ensure!(
                    (size & !RAW) as usize == raw.len(),
                    "block {block} reports a raw size of {} for {} bytes",
                    size & !RAW,
                    raw.len()
                );
                frame.extend_from_slice(&block_header(last, BLOCK_RAW, raw.len() as u32));
                frame.extend_from_slice(raw);
            } else {
                let out = &output[slot * slot_bytes..(slot + 1) * slot_bytes];
                ensure!(
                    (size as usize) < block_bytes.min(len - block_start) && (size as usize) <= out.len(),
                    "block {block} reports a compressed size of {size}"
                );
                frame.extend_from_slice(&block_header(last, BLOCK_COMPRESSED, size));
                frame.extend_from_slice(&out[..size as usize]);
            }
        }
        first_block += encoded;
    }
    checksum(&mut frame);
    Ok(frame)
}

/// Magic, descriptor, window descriptor unless the whole content fits the window, content size.
fn frame_header(content_size: u64, window_log: u32, checksum: bool) -> Vec<u8> {
    let mut header = MAGIC.to_le_bytes().to_vec();
    let single_segment = (1u64 << window_log) >= content_size;
    let size_code: u8 =
        u8::from(content_size >= 256) + u8::from(content_size >= 65536 + 256) + u8::from(content_size >= 0xFFFF_FFFF);
    header.push((size_code << 6) | (u8::from(single_segment) << 5) | (u8::from(checksum) << 2));
    if !single_segment {
        header.push(((window_log - 10) as u8) << 3);
    }
    match size_code {
        0 => {
            if single_segment {
                header.push(content_size as u8);
            }
        }
        1 => header.extend_from_slice(&((content_size - 256) as u16).to_le_bytes()),
        2 => header.extend_from_slice(&(content_size as u32).to_le_bytes()),
        _ => header.extend_from_slice(&content_size.to_le_bytes()),
    }
    header
}
/// XXH64 of `bytes` with seed zero; the frame's content checksum is its low 32 bits.
pub fn xxh64(bytes: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;
    let round = |acc: u64, lane: u64| acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
    let (stripes, mut rest) = bytes.as_chunks::<32>();
    let mut hash = if bytes.len() < 32 {
        P5
    } else {
        let mut lanes = [P1.wrapping_add(P2), P2, 0, P1.wrapping_neg()];
        for stripe in stripes {
            for (lane, bytes) in lanes.iter_mut().zip(stripe.as_chunks::<8>().0) {
                *lane = round(*lane, u64::from_le_bytes(*bytes));
            }
        }
        let mut hash = lanes[0]
            .rotate_left(1)
            .wrapping_add(lanes[1].rotate_left(7))
            .wrapping_add(lanes[2].rotate_left(12))
            .wrapping_add(lanes[3].rotate_left(18));
        for lane in lanes {
            hash = (hash ^ round(0, lane)).wrapping_mul(P1).wrapping_add(P4);
        }
        hash
    };
    hash = hash.wrapping_add(bytes.len() as u64);
    while rest.len() >= 8 {
        hash = (hash ^ round(0, word(&rest[..8])))
            .rotate_left(27)
            .wrapping_mul(P1)
            .wrapping_add(P4);
        rest = &rest[8..];
    }
    if rest.len() >= 4 {
        hash = (hash ^ u64::from(u32::from_le_bytes(rest[..4].try_into().expect("four bytes"))).wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        rest = &rest[4..];
    }
    for &byte in rest {
        hash = (hash ^ u64::from(byte).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(P2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(P3);
    hash ^ (hash >> 32)
}
fn block_header(last: bool, kind: u32, size: u32) -> [u8; 3] {
    let word = u32::from(last) | (kind << 1) | (size << 3);
    [word as u8, (word >> 8) as u8, (word >> 16) as u8]
}
