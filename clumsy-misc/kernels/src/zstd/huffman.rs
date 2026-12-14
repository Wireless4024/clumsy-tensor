//! Huffman coding of a block's literals as the format describes it: canonical
//! codes of at most `MAX_BITS`, assigned in symbol order within each length;
//! a table of 4-bit weights with the last one deduced by the decoder; and the
//! literal bytes in one stream, or four with a jump table, each written backwards.
//! <https://www.rfc-editor.org/rfc/rfc8878#section-4.2>
//! Weight compression and table-description selection adapt Zstandard's
//! `HUF_compressWeights` and `HUF_writeCTable_wksp` under BSD-3-Clause.
//! Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
//! See `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` for terms, source mapping and
//! local changes, including the different tree construction and length limiting.
use super::bits::Writer;
use clumsy_compute::memory::{
    Memory,
    Writable,
};

pub const SYMBOLS: usize = 256;
/// The format's longest literal code.
pub const MAX_BITS: u32 = 11;
/// Fewer literals than this stay raw: the weight table alone costs up to 129 bytes.
pub const MIN_LITERALS: usize = 64;
/// Four streams need at least this many literals; fewer than 256 use one.
pub const FOUR_STREAMS_FROM: usize = 256;

/// A code: lengths in bits (zero for an absent symbol), code values, the
/// longest length and the highest symbol present.
pub struct Code {
    pub lengths: [u8; SYMBOLS],
    pub codes: [u16; SYMBOLS],
    pub max_bits: u32,
    pub max_symbol: usize,
}

// Lengths of a Huffman tree over `counts` (zero counts absent), unlimited.
#[inline(always)]
fn tree_lengths(counts: &[u32; SYMBOLS], lengths: &mut [u8; SYMBOLS]) -> u32 {
    // Leaves sorted by ascending count, then internal nodes in creation order; parents
    // always have higher indices than their children.
    let mut order = [0u16; SYMBOLS];
    let mut leaves = 0;
    for (symbol, &count) in counts.iter().enumerate() {
        if count != 0 {
            order[leaves] = symbol as u16;
            leaves += 1;
        }
    }
    for i in 1..leaves {
        let moving = order[i];
        let mut j = i;
        while j > 0 && counts[order[j - 1] as usize] > counts[moving as usize] {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = moving;
    }
    let mut weight = [0u32; 2 * SYMBOLS];
    let mut parent = [0u16; 2 * SYMBOLS];
    for i in 0..leaves {
        weight[i] = counts[order[i] as usize];
    }
    let (mut leaf, mut node, mut next) = (0usize, leaves, leaves);
    while next < 2 * leaves - 1 {
        let pick = |leaf: &mut usize, node: &mut usize| -> usize {
            if *leaf < leaves && (*node >= next || weight[*leaf] <= weight[*node]) {
                *leaf += 1;
                *leaf - 1
            } else {
                *node += 1;
                *node - 1
            }
        };
        let a = pick(&mut leaf, &mut node);
        let b = pick(&mut leaf, &mut node);
        weight[next] = weight[a] + weight[b];
        parent[a] = next as u16;
        parent[b] = next as u16;
        next += 1;
    }
    let root = next - 1;
    let mut depth = [0u8; 2 * SYMBOLS];
    let mut max = 0;
    let mut i = root;
    while i > 0 {
        i -= 1;
        depth[i] = depth[parent[i] as usize] + 1;
        if i < leaves {
            lengths[order[i] as usize] = depth[i];
            if u32::from(depth[i]) > max {
                max = u32::from(depth[i]);
            }
        }
    }
    max
}

/// The code for `counts`, or None with fewer than two symbols present. Lengths
/// come from a Huffman tree; a tree deeper than `MAX_BITS` is rebuilt over
/// counts halved until it fits, which keeps the code complete.
#[inline(always)]
pub fn build(counts: &[u32; SYMBOLS]) -> Option<Code> {
    let present = counts.iter().filter(|&&count| count != 0).count();
    if present < 2 {
        return None;
    }
    let mut scaled = *counts;
    let mut lengths = [0u8; SYMBOLS];
    let mut max_bits = tree_lengths(&scaled, &mut lengths);
    while max_bits > MAX_BITS {
        for count in scaled.iter_mut() {
            if *count != 0 {
                *count = (*count >> 1).max(1);
            }
        }
        lengths = [0u8; SYMBOLS];
        max_bits = tree_lengths(&scaled, &mut lengths);
    }
    let mut per_rank = [0u32; MAX_BITS as usize + 1];
    for &length in &lengths {
        per_rank[length as usize] += 1;
    }
    per_rank[0] = 0;
    let mut start = [0u32; MAX_BITS as usize + 1];
    let mut min = 0u32;
    let mut rank = max_bits as usize;
    while rank > 0 {
        start[rank] = min;
        min += per_rank[rank];
        min >>= 1;
        rank -= 1;
    }
    let mut codes = [0u16; SYMBOLS];
    let mut max_symbol = 0;
    for symbol in 0..SYMBOLS {
        let length = lengths[symbol] as usize;
        if length != 0 {
            codes[symbol] = start[length] as u16;
            start[length] += 1;
            max_symbol = symbol;
        }
    }
    Some(Code {
        lengths,
        codes,
        max_bits,
        max_symbol,
    })
}

/// Weights are at most `MAX_BITS`; their FSE table has at most this accuracy.
const WEIGHT_TABLE_LOG: u32 = 6;

// The weights as one FSE stream after its table description, libzstd's
// `HUF_compressWeights`: 0 when not compressible or not fitting, 1 for one
// weight value throughout, else the bytes written.
#[inline(always)]
unsafe fn compress_weights(
    weights: &[u8],
    out: &impl Memory<u8, Access: Writable>,
    at: usize,
    capacity: usize,
) -> usize {
    use super::fse::{
        Encoder,
        compress_two_state,
        normalize,
        optimal_table_log,
        write_ncount,
    };
    if weights.len() <= 1 {
        return 0;
    }
    let mut counts = [0u32; MAX_BITS as usize + 2];
    let mut max_weight = 0;
    for &weight in weights {
        counts[weight as usize] += 1;
        if weight as usize > max_weight {
            max_weight = weight as usize;
        }
    }
    let max_count = *counts.iter().max().unwrap();
    if max_count as usize == weights.len() {
        return 1;
    }
    if max_count == 1 {
        return 0;
    }
    let table_log = optimal_table_log(WEIGHT_TABLE_LOG, weights.len(), max_weight);
    let mut norm = [0i16; MAX_BITS as usize + 2];
    if !normalize(&mut norm, &counts, weights.len() as u32, max_weight, table_log, false) {
        return 0;
    }
    let Some(header) = write_ncount(out, at, capacity, &norm, max_weight, table_log) else {
        return 0;
    };
    let Some(table) = Encoder::<64, { MAX_BITS as usize + 2 }>::try_new(&norm, table_log) else {
        return 0;
    };
    let stream = compress_two_state(weights, &table, out, at + header, capacity - header);
    if stream == 0 { 0 } else { header + stream }
}

impl Code {
    /// The weight table: `max_symbol` weights, the decoder deducing the last
    /// symbol's, FSE-compressed after a size byte when that is worthwhile, else
    /// as direct 4-bit values after a count byte, which the format allows only up
    /// to symbol 128. Bytes written, or None when neither form applies or fits.
    /// # Safety
    /// `out` addresses `capacity` writable bytes from `at`.
    #[inline(always)]
    pub unsafe fn write_weights(
        &self,
        out: &impl Memory<u8, Access: Writable>,
        at: usize,
        capacity: usize,
    ) -> Option<usize> {
        let weight = |symbol: usize| {
            if self.lengths[symbol] == 0 {
                0u8
            } else {
                (self.max_bits + 1 - u32::from(self.lengths[symbol])) as u8
            }
        };
        let mut weights = [0u8; SYMBOLS];
        for (symbol, slot) in weights.iter_mut().enumerate().take(self.max_symbol) {
            *slot = weight(symbol);
        }
        if capacity < 2 {
            return None;
        }
        let compressed = compress_weights(&weights[..self.max_symbol], out, at + 1, capacity - 1);
        if compressed > 1 && compressed < self.max_symbol / 2 {
            out.set(at, compressed as u8);
            return Some(compressed + 1);
        }
        if self.max_symbol > 128 || capacity < self.max_symbol.div_ceil(2) + 1 {
            return None;
        }
        out.set(at, (128 + self.max_symbol - 1) as u8);
        let mut symbol = 0;
        while symbol < self.max_symbol {
            let low = if symbol + 1 < self.max_symbol {
                weights[symbol + 1]
            } else {
                0
            };
            out.set(at + 1 + symbol / 2, (weights[symbol] << 4) | low);
            symbol += 2;
        }
        Some(self.max_symbol.div_ceil(2) + 1)
    }
    /// One stream of `count` literals from `from`, written backwards into
    /// `capacity` bytes at `at`; the stream's byte length, zero when it did not fit.
    /// # Safety
    /// `literals` addresses the range; `out` addresses `capacity` writable bytes from `at`.
    #[inline(always)]
    pub unsafe fn write_stream(
        &self,
        literals: &impl Memory<u8>,
        from: usize,
        count: usize,
        out: &impl Memory<u8, Access: Writable>,
        at: usize,
        capacity: usize,
    ) -> usize {
        if capacity <= size_of::<u64>() {
            return 0;
        }
        let mut bits = Writer::new(out.offset_elements(at), capacity);
        let mut remaining = count;
        while remaining > 0 {
            // Four codes of at most eleven bits fit the register between flushes.
            let batch = remaining.min(4);
            let mut i = 0;
            while i < batch {
                remaining -= 1;
                let symbol = literals.get(from + remaining) as usize;
                bits.add(u64::from(self.codes[symbol]), u32::from(self.lengths[symbol]));
                i += 1;
            }
            bits.flush();
        }
        bits.close()
    }
}

/// The literals section with Huffman-coded literals: header, weights, the
/// jump table when four streams are used, then the streams. Bytes written, or
/// None when the literals are too few, too uniform, do not fit `capacity` or do
/// not get smaller than `raw_size`.
/// # Safety
/// `literals` addresses `count` bytes; `out` addresses `capacity` writable bytes from `at`.
#[inline(always)]
pub unsafe fn write_section(
    literals: &impl Memory<u8>,
    count: usize,
    out: &impl Memory<u8, Access: Writable>,
    at: usize,
    capacity: usize,
    raw_size: usize,
) -> Option<usize> {
    if count < MIN_LITERALS || capacity < raw_size {
        return None;
    }
    let mut counts = [0u32; SYMBOLS];
    let mut i = 0;
    while i < count {
        counts[literals.get(i) as usize] += 1;
        i += 1;
    }
    let code = build(&counts)?;
    let header_size = 3 + usize::from(count >= 1 << 10) + usize::from(count >= 1 << 14);
    let four = count >= FOUR_STREAMS_FROM;
    // Whatever is not smaller than the raw section is not worth writing.
    let limit = raw_size.min(capacity);
    let mut end = at + header_size;
    end += code.write_weights(out, end, (at + limit).saturating_sub(end))?;
    if four {
        let jump = end;
        end += 6;
        let segment = count.div_ceil(4);
        let mut from = 0;
        let mut stream = 0;
        while stream < 4 {
            let part = if stream == 3 { count - from } else { segment };
            let written = code.write_stream(literals, from, part, out, end, (at + limit).saturating_sub(end));
            if written == 0 || written > u16::MAX as usize {
                return None;
            }
            if stream < 3 {
                out.set(jump + 2 * stream, written as u8);
                out.set(jump + 2 * stream + 1, (written >> 8) as u8);
            }
            end += written;
            from += part;
            stream += 1;
        }
    } else {
        let written = code.write_stream(literals, 0, count, out, end, (at + limit).saturating_sub(end));
        if written == 0 {
            return None;
        }
        end += written;
    }
    let compressed = end - at - header_size;
    if end - at >= raw_size {
        return None;
    }
    // Literals_Block_Type 2, Size_Format by header size, Regenerated_Size, Compressed_Size.
    let header: u64 = match header_size {
        3 => 2 | (u64::from(four) << 2) | ((count as u64) << 4) | ((compressed as u64) << 14),
        4 => 2 | (2 << 2) | ((count as u64) << 4) | ((compressed as u64) << 18),
        _ => 2 | (3 << 2) | ((count as u64) << 4) | ((compressed as u64) << 22),
    };
    let mut byte = 0;
    while byte < header_size {
        out.set(at + byte, (header >> (8 * byte)) as u8);
        byte += 1;
    }
    Some(end - at)
}
