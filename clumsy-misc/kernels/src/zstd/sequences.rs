//! Per-block sequence coding tables: each of the three fields is coded with the
//! format's predefined distribution, as one repeated symbol, or with a table
//! normalized from the block's own counts, whichever libzstd's estimates find
//! cheapest, and the chosen table's description precedes the bitstream.
//! <https://www.rfc-editor.org/rfc/rfc8878#section-3.1.1.3.2.1>
//! Table selection and cost estimates are adapted from Zstandard under BSD-3-Clause.
//! Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
//! See `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` for terms, source mapping and
//! local changes.
use super::fse::{
    Encoder,
    LL_DEFAULT,
    LL_DEFAULT_LOG,
    MAX_LL,
    MAX_ML,
    MAX_OF,
    ML_DEFAULT,
    ML_DEFAULT_LOG,
    OF_DEFAULT,
    OF_DEFAULT_LOG,
    normalize,
    optimal_table_log,
    write_ncount,
};
use clumsy_compute::memory::{
    Memory,
    Writable,
};

/// Largest accuracy of a block's tables per field.
pub const LL_LOG: u32 = 9;
pub const ML_LOG: u32 = 9;
pub const OF_LOG: u32 = 8;
/// The highest offset code the predefined distribution covers.
pub const OF_DEFAULT_MAX: usize = 28;
pub type LlTable = Encoder<512, { MAX_LL + 1 }>;
pub type MlTable = Encoder<512, { MAX_ML + 1 }>;
pub type OfTable = Encoder<256, { MAX_OF + 1 }>;
const fn pad<const N: usize, const M: usize>(norm: &[i16; N]) -> [i16; M] {
    let mut padded = [0i16; M];
    let mut i = 0;
    while i < N {
        padded[i] = norm[i];
        i += 1;
    }
    padded
}
pub static LL_PREDEFINED: LlTable = Encoder::new(&LL_DEFAULT, LL_DEFAULT_LOG);
pub static ML_PREDEFINED: MlTable = Encoder::new(&ML_DEFAULT, ML_DEFAULT_LOG);
pub static OF_PREDEFINED: OfTable = Encoder::new(&pad::<29, { MAX_OF + 1 }>(&OF_DEFAULT), OF_DEFAULT_LOG);

/// Symbol_Compression_Mode values.
pub const PREDEFINED: u32 = 0;
pub const RLE: u32 = 1;
pub const COMPRESSED: u32 = 2;

/// Bits times 256 of coding `count` occurrences at a probability of `norm`/256.
const INVERSE_PROBABILITY_LOG256: [u32; 256] = [
    0, 2048, 1792, 1642, 1536, 1453, 1386, 1329, 1280, 1236, 1197, 1162, 1130, 1100, 1073, 1047, 1024, 1001, 980, 960,
    941, 923, 906, 889, 874, 859, 844, 830, 817, 804, 791, 779, 768, 756, 745, 734, 724, 714, 704, 694, 685, 676, 667,
    658, 650, 642, 633, 626, 618, 610, 603, 595, 588, 581, 574, 567, 561, 554, 548, 542, 535, 529, 523, 517, 512, 506,
    500, 495, 489, 484, 478, 473, 468, 463, 458, 453, 448, 443, 438, 434, 429, 424, 420, 415, 411, 407, 402, 398, 394,
    390, 386, 382, 377, 373, 370, 366, 362, 358, 354, 350, 347, 343, 339, 336, 332, 329, 325, 322, 318, 315, 311, 308,
    305, 302, 298, 295, 292, 289, 286, 282, 279, 276, 273, 270, 267, 264, 261, 258, 256, 253, 250, 247, 244, 241, 239,
    236, 233, 230, 228, 225, 222, 220, 217, 215, 212, 209, 207, 204, 202, 199, 197, 194, 192, 190, 187, 185, 182, 180,
    178, 175, 173, 171, 168, 166, 164, 162, 159, 157, 155, 153, 151, 149, 146, 144, 142, 140, 138, 136, 134, 132, 130,
    128, 126, 123, 121, 119, 117, 115, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 94, 93, 91, 89, 87, 85, 83, 82,
    80, 78, 76, 74, 73, 71, 69, 67, 66, 64, 62, 61, 59, 57, 55, 54, 52, 50, 49, 47, 46, 44, 42, 41, 39, 37, 36, 34, 33,
    31, 30, 28, 26, 25, 23, 22, 20, 19, 17, 16, 14, 13, 11, 10, 8, 7, 5, 4, 2, 1,
];

#[inline(always)]
fn entropy_cost(counts: &[u32], max: usize, total: u32) -> usize {
    let mut cost = 0u64;
    for &count in &counts[..=max] {
        let mut norm = (256 * u64::from(count) / u64::from(total)) as usize;
        if count != 0 && norm == 0 {
            norm = 1;
        }
        cost += u64::from(count) * u64::from(INVERSE_PROBABILITY_LOG256[norm]);
    }
    (cost >> 8) as usize
}
#[inline(always)]
fn cross_entropy_cost(norm: &[i16], accuracy_log: u32, counts: &[u32], max: usize) -> usize {
    let shift = 8 - accuracy_log;
    let mut cost = 0u64;
    for (symbol, &count) in counts[..=max].iter().enumerate() {
        let probability = if norm[symbol] != -1 { norm[symbol] as u32 } else { 1 };
        cost += u64::from(count) * u64::from(INVERSE_PROBABILITY_LOG256[(probability << shift) as usize]);
    }
    (cost >> 8) as usize
}
// The description size of a table normalized for `counts`, None when none can be formed.
#[inline(always)]
unsafe fn ncount_cost<const SYMBOLS: usize>(
    counts: &[u32; SYMBOLS],
    max: usize,
    nb_seq: u32,
    fse_log: u32,
) -> Option<usize> {
    let table_log = optimal_table_log(fse_log, nb_seq as usize, max);
    let mut norm = [0i16; SYMBOLS];
    if !normalize(&mut norm, counts, nb_seq, max, table_log, nb_seq >= 2048) {
        return None;
    }
    // At most 53 symbols of up to 10 bits plus run codes: far below the format's 512-byte bound.
    let mut scratch = [0u8; 160];
    // This array is private device storage, not a global allocation. A raw
    // pointer keeps its native address space through the generic byte writer.
    write_ncount(&scratch.as_mut_ptr(), 0, scratch.len(), &norm, max, table_log)
}

/// One field's chosen coding and the table that codes it.
pub struct Field<const STATES: usize, const SYMBOLS: usize> {
    pub mode: u32,
    pub table: Encoder<STATES, SYMBOLS>,
}

/// What the format fixes for a field: its table accuracy limit and predefined distribution.
pub struct Defaults<'a, const STATES: usize, const SYMBOLS: usize> {
    pub fse_log: u32,
    pub norm: [i16; SYMBOLS],
    pub log: u32,
    /// The highest code the predefined distribution covers.
    pub max: usize,
    pub table: &'a Encoder<STATES, SYMBOLS>,
}
pub const LL_DEFAULTS: Defaults<'static, 512, { MAX_LL + 1 }> = Defaults {
    fse_log: LL_LOG,
    norm: LL_DEFAULT,
    log: LL_DEFAULT_LOG,
    max: MAX_LL,
    table: &LL_PREDEFINED,
};
pub const OF_DEFAULTS: Defaults<'static, 256, { MAX_OF + 1 }> = Defaults {
    fse_log: OF_LOG,
    norm: pad::<29, { MAX_OF + 1 }>(&OF_DEFAULT),
    log: OF_DEFAULT_LOG,
    max: OF_DEFAULT_MAX,
    table: &OF_PREDEFINED,
};
pub const ML_DEFAULTS: Defaults<'static, 512, { MAX_ML + 1 }> = Defaults {
    fse_log: ML_LOG,
    norm: ML_DEFAULT,
    log: ML_DEFAULT_LOG,
    max: MAX_ML,
    table: &ML_PREDEFINED,
};

/// A field's codes over a block: their counts, the sequence count and the final
/// sequence's code, which the stream starts from at no cost.
pub struct Counted<const SYMBOLS: usize> {
    pub counts: [u32; SYMBOLS],
    pub nb_seq: u32,
    pub last: usize,
}

/// Choose and describe a field's coding, writing the description into
/// `capacity` bytes at `at`. The bytes written and the field, or None when no
/// coding fits.
/// # Safety
/// `out` addresses `capacity` writable bytes from `at`.
#[inline(always)]
pub unsafe fn choose<const STATES: usize, const SYMBOLS: usize>(
    defaults: &Defaults<'_, STATES, SYMBOLS>,
    counted: &Counted<SYMBOLS>,
    out: &impl Memory<u8, Access: Writable>,
    at: usize,
    capacity: usize,
) -> Option<(usize, Field<STATES, SYMBOLS>)> {
    let (counts, nb_seq) = (&counted.counts, counted.nb_seq);
    let mut max = 0;
    let mut most_frequent = 0;
    for (symbol, &count) in counts.iter().enumerate() {
        if count != 0 {
            max = symbol;
        }
        if count > most_frequent {
            most_frequent = count;
        }
    }
    let default_allowed = max <= defaults.max;
    let mode = if most_frequent == nb_seq {
        if default_allowed && nb_seq <= 2 {
            PREDEFINED
        } else {
            RLE
        }
    } else {
        let basic = if default_allowed {
            cross_entropy_cost(&defaults.norm, defaults.log, counts, max)
        } else {
            usize::MAX
        };
        let compressed = match ncount_cost(counts, max, nb_seq, defaults.fse_log) {
            Some(description) => (description << 3) + entropy_cost(counts, max, nb_seq),
            None => usize::MAX,
        };
        if basic != usize::MAX && basic <= compressed {
            PREDEFINED
        } else if compressed != usize::MAX {
            COMPRESSED
        } else {
            return None;
        }
    };
    match mode {
        PREDEFINED => Some((
            0,
            Field {
                mode,
                table: Encoder {
                    table_log: defaults.table.table_log,
                    next_state: defaults.table.next_state,
                    symbols: defaults.table.symbols,
                },
            },
        )),
        RLE => {
            if capacity == 0 {
                return None;
            }
            out.set(at, max as u8);
            Some((
                1,
                Field {
                    mode,
                    table: Encoder::rle(max),
                },
            ))
        }
        _ => {
            let mut counts = *counts;
            let mut nb_seq = nb_seq;
            if counts[counted.last] > 1 {
                counts[counted.last] -= 1;
                nb_seq -= 1;
            }
            let table_log = optimal_table_log(defaults.fse_log, nb_seq as usize, max);
            let mut norm = [0i16; SYMBOLS];
            if !normalize(&mut norm, &counts, nb_seq, max, table_log, nb_seq >= 2048) {
                return None;
            }
            let written = write_ncount(out, at, capacity, &norm, max, table_log)?;
            Some((
                written,
                Field {
                    mode,
                    table: Encoder::try_new(&norm, table_log)?,
                },
            ))
        }
    }
}
