//! Finite-state-entropy encoding tables for the Zstandard format, including the
//! format's predefined distributions evaluated at compile time. Encoding runs
//! backwards: the first symbol encoded is the last decoded.
//! <https://www.rfc-editor.org/rfc/rfc8878#section-4.1>
//! Adapted from Zstandard's FSE encoder under BSD-3-Clause.
//! Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
//! See `LICENSE-ZSTD` and `THIRD_PARTY_NOTICES.md` for terms, source mapping and
//! local changes.

/// One symbol's share of the table: the bit count and next-state deltas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolTransform {
    pub delta_nb_bits: u32,
    pub delta_find_state: i32,
}

/// An encoding table over `SYMBOLS` symbols with `STATES = 1 << table_log` states.
pub struct Encoder<const STATES: usize, const SYMBOLS: usize> {
    pub table_log: u32,
    pub next_state: [u16; STATES],
    pub symbols: [SymbolTransform; SYMBOLS],
}

#[inline(always)]
const fn highbit(value: u32) -> u32 {
    31 - value.leading_zeros()
}

impl<const STATES: usize, const SYMBOLS: usize> Encoder<STATES, SYMBOLS> {
    /// Build from a normalized distribution: counts summing to `1 << table_log`,
    /// with -1 marking a symbol of probability below one state. A table smaller
    /// than `STATES` uses the first `1 << table_log` states. Panics on a
    /// distribution `try_new` rejects; for the compile-time tables.
    #[inline(always)]
    pub const fn new(normalized: &[i16; SYMBOLS], table_log: u32) -> Self {
        match Self::try_new(normalized, table_log) {
            Some(encoder) => encoder,
            None => panic!("the distribution does not fit a table of that size"),
        }
    }
    /// `new` for a distribution computed at run time: None when the states do
    /// not hold the table, a count is negative other than -1, or the counts do
    /// not fill the table.
    #[inline(always)]
    pub const fn try_new(normalized: &[i16; SYMBOLS], table_log: u32) -> Option<Self> {
        let table_size = 1usize << table_log;
        if table_size > STATES {
            return None;
        }
        assert!(SYMBOLS <= 64, "at most 64 symbols");
        let mask = table_size - 1;
        let step = (table_size >> 1) + (table_size >> 3) + 3;
        let mut cumul = [0u32; 65];
        let mut table_symbol = [0u8; STATES];
        let mut high_threshold = table_size - 1;
        let mut u = 1;
        while u <= SYMBOLS {
            if normalized[u - 1] == -1 {
                cumul[u] = cumul[u - 1] + 1;
                table_symbol[high_threshold] = (u - 1) as u8;
                high_threshold -= 1;
            } else {
                if normalized[u - 1] < 0 {
                    return None;
                }
                cumul[u] = cumul[u - 1] + normalized[u - 1] as u32;
            }
            u += 1;
        }
        cumul[SYMBOLS] = table_size as u32 + 1;
        let mut position = 0usize;
        let mut symbol = 0;
        while symbol < SYMBOLS {
            let mut occurrence = 0;
            while occurrence < normalized[symbol] {
                table_symbol[position] = symbol as u8;
                position = (position + step) & mask;
                while position > high_threshold {
                    position = (position + step) & mask;
                }
                occurrence += 1;
            }
            symbol += 1;
        }
        if position != 0 {
            return None;
        }
        let mut next_state = [0u16; STATES];
        let mut state = 0;
        while state < table_size {
            let symbol = table_symbol[state] as usize;
            next_state[cumul[symbol] as usize] = (table_size + state) as u16;
            cumul[symbol] += 1;
            state += 1;
        }
        let mut symbols = [SymbolTransform {
            delta_nb_bits: 0,
            delta_find_state: 0,
        }; SYMBOLS];
        let mut total = 0u32;
        let mut symbol = 0;
        while symbol < SYMBOLS {
            let count = normalized[symbol];
            symbols[symbol] = if count == 0 {
                SymbolTransform {
                    delta_nb_bits: ((table_log + 1) << 16) - table_size as u32,
                    delta_find_state: 0,
                }
            } else if count == -1 || count == 1 {
                let transform = SymbolTransform {
                    delta_nb_bits: (table_log << 16) - table_size as u32,
                    delta_find_state: total as i32 - 1,
                };
                total += 1;
                transform
            } else {
                let count = count as u32;
                let max_bits_out = table_log - highbit(count - 1);
                let min_state_plus = count << max_bits_out;
                let transform = SymbolTransform {
                    delta_nb_bits: (max_bits_out << 16) - min_state_plus,
                    delta_find_state: total as i32 - count as i32,
                };
                total += count;
                transform
            };
            symbol += 1;
        }
        Some(Self {
            table_log,
            next_state,
            symbols,
        })
    }
    /// The table coding one `symbol` throughout: zero states, zero bits per symbol.
    #[inline(always)]
    pub const fn rle(symbol: usize) -> Self {
        let mut symbols = [SymbolTransform {
            delta_nb_bits: 0,
            delta_find_state: 0,
        }; SYMBOLS];
        symbols[symbol] = SymbolTransform {
            delta_nb_bits: 0,
            delta_find_state: 0,
        };
        Self {
            table_log: 0,
            next_state: [0; STATES],
            symbols,
        }
    }
}

/// Encoder state over one table, driven in reverse symbol order.
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub value: u32,
    pub table_log: u32,
}
impl State {
    /// Start on `symbol`, the last symbol the decoder will read, at the smallest
    /// state that encodes it so it costs nothing.
    #[inline(always)]
    pub fn start<const STATES: usize, const SYMBOLS: usize>(table: &Encoder<STATES, SYMBOLS>, symbol: usize) -> Self {
        let transform = table.symbols[symbol];
        let nb_bits_out = (transform.delta_nb_bits + (1 << 15)) >> 16;
        let value = (nb_bits_out << 16).wrapping_sub(transform.delta_nb_bits);
        let value = u32::from(table.next_state[((value >> nb_bits_out) as i32 + transform.delta_find_state) as usize]);
        Self {
            value,
            table_log: table.table_log,
        }
    }
    /// Emit the bits for the transition to `symbol` and move to the next state.
    #[inline(always)]
    pub fn encode<const STATES: usize, const SYMBOLS: usize>(
        &mut self,
        bits: &mut super::bits::Writer<
            impl clumsy_compute::memory::Memory<u8, Access: clumsy_compute::memory::Writable>,
        >,
        table: &Encoder<STATES, SYMBOLS>,
        symbol: usize,
    ) {
        let transform = table.symbols[symbol];
        let nb_bits_out = (self.value + transform.delta_nb_bits) >> 16;
        bits.add(u64::from(self.value), nb_bits_out);
        self.value =
            u32::from(table.next_state[((self.value >> nb_bits_out) as i32 + transform.delta_find_state) as usize]);
    }
    /// Write the final state, `table_log` bits, and flush.
    /// # Safety
    /// The writer's `flush` contract.
    #[inline(always)]
    pub unsafe fn finish(
        &self,
        bits: &mut super::bits::Writer<
            impl clumsy_compute::memory::Memory<u8, Access: clumsy_compute::memory::Writable>,
        >,
    ) {
        bits.add(u64::from(self.value), self.table_log);
        bits.flush();
    }
}

/// Literal-length codes: `LL_CODES` is exact below 64, then `highbit + 19`.
pub const MAX_LL: usize = 35;
pub const MAX_ML: usize = 52;
pub const MAX_OF: usize = 31;
pub const LL_BITS: [u8; MAX_LL + 1] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
pub const ML_BITS: [u8; MAX_ML + 1] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2,
    3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
const LL_CODES: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21,
    21, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
    24, 24, 24, 24,
];
const ML_CODES: [u8; 128] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39,
    39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41,
    41, 41, 41, 41, 41, 41, 41, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
    42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
];
#[inline(always)]
pub fn ll_code(literal_length: u32) -> u8 {
    if literal_length > 63 {
        (highbit(literal_length) + 19) as u8
    } else {
        LL_CODES[literal_length as usize]
    }
}
/// `ml_base` is the match length less the format's `MATCH_BASE` of 3.
#[inline(always)]
pub fn ml_code(ml_base: u32) -> u8 {
    if ml_base > 127 {
        (highbit(ml_base) + 36) as u8
    } else {
        ML_CODES[ml_base as usize]
    }
}
/// `off_base` is the offset plus three; the code is also its extra-bit count.
#[inline(always)]
pub fn of_code(off_base: u32) -> u8 {
    highbit(off_base) as u8
}

/// The format's predefined distributions and their accuracy logs.
pub const LL_DEFAULT: [i16; MAX_LL + 1] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
];
pub const ML_DEFAULT: [i16; MAX_ML + 1] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
pub const OF_DEFAULT: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
pub const LL_DEFAULT_LOG: u32 = 6;
pub const ML_DEFAULT_LOG: u32 = 6;
pub const OF_DEFAULT_LOG: u32 = 5;

pub const MIN_TABLE_LOG: u32 = 5;
pub const MAX_TABLE_LOG: u32 = 12;

/// The accuracy a table for `count` symbols over an alphabet up to `max_symbol`
/// gets, at most `max_table_log`: libzstd's choice, two bits under the input's
/// size. For fewer than five symbols libzstd's unsigned subtraction wraps and
/// leaves the maximum, where this saturates to zero; both describe a valid table.
#[inline(always)]
pub fn optimal_table_log(max_table_log: u32, count: usize, max_symbol: usize) -> u32 {
    let max_bits_source = highbit(count as u32 - 1).saturating_sub(2);
    let min_bits = (highbit(count as u32) + 1).min(highbit(max_symbol as u32) + 2);
    let mut table_log = if max_table_log == 0 { 11 } else { max_table_log };
    if max_bits_source < table_log {
        table_log = max_bits_source;
    }
    if min_bits > table_log {
        table_log = min_bits;
    }
    table_log.clamp(MIN_TABLE_LOG, MAX_TABLE_LOG)
}

/// Normalize `counts` over symbols `0..=max_symbol`, totalling `total`, to a
/// distribution summing to `1 << table_log`; `low_prob` lets a rare symbol take
/// the -1 share. False when a symbol takes the whole input or no distribution
/// could be formed, libzstd's two-stage method either way.
#[inline(always)]
pub fn normalize(
    norm: &mut [i16],
    counts: &[u32],
    total: u32,
    max_symbol: usize,
    table_log: u32,
    low_prob: bool,
) -> bool {
    const REST_TO_BEAT: [u64; 8] = [0, 473_195, 504_333, 520_860, 550_000, 700_000, 750_000, 830_000];
    let low_prob_count: i16 = if low_prob { -1 } else { 1 };
    let scale = 62 - table_log;
    let step = (1u64 << 62) / u64::from(total);
    let v_step = 1u64 << (scale - 20);
    let mut still_to_distribute: i32 = 1 << table_log;
    let mut largest = 0;
    let mut largest_probability: i16 = 0;
    let low_threshold = total >> table_log;
    for symbol in 0..=max_symbol {
        let count = counts[symbol];
        if count == total {
            return false;
        }
        if count == 0 {
            norm[symbol] = 0;
            continue;
        }
        if count <= low_threshold {
            norm[symbol] = low_prob_count;
            still_to_distribute -= 1;
        } else {
            let scaled = u64::from(count) * step;
            let mut probability = (scaled >> scale) as i16;
            if probability < 8 {
                let rest_to_beat = v_step * REST_TO_BEAT[probability as usize];
                probability += i16::from(scaled - ((probability as u64) << scale) > rest_to_beat);
            }
            if probability > largest_probability {
                largest_probability = probability;
                largest = symbol;
            }
            norm[symbol] = probability;
            still_to_distribute -= i32::from(probability);
        }
    }
    if -still_to_distribute >= i32::from(norm[largest] >> 1) {
        normalize_second(norm, table_log, counts, total, max_symbol, low_prob_count)
    } else {
        norm[largest] += still_to_distribute as i16;
        true
    }
}
#[inline(always)]
fn normalize_second(
    norm: &mut [i16],
    table_log: u32,
    counts: &[u32],
    mut total: u32,
    max_symbol: usize,
    low_prob_count: i16,
) -> bool {
    const NOT_YET: i16 = -2;
    let mut distributed = 0u32;
    let low_threshold = total >> table_log;
    let mut low_one = ((u64::from(total) * 3) >> (table_log + 1)) as u32;
    for symbol in 0..=max_symbol {
        let count = counts[symbol];
        if count == 0 {
            norm[symbol] = 0;
            continue;
        }
        if count <= low_threshold {
            norm[symbol] = low_prob_count;
            distributed += 1;
            total -= count;
            continue;
        }
        if count <= low_one {
            norm[symbol] = 1;
            distributed += 1;
            total -= count;
            continue;
        }
        norm[symbol] = NOT_YET;
    }
    let mut to_distribute = (1u32 << table_log) - distributed;
    if to_distribute == 0 {
        return true;
    }
    if total / to_distribute > low_one {
        low_one = ((u64::from(total) * 3) / (u64::from(to_distribute) * 2)) as u32;
        for symbol in 0..=max_symbol {
            if norm[symbol] == NOT_YET && counts[symbol] <= low_one {
                norm[symbol] = 1;
                distributed += 1;
                total -= counts[symbol];
            }
        }
        to_distribute = (1u32 << table_log) - distributed;
    }
    if distributed as usize == max_symbol + 1 {
        let mut largest = 0;
        for symbol in 0..=max_symbol {
            if counts[symbol] > counts[largest] {
                largest = symbol;
            }
        }
        norm[largest] += to_distribute as i16;
        return true;
    }
    if total == 0 {
        let mut symbol = 0;
        while to_distribute > 0 {
            if norm[symbol] > 0 {
                to_distribute -= 1;
                norm[symbol] += 1;
            }
            symbol = (symbol + 1) % (max_symbol + 1);
        }
        return true;
    }
    let v_step_log = 62 - table_log;
    let mid = (1u64 << (v_step_log - 1)) - 1;
    let r_step = ((1u64 << v_step_log) * u64::from(to_distribute) + mid) / u64::from(total);
    let mut running = mid;
    for symbol in 0..=max_symbol {
        if norm[symbol] == NOT_YET {
            let end = running + u64::from(counts[symbol]) * r_step;
            let weight = (end >> v_step_log) - (running >> v_step_log);
            if weight < 1 {
                return false;
            }
            norm[symbol] = weight as i16;
            running = end;
        }
    }
    true
}

/// The table description of `norm` over `0..=max_symbol` at `table_log`, as
/// the decoder reads it, into `capacity` bytes at `at`; bytes written, or None
/// when it does not fit.
/// # Safety
/// `out` addresses `capacity` writable bytes from `at`.
#[inline(always)]
pub unsafe fn write_ncount(
    out: &impl clumsy_compute::memory::Memory<u8, Access: clumsy_compute::memory::Writable>,
    at: usize,
    capacity: usize,
    norm: &[i16],
    max_symbol: usize,
    table_log: u32,
) -> Option<usize> {
    let table_size = 1i32 << table_log;
    let mut written = 0usize;
    let mut stream: u32 = table_log - MIN_TABLE_LOG;
    let mut bit_count: i32 = 4;
    let mut remaining = table_size + 1;
    let mut threshold = table_size;
    let mut nb_bits = table_log as i32 + 1;
    let mut symbol = 0usize;
    let alphabet = max_symbol + 1;
    let mut previous_is_zero = false;
    let flush = |written: &mut usize, stream: &mut u32| -> bool {
        if *written + 2 > capacity {
            return false;
        }
        out.set(at + *written, *stream as u8);
        out.set(at + *written + 1, (*stream >> 8) as u8);
        *written += 2;
        *stream >>= 16;
        true
    };
    while symbol < alphabet && remaining > 1 {
        if previous_is_zero {
            let mut start = symbol;
            while symbol < alphabet && norm[symbol] == 0 {
                symbol += 1;
            }
            if symbol == alphabet {
                return None;
            }
            while symbol >= start + 24 {
                start += 24;
                stream = stream.wrapping_add(0xFFFF << bit_count);
                if !flush(&mut written, &mut stream) {
                    return None;
                }
            }
            while symbol >= start + 3 {
                start += 3;
                stream = stream.wrapping_add(3 << bit_count);
                bit_count += 2;
            }
            stream = stream.wrapping_add(((symbol - start) as u32) << bit_count);
            bit_count += 2;
            if bit_count > 16 {
                if !flush(&mut written, &mut stream) {
                    return None;
                }
                bit_count -= 16;
            }
        }
        let count = i32::from(norm[symbol]);
        symbol += 1;
        let max = (2 * threshold - 1) - remaining;
        remaining -= count.abs();
        let mut count = count + 1;
        if count >= threshold {
            count += max;
        }
        stream = stream.wrapping_add((count as u32) << bit_count);
        bit_count += nb_bits;
        bit_count -= i32::from(count < max);
        previous_is_zero = count == 1;
        if remaining < 1 {
            return None;
        }
        while remaining < threshold {
            nb_bits -= 1;
            threshold >>= 1;
        }
        if bit_count > 16 {
            if !flush(&mut written, &mut stream) {
                return None;
            }
            bit_count -= 16;
        }
    }
    if remaining != 1 {
        return None;
    }
    if written + 2 > capacity {
        return None;
    }
    out.set(at + written, stream as u8);
    out.set(at + written + 1, (stream >> 8) as u8);
    Some(written + (bit_count as usize).div_ceil(8))
}

/// One FSE stream of `symbols` with two interleaved states, as libzstd's
/// `FSE_compress_usingCTable` writes it with a 64-bit register, into `capacity`
/// bytes at `at`; the stream's length, zero when too short or when it did not fit.
/// # Safety
/// `out` addresses `capacity` writable bytes from `at`.
#[inline(always)]
pub unsafe fn compress_two_state<const STATES: usize, const SYMBOLS: usize>(
    symbols: &[u8],
    table: &Encoder<STATES, SYMBOLS>,
    out: &impl clumsy_compute::memory::Memory<u8, Access: clumsy_compute::memory::Writable>,
    at: usize,
    capacity: usize,
) -> usize {
    let mut count = symbols.len();
    if count <= 2 || capacity <= size_of::<u64>() {
        return 0;
    }
    let mut bits = super::bits::Writer::new(out.offset_elements(at), capacity);
    let next = |count: &mut usize| {
        *count -= 1;
        symbols[*count] as usize
    };
    let (mut first, mut second);
    if count & 1 != 0 {
        first = State::start(table, next(&mut count));
        second = State::start(table, next(&mut count));
        first.encode(&mut bits, table, next(&mut count));
        bits.flush();
    } else {
        second = State::start(table, next(&mut count));
        first = State::start(table, next(&mut count));
    }
    if (symbols.len() - 2) & 2 != 0 {
        second.encode(&mut bits, table, next(&mut count));
        first.encode(&mut bits, table, next(&mut count));
        bits.flush();
    }
    while count > 0 {
        second.encode(&mut bits, table, next(&mut count));
        first.encode(&mut bits, table, next(&mut count));
        second.encode(&mut bits, table, next(&mut count));
        first.encode(&mut bits, table, next(&mut count));
        bits.flush();
    }
    second.finish(&mut bits);
    first.finish(&mut bits);
    bits.close()
}
