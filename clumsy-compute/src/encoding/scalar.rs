//! CQ scalar blocks: exact payload bytes, no repeated header or per-group padding.
//! S8 means a nonnegative binary16 scale with bits `(code as u16) << 7`.
//! Code assignment uses F32 reciprocal multiplication, nearest-even rounding,
//! and an encoder-selected scale; decoding multiplies in F32 before
//! the requested output rounding. These are source-only encoders, not H fitting.
use super::{
    Block,
    BlockError,
    Decode,
    Encode,
    q8,
};
use crate::{
    BF16,
    BF16x2,
    Cast,
    CastImpl,
    F16,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
    ops::{
        Round,
        RoundMode,
        UnaryOp,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Packing {
    Bits,
    HighMask,
    Direct,
}

/// Per-group scale selection for the native scalar S8 family. `clumsy.quantization.strategy`
/// selects the build default for ordinary block and Tensor encoding, not a storage format.
#[clumsy_compute_macros::clumsy_config("clumsy.quantization.strategy")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QuantizationStrategy {
    /// Choose the smallest legal scale covering the group's absolute maximum with
    /// the largest positive code, or the format cap if no scale covers it.
    #[default]
    Fast,
    /// Minimize squared reconstruction error over up to 17 neighboring scales.
    Accurate,
}

/// Positive binary16 scale with five exponent and three fraction bits.
/// Physical codecs validate their allowed finite code range before decoding.
#[inline(always)]
pub fn decode_s8_scale(code: u8) -> F16 {
    F16::from_bits((code as u16) << 7)
}

#[inline(always)]
unsafe fn read_code(source: &impl Memory<u8>, index: usize, bits: usize, packing: Packing) -> i32 {
    if packing == Packing::Direct {
        return unsafe { source.cast::<i8>().get(index) } as i32;
    }
    if packing == Packing::HighMask {
        let byte = unsafe { source.get(index / 2) };
        let high = unsafe { source.get(4) };
        return (((byte >> ((index % 2) * 4)) & 15) | (((high >> index) & 1) << 4)) as i32 - 16;
    }
    let start = index * bits;
    let offset = start / 8;
    let shift = start % 8;
    let lo = unsafe { source.get(offset) } as u16;
    let mut word = lo >> shift;
    if shift + bits > 8 {
        word |= (unsafe { source.get(offset + 1) } as u16) << (8 - shift);
    }
    (word as i32 & ((1i32 << bits) - 1)) - (1i32 << (bits - 1))
}
// Each sub-byte S8 scale group fits in one word assembled from its packed bytes.
// Random access only reads the bytes needed by read_code.
#[inline(always)]
unsafe fn read_word(source: &impl Memory<u8>, code_bytes: usize) -> u64 {
    let mut word = 0u64;
    for i in 0..code_bytes {
        word |= (unsafe { source.get(i) } as u64) << (i * 8);
    }
    word
}
#[inline(always)]
fn read_word_code(word: u64, index: usize, bits: usize, packing: Packing) -> i32 {
    if packing == Packing::HighMask {
        let low = ((word >> (index / 2 * 8 + index % 2 * 4)) & 15) as i32;
        let high = ((word >> (32 + index)) & 1) as i32;
        return (low | (high << 4)) - 16;
    }
    ((word >> (index * bits)) as i32 & ((1i32 << bits) - 1)) - (1i32 << (bits - 1))
}
#[inline(always)]
fn write_code<const N: usize>(payload: &mut [u8; N], index: usize, bits: usize, packing: Packing, value: i32) {
    if packing == Packing::Direct {
        payload[index] = value as i8 as u8;
        return;
    }
    let code = (value + (1i32 << (bits - 1))) as u16;
    if packing == Packing::HighMask {
        let shift = index % 2 * 4;
        payload[index / 2] |= ((code & 15) as u8) << shift;
        payload[4] |= (((code >> 4) & 1) as u8) << index;
        return;
    }
    let start = index * bits;
    let offset = start / 8;
    let shift = start % 8;
    payload[offset] |= (code << shift) as u8;
    if shift + bits > 8 {
        payload[offset + 1] |= (code >> (8 - shift)) as u8;
    }
}
#[inline(always)]
unsafe fn scale(source: &impl Memory<u8>, code_bytes: usize) -> f32 {
    let code = unsafe { source.get(code_bytes) };
    decode_s8_scale(code).to_f32()
}
#[inline(always)]
fn code(value: f32, inverse: f32, minimum: i32, maximum: i32) -> i32 {
    let rounded = Round(RoundMode::NearestEven).scalar(value * inverse);
    (rounded as i32).clamp(minimum, maximum)
}

#[inline(always)]
fn covering_scale(maximum: f32, upper: i32, cap: u16) -> u16 {
    let low = (F16::from_f32(maximum / upper as f32).to_bits() >> 7).min(cap);
    // F16 conversion may round onto a grid point. Compare its exact coverage
    // to the original maximum, not the rounded target, before stepping up.
    let coverage = F16::from_bits(low << 7).to_f32() * upper as f32;
    (low + u16::from(coverage < maximum)).min(cap)
}

#[inline(always)]
fn search_seed(maximum: f32, upper: i32, cap: u16) -> i32 {
    let target = F16::from_f32(maximum / upper as f32);
    let low = (target.to_bits() >> 7).min(cap);
    let next = (low + 1).min(cap);
    let lo = F16::from_bits(low << 7).to_f32();
    let hi = F16::from_bits(next << 7).to_f32();
    if (hi - target.to_f32()).abs() < (lo - target.to_f32()).abs() {
        i32::from(next)
    } else {
        i32::from(low)
    }
}

#[inline(always)]
unsafe fn fit<X: MemoryValue + CastImpl<f32>, const N: usize, const G: usize>(
    input: &impl Memory<X>,
    output: &impl Memory<u8, Access: Writable>,
    bits: usize,
    packing: Packing,
    maximum_scale_code: u16,
    strategy: QuantizationStrategy,
) -> Result<(), BlockError> {
    const {
        assert!(G > 0 && G <= 16 && N > 0);
    }
    let mut values = [0f32; G];
    let mut maximum = 0f32;
    for (i, x) in values.iter_mut().enumerate() {
        *x = unsafe { input.get(i) }.conv::<f32>();
        if !x.is_finite() {
            return Err(BlockError::NonFinite);
        }
        maximum = maximum.max(x.abs());
    }
    let code_bytes = G * bits / 8;
    let max_positive = (1i32 << (bits - 1)) - 1;
    let min_code = -(1i32 << (bits - 1));
    let best_scale = match strategy {
        QuantizationStrategy::Fast => {
            // At F32 square overflow every legal S8 reconstruction is smaller than
            // one ULP of the input. Neither encoder can form a finite squared residual.
            if !(maximum * maximum).is_finite() {
                return Err(BlockError::Scale);
            }
            covering_scale(maximum, max_positive, maximum_scale_code)
        }
        QuantizationStrategy::Accurate => {
            let seed = search_seed(maximum, max_positive, maximum_scale_code);
            let mut best_loss = f64::INFINITY;
            let mut best_scale = 0u16;
            // Search 17 scales around the FP16-rounded seed. This fits source weights,
            // without activation statistics. Keep residual squares in F32 and their
            // ordered sum in F64 so scalar and cooperative encoders rank candidates alike.
            for delta in -8i32..=8 {
                let candidate = seed + delta;
                if !(0..=maximum_scale_code as i32).contains(&candidate) {
                    continue;
                }
                let bits = (candidate as u16) << 7;
                let represented = F16::from_bits(bits).to_f32();
                if !represented.is_finite() {
                    continue;
                }
                let inverse = if represented == 0. { 0. } else { 1. / represented };
                if !inverse.is_finite() {
                    continue;
                }
                let mut loss = 0f64;
                for &x in &values {
                    let q = code(x, inverse, min_code, max_positive);
                    let error = x - (q as f32 * represented);
                    loss += (error * error) as f64;
                }
                if loss < best_loss {
                    best_loss = loss;
                    best_scale = candidate as u16;
                }
            }
            if !best_loss.is_finite() {
                return Err(BlockError::Scale);
            }
            best_scale
        }
    };
    let scale_bits = best_scale << 7;
    let represented = F16::from_bits(scale_bits).to_f32();
    let inverse = if represented == 0. { 0. } else { 1. / represented };
    let mut bytes = [0u8; N];
    for (i, &x) in values.iter().enumerate() {
        let q = code(x, inverse, min_code, max_positive);
        write_code(&mut bytes, i, bits, packing, q);
    }
    bytes[code_bytes] = best_scale as u8;
    for (i, &byte) in bytes.iter().enumerate() {
        unsafe {
            output.set(i, byte);
        }
    }
    Ok(())
}
// Separately fitted groups form one physical block. Each group's bits
// occupy one contiguous code region; the scale codes follow all weights.
// No independent G8/G16 storage format or observable partial-block codec.
macro_rules! encode_for {
    ($name:ident,$bits:literal,$items:literal,$packing:ident,$max:expr,$ty:ty) => {
        impl Encode<$ty> for $name {
            type Scratch = [$ty; $items * GROUPS_PER_BLOCK];
            #[inline(always)]
            unsafe fn encode_into(
                parameters: &impl Memory<()>,
                input: &impl Memory<$ty>,
                output: &impl Memory<Self, Access: Writable>,
            ) -> Result<(), BlockError> {
                unsafe { Self::encode_into_with_strategy(parameters, input, output, QuantizationStrategy::default()) }
            }
            #[inline(always)]
            unsafe fn encode_into_with_strategy(
                _: &impl Memory<()>,
                input: &impl Memory<$ty>,
                output: &impl Memory<Self, Access: Writable>,
                strategy: QuantizationStrategy,
            ) -> Result<(), BlockError> {
                let bytes = output.cast::<u8>();
                const CODES: usize = $items * $bits / 8;
                for group in 0..GROUPS_PER_BLOCK {
                    // Scratch may reside in device-local memory, not global memory.
                    let mut encoded = [0u8; CODES + 1];
                    unsafe {
                        fit::<$ty, { CODES + 1 }, $items>(
                            &input.offset_elements(group * $items),
                            &encoded.as_mut_ptr(),
                            $bits,
                            Packing::$packing,
                            $max,
                            strategy,
                        )?;
                    }
                    for index in 0..CODES {
                        unsafe {
                            bytes.set(group * CODES + index, encoded[index]);
                        }
                    }
                    unsafe {
                        bytes.set(GROUPS_PER_BLOCK * CODES + group, encoded[CODES]);
                    }
                }
                Ok(())
            }
        }
    };
}

macro_rules! decode_for {
    ($name:ident,$bits:literal,$items:literal,Direct,$ty:ty,$cast:expr) => {
        impl Decode<$ty> for $name {
            type Prepared = f32;
            const ITEMS: usize = Self::VALUES;
            const GROUP_ITEMS: usize = $items;

            #[inline(always)]
            unsafe fn prepare_group(source: &impl Memory<Self>, _: &impl Memory<()>, group: usize) -> Self::Prepared {
                unsafe { scale(&source.cast::<u8>(), Self::VALUES + group) }
            }
            #[inline(always)]
            unsafe fn read_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                scale: &Self::Prepared,
                index: usize,
            ) -> $ty {
                let code = unsafe { source.cast::<i8>().get(index) };
                ($cast)(code as f32 * *scale)
            }
            #[inline(always)]
            unsafe fn decode_group<O: FnMut(usize, $ty), const LOCAL_INDEX: bool>(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                scale: &Self::Prepared,
                group: usize,
                mut operation: O,
            ) {
                const CODE_OFFSET: usize = core::mem::offset_of!($name, codes);
                unsafe {
                    q8::decode_group::<Self, $items, CODE_OFFSET, LOCAL_INDEX>(source, group, |i, code| {
                        operation(i, ($cast)(code as f32 * *scale));
                    });
                }
            }
        }
    };
    ($name:ident,$bits:literal,$items:literal,$packing:ident,$ty:ty,$cast:expr) => {
        impl Decode<$ty> for $name {
            type Prepared = f32;
            const ITEMS: usize = Self::VALUES;
            const GROUP_ITEMS: usize = $items;

            #[inline(always)]
            unsafe fn prepare_group(source: &impl Memory<Self>, _: &impl Memory<()>, group: usize) -> Self::Prepared {
                const CODES: usize = $items * $bits / 8;
                unsafe { scale(&source.cast::<u8>(), GROUPS_PER_BLOCK * CODES + group) }
            }
            #[inline(always)]
            unsafe fn read_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                scale: &Self::Prepared,
                index: usize,
            ) -> $ty {
                const CODES: usize = $items * $bits / 8;
                let codes = source.cast::<u8>().offset_elements(index / $items * CODES);
                let q = unsafe { read_code(&codes, index % $items, $bits, Packing::$packing) };
                ($cast)(q as f32 * *scale)
            }
            #[inline(always)]
            unsafe fn decode_group<O: FnMut(usize, $ty), const LOCAL_INDEX: bool>(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                scale: &Self::Prepared,
                group: usize,
                mut operation: O,
            ) {
                const CODES: usize = $items * $bits / 8;
                const { assert!(CODES <= 8) }
                let codes = source.cast::<u8>().offset_elements(group * CODES);
                let packed = unsafe { read_word(&codes, CODES) };
                let base = if LOCAL_INDEX { 0 } else { group * $items };
                for lane in 0..$items {
                    let q = read_word_code(packed, lane, $bits, Packing::$packing);
                    operation(base + lane, ($cast)(q as f32 * *scale));
                }
            }
        }
    };
}

// Four scale groups keep every block word-aligned without padding, including
// direct signed G16 (64 code bytes followed by four scale bytes).
const GROUPS_PER_BLOCK: usize = 4;
macro_rules! scalar_block {
    ($name:ident,$bits:literal,$items:literal,$packing:ident,$max:expr) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(C, align(4))]
        pub struct $name {
            pub codes: [u8; $items * $bits / 8 * GROUPS_PER_BLOCK],
            pub scales: [u8; GROUPS_PER_BLOCK],
        }
        impl Default for $name {
            fn default() -> Self {
                Self {
                    codes: [0; $items * $bits / 8 * GROUPS_PER_BLOCK],
                    scales: [0; GROUPS_PER_BLOCK],
                }
            }
        }
        unsafe impl MemoryValue for $name {}
        impl Block for $name {
            type Parameter = ();
            const HEADER_BYTES: usize = 0;
        }
        impl $name {
            pub const BITS: usize = $bits;
            pub const VALUES: usize = $items * GROUPS_PER_BLOCK;
            pub const SCALE_GROUP: usize = $items;
            pub const MAX_SCALE_CODE: u16 = $max;
        }
        const _: () = {
            assert!(core::mem::size_of::<$name>() == ($items * $bits / 8 + 1) * GROUPS_PER_BLOCK);
            assert!(core::mem::align_of::<$name>() == 4);
        };
        decode_for!($name, $bits, $items, $packing, f32, |value: f32| value);
        decode_for!($name, $bits, $items, $packing, F16, F16::from_f32);
        decode_for!($name, $bits, $items, $packing, BF16, BF16::from_f32);
        encode_for!($name, $bits, $items, $packing, $max, f32);
        encode_for!($name, $bits, $items, $packing, $max, F16);
        encode_for!($name, $bits, $items, $packing, $max, BF16);
        subgroup_for!($name, $bits, $items, $packing, $max, f32, |x: f32| x, false);
        subgroup_for!($name, $bits, $items, $packing, $max, F16, F16::from_f32, false);
        subgroup_for!(
            $name,
            $bits,
            $items,
            $packing,
            $max,
            BF16,
            BF16::from_f32,
            $bits == 8
        );
    };
}

/// Cooperative S8 codecs use the first 32 lanes for payload. In a 64-lane subgroup the upper
/// lanes participate in every collective without touching input or output.
/// Each decode owns one physical block; an encoder may tile multiple blocks.
pub trait SubgroupS8Codec<X: MemoryValue>: Block {
    /// Positive number of physical blocks in a full encoder tile. Implementations
    /// using more than one must support smaller final tiles in [`Self::encode_tile`].
    const ENCODE_BLOCKS_PER_SUBGROUP: usize = 1;
    /// # Safety
    /// Same as [`Self::encode_subgroup_with_strategy`], with `blocks` contiguous source
    /// and destination blocks, `1 <= blocks <= ENCODE_BLOCKS_PER_SUBGROUP`, uniform across lanes.
    unsafe fn encode_tile<const LANES: usize>(
        input: &impl Memory<X>,
        output: &impl Memory<Self, Access: Writable>,
        status: &impl Memory<u32, Access: Writable>,
        blocks: usize,
        strategy: QuantizationStrategy,
    ) where
        crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
    {
        debug_assert_eq!(blocks, 1);
        unsafe {
            Self::encode_subgroup_with_strategy::<LANES>(input, output, status, strategy);
        }
    }
    /// # Safety
    /// All `LANES` lanes of a full subgroup execute convergently,
    /// source covers ITEMS initialized Xs, and output covers one writable Self.
    /// Distinct subgroups own disjoint blocks; status is an initialized atomic U32.
    unsafe fn encode_subgroup<const LANES: usize>(
        source: &impl Memory<X>,
        output: &impl Memory<Self, Access: Writable>,
        status: &impl Memory<u32, Access: Writable>,
    ) where
        crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth;
    /// Select the scale fit for this subgroup explicitly instead of using the build default.
    /// # Safety
    /// Same contract as [`Self::encode_subgroup`]; all participating lanes must use
    /// the same strategy because Accurate performs additional collectives.
    #[inline(always)]
    unsafe fn encode_subgroup_with_strategy<const LANES: usize>(
        source: &impl Memory<X>,
        output: &impl Memory<Self, Access: Writable>,
        status: &impl Memory<u32, Access: Writable>,
        _strategy: QuantizationStrategy,
    ) where
        crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
    {
        unsafe { Self::encode_subgroup::<LANES>(source, output, status) }
    }
    /// # Safety
    /// The same complete-subgroup participation and disjoint-output rules apply;
    /// source is a validated initialized physical block and output covers ITEMS.
    unsafe fn decode_subgroup<const LANES: usize>(
        source: &impl Memory<Self>,
        output: &impl Memory<X, Access: Writable>,
    ) where
        crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth;
}

#[inline(always)]
fn encoded_code(value: i32, bits: usize, packing: Packing) -> u32 {
    if packing == Packing::Direct {
        value as i8 as u8 as u32
    } else {
        (value + (1i32 << (bits - 1))) as u32
    }
}

// Each W-lane partition independently fits one physical scale. An ordered
// f64 sum of per-lane F32 residual squares retains the scalar fitter's exact
// candidate ordering, rather than silently changing the fitting objective.
#[inline(always)]
unsafe fn subgroup_encode<
    X: MemoryValue + CastImpl<f32>,
    B: Block,
    const G: usize,
    const BITS: usize,
    const CODES: usize,
    const W: u32,
    const MAX: u16,
    const LANES: usize,
    const PAIRED: bool,
>(
    input: &impl Memory<X>,
    output: &impl Memory<B, Access: Writable>,
    status: &impl Memory<u32, Access: Writable>,
    packing: Packing,
    strategy: QuantizationStrategy,
    blocks: usize,
) where
    crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
{
    use crate::KernelStatus;
    use crate::subgroup::SubgroupValue;
    const {
        assert!(if PAIRED {
            BITS == 8 && (W == 4 || W == 8) && G == W as usize * 2 && size_of::<X>() == size_of::<BF16>()
        } else {
            W as usize * GROUPS_PER_BLOCK == 32 && (G == W as usize || (G == 16 && (BITS == 4 || BITS == 8)))
        });
        assert!(size_of::<B>() == (CODES + 1) * GROUPS_PER_BLOCK && align_of::<B>() >= align_of::<u16>());
        assert!(CODES <= 8 || (BITS == 8 && G == 2 * W as usize));
        assert!(LANES >= 32);
    }
    let members = SubgroupValue::<_, LANES>::full_mask();
    // A BF16 tile covers two G8 blocks or one G16 block. Mask IO, never
    // collectives, for a missing G8 tail block or the upper half of a 64-lane subgroup.
    let lanes_per_block = W as usize * GROUPS_PER_BLOCK;
    let inactive = |lane: u32| lane >= 32 || (lanes_per_block < 32 && lane as usize / lanes_per_block >= blocks);
    let values = SubgroupValue::<_, LANES>::from_fn(|lane| {
        if inactive(lane) {
            return (0f32, 0f32, 0u32);
        }
        let index = lane as usize * (G / W as usize);
        let (x, y) = if PAIRED {
            // The source is two BF16 scalars in memory order, even at an odd
            // view origin. Form the packed value in registers, not at the address.
            let lanes = unsafe { input.offset_elements(index).load::<[BF16; 2]>() };
            let [a, b] = BF16x2::from_lanes(lanes).conv::<[f32; 2]>();
            (a, b)
        } else {
            let x = unsafe { input.get(index) }.conv::<f32>();
            let y = if G > W as usize {
                unsafe { input.get(index + 1) }.conv::<f32>()
            } else {
                0.
            };
            (x, y)
        };
        let bad = u32::from(!x.is_finite() || !y.is_finite());
        (
            if x.is_finite() { x } else { 0. },
            if y.is_finite() { y } else { 0. },
            bad,
        )
    });
    let mut maximum = values.map(|(x, y, _)| x.abs().max(y.abs()));
    let mut invalid = values.map(|(_, _, bad)| bad);
    let mut distance = W / 2;
    while distance != 0 {
        let peer = unsafe { maximum.shuffle_xor::<W>(members, SubgroupValue::splat(distance)) };
        maximum = maximum.zip(peer, |a, b| a.max(b));
        let peer = unsafe { invalid.shuffle_xor::<W>(members, SubgroupValue::splat(distance)) };
        invalid = invalid.zip(peer, |a, b| a | b);
        distance /= 2;
    }
    let upper = (1i32 << (BITS - 1)) - 1;
    let (best, valid) = match strategy {
        QuantizationStrategy::Fast => (
            maximum.map(|m| u32::from(covering_scale(m, upper, MAX))),
            maximum.map(|m| (m * m).is_finite()),
        ),
        QuantizationStrategy::Accurate => {
            let seed = maximum.map(|m| search_seed(m, upper, MAX));
            let mut best = SubgroupValue::<u32, LANES>::splat(0);
            let mut best_loss = SubgroupValue::<f64, LANES>::splat(f64::INFINITY);
            for delta in -8..=8 {
                let candidate = seed.map(|s| s + delta);
                let errors = values.zip(candidate, |x, c| {
                    let (a, b, _) = x;
                    if c < 0 || c > MAX as i32 {
                        return (f64::INFINITY, 0f64);
                    }
                    let scale = F16::from_bits((c as u16) << 7).to_f32();
                    let inverse = if scale == 0. { 0. } else { 1. / scale };
                    if !inverse.is_finite() {
                        return (f64::INFINITY, 0.);
                    }
                    let upper = (1i32 << (BITS - 1)) - 1;
                    let lower = -(1i32 << (BITS - 1));
                    let dx = a - code(a, inverse, lower, upper) as f32 * scale;
                    let dy = b - code(b, inverse, lower, upper) as f32 * scale;
                    ((dx * dx) as f64, if G > W as usize { (dy * dy) as f64 } else { 0. })
                });
                let first = errors.map(|(x, _)| x);
                let second = errors.map(|(_, x)| x);
                let mut sum = SubgroupValue::<f64, LANES>::splat(0.);
                for lane in 0..W {
                    let e = unsafe { first.shuffle::<W>(members, SubgroupValue::splat(lane)) };
                    sum = sum.zip(e, |a, b| a + b);
                    if G > W as usize {
                        let e = unsafe { second.shuffle::<W>(members, SubgroupValue::splat(lane)) };
                        sum = sum.zip(e, |a, b| a + b);
                    }
                }
                let improved = sum.zip(best_loss, |a, b| a < b);
                best = best.zip(candidate.zip(improved, |c, better| (c, better)), |old, (c, better)| {
                    if better { c as u32 } else { old }
                });
                best_loss = best_loss.zip(sum, |old, new| old.min(new));
            }
            (best, best_loss.map(|loss| loss.is_finite()))
        }
    };
    let lane_bits = values.zip(best, |x, s| {
        let (a, b, _) = x;
        let scale = F16::from_bits((s as u16) << 7).to_f32();
        let inverse = if scale == 0. { 0. } else { 1. / scale };
        let upper = (1i32 << (BITS - 1)) - 1;
        let lower = -(1i32 << (BITS - 1));
        let qa = code(a, inverse, lower, upper);
        let qb = if G > W as usize {
            code(b, inverse, lower, upper)
        } else {
            0
        };
        (encoded_code(qa, BITS, packing), encoded_code(qb, BITS, packing))
    });
    // A lane with two direct codes owns a halfword. Other groups fit in a
    // single word which the subgroup leader assembles and writes.
    let code_pair = BITS == 8 && G == 2 * W as usize;
    let payload = if code_pair {
        lane_bits.map(|(a, b)| u16::from_ne_bytes([a as u8, b as u8]) as u64)
    } else {
        let bits = lane_bits.zip(SubgroupValue::<u32, LANES>::from_fn(|lane| lane % W), |(a, b), slot| {
            if G > W as usize {
                return (a as u64 | (b as u64) << 4) << (slot * 8);
            }
            if packing == Packing::HighMask {
                return (((a & 15) as u64) << (slot * 4)) | ((((a >> 4) & 1) as u64) << (32 + slot));
            }
            (a as u64) << (slot * BITS as u32)
        });
        unsafe { bits.fold_shuffle_xor::<W>(members, W / 2, |d| d / 2, |a, b| a | b) }
    };
    let codes = output.cast::<u8>();
    payload
        .zip(best, |word, s| (word, s))
        .zip(invalid.zip(valid, |bad, valid| (bad, valid)), |a, b| (a, b))
        .for_each(|lane, ((word, scale), (bad, valid))| {
            let leader = lane % W == 0;
            if inactive(lane) || (!code_pair && !leader) {
                return;
            }
            let group = (lane / W) as usize;
            if bad != 0 || !valid {
                if leader {
                    let error = if bad != 0 { 1 } else { 2 };
                    unsafe {
                        KernelStatus::from_raw(error).accumulate(status);
                    }
                }
                return;
            }
            if code_pair {
                let block = output.offset_elements(lane as usize / lanes_per_block).cast::<u8>();
                unsafe { block.cast::<u16>().set(lane as usize % lanes_per_block, word as u16) };
                if leader {
                    unsafe { block.set(CODES * GROUPS_PER_BLOCK + group % GROUPS_PER_BLOCK, scale as u8) };
                }
            } else {
                for byte in 0..CODES {
                    unsafe {
                        codes.set(group * CODES + byte, (word >> (byte * 8)) as u8);
                    }
                }
                unsafe {
                    codes.set(CODES * GROUPS_PER_BLOCK + group, scale as u8);
                }
            }
        });
}

#[inline(always)]
unsafe fn subgroup_decode<
    X: MemoryValue,
    B: Block,
    const G: usize,
    const BITS: usize,
    const CODES: usize,
    const W: u32,
    const LANES: usize,
>(
    input: &impl Memory<B>,
    output: &impl Memory<X, Access: Writable>,
    packing: Packing,
    cast: impl Fn(f32) -> X,
) where
    crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
{
    use crate::subgroup::SubgroupValue;
    const {
        assert!(W as usize * GROUPS_PER_BLOCK == 32);
        assert!(G == W as usize || (G == 16 && (BITS == 4 || BITS == 8)));
        assert!(LANES >= 32);
    }
    let members = SubgroupValue::<_, LANES>::full_mask();
    let bytes = input.cast::<u8>();
    let seeds = SubgroupValue::<u32, LANES>::from_fn(|lane| {
        if (lane as usize) < GROUPS_PER_BLOCK {
            unsafe { bytes.get(CODES * GROUPS_PER_BLOCK + lane as usize) as u32 }
        } else {
            0
        }
    });
    let scales = unsafe { seeds.shuffle::<32>(members, SubgroupValue::from_fn(|lane| (lane % 32) / W)) };
    let codes = SubgroupValue::<_, LANES>::from_fn(|lane| {
        if lane >= 32 {
            return (0i32, 0i32);
        }
        let group = (lane / W) as usize;
        let slot = (lane % W) as usize * (G / W as usize);
        let source = bytes.offset_elements(group * CODES);
        let a = unsafe { read_code(&source, slot, BITS, packing) };
        let b = if G > W as usize {
            unsafe { read_code(&source, slot + 1, BITS, packing) }
        } else {
            0
        };
        (a, b)
    });
    codes
        .zip(scales, |(a, b), s| {
            let scale = F16::from_bits((s as u16) << 7).to_f32();
            (cast(a as f32 * scale), cast(b as f32 * scale))
        })
        .for_each(|lane, (a, b)| {
            if lane >= 32 {
                return;
            }
            let index = lane as usize * (G / W as usize);
            unsafe {
                output.set(index, a);
            }
            if G > W as usize {
                unsafe {
                    output.set(index + 1, b);
                }
            }
        });
}

macro_rules! subgroup_for {
    ($name:ident,$bits:literal,$items:literal,$packing:ident,$max:expr,$ty:ty,$cast:expr,$paired:expr) => {
        impl SubgroupS8Codec<$ty> for $name {
            const ENCODE_BLOCKS_PER_SUBGROUP: usize = if $paired { 64 / Self::VALUES } else { 1 };
            #[inline(always)]
            unsafe fn encode_subgroup<const LANES: usize>(
                input: &impl Memory<$ty>,
                output: &impl Memory<Self, Access: Writable>,
                status: &impl Memory<u32, Access: Writable>,
            ) where
                crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
            {
                unsafe {
                    Self::encode_subgroup_with_strategy::<LANES>(input, output, status, QuantizationStrategy::default())
                }
            }
            #[inline(always)]
            unsafe fn encode_subgroup_with_strategy<const LANES: usize>(
                input: &impl Memory<$ty>,
                output: &impl Memory<Self, Access: Writable>,
                status: &impl Memory<u32, Access: Writable>,
                strategy: QuantizationStrategy,
            ) where
                crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
            {
                unsafe {
                    Self::encode_tile::<LANES>(input, output, status, 1, strategy);
                }
            }
            #[inline(always)]
            unsafe fn encode_tile<const LANES: usize>(
                input: &impl Memory<$ty>,
                output: &impl Memory<Self, Access: Writable>,
                status: &impl Memory<u32, Access: Writable>,
                blocks: usize,
                strategy: QuantizationStrategy,
            ) where
                crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
            {
                unsafe {
                    subgroup_encode::<
                        $ty,
                        Self,
                        $items,
                        $bits,
                        { $items * $bits / 8 },
                        {
                            if $paired {
                                $items / 2
                            } else {
                                32 / GROUPS_PER_BLOCK as u32
                            }
                        },
                        $max,
                        LANES,
                        { $paired },
                    >(input, output, status, Packing::$packing, strategy, blocks);
                }
            }
            #[inline(always)]
            unsafe fn decode_subgroup<const LANES: usize>(
                input: &impl Memory<Self>,
                output: &impl Memory<$ty, Access: Writable>,
            ) where
                crate::subgroup::Width<LANES>: crate::subgroup::SubgroupWidth,
            {
                unsafe {
                    subgroup_decode::<
                        $ty,
                        Self,
                        $items,
                        $bits,
                        { $items * $bits / 8 },
                        { 32 / GROUPS_PER_BLOCK as u32 },
                        LANES,
                    >(input, output, Packing::$packing, $cast);
                }
            }
        }
    };
}
// Four scale groups per 32-bit-aligned physical block, no per-group padding.
scalar_block!(Q4S8G16, 4, 16, Bits, 223);
scalar_block!(Q4S8G8, 4, 8, Bits, 223);
scalar_block!(Q5S8G8, 5, 8, HighMask, 215);
scalar_block!(Q6S8G8, 6, 8, Bits, 207);
scalar_block!(Q7S8G8, 7, 8, Bits, 199);
scalar_block!(Q8S8G8, 8, 8, Direct, 191);
scalar_block!(Q8S8G16, 8, 16, Direct, 191);

#[cfg(test)]
mod tests;
