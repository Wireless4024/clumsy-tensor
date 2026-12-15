//! MMVQ lane dot products from GGML b12556 `vecdotq.cuh` (MIT; see LICENSE).
//! A lane consumes `QI / VDR`'s share of a weight block without decoding it to F32.
use super::{
    activation::Q8Block,
    *,
};
use core::f32::math::mul_add;

pub trait VectorWeight: QuantizedBlock {
    /// Participating lanes per encoded block (`QI / VDR`).
    const LANES: usize;
    /// # Safety
    /// `w` addresses a complete weight block, `y` its corresponding Q8 blocks,
    /// and `lane < LANES`. Accumulation follows the format's scaling order.
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32;
}

#[inline(always)]
pub(crate) fn dot4(a: u32, b: u32, c: i32) -> i32 {
    #[cfg(clumsy_cuda_cap = "dp4a")]
    unsafe {
        clumsy_gpu_intrinsics::nvvm::idp4a_s_s(a, b, c as u32) as i32
    }
    #[cfg(not(clumsy_cuda_cap = "dp4a"))]
    {
        let mut sum = c;
        #[rustc_unroll(full)]
        for i in 0..4 {
            sum += i32::from(a.to_le_bytes()[i] as i8) * i32::from(b.to_le_bytes()[i] as i8);
        }
        sum
    }
}

#[inline(always)]
unsafe fn yword(y: impl Memory<Q8Block>, i: usize) -> u32 {
    unsafe { y.cast::<u32>().get(i + 1) }
}
#[inline(always)]
unsafe fn yd(y: impl Memory<Q8Block>) -> f32 {
    unsafe { y.cast::<F16>().get(0).to_f32() }
}

#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline(always)]
unsafe fn q8_0_dot(w: impl Memory<Q8_0>, y: impl Memory<Q8Block>, lane: usize) -> i32 {
    unsafe {
        // Odd 34-byte blocks guarantee only halfword alignment.
        let pairs = w.cast::<u16>();
        let i = 2 * lane;
        let raw = [i, i + 1].map(|k| (pairs.get(1 + 2 * k), pairs.get(2 + 2 * k), yword(y, k)));
        let [(a, x), (b, y)] = raw.map(|(lo, hi, y)| (u32::from(lo) | (u32::from(hi) << 16), y));
        dot4(b, y, dot4(a, x, 0))
    }
}

impl VectorWeight for Q8_0 {
    const LANES: usize = 4;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        unsafe {
            let scale = load_scale(&w);
            let d = y.cast::<F16>().get(0);
            #[cfg(target_arch = "x86_64")]
            let dot = {
                use core::arch::x86_64::*;
                // Widen before multiplying: even two (-128 * -128) products exceed i16.
                // Each load covers exactly one lane, including the last lane of a 34-byte block.
                let widen = |bytes: i64| {
                    let v = _mm_cvtsi64_si128(bytes);
                    _mm_unpacklo_epi8(v, _mm_cmpgt_epi8(_mm_setzero_si128(), v))
                };
                let a = widen(w.cast::<u8>().offset_elements(2 + 8 * lane).load_unaligned());
                let b = widen(y.cast::<u8>().offset_elements(4 + 8 * lane).load_unaligned());
                let pairs = _mm_madd_epi16(a, b);
                let halves = _mm_add_epi32(pairs, _mm_shuffle_epi32::<0x4e>(pairs));
                _mm_cvtsi128_si32(_mm_add_epi32(halves, _mm_shuffle_epi32::<0xb1>(halves)))
            };
            #[cfg(not(target_arch = "x86_64"))]
            let dot = q8_0_dot(w, y, lane);
            mul_add(scale.to_f32() * d.to_f32(), dot as f32, acc)
        }
    }
}

#[cfg(test)]
#[test]
fn q8_0_lane_dots_at_both_block_alignments() {
    use crate::memory::Global;

    let weights = core::array::from_fn::<_, 2, _>(|block| Q8_0 {
        scale: F16::from_f32(0.5),
        codes: core::array::from_fn(|i| if i < 8 { -128 } else { (37 * i + block) as i8 }),
    });
    let y = Q8Block {
        d: F16::from_f32(0.25),
        s: F16::from_f32(0.),
        codes: core::array::from_fn(|i| if i < 8 { -128 } else { (19 * i + 7) as i8 }),
    };
    // Consecutive blocks are 34 bytes apart: one base is only two-byte aligned.
    for w in &weights {
        for lane in 0..Q8_0::LANES {
            let sum: i32 = (8 * lane..8 * lane + 8)
                .map(|i| i32::from(w.codes[i]) * i32::from(y.codes[i]))
                .sum();
            let portable = unsafe { q8_0_dot(Global::new(w), Global::new(&y), lane) };
            assert_eq!(portable, sum);
            let actual = unsafe { Q8_0::accumulate(Global::new(w), Global::new(&y), lane, 1.) };
            assert_eq!(actual, 1. + sum as f32 * 0.125);
        }
    }
}

impl VectorWeight for Q4_K {
    const LANES: usize = 16;
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        unsafe { affine_dot::<false>(w.cast(), y, lane, acc) }
    }
}

impl VectorWeight for Q5_K {
    const LANES: usize = 16;
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        unsafe { affine_dot::<true>(w.cast(), y, lane, acc) }
    }
}

#[inline(always)]
unsafe fn affine_dot<const HIGH: bool>(
    halves: impl Memory<u16>,
    y: impl Memory<Q8Block>,
    lane: usize,
    acc: f32,
) -> f32 {
    unsafe {
        let pair = lane / 4;
        let j = lane % 4;
        let base = (if HIGH { 24 } else { 8 }) + pair * 16 + 2 * j;
        let half_at = |i| u16::from_le(halves.get(i));
        let [scale, min_scale] = [0, 1].map(|i| F16::from_bits(half_at(i)).to_f32());
        let word_at = |i| u32::from(half_at(i)) | (u32::from(half_at(i + 1)) << 16);
        let v = [base, base + 8].map(word_at);
        let hi = if HIGH {
            [8 + 2 * j, 16 + 2 * j].map(|i| word_at(i) >> (pair * 2))
        } else {
            [0; 2]
        };
        // Each header halfword holds fields for two consecutive subgroups.
        // Groups 4..7 combine the high two bits with a separate low nibble.
        let [s, m, packed] = [2, 4, 6].map(|i| half_at(i + (pair & 1)));
        let [scales, mins] = [(s, packed), (m, packed >> 4)].map(|(field, nibble)| {
            let both = if pair < 2 {
                field & 0x3f3f
            } else {
                ((field & 0xc0c0) >> 2) | (nibble & 0x0f0f)
            };
            both.to_le_bytes()
        });
        let mut d = 0.0;
        let mut m = 0.0;
        #[rustc_unroll(full)]
        for side in 0..2 {
            let sub = pair * 2 + side;
            let (sc, min) = (scales[side], mins[side]);
            let y = y.offset_elements(sub);
            let [u0, u1] = [yword(y, j), yword(y, j + 4)];
            let [a, b] = core::array::from_fn(|i| {
                if HIGH {
                    Q5_K::codes(v[i], hi[i], side)
                } else {
                    (v[i] >> (4 * side)) & 0x0f0f0f0f
                }
            });
            let dot = dot4(b, u1, dot4(a, u0, 0));
            let sum = dot4(0x01010101, u1, dot4(0x01010101, u0, 0));
            d = mul_add(yd(y), (dot * i32::from(sc)) as f32, d);
            m = mul_add(yd(y), (sum * i32::from(min)) as f32, m);
        }
        // Round the block contribution before adding it to the running sum.
        let block = mul_add(scale, d, -min_scale * m);
        acc + block
    }
}

impl VectorWeight for Q6_K {
    const LANES: usize = 16;
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        // Each lane owns eight consecutive weights in two 32-value planes
        // separated by 64. The same low and high words serve both planes.
        let half = lane / 8;
        let quarter = lane % 8 / 4;
        let j = 2 * (lane % 4);
        let words = w.cast::<u16>();
        unsafe {
            let read = |i| u32::from(words.get(2 * i)) | (u32::from(words.get(2 * i + 1)) << 16);
            let lo = [2 * lane, 2 * lane + 1].map(read);
            let hi = [32 + 8 * half + j, 33 + 8 * half + j].map(|i| read(i) >> (2 * quarter));
            let d = F16::from_bits(words.get(104)).to_f32();
            let mut sum = 0.;
            #[rustc_unroll(full)]
            for side in 0..2 {
                let group = 4 * half + quarter + 2 * side;
                let sc = w.cast::<i8>().get(192 + 2 * group + j / 4);
                let y = y.offset_elements(group);
                let dot = dot4(
                    Q6_K::codes(lo[1], hi[1], side),
                    yword(y, j + 1),
                    dot4(Q6_K::codes(lo[0], hi[0], side), yword(y, j), 0),
                );
                sum = mul_add(yd(y), (dot * i32::from(sc)) as f32, sum);
            }
            mul_add(d, sum, acc)
        }
    }
}

#[cfg(test)]
#[test]
fn q4_k_lanes_match_decoded_weights_at_halfword_alignment() {
    use crate::memory::Global;

    #[repr(C, align(4))]
    struct Offset(u16, Q4_K);
    let mut storage = Offset(0, Q4_K::default());
    let w = &mut storage.1;
    w.bytes[..2].copy_from_slice(&F16::from_f32(1.).to_bits().to_le_bytes());
    w.bytes[2..4].copy_from_slice(&F16::from_f32(2.).to_bits().to_le_bytes());
    for (i, byte) in w.bytes[4..].iter_mut().enumerate() {
        *byte = (37 * i + 93) as u8;
    }
    let y = core::array::from_fn::<_, 8, _>(|group| Q8Block {
        d: F16::from_f32((group + 1) as f32),
        s: F16::from_f32(0.),
        codes: core::array::from_fn(|i| ((group + 3 * i) % 13) as i8 - 6),
    });
    let mut expected = [1.; Q4_K::LANES];
    let w = Global::new(w);
    unsafe {
        <Q4_K as Decode<f32>>::decode(&w, &Global::new(&()), |i, weight| {
            let group = i / 32;
            let lane = 4 * (group / 2) + (i % 16) / 4;
            expected[lane] += weight * f32::from(y[group].codes[i % 32]) * y[group].d.to_f32();
        });
        for (lane, sum) in expected.into_iter().enumerate() {
            assert_eq!(Q4_K::accumulate(w, Global::new(y.as_ptr()), lane, 1.), sum);
        }
    }
}

#[cfg(test)]
#[test]
fn q4_k_block_cancellation_preserves_prior_sum() {
    use crate::memory::Global;

    let mut w = Q4_K::default();
    let scale = F16::from_f32(2048.).to_bits().to_le_bytes();
    w.bytes[..2].copy_from_slice(&scale);
    w.bytes[2..4].copy_from_slice(&scale);
    w.bytes[4..6].fill(32);
    w.bytes[8..10].fill(32);
    w.bytes[16..].fill(0x11);
    let y = [Q8Block {
        d: F16::from_f32(32.),
        s: F16::from_f32(1024.),
        codes: [1; 32],
    }; 8];
    // Both scaled terms for lane zero are 2^25. Adding 1 before cancellation loses it.
    let actual = unsafe { Q4_K::accumulate(Global::new(&w), Global::new(y.as_ptr()), 0, 1.) };
    assert_eq!(actual, 1.);
}

impl VectorWeight for Q2_K {
    const LANES: usize = 8;
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        // Packed codes and both block scales are two-byte aligned, not necessarily four.
        let halves = w.cast::<u16>();
        unsafe {
            let half_at = |i| u16::from_le(halves.get(i));
            let index = 2 * lane;
            let j = index % 8;
            let base = 8 + 2 * index;
            let v = [base, base + 2].map(|i| u32::from(half_at(i)) | (u32::from(half_at(i + 1)) << 16));
            let (mut d, mut m) = (0.0, 0.0);
            #[rustc_unroll(full)]
            for plane in 0..4 {
                let sub = 4 * (index / 8) + plane;
                let sc = byte(&w.cast::<u8>(), 2 * sub + j / 4);
                let y = y.offset_elements(sub);
                let [a, b] = v.map(|v| (v >> (2 * plane)) & 0x03030303);
                let (u0, u1) = (yword(y, j), yword(y, j + 1));
                let dot = dot4(b, u1, dot4(a, u0, 0));
                let sum = dot4(0x01010101, u1, dot4(0x01010101, u0, 0));
                d = mul_add(yd(y), (dot * i32::from(sc & 15)) as f32, d);
                m = mul_add(yd(y), (sum * i32::from(sc >> 4)) as f32, m);
            }
            // Round the scale/min cancellation within this block before adding the prior sum.
            let [scale, min] = [40, 41].map(|i| F16::from_bits(half_at(i)).to_f32());
            let block = mul_add(scale, d, -min * m);
            acc + block
        }
    }
}

#[cfg(test)]
#[test]
fn q2_k_lane_dots_at_halfword_alignment() {
    use crate::memory::Global;

    #[repr(C, align(4))]
    struct Offset(u16, Q2_K);
    let mut storage = Offset(0, Q2_K::default());
    let w = &mut storage.1;
    for (i, b) in w.bytes[..80].iter_mut().enumerate() {
        *b = (i * 37 + 93) as u8;
    }
    w.bytes[80..82].copy_from_slice(&F16::from_f32(1.).to_bits().to_le_bytes());
    w.bytes[82..].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
    let y = core::array::from_fn::<_, 8, _>(|g| Q8Block {
        d: F16::from_f32((g + 1) as f32),
        s: F16::from_f32(0.),
        codes: core::array::from_fn(|i| ((g + 3 * i) % 13) as i8 - 6),
    });
    let mut expected = [1.; Q2_K::LANES];
    let w = Global::new(w);
    unsafe {
        <Q2_K as Decode<f32>>::decode(&w, &Global::new(&()), |i, weight| {
            let group = &y[i / 32];
            expected[4 * (i / 128) + (i % 32) / 8] += weight * group.d.to_f32() * f32::from(group.codes[i % 32]);
        });
        for (lane, sum) in expected.into_iter().enumerate() {
            assert_eq!(Q2_K::accumulate(w, Global::new(y.as_ptr()), lane, 1.), sum);
        }
    }
}

#[cfg(test)]
#[test]
fn q2_k_block_cancellation_preserves_prior_sum() {
    use crate::memory::Global;

    let mut w = Q2_K::default();
    w.bytes[..16].fill(0x88);
    w.bytes[16..80].fill(0x55);
    let scale = F16::from_f32(2048.).to_bits().to_le_bytes();
    w.bytes[80..82].copy_from_slice(&scale);
    w.bytes[82..84].copy_from_slice(&scale);
    let y = [Q8Block {
        d: F16::from_f32(64.),
        s: F16::from_f32(2048.),
        codes: [1; 32],
    }; 8];
    // Both scaled terms are 2^25, so the prior 1 is lost if added to either one first.
    let actual = unsafe { Q2_K::accumulate(Global::new(&w), Global::new(y.as_ptr()), 0, 1.) };
    assert_eq!(actual, 1.);
}

#[inline(always)]
pub(super) fn even_signs(index: u32) -> u8 {
    // Keep the population count word-sized; shaders have no byte popcount.
    let low = index & 127;
    (low | ((low.count_ones() & 1) << 7)) as u8
}
#[inline(always)]
pub(super) fn sign4_nonzero(word: u32, bits: u8) -> u32 {
    // Spread the low four sign bits to bit zero of their respective bytes.
    let neg = (u32::from(bits & 15) * 0x0020_4081) & 0x0101_0101;
    // Grid magnitudes are nonzero: complementing a selected byte and adding
    // one negates it without carrying into the next byte.
    (word ^ (neg * 0xff)) + neg
}
#[inline(always)]
unsafe fn grid_dot(grid: u64, signs: u8, y: impl Memory<Q8Block>, p: usize, acc: i32) -> i32 {
    unsafe {
        dot4(
            sign4_nonzero((grid >> 32) as u32, signs >> 4),
            yword(y, 2 * p + 1),
            dot4(sign4_nonzero(grid as u32, signs), yword(y, 2 * p), acc),
        )
    }
}
#[test]
fn signed_grid_words_match_independent_byte_negation() {
    let check = |word: u32| {
        let bytes = word.to_le_bytes();
        assert!(!bytes.contains(&0));
        for bits in 0u8..16 {
            let expected = core::array::from_fn(|i| {
                if bits & (1 << i) != 0 {
                    bytes[i].wrapping_neg()
                } else {
                    bytes[i]
                }
            });
            assert_eq!(sign4_nonzero(word, bits).to_le_bytes(), expected);
        }
    };
    for &grid in IQ2XXS_GRID.iter().chain(&IQ2XS_GRID).chain(&IQ2S_GRID) {
        check(grid as u32);
        check((grid >> 32) as u32);
    }
    for &grid in IQ3S_GRID.iter().chain(&IQ3XXS_GRID) {
        check(grid);
    }
}
#[inline(always)]
fn two_scales(sum: [i32; 2], sc: u8) -> i32 {
    (sum[0] * i32::from(sc & 15) + sum[1] * i32::from(sc >> 4) + (sum[0] + sum[1]) / 2) / 4
}

impl VectorWeight for IQ2_XXS {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let indices = dword(&w, 2 + lane * 8);
            let meta = dword(&w, 6 + lane * 8);
            // Fixed byte positions keep the packed grid indices in registers on the GPU.
            let group = |p: usize, sum| {
                let index = ((indices >> (8 * p)) & 0xff) as usize;
                grid_dot(IQ2XXS_GRID[index], even_signs(meta >> (7 * p)), y, p, sum)
            };
            let sum = group(1, group(0, 0));
            let sum = group(3, group(2, sum));
            mul_add(half(&w, 0) * yd(y), (sum * ((meta >> 27 | 1) as i32) / 8) as f32, acc)
        }
    }
}
impl VectorWeight for IQ2_XS {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let mut sums = [0; 2];
            #[rustc_unroll(full)]
            for p in 0..4 {
                let ix = word(&w, 2 + 8 * lane + 2 * p);
                sums[p / 2] = grid_dot(
                    IQ2XS_GRID[usize::from(ix & 511)],
                    even_signs(u32::from(ix >> 9)),
                    y,
                    p,
                    sums[p / 2],
                );
            }
            mul_add(half(&w, 0) * yd(y), two_scales(sums, byte(&w, 66 + lane)) as f32, acc)
        }
    }
}
impl VectorWeight for IQ2_S {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let hi = byte(&w, 66 + lane);
            let mut sums = [0; 2];
            let ids = dword(&w, 2 + 4 * lane).to_le_bytes();
            let signs = dword(&w, 34 + 4 * lane).to_le_bytes();
            #[rustc_unroll(full)]
            for p in 0..4 {
                let ix = usize::from(ids[p]) | (usize::from((hi >> (2 * p)) & 3) << 8);
                sums[p / 2] = grid_dot(IQ2S_GRID[ix], signs[p], y, p, sums[p / 2]);
            }
            mul_add(half(&w, 0) * yd(y), two_scales(sums, byte(&w, 74 + lane)) as f32, acc)
        }
    }
}
impl VectorWeight for IQ3_XXS {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let meta = dword(&w, 66 + 4 * lane);
            let mut sum = 0;
            #[rustc_unroll(full)]
            for p in 0..4 {
                let ids = word(&w, 2 + 8 * lane + 2 * p).to_le_bytes();
                let grid =
                    u64::from(IQ3XXS_GRID[usize::from(ids[0])]) | (u64::from(IQ3XXS_GRID[usize::from(ids[1])]) << 32);
                sum = grid_dot(grid, even_signs(meta >> (7 * p)), y, p, sum);
            }
            mul_add(
                half(&w, 0) * yd(y),
                (((meta >> 28) as i32 * sum + sum / 2) / 2) as f32,
                acc,
            )
        }
    }
}
impl VectorWeight for IQ3_S {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let hi = byte(&w, 66 + lane);
            let signs = dword(&w, 74 + 4 * lane);
            // Each pair of grid words uses one fixed byte of the packed signs.
            let group = |p: usize, sum| {
                let id = word(&w, 2 + 8 * lane + 2 * p).to_le_bytes();
                let table = |j: usize| IQ3S_GRID[usize::from(id[j]) | (usize::from((hi >> (2 * p + j)) & 1) << 8)];
                grid_dot(
                    u64::from(table(0)) | (u64::from(table(1)) << 32),
                    (signs >> (8 * p)) as u8,
                    y,
                    p,
                    sum,
                )
            };
            let sum = group(1, group(0, 0));
            let sum = group(3, group(2, sum));
            let scale = 1 + 2 * i32::from(packed_u4(&w, 106, lane));
            mul_add(half(&w, 0) * yd(y), (scale * sum) as f32, acc)
        }
    }
}

/// GGML's device table stores each 8-code ternary group as four pairs of nibbles.
const TERNARY: [u32; 2048] = {
    let mut grid = [0; 2048];
    let mut i = 0;
    while i < 2048 {
        let bytes = IQ1S_GRID[i].to_le_bytes();
        let mut x = 0;
        let mut j = 0;
        while j < 4 {
            x |= u32::from_le_bytes([bytes[j].wrapping_add(1) | bytes[4 + j].wrapping_add(1) << 4, 0, 0, 0]) << (8 * j);
            j += 1;
        }
        grid[i] = x;
        i += 1;
    }
    grid
};
#[inline(always)]
fn ternary_dot(ix: usize, a: u32, b: u32, acc: i32) -> i32 {
    let q = TERNARY[ix];
    dot4((q >> 4) & 0x0f0f0f0f, b, dot4(q & 0x0f0f0f0f, a, acc))
}
impl VectorWeight for IQ1_S {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let hi = word(&w, 34 + 2 * lane);
            let ids = dword(&w, 2 + 4 * lane);
            let group = |p: usize, sum| {
                let id = (ids >> (8 * p)) as u8;
                let ix = usize::from(id) | (usize::from((hi >> (3 * p)) & 7) << 8);
                ternary_dot(ix, yword(y, 2 * p), yword(y, 2 * p + 1), sum)
            };
            let sum = group(1, group(0, 0));
            let sum = group(3, group(2, sum));
            let scale = half(&w, 0) * f32::from(((hi >> 11) & 14) + 1);
            let delta = if hi & 0x8000 == 0 { -0.875 } else { -1.125 };
            let sy = y.cast::<F16>().get(1).to_f32();
            mul_add(scale, mul_add(yd(y), sum as f32, sy * delta), acc)
        }
    }
}
impl VectorWeight for IQ1_M {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        let w = w.cast::<u8>();
        let y = y.offset_elements(lane);
        unsafe {
            let ids = dword(&w, 4 * lane).to_le_bytes();
            let hi = word(&w, 32 + 2 * lane);
            let mut sums = [0; 2];
            let mut correction = [0.0; 2];
            #[rustc_unroll(full)]
            for (p, id) in ids.into_iter().enumerate() {
                let h = hi >> (4 * p);
                let ix = usize::from(id) | (usize::from(h & 7) << 8);
                let a = yword(y, 2 * p);
                let b = yword(y, 2 * p + 1);
                sums[p / 2] = ternary_dot(ix, a, b, sums[p / 2]);
                let sy = dot4(a, 0x01010101, dot4(b, 0x01010101, 0));
                correction[p / 2] += (if h & 8 == 0 { -0.875 } else { -1.125 }) * sy as f32;
            }
            let words = core::array::from_fn(|i| word(&w, 48 + 2 * i));
            let scale = F16::from_bits(iq1m_scale(words)).to_f32() * yd(y);
            // Read the lane's packed subscale directly, without a per-work-item array or branch.
            let sub = word(&w, 48 + 2 * (lane / 2)) >> (6 * (lane % 2));
            let [a, b] = core::array::from_fn(|i| sums[i] as f32 + correction[i]);
            mul_add(
                scale,
                mul_add(a, f32::from(1 + 2 * (sub & 7)), b * f32::from(1 + 2 * ((sub >> 3) & 7))),
                acc,
            )
        }
    }
}

#[inline(always)]
pub(crate) fn nonlinear4(q: u32) -> [u32; 2] {
    #[cfg(clumsy_cuda)]
    {
        use clumsy_gpu_intrinsics::nvvm::prmt;
        const TABLE: [u32; 4] = {
            let mut a = [0; 4];
            let mut i = 0;
            while i < 4 {
                let j = i * 4;
                a[i] = u32::from_le_bytes([
                    KVALUES_IQ4NL[j] as u8,
                    KVALUES_IQ4NL[j + 1] as u8,
                    KVALUES_IQ4NL[j + 2] as u8,
                    KVALUES_IQ4NL[j + 3] as u8,
                ]);
                i += 1;
            }
            a
        };
        let lookup = |s: u32| unsafe {
            let i = s & 0x7777;
            prmt(
                prmt(TABLE[0], TABLE[1], i),
                prmt(TABLE[2], TABLE[3], i),
                0x3210 | ((s & 0x8888) >> 1),
            )
        };
        let a = lookup(q);
        let b = lookup(q >> 16);
        unsafe { [prmt(a, b, 0x6420), prmt(a, b, 0x7531)] }
    }
    #[cfg(not(clumsy_cuda))]
    {
        [0, 4].map(|s| {
            u32::from_le_bytes(
                q.to_le_bytes()
                    .map(|x| KVALUES_IQ4NL[usize::from((x >> s) & 15u8)] as u8),
            )
        })
    }
}
impl VectorWeight for IQ4_XS {
    const LANES: usize = 8;
    #[crate::algebraic]
    #[inline(always)]
    unsafe fn accumulate(w: impl Memory<Self>, y: impl Memory<Q8Block>, lane: usize, acc: f32) -> f32 {
        // IQ4_XS guarantees halfword alignment, including for the packed code pairs.
        let halves = w.cast::<u16>();
        let y = y.offset_elements(lane);
        unsafe {
            let half_at = |i| u16::from_le(halves.get(i));
            let mut sum = 0;
            #[rustc_unroll(full)]
            for j in 0..4 {
                let i = 4 + 8 * lane + 2 * j;
                let codes = u32::from(half_at(i)) | (u32::from(half_at(i + 1)) << 16);
                let [a, b] = nonlinear4(codes);
                sum = dot4(b, yword(y, 4 + j), dot4(a, yword(y, j), sum));
            }
            let low = i32::from(packed_u4(&w.cast::<u8>(), 4, lane));
            let high = i32::from((half_at(1) >> (2 * lane)) & 3);
            let sc = (low | (high << 4)) - 32;
            mul_add(F16::from_bits(half_at(0)).to_f32() * yd(y), (sum * sc) as f32, acc)
        }
    }
}

#[cfg(test)]
#[test]
fn iq4_xs_lane_dots_at_halfword_alignment() {
    use crate::memory::Global;

    #[repr(C, align(4))]
    struct Offset(u16, IQ4_XS);
    let mut storage = Offset(0, IQ4_XS::default());
    let w = &mut storage.1;
    w.bytes[..2].copy_from_slice(&F16::from_f32(1.).to_bits().to_le_bytes());
    for (i, byte) in w.bytes[2..].iter_mut().enumerate() {
        *byte = (37 * i + 93) as u8;
    }
    let y = core::array::from_fn::<_, 8, _>(|g| Q8Block {
        d: F16::from_f32(1.),
        s: F16::from_f32(0.),
        codes: core::array::from_fn(|i| ((g + 3 * i) % 13) as i8 - 6),
    });
    let mut expected = [1.; IQ4_XS::LANES];
    let w = Global::new(w);
    unsafe {
        <IQ4_XS as Decode<f32>>::decode(&w, &Global::new(&()), |i, weight| {
            expected[i / 32] += weight * f32::from(y[i / 32].codes[i % 32]);
        });
        for (lane, sum) in expected.into_iter().enumerate() {
            assert_eq!(IQ4_XS::accumulate(w, Global::new(y.as_ptr()), lane, 1.), sum);
        }
    }
}
