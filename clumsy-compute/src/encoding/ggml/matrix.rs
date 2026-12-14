//! Weight-side staging and scale arithmetic for native integer matrix tiles.
//! See the GGML b12556 `mmq-load-tiles.cuh` / `mmq-vec-dot.cuh` attribution.
use super::Q4_K;
use crate::{
    F16,
    memory::{
        Memory,
        Writable,
    },
};

#[inline(always)]
pub(crate) unsafe fn load_pair(row: impl Memory<u16>, i: usize) -> u32 {
    unsafe { u32::from(row.get(i)) | u32::from(row.get(i + 1)) << 16 }
}

impl super::IQ4_XS {
    /// Expand four low and four high nibbles from one halfword-aligned block.
    #[inline(always)]
    pub(crate) unsafe fn matrix_codes(block: impl Memory<u16>, lane: u32) -> [u32; 2] {
        let word = unsafe { load_pair(block, 4 + 2 * lane as usize) };
        super::vecdot::nonlinear4(word)
    }

    /// Read the scale and high bits at the tile's guaranteed halfword alignment;
    /// only the packed low nibbles need byte addressing.
    #[inline(always)]
    pub(crate) unsafe fn matrix_scale(block: impl Memory<u16>, group: u32) -> f32 {
        let d = F16::from_bits(u16::from_le(unsafe { block.get(0) })).to_f32();
        let high = (u16::from_le(unsafe { block.get(1) }) >> (2 * group)) & 3;
        let low = unsafe { super::packed_u4(&block.cast(), 4, group as usize) };
        let scale = i32::from(low) | (i32::from(high) << 4);
        d * (scale - 32) as f32
    }
}

#[inline(always)]
unsafe fn q4_word_at(row: impl Memory<u16>, i: usize, aligned: bool) -> u32 {
    if aligned {
        unsafe { row.cast::<u32>().get(i) }
    } else {
        unsafe { load_pair(row, i * 2) }
    }
}

impl Q4_K {
    #[inline(always)]
    pub(crate) fn code_lane(lane: u32) -> u32 {
        16 * (lane / 8) + lane % 8
    }

    /// Expand one packed word and, for Q5_K, its high bitplane into two groups.
    /// # Safety
    /// `row` addresses a complete halfword-aligned Q4_K or Q5_K block, `lane < 32`,
    /// and `dst` is writable at both `offset` and `offset + 8`. If `aligned`
    /// is true, `row` must be four-byte aligned.
    #[inline(always)]
    pub(crate) unsafe fn stage_lane<const HIGH: bool>(
        row: impl Memory<u16>,
        lane: u32,
        dst: impl Memory<u32, Access: Writable>,
        offset: u32,
        aligned: bool,
    ) {
        let packed = unsafe { q4_word_at(row, (if HIGH { 12 } else { 4 }) + lane as usize, aligned) };
        let codes = if HIGH {
            let hi = unsafe { q4_word_at(row, (4 + lane % 8) as usize, aligned) } >> (2 * (lane / 8));
            [0, 1].map(|s| super::Q5_K::codes(packed, hi, s))
        } else {
            [packed & 0x0f0f0f0f, (packed >> 4) & 0x0f0f0f0f]
        };
        unsafe {
            dst.set(offset as usize, codes[0]);
            dst.set((offset + 8) as usize, codes[1]);
        }
    }

    /// One lane expands four consecutive scale/min groups of a halfword-aligned block.
    /// `aligned` may only be true for a four-byte aligned block.
    #[inline(always)]
    pub(crate) unsafe fn matrix_meta4(block: impl Memory<u16>, half: u32, aligned: bool) -> (u32, [u32; 4]) {
        Self::unpack_meta4(half, |i| unsafe { q4_word_at(block, i, aligned) })
    }

    /// Expand four groups from the scale/min header. Only the upper half uses word three.
    #[inline(always)]
    pub(crate) fn unpack_meta4(half: u32, word: impl Fn(usize) -> u32) -> (u32, [u32; 4]) {
        let dm = word(0);
        let (s0, m0) = (word(1), word(2));
        let (s, mn) = if half == 0 {
            (s0 & 0x3f3f3f3f, m0 & 0x3f3f3f3f)
        } else {
            let hi = word(3);
            (
                (hi & 0x0f0f0f0f) | ((s0 >> 2) & 0x30303030),
                ((hi >> 4) & 0x0f0f0f0f) | ((m0 >> 2) & 0x30303030),
            )
        };
        (
            dm,
            core::array::from_fn(|l| {
                super::tile_codes::affine_factors((s >> (8 * l)) & 255, 8 * ((mn >> (8 * l)) & 255))
            }),
        )
    }
}

impl super::Q6_K {
    /// The 210-byte stride preserves halfword alignment, not word alignment.
    #[inline(always)]
    pub(crate) unsafe fn matrix_high(row: impl Memory<u16>, lane: u32) -> u32 {
        unsafe { load_pair(row, (64 + 16 * (lane / 16) + 2 * (lane % 8)) as usize) }
    }

    #[inline(always)]
    pub(crate) unsafe fn matrix_codes(row: impl Memory<u16>, lane: u32, hi: u32) -> [u32; 2] {
        let lo = unsafe { load_pair(row, 2 * lane as usize) };
        [0, 1].map(|side| Self::codes(lo, hi >> (2 * (lane % 16 / 8)), side))
    }
}
