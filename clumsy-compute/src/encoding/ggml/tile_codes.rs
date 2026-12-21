//! Expand serialized superblocks into packed integer MMA operands without
//! reconstructing or requantizing the weights.
use super::*;

#[inline(always)]
fn signed4(grid: u64, signs: u8, first: usize) -> u32 {
    let shift = first & 4;
    vecdot::sign4_nonzero((grid >> (8 * shift)) as u32, signs >> shift)
}

impl IQ2_XXS {
    #[inline(always)]
    pub(crate) unsafe fn tile_group(block: impl Memory<u16>, group: usize) -> ([[u32; 2]; 4], u32) {
        let s = &block.cast();
        let (scale, aux) = unsafe { Self::group_state(s, group) };
        let ids = unsafe { dword(s, 2 + 8 * group) }.to_le_bytes();
        let codes = core::array::from_fn(
            #[inline(always)]
            |pair| {
                let grid = IQ2XXS_GRID[ids[pair] as usize];
                let signs = vecdot::even_signs(aux >> (7 * pair));
                [signed4(grid, signs, 0), signed4(grid, signs, 4)]
            },
        );
        (codes, scale.to_bits())
    }
}
impl IQ2_XS {
    #[inline(always)]
    pub(crate) unsafe fn tile_group(s: impl Memory<u16>, group: usize) -> ([[u32; 2]; 2], u32) {
        let scale = unsafe { Self::group_state(&s.cast(), group) };
        let codes = core::array::from_fn(
            #[inline(always)]
            |pair| {
                let ix = u16::from_le(unsafe { s.get(1 + 2 * group + pair) });
                let grid = IQ2XS_GRID[(ix & 511) as usize];
                let signs = vecdot::even_signs(u32::from(ix >> 9));
                [signed4(grid, signs, 0), signed4(grid, signs, 4)]
            },
        );
        (codes, scale.to_bits())
    }
}
impl IQ2_S {
    #[inline(always)]
    pub(crate) unsafe fn tile_group(block: impl Memory<u16>, group: usize) -> ([[u32; 2]; 2], u32) {
        let (scale, high) = unsafe { Self::group_state(&block.cast(), group) };
        let ids = u16::from_le(unsafe { block.get(1 + group) }).to_le_bytes();
        let signs = u16::from_le(unsafe { block.get(17 + group) }).to_le_bytes();
        let codes = core::array::from_fn(
            #[inline(always)]
            |pair| {
                let ix = usize::from(ids[pair]) | (usize::from((high >> (2 * pair)) & 3) << 8);
                let grid = IQ2S_GRID[ix];
                [signed4(grid, signs[pair], 0), signed4(grid, signs[pair], 4)]
            },
        );
        (codes, scale.to_bits())
    }
}
impl IQ3_XXS {
    #[inline(always)]
    pub(crate) unsafe fn tile_group(block: impl Memory<u16>, group: usize) -> ([[u32; 2]; 4], u32) {
        let d = F16::from_bits(u16::from_le(unsafe { block.get(0) })).to_f32();
        let aux = unsafe { matrix::load_pair(block, 33 + 2 * group) };
        let scale = Self::group_scale(d, aux);
        let codes = core::array::from_fn(
            #[inline(always)]
            |pair| {
                let [lo, hi] = u16::from_le(unsafe { block.get(1 + 4 * group + pair) }).to_le_bytes();
                let signs = vecdot::even_signs(aux >> (7 * pair));
                [
                    vecdot::sign4_nonzero(IQ3XXS_GRID[lo as usize], signs),
                    vecdot::sign4_nonzero(IQ3XXS_GRID[hi as usize], signs >> 4),
                ]
            },
        );
        (codes, scale.to_bits())
    }
}
impl IQ3_S {
    #[inline(always)]
    pub(crate) unsafe fn tile_group(block: impl Memory<u16>, group: usize) -> ([[u32; 2]; 4], u32) {
        let (scale, high) = unsafe { Self::group_state(&block.cast(), group) };
        let signs = unsafe { matrix::load_pair(block, 37 + 2 * group) }.to_le_bytes();
        let codes = core::array::from_fn(
            #[inline(always)]
            |pair| {
                let [lo, hi] = u16::from_le(unsafe { block.get(1 + 4 * group + pair) }).to_le_bytes();
                let bits = high >> (2 * pair);
                let a = IQ3S_GRID[usize::from(lo) | (usize::from(bits & 1) << 8)];
                let b = IQ3S_GRID[usize::from(hi) | (usize::from((bits >> 1) & 1) << 8)];
                [
                    vecdot::sign4_nonzero(a, signs[pair]),
                    vecdot::sign4_nonzero(b, signs[pair] >> 4),
                ]
            },
        );
        (codes, scale.to_bits())
    }
}

#[inline(always)]
pub(super) fn affine_factors(scale: u32, minimum_eighths: u32) -> u32 {
    scale | (minimum_eighths << 16)
}

impl IQ1_S {
    #[inline(always)]
    pub(crate) unsafe fn tile_group(block: impl Memory<u16>, group: usize) -> ([[u32; 2]; 4], u32) {
        let s = &block.cast();
        let h = unsafe { word(s, 34 + 2 * group) };
        let ids = unsafe { dword(s, 2 + 4 * group) }.to_le_bytes();
        let codes = core::array::from_fn(
            #[inline(always)]
            |pair| {
                let ix = usize::from(ids[pair]) | (usize::from((h >> (3 * pair)) & 7) << 8);
                let grid = u64::from_le_bytes(IQ1S_GRID[ix].to_le_bytes().map(|q| q.wrapping_add(1)));
                [grid as u32, (grid >> 32) as u32]
            },
        );
        let scale = 2 * u32::from((h >> 12) & 7) + 1;
        (
            codes,
            affine_factors(scale, scale * if h & 0x8000 == 0 { 7 } else { 9 }),
        )
    }
}
impl IQ1_M {
    #[inline(always)]
    pub(crate) unsafe fn tile_meta(s: &impl Memory<u8>, group: usize) -> u32 {
        let (d, _) = unsafe { Self::group_state(s, group) };
        (d * 0.125).to_bits()
    }
    #[inline(always)]
    pub(crate) unsafe fn tile_word(s: &impl Memory<u8>, first: usize) -> u32 {
        let p = first / 8;
        let h = unsafe { packed_u4(s, 32, p) };
        let ix = usize::from(unsafe { byte(s, p) }) | (usize::from(h & 7) << 8);
        let grid = (IQ1S_GRID[ix] >> (8 * (first & 4))) as u32;
        // Delta may change every eight codes, inside one sixteen-value scale.
        let delta = if h & 8 == 0 { 1i8 } else { -1 };
        u32::from_le_bytes(grid.to_le_bytes().map(|q| (8 * q as i8 + delta) as u8))
    }
}
impl Q2_K {
    #[inline(always)]
    pub(crate) unsafe fn tile_planes<const ALIGNED: bool>(s: &impl Memory<u8>, word_index: usize) -> [u32; 4] {
        // The 84-byte block stride and 16-byte code offset preserve word alignment.
        let packed = if ALIGNED {
            u32::from_le(unsafe { s.cast::<u32>().get(4 + word_index) })
        } else {
            unsafe { dword(s, 16 + 4 * word_index) }
        };
        [0, 2, 4, 6].map(|shift| (packed >> shift) & 0x03030303)
    }
    #[inline(always)]
    pub(crate) unsafe fn tile_meta(s: &impl Memory<u8>, group: usize) -> u32 {
        let factors = u32::from(unsafe { byte(s, group) });
        affine_factors(factors & 15, 8 * (factors >> 4))
    }
}
