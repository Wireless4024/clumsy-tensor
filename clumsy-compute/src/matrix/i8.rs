//! Signed-byte MMA tiles for one 32-lane subgroup. A is stored by weight row, B by
//! activation row; both pack four K values per word. Pitches and tile-relative
//! word offsets are measured in `u32` words and must fit in `u32`.
use crate::memory::Memory;

/// One lane's view of a 16 × N output tile. All lanes load and multiply
/// convergently; `cell` maps a lane-local accumulator back to (row, column).
pub(crate) struct I8Tile<const N: u32> {
    lane: u32,
}
impl<const N: u32> I8Tile<N> {
    pub(crate) const ROWS: u32 = 16;
    pub(crate) const COLS: u32 = N;
    pub(crate) const K: u32 = 32;
    pub(crate) const K_WORDS: u32 = Self::K / 4;
    pub(crate) const CELLS: u32 = Self::ROWS * Self::COLS / 32;

    #[inline(always)]
    pub(crate) fn for_lane(lane: u32) -> Self {
        Self { lane }
    }
}

#[cfg(clumsy_hip)]
pub(crate) const WORDS: u8 = clumsy_gpu_intrinsics::amdgpu::I8_WMMA_WORDS;

pub(crate) const IMPLEMENTATION: crate::image::I8Mmq = {
    #[cfg(clumsy_hip)]
    {
        match WORDS {
            0 => crate::image::I8Mmq::None,
            2 => crate::image::I8Mmq::Hip2Words,
            4 => crate::image::I8Mmq::Hip4Words,
            _ => panic!("unsupported integer WMMA operand ABI"),
        }
    }
    #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
    {
        crate::image::I8Mmq::Cuda
    }
    #[cfg(not(any(clumsy_hip, all(clumsy_cuda, target_feature = "sm_80"))))]
    {
        crate::image::I8Mmq::None
    }
};

// Native fragments hold instruction registers; software fragments hold packed rows.
#[cfg(not(clumsy_hip))]
mod m16n8 {
    use super::{
        I8Tile,
        Memory,
    };
    #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
    pub type A = [u32; 4];
    #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
    pub type B = [u32; 2];
    #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
    pub type A = [[u32; 8]; 2];
    #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
    pub type B = [[u32; 8]; 2];

    // Keep packed shader dots on the matrix tile: adjacent cells reuse the
    // same words. The streaming vector product is faster with its own dot.
    #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
    #[inline(always)]
    fn dot4(a: u32, b: u32, c: i32) -> i32 {
        #[cfg(clumsy_spirv)]
        if crate::spirv::native(crate::spirv::Native::Dot4) {
            return crate::spirv::dot4(a, b, c);
        }
        crate::encoding::ggml::vecdot::dot4(a, b, c)
    }

    impl I8Tile<8> {
        #[inline(always)]
        pub(crate) fn cell(&self, i: u32) -> (u32, u32) {
            (self.lane / 4 + 8 * (i / 2), 2 * (self.lane % 4) + i % 2)
        }
        /// One 16-value group. A supplies packed words by (row, word); a row of
        /// signed-byte ones produces the column sums in the same accumulator layout.
        #[inline(always)]
        pub(crate) unsafe fn product16<const Q: u32>(
            &self,
            a: impl Fn(u32, u32) -> u32,
            x: impl Memory<u32>,
        ) -> [i32; Self::CELLS as usize] {
            let b = |t: u32, k: u32| unsafe { x.get((t * Q + k) as usize) };
            #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
            {
                let (r, k) = (self.lane / 4, self.lane % 4);
                unsafe {
                    clumsy_gpu_intrinsics::nvvm::mma_m16n8k16_row_col_s8(a(r, k), a(r + 8, k), b(r, k), 0, 0, 0, 0)
                }
                .map(|v| v as i32)
            }
            #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
            core::array::from_fn(|i| {
                let (r, t) = self.cell(i as u32);
                (0..4).fold(0, |c, k| dot4(a(r, k), b(t, k), c))
            })
        }
        /// Load A once for reuse across adjacent B tiles. Native A rows are 16-byte-aligned shared memory.
        #[inline(always)]
        pub(crate) unsafe fn load_a<const P: u32>(&self, w: impl Memory<u32>) -> A {
            let lane = self.lane;
            #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
            return unsafe {
                clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_b16(
                    w.as_ptr().add(((lane % 16) * P + 4 * (lane / 16)) as usize).cast(),
                )
            };
            #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
            core::array::from_fn(|r| {
                core::array::from_fn(|k| unsafe { w.get(((lane / 4 + 8 * r as u32) * P + k as u32) as usize) })
            })
        }
        #[inline(always)]
        pub(crate) unsafe fn load_b<const P: u32>(&self, x: impl Memory<u32>) -> B {
            let lane = self.lane;
            #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
            return core::array::from_fn(|h| unsafe { x.get(((lane / 4) * P + lane % 4 + 4 * h as u32) as usize) });
            #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
            core::array::from_fn(|t| {
                core::array::from_fn(|k| unsafe { x.get(((2 * (lane % 4) + t as u32) * P + k as u32) as usize) })
            })
        }
        #[inline(always)]
        pub(crate) unsafe fn dot(a: A, b: B) -> [i32; Self::CELLS as usize] {
            #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
            return unsafe {
                clumsy_gpu_intrinsics::nvvm::mma_m16n8k32_row_col_s8(a[0], a[1], a[2], a[3], b[0], b[1], 0, 0, 0, 0)
            }
            .map(|v| v as i32);
            #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
            core::array::from_fn(|i| (0..8).fold(0, |s, k| dot4(a[i / 2][k], b[i % 2][k], s)))
        }
        /// Multiply one 16-value half of a K32 fragment pair. Both halves can
        /// share the aligned matrix load even when their weight scales differ.
        #[inline(always)]
        pub(crate) unsafe fn dot_half(a: A, b: B, h: usize) -> [i32; Self::CELLS as usize] {
            #[cfg(all(clumsy_cuda, target_feature = "sm_80"))]
            return unsafe {
                clumsy_gpu_intrinsics::nvvm::mma_m16n8k16_row_col_s8(a[2 * h], a[2 * h + 1], b[h], 0, 0, 0, 0)
            }
            .map(|v| v as i32);
            #[cfg(not(all(clumsy_cuda, target_feature = "sm_80")))]
            core::array::from_fn(|i| (4 * h..4 * h + 4).fold(0, |s, k| dot4(a[i / 2][k], b[i % 2][k], s)))
        }
    }
}

#[cfg(clumsy_hip)]
impl I8Tile<16> {
    #[inline(always)]
    pub(crate) fn cell(&self, i: u32) -> (u32, u32) {
        let l = self.lane;
        if WORDS == 4 {
            return (2 * i + l / 16, l % 16);
        } else if WORDS == 2 {
            return (8 * (l / 16) + i, l % 16);
        }
        (l / 4 + 8 * (i % 4 / 2), 8 * (i / 4) + 2 * (l % 4) + i % 2)
    }

    #[inline(always)]
    pub(crate) unsafe fn product<const A_PITCH: u32, const B_PITCH: u32>(
        &self,
        weights: impl Memory<u32>,
        activations: impl Memory<u32>,
    ) -> [i32; Self::CELLS as usize] {
        unsafe { self.product_words::<B_PITCH, 8>(|r, k| weights.get((r * A_PITCH + k) as usize), activations) }
    }
    #[inline(always)]
    pub(crate) unsafe fn product16<const Q: u32>(
        &self,
        a: impl Fn(u32, u32) -> u32,
        x: impl Memory<u32>,
    ) -> [i32; Self::CELLS as usize] {
        unsafe { self.product_words::<Q, 4>(a, x) }
    }
    #[inline(always)]
    unsafe fn product_words<const B_PITCH: u32, const K_WORDS: u32>(
        &self,
        a: impl Fn(u32, u32) -> u32,
        activations: impl Memory<u32>,
    ) -> [i32; Self::CELLS as usize] {
        let b = #[inline(always)]
        |col: u32, word: u32| unsafe { activations.get((col * B_PITCH + word) as usize) };
        use clumsy_gpu_intrinsics::amdgpu as amd;
        let r = self.lane % 16;
        let mut c = [0; 8];
        if WORDS == 4 {
            for step in 0..K_WORDS / 4 {
                let k = step * 4;
                c = unsafe {
                    amd::wmma_i32_16x16x16_iu8_gfx11::<1, 1, 1>(
                        core::array::from_fn(|i| a(r, k + i as u32)),
                        core::array::from_fn(|i| b(r, k + i as u32)),
                        c,
                    )
                };
            }
            return c.map(|v| v as i32);
        } else if WORDS == 2 {
            let k = (K_WORDS / 2) * (self.lane / 16);
            let step = #[inline(always)]
            |k, c| unsafe {
                amd::wmma_i32_16x16x16_iu8::<1, 1, 1>([a(r, k), a(r, k + 1)], [b(r, k), b(r, k + 1)], c)
            };
            // Fixed offsets keep the two gfx12 WMMA steps out of an indexed loop.
            let c = step(k, c);
            if K_WORDS == 4 {
                return c.map(|v| v as i32);
            }
            return step(k + 2, c).map(|v| v as i32);
        }
        core::array::from_fn(|i| {
            let (r, t) = self.cell(i as u32);
            (0..K_WORDS).fold(0, |c, k| crate::encoding::ggml::vecdot::dot4(a(r, k), b(t, k), c))
        })
    }
}
