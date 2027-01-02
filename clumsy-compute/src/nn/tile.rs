//! The pieces a tiled matrix product is assembled from.
//!
//! A worker owns the loop: it stages a K panel of both operands into shared
//! memory, steps every work-item's accumulator over it and stores the result
//! once. A [`Stage`] supplies inputs; [`Registers`] composes arithmetic
//! atoms into the [`Tile`] each unit computes. [`Reduction`] combines the
//! panels; [`Epilogue`] sees the whole result before the store.
#[cfg(clumsy_host)]
use crate::BigDecimal;
use crate::{
    FloatConstants,
    FusedMulAdd,
    memory::{
        AsyncCopyTarget,
        Global,
        Memory,
        MemoryInfo,
        MemoryValue,
        ReadWrite,
    },
    workgroup::Workgroup,
};
use core::marker::PhantomData;

#[cfg(any(
    clumsy_host,
    clumsy_spirv,
    clumsy_cuda_cap = "mma_m16n8k16_bf16_f32",
    clumsy_cuda_cap = "mma_m16n8k16_f16_f32",
    clumsy_gfx12_wave32_wmma
))]
pub mod mma;

#[cfg(not(clumsy_spirv))]
pub mod projection;

/// Physical order within one shared panel, chosen by its consumer. Map
/// the complete logical element offset, then add the panel's slot base.
#[derive(Clone, Copy)]
pub enum PanelLayout {
    Rows,
    /// Spread the eight 16-byte rows read by a 16-bit matrix load over
    /// distinct bank groups, without breaking a producer's copy packet.
    Xor8,
    /// FP8 A: the same bank groups as `Xor8`, but 16 elements per packet.
    Xor16,
    /// Adjacent rows interleaved as the pairs consumed by wave32 WMMA.
    RowPairs,
    /// FP8 B: a contiguous K16 packet per column, in groups of 16 rows.
    Columns16,
    /// 16-bit BT: two K8 packets per column, bank-swizzled as a K16 row.
    Columns16Xor8,
    /// TF32 BT: four K4 packets per column, bank-swizzled as a K16 row.
    Columns16Xor4,
    /// Transposed FP8 B: keep the four K16 packets in one swizzled K64 row.
    /// Adjacent copies then use both halves of each 32-byte global sector.
    Columns64,
}

impl PanelLayout {
    #[inline(always)]
    fn columns(self) -> bool {
        matches!(
            self,
            Self::Columns16 | Self::Columns16Xor4 | Self::Columns16Xor8 | Self::Columns64
        )
    }

    /// Number of rows that must be staged together.
    pub const fn row_group(self) -> usize {
        match self {
            Self::Rows | Self::Xor8 | Self::Xor16 => 1,
            Self::RowPairs => 2,
            Self::Columns16 | Self::Columns16Xor4 | Self::Columns16Xor8 => 16,
            Self::Columns64 => 64,
        }
    }

    #[inline(always)]
    pub fn index<const PITCH: usize>(self, at: usize) -> usize {
        use crate::layout::{
            Mapping,
            XorSwizzle,
        };
        match self {
            Self::Rows => at,
            Self::Columns16Xor4 | Self::Columns16Xor8 => {
                let (row, col) = (at / PITCH, at % PITCH);
                let at = (row / 16 * PITCH + col) * 16 + row % 16;
                if matches!(self, Self::Columns16Xor4) {
                    XorSwizzle::<2, 2, 3>.map(at)
                } else {
                    XorSwizzle::<1, 3, 3>.map(at)
                }
            }
            Self::Columns64 => {
                let (row, col) = (at / PITCH, at % PITCH);
                XorSwizzle::<2, 4, 3>.map((row / 64 * PITCH + col) * 64 + row % 64)
            }
            Self::RowPairs | Self::Columns16 => {
                let (row, col) = (at / PITCH, at % PITCH);
                // Whole-group steps change only the store displacement.
                let group = self.row_group();
                at - (row % group) * (PITCH - 1) + col * (group - 1)
            }
            // XOR packet bits *within* the row, so even the last row fits.
            Self::Xor8 => match PITCH {
                16 => XorSwizzle::<1, 3, 3>.map(at),
                32 => XorSwizzle::<2, 3, 3>.map(at),
                64 => XorSwizzle::<3, 3, 3>.map(at),
                128 => XorSwizzle::<3, 3, 4>.map(at),
                256 => XorSwizzle::<3, 3, 5>.map(at),
                _ => at,
            },
            Self::Xor16 => match PITCH {
                32 => XorSwizzle::<1, 4, 3>.map(at),
                64 => XorSwizzle::<2, 4, 3>.map(at),
                _ => at,
            },
        }
    }
}

/// Loads a logical element into shared memory. Only the stage knows how
/// many values a stored word contains or where its scale lives.
///
/// # Safety
/// Across all participants `fill` must initialize each staged cell exactly
/// once, including padding. The worker reads the whole panel after waiting.
/// Every participant must invoke `next` exactly once to initialize the other panel.
pub unsafe trait Stage: Copy {
    type Source: MemoryValue;
    type Staged: MemoryValue;
    /// Staged for a cell outside the operand. It must contribute nothing to
    /// any product it reaches.
    const PAD: Self::Staged;
    /// As a packed right operand, accept an odd width and let the worker
    /// gather an incomplete K panel separately from the packet loop.
    const MASK_EDGES: bool = false;
    /// `origin + offset` counts logical elements, not packed words. The host
    /// can supply the entire index in `origin` even within one panel.
    /// # Safety
    /// The storage and any side inputs for logical element `origin + offset`
    /// must be readable in this stage's representation.
    unsafe fn load(self, source: impl Memory<Self::Source>, origin: usize, offset: u32) -> Self::Staged;

    /// Fill the participant's share of the workgroup panel in `src.layout` order.
    /// `next` can run between this panel's loads and stores to keep independent
    /// global reads in flight together. Even idle participants must call it.
    /// May issue asynchronous copies; the worker commits and waits before
    /// consuming the panel. Do not commit or wait inside the stage.
    /// # Safety
    /// Each index in `0..WIDTH` participates once. `src` is readable by
    /// this stage over its valid extent. Panel-relative offsets must fit
    /// `u32` on devices or with `PACKETS`, and `usize` otherwise.
    /// `dst` is a disjoint writable `ROWS`×`COLS` panel.
    /// `ROWS` must be a multiple of the layout's `row_group()`.
    /// `next` must not touch this panel's destination, commit or wait.
    /// With `PACKETS`, the source address (even for an empty extent),
    /// destination and panel row size must be 16-byte aligned. Normally
    /// the source pitch is also 16-byte aligned and `src.valid` covers
    /// the complete panel except for missing rows with `row_group() == 1`,
    /// missing columns with `Columns16Xor4` or `Columns16Xor8`, or whole
    /// packets missing with `Xor8` or `RowPairs`. [`Identity::words`]
    /// takes full rows in groups of four and a 4-byte aligned pitch. It
    /// copies pairs along N for `Xor8` or `RowPairs` (even valid width),
    /// or along K for `Columns16Xor8` (any number of valid columns).
    /// [`Identity::masked_words`] also allows a single final column.
    /// [`Identity::masked_bt`] takes `Columns16Xor8` with just 2-byte
    /// pitch alignment. Both masked stages still require whole K groups.
    /// Cells are 32-bit (`Xor8`, `Columns16Xor4`), 16-bit (`Rows`, `RowPairs`, `Xor8`, `Columns16Xor8`)
    /// or bytes (`Rows`, `Xor16`, `Columns16`, `Columns64`). The column
    /// stride is one, except that
    /// `Columns16` may reverse the two strides and `Columns16Xor4`, `Columns16Xor8` and
    /// `Columns64` require reversed strides (unit K stride).
    #[inline(always)]
    unsafe fn fill<const ROWS: usize, const COLS: usize, const WIDTH: usize, const PACKETS: bool>(
        self,
        index: u32,
        src: Panel<Self::Source>,
        dst: impl Memory<Self::Staged, Access = ReadWrite> + AsyncCopyTarget<Global<Self::Staged>>,
        next: impl Fn(),
    ) {
        unsafe { src.strided::<Self, ROWS, COLS, WIDTH>(index, self, dst, next) };
    }
}

/// Largest relative element offset in a strided rectangle, saturating at
/// `u64::MAX`. Only valid cells count; an empty panel needs no displacement.
#[cfg(clumsy_host)]
pub fn last_offset(rows: u32, cols: u32, strides: [u32; 2]) -> u64 {
    if rows == 0 || cols == 0 {
        return 0;
    }
    let row = u64::from(rows - 1) * u64::from(strides[0]);
    row.saturating_add(u64::from(cols - 1) * u64::from(strides[1]))
}

/// Logical source rectangle. `origin` includes the batch and panel offsets;
/// `valid` excludes padding on the bottom and right.
#[derive(Clone, Copy)]
pub struct Panel<T> {
    pub source: Global<T>,
    pub origin: usize,
    pub strides: [u32; 2],
    pub valid: [u32; 2],
    /// Layout of the destination, not the global source.
    pub layout: PanelLayout,
}

impl<T: MemoryValue> Panel<T> {
    // Whole-packet steps preserve alignment. Keep the residue of the actual
    // batch and view offset, including for a zero-byte source transfer.
    #[inline(always)]
    fn anchor(&self, pack: usize) -> Global<T> {
        self.source.offset_elements(self.origin % pack)
    }

    #[inline(always)]
    fn can_pad_rows<const ROWS: usize, const COLS: usize, const WIDTH: usize>(&self, pack: usize) -> bool {
        // Interleaving needs whole groups. On HIP, predicating multiple
        // synchronous packets per lane also inflates the VGPR footprint.
        self.layout.row_group() == 1 && (!cfg!(clumsy_hip) || ROWS * COLS <= WIDTH * pack)
    }

    /// Whether this rectangle admits 16-byte identity copies, including
    /// zero-filled rows (columns for K-contiguous B). This says nothing
    /// about a packed stage's decoding.
    #[inline(always)]
    pub fn supports_packets<const ROWS: usize, const COLS: usize, const WIDTH: usize>(
        &self,
        dst: &impl MemoryInfo,
    ) -> bool {
        // Device launch plans check this up front. CPU dispatch can see
        // wider views, which require a pointer-width gather instead.
        #[cfg(clumsy_host)]
        if last_offset(self.valid[0], self.valid[1], self.strides) > u64::from(u32::MAX) {
            return false;
        }
        let [mut pitch, mut step] = self.strides;
        let bt = self.layout.columns() && pitch == 1;
        if bt {
            core::mem::swap(&mut pitch, &mut step);
        }
        let pack = 16 / size_of::<T>().max(1);
        !cfg!(clumsy_spirv)
            && size_of::<T>().is_power_of_two()
            && pack > 0
            && COLS.is_multiple_of(pack)
            && step == 1
            && (pitch as usize).is_multiple_of(pack)
            && match self.layout {
                PanelLayout::Rows | PanelLayout::Xor16 => true,
                PanelLayout::Columns16Xor4 => bt && pack == 4,
                PanelLayout::Xor8 => pack <= 8,
                PanelLayout::RowPairs => pack == 8,
                PanelLayout::Columns16Xor8 => bt && pack == 8,
                PanelLayout::Columns16 => pack == 16,
                PanelLayout::Columns64 => bt && pack == 16,
            }
            && (self.can_pad_rows::<ROWS, COLS, WIDTH>(pack) || self.valid[0] == ROWS as u32)
            && (bt || self.valid[1] == COLS as u32)
            && self.anchor(pack).is_aligned_by(16)
            && dst.is_aligned_by(16)
    }

    /// Synchronously gather through [`Stage::load`]. Each participant runs
    /// `next` once, possibly while its values are still in registers.
    /// # Safety
    /// As for [`Stage::fill`] without `PACKETS`. `next` may consume another
    /// completed, disjoint slot but must not rely on any of these stores.
    #[inline(always)]
    pub unsafe fn strided<S: Stage<Source = T>, const ROWS: usize, const COLS: usize, const WIDTH: usize>(
        self,
        index: u32,
        stage: S,
        dst: impl Memory<S::Staged, Access = ReadWrite>,
        mut next: impl FnMut(),
    ) {
        // A single four-value gather per lane can overlap the other panel
        // even on edge tiles. Keep values local: returning a 16-bit array by
        // value packs it into a word, waiting for A before issuing B.
        if const { cfg!(any(clumsy_cuda, clumsy_host)) && size_of::<S::Staged>() == 2 && ROWS * COLS == WIDTH * 4 } {
            unsafe { self.gather::<S, ROWS, COLS, WIDTH, 4, false>(index, stage, dst, next) };
            return;
        }
        // HIP waits for every masked load if each is followed by an LDS
        // store. Keep one packet in flight per lane, even at an edge. On CUDA
        // eight values from one panel spill; interleave the stores instead.
        const GROUP: usize = if cfg!(any(clumsy_host, clumsy_hip)) { 4 } else { 1 };
        let full = self.valid[0] as usize == ROWS && self.valid[1] as usize == COLS;
        if const { cfg!(any(clumsy_host, clumsy_hip)) && size_of::<T>() == 2 && ROWS * COLS == WIDTH * 8 } {
            if full {
                unsafe { self.gather::<S, ROWS, COLS, WIDTH, 8, true>(index, stage, dst, || {}) };
            } else {
                unsafe { self.gather::<S, ROWS, COLS, WIDTH, 8, false>(index, stage, dst, || {}) };
            }
        } else if ROWS * COLS == WIDTH * 4 && full {
            unsafe { self.gather::<S, ROWS, COLS, WIDTH, GROUP, true>(index, stage, dst, || {}) };
        } else {
            unsafe { self.gather::<S, ROWS, COLS, WIDTH, GROUP, false>(index, stage, dst, || {}) };
        }
        next();
    }

    #[inline(always)]
    unsafe fn gather<
        S: Stage<Source = T>,
        const ROWS: usize,
        const COLS: usize,
        const WIDTH: usize,
        const GROUP: usize,
        const FULL: bool,
    >(
        self,
        index: u32,
        stage: S,
        dst: impl Memory<S::Staged, Access = ReadWrite>,
        mut after_loads: impl FnMut(),
    ) {
        #[cfg_attr(clumsy_hip, rustc_unroll(never))]
        #[cfg_attr(clumsy_cuda, rustc_unroll(4))]
        for group in 0..(ROWS * COLS).div_ceil(WIDTH * GROUP) {
            let first = index + (group * WIDTH * GROUP) as u32;
            let mut values = [S::PAD; GROUP];
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for i in 0..GROUP {
                let at = first + (i * WIDTH) as u32;
                let (row, col) = (at / COLS as u32, at % COLS as u32);
                if FULL || (row < self.valid[0] && col < self.valid[1]) {
                    #[cfg(clumsy_host)]
                    let (origin, offset) = (
                        self.origin + row as usize * self.strides[0] as usize + col as usize * self.strides[1] as usize,
                        0,
                    );
                    #[cfg(not(clumsy_host))]
                    let (origin, offset) = {
                        // Reuse four lane offsets across the two halves of an eight-cell
                        // gather. One uniform displacement suffices when the halves
                        // are whole rows; a separate displacement per cell spills on HIP.
                        let shift = if GROUP == 8 && (4 * WIDTH).is_multiple_of(COLS) && i >= 4 {
                            (4 * WIDTH / COLS) as u32
                        } else {
                            0
                        };
                        let origin = self.origin + (shift * self.strides[0]) as usize;
                        let offset = (row - shift) * self.strides[0] + col * self.strides[1];
                        (origin, offset)
                    };
                    values[i] = unsafe { stage.load(self.source, origin, offset) };
                }
            }
            after_loads();
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for i in 0..GROUP {
                let at = first as usize + i * WIDTH;
                if (ROWS * COLS).is_multiple_of(WIDTH * GROUP) || at < ROWS * COLS {
                    unsafe { dst.set(self.layout.index::<COLS>(at), values[i]) };
                }
            }
        }
    }
}

/// One 4×4 byte transpose in flight. Separate the read from publication so
/// a synchronous producer can fetch the next packet before using this one.
#[cfg(not(clumsy_spirv))]
#[derive(Clone, Copy, Default)]
pub struct ColumnPacket<const COLS: usize>([u32; 4]);

#[cfg(not(clumsy_spirv))]
impl<const COLS: usize> ColumnPacket<COLS> {
    #[inline(always)]
    fn origin(packet: usize) -> (usize, usize) {
        (packet / (COLS / 4) * 4, packet % (COLS / 4) * 4)
    }

    /// Read neighboring words rather than gathering down columns.
    /// # Safety
    /// `packet` identifies a complete row-major 4×4 block in a `COLS`-wide
    /// panel. All four words must be readable and aligned, with byte offsets
    /// fitting u32 and `COLS` a positive multiple of four.
    #[inline(always)]
    pub unsafe fn load(base: impl Memory<u8>, pitch: u32, packet: usize) -> Self {
        let (row, col) = Self::origin(packet);
        Self(core::array::from_fn(|i| {
            let offset = (row + i) as u32 * pitch + col as u32;
            unsafe { base.offset_elements(offset as usize).load_aligned() }
        }))
    }

    /// Scatter the four transposed words into a [`PanelLayout::Columns16`] panel.
    /// # Safety
    /// `packet` must be the matching block index. Its four words must be
    /// aligned and exclusively writable in `dst`.
    #[inline(always)]
    pub unsafe fn store(self, dst: impl Memory<u8, Access = ReadWrite>, packet: usize) {
        let (row, col) = Self::origin(packet);
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for j in 0..4 {
            let target = PanelLayout::Columns16.index::<COLS>(row * COLS + col + j);
            let word = u32::from_ne_bytes(self.0.map(|r| r.to_ne_bytes()[j]));
            unsafe { dst.offset_elements(target).store_aligned(word) };
        }
    }
}

/// Stages the stored element unchanged.
/// `ALIGN` is the source pitch alignment in bytes for packed copies.
#[derive(Clone, Copy)]
pub struct Identity<T, const ALIGN: usize = 16, const MASKED: bool = false>(PhantomData<T>);

impl<T> Default for Identity<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T> Identity<T> {
    /// Stage pairs of 16-bit values when the pitch or tail rules out
    /// aligned 16-byte copies. Choose once for the entire contraction.
    pub const fn words() -> Identity<T, 4> {
        Identity(PhantomData)
    }

    /// Copy aligned words and zero the missing half of the final word.
    pub const fn masked_words() -> Identity<T, 4, true> {
        Identity(PhantomData)
    }

    /// Stage K-contiguous 16-bit columns without assuming word alignment.
    pub const fn masked_bt() -> Identity<T, 2, true> {
        Identity(PhantomData)
    }
}

#[cfg(any(clumsy_spirv, test))]
const SHADER_SIDE: usize = mma::Mma::<crate::BF16>::SHADER_SIDE;

// One 2×2 patch per invocation. Owning both halves of each workgroup word
// avoids atomic read-modify-writes, even when the source needs a gather.
// SAFETY: Stage::fill for a SHADER_SIDE square of halfword-aligned 16-bit
// values, word-aligned row-major destination and one invocation per patch.
#[cfg(any(clumsy_spirv, test))]
#[inline(always)]
unsafe fn copy_shader_patch<T: MemoryValue>(src: Panel<T>, dst: impl Memory<T, Access = ReadWrite>, index: u32) {
    const SIDE: u32 = SHADER_SIDE as u32;
    let (row, col) = (index / (SIDE / 2), index % (SIDE / 2));
    let [rs, cs] = src.strides;
    let base = src.source.offset_elements(src.origin);
    let (step, pitch) = if rs == 1 { (rs, cs) } else { (cs, rs) };
    let [top, bottom] = if src.valid == [SIDE, SIDE] && step == 1 && pitch.is_multiple_of(2) && base.is_aligned_by(4) {
        // Coordinates count pairs on both axes, so this offset counts words
        // for either orientation. Transpose a column-major patch in registers.
        let words = base.cast::<u32>();
        let at = row * rs + col * cs;
        let a = unsafe { words.get(at as usize) };
        let b = unsafe { words.get((at + pitch / 2) as usize) };
        if rs == 1 {
            [(a & 0xffff) | (b << 16), (a >> 16) | (b & 0xffff_0000)]
        } else {
            [a, b]
        }
    } else {
        let get = |r: u32, c: u32| {
            if r < src.valid[0] && c < src.valid[1] {
                unsafe { base.cast::<u16>().get((r * rs + c * cs) as usize) as u32 }
            } else {
                0
            }
        };
        let pair = |r| get(r, col * 2) | (get(r, col * 2 + 1) << 16);
        [pair(row * 2), pair(row * 2 + 1)]
    };
    let out = dst.cast::<u32>();
    let at = row * SIDE + col;
    unsafe {
        out.set(at as usize, top);
        out.set((at + SIDE / 2) as usize, bottom);
    }
}

// One pair of 16-bit rows. Four columns fill a single LDS packet;
// eight let the lane issue two 16-byte reads instead of four 8-byte
// reads with a wait in the middle.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn copy_row_pair<const COLS: usize, const N: usize, T: MemoryValue>(
    src: Panel<T>,
    dst: impl Memory<T, Access = ReadWrite>,
    at: usize,
) {
    let (row, col) = (at / 2 / COLS * 2, at / 2 % COLS);
    let [lo, hi] = if col < src.valid[1] as usize {
        let pitch = src.strides[0];
        let offset = row as u32 * pitch + col as u32;
        let input = src.source.offset_elements(src.origin + offset as usize);
        core::array::from_fn(|i| unsafe { input.offset_elements(i * pitch as usize).load_aligned::<[u16; N]>() })
    } else {
        [[0; N]; 2]
    };
    for block in 0..N / 4 {
        let i = block * 4;
        let values = [
            lo[i],
            hi[i],
            lo[i + 1],
            hi[i + 1],
            lo[i + 2],
            hi[i + 2],
            lo[i + 3],
            hi[i + 3],
        ];
        unsafe { dst.offset_elements(at + block * 8).store_aligned(values) };
    }
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn copy_row_words<const COLS: usize, const N: usize, const MASKED: bool, T: MemoryValue>(
    src: Panel<T>,
    dst: impl Memory<T, Access = ReadWrite>,
    at: usize,
) {
    // One pair of columns per lane. Issue all N row reads under one
    // predicate before interleaving adjacent rows for WMMA.
    let (row, col) = (at / N / COLS * N, at / N % COLS);
    let target = dst.offset_elements(src.layout.index::<COLS>(row * COLS + col));
    let words: [[u16; 2]; N] = if MASKED && col + 1 == src.valid[1] as usize {
        core::array::from_fn(|i| {
            let offset = (row + i) as u32 * src.strides[0] + col as u32;
            [
                unsafe { src.source.offset_elements(src.origin + offset as usize).load_aligned() },
                0,
            ]
        })
    } else if col < src.valid[1] as usize {
        core::array::from_fn(|i| {
            let offset = (row + i) as u32 * src.strides[0] + col as u32;
            unsafe { src.source.offset_elements(src.origin + offset as usize).load_aligned() }
        })
    } else {
        [[0; 2]; N]
    };
    for i in 0..N / 2 {
        let lo = words[i * 2];
        let hi = words[i * 2 + 1];
        unsafe {
            target
                .offset_elements(i * 2 * COLS)
                .store_aligned([lo[0], hi[0], lo[1], hi[1]])
        };
    }
}

// Adjacent lanes cover one K16 per column. Load all K8 packets before
// publishing any: copying a word at a time serializes reads behind stores.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn copy_bt<const COLS: usize, const N: usize, const ALIGN: usize, T: MemoryValue>(
    src: Panel<T>,
    dst: impl Memory<T, Access = ReadWrite>,
    index: usize,
) {
    let (col, k) = (index / 2, index % 2 * 8);
    let values: [u128; N] = if col < src.valid[1] as usize {
        let offset = col as u32 * src.strides[1] + k as u32;
        let input = src.source.offset_elements(src.origin + offset as usize);
        core::array::from_fn(|i| {
            let packet = input.offset_elements(i * 16);
            if ALIGN < 16 {
                unsafe { packet.load_unaligned() }
            } else {
                unsafe { packet.load_aligned() }
            }
        })
    } else {
        [0; N]
    };
    for (i, value) in values.into_iter().enumerate() {
        let at = src.layout.index::<COLS>((k + i * 16) * COLS + col);
        unsafe { dst.offset_elements(at).store_aligned(value) };
    }
}

// SAFETY: both partitions cover the panel once; whole packets are used
// only for aligned, contiguous rows. The sealed arithmetic scalars encode
// zero as all-zero bits (including decimal scale), so absent rows can use zfill.
unsafe impl<T: MemoryValue + crate::ArithmeticIdentity, const ALIGN: usize, const MASKED: bool> Stage
    for Identity<T, ALIGN, MASKED>
{
    type Source = T;
    type Staged = T;
    const PAD: T = T::ZERO;
    const MASK_EDGES: bool = MASKED;
    #[inline(always)]
    unsafe fn load(self, source: impl Memory<T>, origin: usize, offset: u32) -> T {
        // SAFETY: one stored element per logical element.
        unsafe { source.offset_elements(origin).get(offset as usize) }
    }

    #[inline(always)]
    unsafe fn fill<const ROWS: usize, const COLS: usize, const WIDTH: usize, const PACKETS: bool>(
        self,
        index: u32,
        src: Panel<T>,
        dst: impl Memory<T, Access = ReadWrite> + AsyncCopyTarget<Global<T>>,
        next: impl Fn(),
    ) {
        const {
            if PACKETS {
                assert!(matches!(size_of::<T>(), 1 | 2 | 4) && (COLS * size_of::<T>()).is_multiple_of(16));
                assert!(ALIGN == 16 || (size_of::<T>() == 2 && ROWS.is_multiple_of(4)));
            }
        }
        #[cfg(clumsy_spirv)]
        if size_of::<T>() == 2
            && align_of::<T>() == 2
            && ROWS == SHADER_SIDE
            && COLS == SHADER_SIDE
            && ROWS * COLS == WIDTH * 4
            && matches!(src.layout, PanelLayout::Rows)
            && dst.is_aligned_by(4)
        {
            unsafe { copy_shader_patch(src, dst, index) };
            next();
            return;
        }
        #[cfg(not(clumsy_spirv))]
        {
            let pitch = src.strides[0];
            let words = PACKETS && ALIGN < 16;
            let wide_pair = PACKETS
                && ROWS * COLS == WIDTH * 16
                && (ALIGN == 16 || ROWS.is_multiple_of(8))
                && matches!(src.layout, PanelLayout::RowPairs);
            let pack = if wide_pair {
                16
            } else if words && matches!(src.layout, PanelLayout::Xor8 | PanelLayout::Columns16Xor8) {
                2
            } else {
                16 / size_of::<T>().max(1)
            };
            if PACKETS || src.supports_packets::<ROWS, COLS, WIDTH>(&dst) {
                let base = src.source.offset_elements(src.origin);
                let count = ROWS * COLS / pack;
                // CUDA's swizzled packets use cp.async below. Synchronous
                // copies can hold the packet while the other operand issues.
                let swizzled =
                    cfg!(any(clumsy_host, clumsy_hip)) && ALIGN == 16 && matches!(src.layout, PanelLayout::Xor8);
                if PACKETS
                    && size_of::<T>() == 2
                    && count == WIDTH
                    && (swizzled || matches!(src.layout, PanelLayout::Rows))
                {
                    let at = index as usize * pack;
                    let values =
                        if at / COLS < src.valid[0] as usize && (!swizzled || at % COLS < src.valid[1] as usize) {
                            let offset = (at / COLS) as u32 * pitch + (at % COLS) as u32;
                            unsafe { base.offset_elements(offset as usize).load_aligned::<u128>() }
                        } else {
                            0
                        };
                    next();
                    unsafe { dst.offset_elements(src.layout.index::<COLS>(at)).store_aligned(values) };
                    return;
                }
                // CUDA must keep issuing asynchronous packets here: holding
                // both K halves across the pipeline spills the 64-column tiles.
                if !cfg!(clumsy_cuda)
                    && PACKETS
                    && (ROWS == 32 || words && ROWS == 16)
                    && WIDTH == 2 * COLS
                    && matches!(src.layout, PanelLayout::Columns16Xor8)
                {
                    // Keep exactly the live packets in registers, even for K16.
                    if ROWS == 32 {
                        unsafe { copy_bt::<COLS, 2, ALIGN, _>(src, dst, index as usize) };
                    } else {
                        unsafe { copy_bt::<COLS, 1, ALIGN, _>(src, dst, index as usize) };
                    }
                    next();
                    return;
                }
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for round in 0..count.div_ceil(WIDTH) {
                    let packet = index as usize + round * WIDTH;
                    if count.is_multiple_of(WIDTH) || packet < count {
                        let at = packet * pack;
                        if src.layout.columns() {
                            if pitch == 1 {
                                // BT: adjacent lanes cover the same column's whole K panel.
                                let (col, row) = (at / ROWS, at % ROWS);
                                let target = dst.offset_elements(src.layout.index::<COLS>(row * COLS + col));
                                // Packed FP8 requires full N. Otherwise a missing column
                                // is a whole set of absent packets, not a strided gather.
                                if (!PACKETS || size_of::<T>() != 1) && col >= src.valid[1] as usize {
                                    unsafe { src.anchor(pack).cp_async_zfill(&target, pack, 0) };
                                } else {
                                    let offset = col as u32 * src.strides[1] + row as u32;
                                    let input = base.offset_elements(offset as usize);
                                    if PACKETS && ALIGN == 2 {
                                        // A pair of halves needs only element alignment, unlike
                                        // a four-byte async copy. Both halves lie in this K panel.
                                        let pair = unsafe { input.load_aligned::<[u16; 2]>() };
                                        unsafe { target.store_aligned(pair) };
                                    } else {
                                        unsafe { input.cp_async(&target, pack) };
                                    }
                                }
                            } else {
                                unsafe {
                                    ColumnPacket::<COLS>::load(base.cast(), pitch, packet).store(dst.cast(), packet);
                                }
                            }
                        } else if words && matches!(src.layout, PanelLayout::RowPairs) {
                            // SAFETY: whole 4×2 or 8×2 blocks. Masked copies
                            // load a single half when the second column is absent.
                            if wide_pair {
                                unsafe { copy_row_words::<COLS, 8, MASKED, _>(src, dst, at) };
                            } else {
                                unsafe { copy_row_words::<COLS, 4, MASKED, _>(src, dst, at) };
                            }
                        } else if matches!(src.layout, PanelLayout::RowPairs) {
                            // SAFETY: complete row pairs, aligned to the copy
                            // width, with only whole packets missing on the right.
                            if wide_pair {
                                unsafe { copy_row_pair::<COLS, 8, _>(src, dst, at) };
                            } else {
                                unsafe { copy_row_pair::<COLS, 4, _>(src, dst, at) };
                            }
                        } else {
                            let (row, col) = (at / COLS, at % COLS);
                            if MASKED && words && col + 1 == src.valid[1] as usize {
                                continue;
                            }
                            let target = dst.offset_elements(src.layout.index::<COLS>(at));
                            let mask_rows = if PACKETS {
                                src.valid[0] != ROWS as u32
                            } else {
                                src.can_pad_rows::<ROWS, COLS, WIDTH>(pack)
                            };
                            if (!mask_rows || row < src.valid[0] as usize) && (!PACKETS || col < src.valid[1] as usize)
                            {
                                let input = base.offset_elements((row as u32 * pitch + col as u32) as usize);
                                unsafe { input.cp_async(&target, pack) };
                            } else {
                                // No source bytes are read; reuse the checked address.
                                unsafe { src.anchor(pack).cp_async_zfill(&target, pack, 0) };
                            }
                        }
                    }
                }
                // One lane per row owns the incomplete word. Otherwise each
                // warp stalls on a synchronous half load in every copy round.
                if MASKED && words && matches!(src.layout, PanelLayout::Xor8) && !src.valid[1].is_multiple_of(2) {
                    let col = src.valid[1] - 1;
                    for row in (index as usize..ROWS).step_by(WIDTH) {
                        let input = base.offset_elements((row as u32 * pitch + col) as usize);
                        let target = dst.offset_elements(src.layout.index::<COLS>(row * COLS + col as usize));
                        let last = unsafe { input.load_aligned::<u16>() };
                        unsafe { target.store_aligned([last, 0]) };
                    }
                }
                next();
                return;
            }
        }
        unsafe { src.strided::<Self, ROWS, COLS, WIDTH>(index, self, dst, next) };
    }
}

/// Cells to store in the atom's order. The accumulator itself need not be
/// indexable: only the result of the epilogue has to expose individual cells.
pub trait Fragment<T>: Copy {
    const CELLS: usize;
    fn get(&self, cell: usize) -> T;
}

impl<T: Copy, const N: usize> Fragment<T> for [T; N] {
    const CELLS: usize = N;
    #[inline(always)]
    fn get(&self, cell: usize) -> T {
        self[cell]
    }
}

impl<T: Copy, const ROWS: usize, const COLS: usize> Fragment<T> for [[T; COLS]; ROWS] {
    const CELLS: usize = ROWS * COLS;
    #[inline(always)]
    fn get(&self, cell: usize) -> T {
        self[cell / COLS][cell % COLS]
    }
}

impl<T: Copy, const R: usize, const C: usize, const N: usize> Fragment<T> for [[[T; N]; C]; R] {
    const CELLS: usize = R * C * N;
    #[inline(always)]
    fn get(&self, cell: usize) -> T {
        self[cell / (C * N)][cell / N % C][cell % N]
    }
}

/// The part of a workgroup tile computed together by `ITEMS` participants.
/// A register tile repeats an instruction; a cooperative shader tile can
/// instead consume the whole staged panel directly.
///
/// # Safety
/// `step` may only request coordinates inside the `M`×`K` and `K`×`N`
/// panels. Across `ITEMS` participants, `cell` must cover the `M`×`N` block
/// exactly once. The worker relies on both facts for unchecked memory access.
pub unsafe trait Tile {
    type A: MemoryValue;
    type B: MemoryValue;
    const A_LAYOUT: PanelLayout = PanelLayout::Rows;
    const B_LAYOUT: PanelLayout = PanelLayout::Rows;
    type Acc: Copy;
    /// Accumulated values in `cell` order, ready for the epilogue.
    type Cells: Copy;
    const ITEMS: usize;
    const M: usize;
    const N: usize;
    /// K terms one step consumes.
    const K: usize;
    /// Whether a full panel may duplicate the register step across K.
    const UNROLL_K: bool = true;
    fn zero() -> Self::Acc;
    /// Expose the completed accumulator, including an empty contraction.
    /// # Safety
    /// All participants must call together, before masking any output cells.
    /// `item` is the caller's index in `0..ITEMS`.
    unsafe fn distribute(item: u32, acc: Self::Acc) -> Self::Cells;
    /// Row and column, within the unit, of `cell` in work-item `item`'s fragment.
    fn cell(item: u32, cell: usize) -> (u32, u32);
    /// Accumulate `K` terms. Add the logical origins to offsets before
    /// applying either panel layout, not to the physical base pointers.
    /// # Safety
    /// All `ITEMS` participants execute the same step together, with their
    /// own index in `0..ITEMS` and the instruction's required lane layout.
    /// The `M`×`K` and `K`×`N` regions are initialized, readable workgroup
    /// memory in `A_LAYOUT` and `B_LAYOUT` order respectively, meeting the
    /// atom's alignment requirements.
    unsafe fn step<const A_PITCH: usize, const B_PITCH: usize>(
        item: u32,
        acc: &mut Self::Acc,
        a: impl Memory<Self::A>,
        b: impl Memory<Self::B>,
        a_origin: usize,
        b_origin: usize,
    );
}

/// One host dot product. Stage stored decimals, not the wider local value:
/// its i64 scale can introduce padding. Widen before multiplying so even
/// products outside the stored scale range can cancel in subsequent steps.
#[cfg(clumsy_host)]
pub struct Decimal<const N: usize, const A: usize>;

// SAFETY: the sole participant reads and writes the single cell at each origin.
#[cfg(clumsy_host)]
unsafe impl<const N: usize, const A: usize> Tile for Decimal<N, A> {
    type A = BigDecimal<N>;
    type B = BigDecimal<N>;
    type Acc = BigDecimal<A, i64>;
    type Cells = Self::Acc;
    const ITEMS: usize = 1;
    const M: usize = 1;
    const N: usize = 1;
    const K: usize = 1;

    fn zero() -> Self::Acc {
        BigDecimal::ZERO
    }
    unsafe fn distribute(_: u32, acc: Self::Acc) -> Self::Cells {
        acc
    }
    fn cell(_: u32, _: usize) -> (u32, u32) {
        (0, 0)
    }
    unsafe fn step<const A_PITCH: usize, const B_PITCH: usize>(
        _: u32,
        acc: &mut Self::Acc,
        a: impl Memory<Self::A>,
        b: impl Memory<Self::B>,
        a_origin: usize,
        b_origin: usize,
    ) {
        // Two raw coefficients plus room for growth at a common scale.
        const { assert!(A == 2 * N + 3) };
        let lhs = unsafe { a.get(a_origin) }.widen::<A>();
        let rhs = unsafe { b.get(b_origin) }.widen::<A>();
        *acc += lhs * rhs;
    }
}

#[cfg(clumsy_host)]
impl<const N: usize, const A: usize> Epilogue<BigDecimal<A, i64>> for Decimal<N, A> {
    type Output = [BigDecimal<N>; 1];
    fn apply(&self, acc: BigDecimal<A, i64>, _: Position) -> Self::Output {
        [acc.round_then_narrow().expect("decimal GEMM result out of range")]
    }
}

/// One register operation, distributed across `ITEMS` lanes. Load the row
/// and column fragments separately so a rectangular tile can reuse both.
///
/// # Safety
/// The loads must stay inside the atom's `M`×`K` and `K`×`N` rectangles.
/// `cell` must partition `M`×`N` exactly over all participants, in the same
/// order as each lane's `M * N / ITEMS` accumulator cells.
pub unsafe trait Atom {
    type A: MemoryValue;
    type B: MemoryValue;
    const A_LAYOUT: PanelLayout = PanelLayout::Rows;
    const B_LAYOUT: PanelLayout = PanelLayout::Rows;
    type Left: Copy;
    type Right: Copy;
    type Acc: Copy;
    const ITEMS: usize;
    const M: usize;
    const N: usize;
    const K: usize;
    /// Forwarded to [`Tile::UNROLL_K`] by [`Registers`].
    const UNROLL_K: bool = true;
    fn zero() -> Self::Acc;
    fn cell(item: u32, cell: usize) -> (u32, u32);
    /// # Safety
    /// At logical offset `origin` the A panel covers M initialized rows
    /// of K values in `A_LAYOUT` with pitch `PITCH`. All lanes participate
    /// as in `mac`, with `item < ITEMS` and the required shared alignment.
    unsafe fn left<const PITCH: usize>(item: u32, a: impl Memory<Self::A>, origin: usize) -> Self::Left;
    /// # Safety
    /// As `left`, with K initialized rows of N values in `B_LAYOUT` at
    /// logical element offset `origin` from the base of the B panel.
    unsafe fn right<const PITCH: usize>(item: u32, b: impl Memory<Self::B>, origin: usize) -> Self::Right;
    /// # Safety
    /// All participants execute together with the instruction's lane layout.
    unsafe fn mac(a: Self::Left, b: Self::Right, acc: &mut Self::Acc);
}

/// A rectangular register tile of `R`×`C` atoms. Accumulators stay in
/// atom order, including any lane-local arrays returned by matrix hardware.
pub struct Registers<Op, const R: usize, const C: usize>(PhantomData<Op>);

// SAFETY: repeats translate disjoint copies of the atom's cell partition;
// the last left/right loads end at the tile's last row/column.
unsafe impl<Op: Atom, const R: usize, const C: usize> Tile for Registers<Op, R, C> {
    type A = Op::A;
    type B = Op::B;
    const A_LAYOUT: PanelLayout = Op::A_LAYOUT;
    const B_LAYOUT: PanelLayout = Op::B_LAYOUT;
    type Acc = [[Op::Acc; C]; R];
    type Cells = Self::Acc;
    const ITEMS: usize = Op::ITEMS;
    const M: usize = R * Op::M;
    const N: usize = C * Op::N;
    const K: usize = Op::K;
    const UNROLL_K: bool = Op::UNROLL_K;
    #[inline(always)]
    fn zero() -> Self::Acc {
        [[Op::zero(); C]; R]
    }
    #[inline(always)]
    unsafe fn distribute(_: u32, acc: Self::Acc) -> Self::Cells {
        acc
    }
    #[inline(always)]
    fn cell(item: u32, cell: usize) -> (u32, u32) {
        let cells = Op::M * Op::N / Op::ITEMS;
        let atom = cell / cells;
        let (row, col) = Op::cell(item, cell % cells);
        (row + (atom / C * Op::M) as u32, col + (atom % C * Op::N) as u32)
    }
    #[inline(always)]
    unsafe fn step<const A_PITCH: usize, const B_PITCH: usize>(
        item: u32,
        acc: &mut Self::Acc,
        a: impl Memory<Self::A>,
        b: impl Memory<Self::B>,
        a_origin: usize,
        b_origin: usize,
    ) {
        let left: [_; R] =
            core::array::from_fn(|i| unsafe { Op::left::<A_PITCH>(item, a, a_origin + i * Op::M * A_PITCH) });
        let right: [_; C] = core::array::from_fn(|j| unsafe { Op::right::<B_PITCH>(item, b, b_origin + j * Op::N) });
        // Dynamic accumulator indices force the entire tile into private memory.
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for i in 0..R {
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for j in 0..C {
                unsafe { Op::mac(left[i], right[j], &mut acc[i][j]) };
            }
        }
    }
}

/// An M×N grid of lanes. Each lane reads one aligned packet of `PACK`
/// adjacent B values and accumulates the corresponding output columns.
/// Convert `Input` to `T` when loading register fragments, before reusing
/// them across the tile. Staging and packet alignment use the input type.
pub struct Fma<T, const M: usize, const N: usize, const PACK: usize, Input = T>(PhantomData<(T, Input)>);

// SAFETY: lane i owns packet i, with K offset zero on both sides. Every
// B row starts at a packet boundary, as required by `right`.
unsafe impl<T, const M: usize, const N: usize, const PACK: usize, Input> Atom for Fma<T, M, N, PACK, Input>
where
    T: MemoryValue + FloatConstants + FusedMulAdd,
    Input: MemoryValue + Into<T>,
{
    type A = Input;
    type B = Input;
    type Left = T;
    type Right = [T; PACK];
    type Acc = [T; PACK];
    const ITEMS: usize = M * N;
    const M: usize = M;
    const N: usize = N * PACK;
    const K: usize = 1;
    // Replicating conversions across a full panel blows out the register
    // budget on large tiles. Keep sub-word accumulators rolled too: CUDA
    // otherwise emits both a full panel of packed FMAs and a tail loop.
    const UNROLL_K: bool = size_of::<Input>() == size_of::<T>() && size_of::<T>() >= size_of::<u32>();
    #[inline(always)]
    fn zero() -> Self::Acc {
        [T::ZERO; PACK]
    }
    #[inline(always)]
    fn cell(item: u32, cell: usize) -> (u32, u32) {
        (item / N as u32, (item as usize % N * PACK + cell) as u32)
    }
    #[inline(always)]
    unsafe fn left<const PITCH: usize>(item: u32, a: impl Memory<Input>, origin: usize) -> T {
        unsafe { a.offset_elements(origin).get(item as usize / N * PITCH).into() }
    }
    #[inline(always)]
    unsafe fn right<const PITCH: usize>(item: u32, b: impl Memory<Input>, origin: usize) -> Self::Right {
        let at = origin + item as usize % N * PACK;
        #[cfg(not(clumsy_spirv))]
        unsafe {
            b.offset_elements(at).load_aligned::<[Input; PACK]>().map(Into::into)
        }
        #[cfg(clumsy_spirv)]
        core::array::from_fn(|i| unsafe { b.get(at + i).into() })
    }
    #[inline(always)]
    unsafe fn mac(a: T, b: Self::Right, acc: &mut Self::Acc) {
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for i in 0..PACK {
            acc[i] = FusedMulAdd::mul_add(a, b[i], acc[i]);
        }
    }
}

/// Where a work-item's fragment sits: the output matrix and the matrix
/// coordinates of its unit's first cell. [`Tile::cell`] places each cell from
/// there; cells past the matrix edge hold values that are never stored.
#[derive(Clone, Copy)]
pub struct Position {
    pub batch: usize,
    pub row: u32,
    pub col: u32,
    /// Valid rows and columns from this origin, clipped to the unit. Either
    /// may be zero: never read a bias or scale for a padded cell.
    pub rows: u32,
    pub cols: u32,
    pub item: u32,
}

/// One unit's position in a reduction. The batch offsets count logical
/// elements from the two view origins, before applying matrix strides.
#[derive(Clone, Copy)]
pub struct PanelPosition {
    pub output: Position,
    pub batch_offsets: [usize; 2],
    /// First logical K term in this partial.
    pub k: usize,
    /// Last partial of this worker's partition, including a short final partial.
    pub last: bool,
}

/// How each staged panel contributes to the result. A matrix instruction's accumulator
/// need not be the running sum (for example, independently scaled groups).
/// # Safety
/// Every participant must invoke `dot` exactly once. Keep collective operations
/// convergent, including at the masked edges of the matrix.
pub unsafe trait Reduction<At: Tile, const PANEL_K: usize> {
    /// A deeper shared panel can hold multiple independent products. Each
    /// must occupy a whole number of tile steps and divide the panel evenly.
    const DOT_K: usize = PANEL_K;
    type State: Copy;
    fn zero() -> Self::State;
    /// # Safety
    /// `at` describes the current partial and unit. Any side inputs used by
    /// this reduction must be readable for real cells, not for padding.
    unsafe fn partial(&self, state: &mut Self::State, at: PanelPosition, dot: impl FnOnce(&mut At::Acc));
}

/// Carry the same accumulator across every K panel.
pub struct Accumulate;

// SAFETY: every participant advances its own accumulator once.
unsafe impl<At: Tile, const PANEL_K: usize> Reduction<At, PANEL_K> for Accumulate {
    type State = At::Acc;
    #[inline(always)]
    fn zero() -> Self::State {
        At::zero()
    }
    #[inline(always)]
    unsafe fn partial(&self, state: &mut Self::State, _: PanelPosition, dot: impl FnOnce(&mut At::Acc)) {
        dot(state);
    }
}

/// The step between the last accumulation and the only store. It receives the
/// work-item's whole fragment from the reduction, so an implementation may
/// treat cells one at a time or together, and may carry its own operands
/// (a bias, a scale, an operation) as fields.
pub trait Epilogue<Acc: Copy> {
    /// Stored cell for cell in the accumulator's order.
    type Output: Copy;

    /// Optional collective on the original distributed accumulators. Runs
    /// once per tile with every participant, before any store or edge mask.
    /// Use [`Workgroup::subgroup`] for lane exchange, not a global round trip.
    #[inline(always)]
    fn prepare<const WIDTH: usize>(&self, _group: &mut Workgroup<Acc, WIDTH>) {}

    fn apply(&self, acc: Acc, at: Position) -> Self::Output;
}

impl<Acc: Copy, Out: Copy, F: Fn(Acc, Position) -> Out> Epilogue<Acc> for F {
    type Output = Out;
    #[inline(always)]
    fn apply(&self, acc: Acc, at: Position) -> Out {
        self(acc, at)
    }
}

/// Stores the accumulator as it is.
#[derive(Clone, Copy, Default)]
pub struct Store;

impl<Acc: Copy> Epilogue<Acc> for Store {
    type Output = Acc;
    #[inline(always)]
    fn apply(&self, acc: Acc, _: Position) -> Acc {
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BF16;

    #[test]
    fn cooperative_patches_preserve_bits_and_zero_only_the_padding() {
        #[repr(align(4))]
        struct Aligned<const N: usize>([BF16; N]);
        let input = Aligned::<512>(core::array::from_fn(|i| BF16::from_bits(0x7f00 + i as u16)));
        for (origin, strides, valid) in [
            (2, [18, 1], [16, 16]),
            (0, [1, 20], [16, 16]),
            (1, [1, 16], [16, 16]),
            (0, [17, 1], [16, 16]),
            (2, [32, 2], [15, 13]),
        ] {
            let src = Panel {
                source: Global::from(&input.0),
                origin,
                strides,
                valid,
                layout: PanelLayout::Rows,
            };
            let guard = BF16::from_bits(0xffff);
            let mut out = Aligned([guard; 260]);
            for index in 0..mma::Mma::<BF16>::SHADER_ITEMS {
                let dst = Global::from(&mut out.0).offset_elements(2);
                // SAFETY: each lane owns a disjoint patch of the aligned 16×16
                // destination and the valid rectangle fits in the input.
                unsafe { copy_shader_patch(src, dst, index as u32) };
            }
            for (i, value) in out.0[2..258].iter().enumerate() {
                let (r, c) = (i as u32 / 16, i as u32 % 16);
                let expected = if r < valid[0] && c < valid[1] {
                    input.0[origin + (r * strides[0] + c * strides[1]) as usize].to_bits()
                } else {
                    0
                };
                assert_eq!(value.to_bits(), expected, "{origin} {strides:?} ({r}, {c})");
            }
            assert!(
                out.0[..2]
                    .iter()
                    .chain(&out.0[258..])
                    .all(|x| x.to_bits() == guard.to_bits())
            );
        }
    }

    #[test]
    fn widening_fma_keeps_bf16_range_and_f32_residuals() {
        type Wide = Registers<Fma<f32, 16, 2, 8, BF16>, 1, 1>;
        #[repr(align(16))]
        struct Rows([BF16; 32]);
        // The first product would overflow through F16, and rounding the
        // result to BF16 would erase the second term in every cell.
        let a = Rows(core::array::from_fn(|i| {
            BF16::from_f32(if i % 2 == 0 { (i / 2 + 1) as f32 * 65536.0 } else { 1.0 })
        }));
        let b = Rows(core::array::from_fn(|i| {
            BF16::from_f32(if i < 16 { (i + 1) as f32 / 65536.0 } else { 1.0 / 1024.0 })
        }));
        for item in 0..32 {
            let mut acc = Wide::zero();
            for k in 0..2 {
                // SAFETY: all lanes participate, with two complete 16-byte
                // packets in each B row and two initialized terms per A row.
                unsafe { Wide::step::<2, 16>(item, &mut acc, Global::from(&a.0), Global::from(&b.0), k, k * 16) };
            }
            for (i, value) in acc[0][0].into_iter().enumerate() {
                let (row, col) = Wide::cell(item, i);
                assert_eq!(row * 16 + col, item * 8 + i as u32);
                assert_eq!(value, ((row + 1) * (col + 1)) as f32 + 1.0 / 1024.0);
            }
        }
    }

    #[test]
    fn matrix_loads_spread_intact_packets_across_all_bank_groups() {
        fn check<const PITCH: usize>(layout: PanelLayout, pack: usize) {
            let map = |at| layout.index::<PITCH>(at);
            for col in (0..PITCH).step_by(pack) {
                for row in [0, 8] {
                    let mut banks = 0u32;
                    for r in row..row + 8 {
                        let at = r * PITCH + col;
                        let packet = map(at);
                        assert_eq!(packet / PITCH, r);
                        assert_eq!(packet % pack, 0);
                        banks |= 1 << (packet / pack % 8);
                        for i in 0..pack {
                            assert_eq!(map(at + i), packet + i);
                            assert_eq!(map(packet + i), at + i);
                        }
                    }
                    assert_eq!(banks, 0xff);
                }
            }
        }
        type Step = mma::Mma<BF16>;
        check::<16>(Step::A_LAYOUT, 8);
        check::<32>(Step::A_LAYOUT, 8);
        check::<32>(Step::B_LAYOUT, 8);
        check::<64>(Step::B_LAYOUT, 8);
        check::<128>(Step::B_LAYOUT, 8);
        check::<256>(Step::B_LAYOUT, 8);
        type Byte = mma::Mma<crate::F8E4M3FN>;
        check::<32>(Byte::A_LAYOUT, 16);
        check::<64>(Byte::A_LAYOUT, 16);
    }

    #[test]
    fn packed_bf16_pads_missing_rows_and_columns() {
        use PanelLayout::{
            Columns16Xor8,
            RowPairs,
            Rows,
            Xor8,
        };
        fn check<const N: usize>(layout: PanelLayout, pitch: u32, rows: u32, cols: u32) {
            #[repr(align(16))]
            struct Aligned<const LEN: usize>([BF16; LEN]);
            let input = Aligned::<{ 32 * 72 }>(core::array::from_fn(|i| BF16::from_bits(i as u16 + 1)));
            let bt = matches!(layout, Columns16Xor8);
            let src = Panel {
                source: Global::from(&input.0),
                origin: 8,
                strides: if bt { [1, pitch] } else { [pitch, 1] },
                valid: [rows, cols],
                layout,
            };
            let mut out = Aligned([BF16::from_bits(0xffff); 32 * 64]);
            for lane in 0..128 {
                let dst = Global::from(&mut out.0);
                let calls = core::cell::Cell::new(0);
                let next = || calls.set(calls.get() + 1);
                // SAFETY: full K32 and aligned origins. Only the masked
                // stage reads partial words. Each lane participates once.
                unsafe {
                    if pitch.is_multiple_of(8) && (bt || cols.is_multiple_of(8)) {
                        Identity::default().fill::<32, N, 128, true>(lane, src, dst, next);
                    } else if bt && !pitch.is_multiple_of(2) {
                        Identity::masked_bt().fill::<32, N, 128, true>(lane, src, dst, next);
                    } else if !bt && !cols.is_multiple_of(2) {
                        Identity::masked_words().fill::<32, N, 128, true>(lane, src, dst, next);
                    } else {
                        Identity::words().fill::<32, N, 128, true>(lane, src, dst, next);
                    }
                }
                assert_eq!(calls.get(), 1);
            }
            for row in 0..32 {
                for col in 0..N {
                    let at = layout.index::<N>(row * N + col);
                    let expected = if row < rows as usize && col < cols as usize {
                        (9 + row * src.strides[0] as usize + col * src.strides[1] as usize) as u16
                    } else {
                        0
                    };
                    assert_eq!(out.0[at].to_bits(), expected);
                }
            }
        }
        check::<32>(Rows, 48, 17, 32);
        check::<32>(Xor8, 48, 17, 32);
        check::<64>(Columns16Xor8, 40, 32, 55);
        check::<64>(Columns16Xor8, 34, 32, 55);
        check::<64>(Columns16Xor8, 33, 32, 55);
        check::<32>(Columns16Xor8, 33, 32, 31);
        for layout in [Xor8, RowPairs] {
            check::<32>(layout, 48, 32, 24);
            check::<32>(layout, 42, 32, 10);
            check::<32>(layout, 48, 32, 15);
            check::<64>(layout, 42, 32, 42);
            check::<64>(layout, 48, 32, 34);
            check::<64>(layout, 66, 32, 64);
            check::<64>(layout, 56, 32, 48);
            check::<64>(layout, 72, 32, 64);
        }
        check::<32>(RowPairs, 40, 32, 2);
        check::<32>(RowPairs, 34, 32, 32);
    }

    #[test]
    fn bf16_bt_copies_whole_k_packets_and_zero_fills_missing_columns() {
        type Step = mma::Mma<BF16, f32, true>;
        #[repr(align(16))]
        struct Aligned<const N: usize>([BF16; N]);
        let input = Aligned::<{ 19 * 72 }>(core::array::from_fn(|i| BF16::from_bits(i as u16 + 1)));
        let b = Panel {
            source: Global::from(&input.0),
            origin: 8,
            strides: [1, 72],
            valid: [64, 19],
            layout: Step::B_LAYOUT,
        };
        let mut out = Aligned([BF16::from_bits(0xffff); 64 * 32]);
        let packets = |src: Panel<BF16>| src.supports_packets::<64, 32, 128>(&Global::from(&out.0));
        assert!(packets(b));
        assert!(!packets(Panel { valid: [63, 19], ..b }));
        assert!(!packets(Panel { origin: 7, ..b }));
        assert!(!packets(Panel { strides: [72, 1], ..b }));
        for lane in 0..128 {
            // SAFETY: both arrays are aligned, with 19 readable K64 columns.
            unsafe { Identity::default().fill::<64, 32, 128, true>(lane, b, Global::from(&mut out.0), || {}) };
        }
        for n in 0..32 {
            for k in 0..64 {
                let at = PanelLayout::Xor8.index::<16>((k / 16 * 32 + n) * 16 + k % 16);
                assert_eq!(b.layout.index::<32>(k * 32 + n), at);
                assert_eq!(out.0[at].to_bits(), if n < 19 { (9 + n * 72 + k) as u16 } else { 0 });
            }
        }
    }

    #[test]
    fn fp8_bt_stages_whole_k64_rows_and_pads_only_a() {
        use crate::F8E4M3FN;
        type Step = mma::Mma<F8E4M3FN, f32, true>;
        #[repr(align(16))]
        struct Aligned<const N: usize>([F8E4M3FN; N]);
        let input = Aligned::<{ 64 * 80 }>(core::array::from_fn(|i| F8E4M3FN::from_bits((i + i / 80) as u8)));
        let a = Panel {
            source: Global::from(&input.0),
            origin: 16,
            strides: [80, 1],
            valid: [17, 64],
            layout: Step::A_LAYOUT,
        };
        let b = Panel {
            strides: [1, 80],
            valid: [64, 64],
            layout: Step::B_LAYOUT,
            ..a
        };
        let mut left = Aligned([F8E4M3FN::from_bits(0xff); 32 * 64]);
        let mut right = Aligned([F8E4M3FN::from_bits(0xff); 64 * 64]);
        let packets = |panel: Panel<F8E4M3FN>| panel.supports_packets::<64, 64, 128>(&Global::from(&right.0));
        assert!(packets(b));
        assert!(!packets(Panel { valid: [48, 64], ..b }));
        assert!(!packets(Panel { strides: [80, 1], ..b }));
        for lane in 0..128 {
            // SAFETY: disjoint aligned panels, complete K64 packets. Only A has missing rows.
            unsafe {
                Identity::default().fill::<32, 64, 128, true>(lane, a, Global::from(&mut left.0), || {});
                Identity::default().fill::<64, 64, 128, true>(lane, b, Global::from(&mut right.0), || {});
            }
        }
        for row in 0..64 {
            for k in 0..64 {
                let at = PanelLayout::Xor16.index::<64>(row * 64 + k);
                assert_eq!(b.layout.index::<64>(k * 64 + row), at);
                let byte = input.0[16 + row * 80 + k].to_bits();
                assert_eq!(right.0[at].to_bits(), byte);
                if row < 32 {
                    assert_eq!(left.0[at].to_bits(), if row < 17 { byte } else { 0 });
                }
            }
        }
    }

    #[test]
    fn fp8_bt_pads_columns_without_gathering_or_reading_past_k() {
        use crate::F8E5M2;
        #[repr(align(16))]
        struct Bytes<const N: usize>([F8E5M2; N]);
        let src = Bytes::<{ 19 * 48 }>(core::array::from_fn(|i| F8E5M2::from_bits((i * 13 + i / 48) as u8)));
        let mut dst = Bytes([F8E5M2::from_bits(0xff); 32 * 32]);
        let b = Panel {
            source: Global::from(&src.0),
            origin: 16,
            strides: [1, 48],
            valid: [32, 19],
            layout: PanelLayout::Columns16,
        };
        let packets = |panel: Panel<F8E5M2>| panel.supports_packets::<32, 32, 128>(&Global::from(&dst.0));
        assert!(packets(b));
        assert!(!packets(Panel { valid: [31, 19], ..b }));
        assert!(!packets(Panel { strides: [48, 1], ..b }));
        assert!(!packets(Panel { strides: [1, 47], ..b }));
        assert!(!packets(Panel { origin: 15, ..b }));
        for lane in 0..128 {
            // SAFETY: 19 readable columns of K32 and a disjoint full panel.
            unsafe { Identity::default().fill::<32, 32, 128, false>(lane, b, Global::from(&mut dst.0), || {}) };
        }
        for n in 0..32 {
            for k in 0..32 {
                let at = b.layout.index::<32>(k * 32 + n);
                assert_eq!(
                    dst.0[at].to_bits(),
                    if n < 19 { src.0[16 + n * 48 + k].to_bits() } else { 0 }
                );
            }
        }
    }

    #[test]
    fn fp8_columns_are_aligned_k16_packets_across_the_panel() {
        const PITCH: usize = 32;
        let layout = PanelLayout::Columns16;
        #[repr(align(4))]
        struct Bytes<const N: usize>([u8; N]);
        let src = Bytes::<{ 32 * 48 }>(core::array::from_fn(|i| (i * 13 + i / 48) as u8));
        let mut dst = Bytes([0; 32 * PITCH]);
        for packet in 0..32 * PITCH / 16 {
            // SAFETY: every block contains four whole, aligned words.
            // Skip the 16 bytes of padding at the end of each source row.
            unsafe {
                ColumnPacket::<PITCH>::load(Global::from(&src.0), 48, packet).store(Global::from(&mut dst.0), packet);
            }
        }
        for k in 0..32 {
            for col in 0..PITCH {
                let at = layout.index::<PITCH>(k * PITCH + col);
                assert_eq!((at / 16, at % 16), (k / 16 * PITCH + col, k % 16));
                assert_eq!(dst.0[at], src.0[k * 48 + col]);
            }
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn wide_host_panels_gather_beyond_the_packet_offset_limit() {
        // Model a sparse view without allocating 16 GiB of padding.
        #[derive(Clone, Copy)]
        struct Address;
        // SAFETY: every logical element is its index. The default fill
        // handles participation and padding without reading the backing.
        unsafe impl Stage for Address {
            type Source = f32;
            type Staged = u64;
            const PAD: u64 = 0;

            unsafe fn load(self, _: impl Memory<f32>, origin: usize, offset: u32) -> u64 {
                origin as u64 + u64::from(offset)
            }
        }

        #[repr(align(16))]
        struct Aligned<T>(T);
        let input = Aligned([0.0f32; 4]);
        let mut output = Aligned([0u64; 16]);
        let src = Panel {
            source: Global::from(&input.0),
            origin: 4,
            strides: [1 << 31, 1],
            valid: [3, 4],
            layout: PanelLayout::Rows,
        };
        let dst = Global::from(&mut output.0);
        assert!(Panel { valid: [2, 4], ..src }.supports_packets::<4, 4, 4>(&dst));
        assert!(!src.supports_packets::<4, 4, 4>(&dst));
        for lane in 0..4 {
            // SAFETY: all four lanes participate, with a disjoint 4×4 destination.
            unsafe { Address.fill::<4, 4, 4, false>(lane, src, dst, || {}) };
        }
        assert_eq!(output.0[11], (1 << 32) + 7);
        assert_eq!(output.0[12], Address::PAD);
    }

    #[test]
    fn packet_eligibility_tracks_the_view_and_the_valid_rectangle() {
        #[repr(align(16))]
        struct Aligned([BF16; 32 * 48]);
        let input = Aligned([BF16::ZERO; 32 * 48]);
        let mut output = Aligned([BF16::ZERO; 32 * 48]);
        let dst = Global::from(&mut output.0);
        let src = Panel {
            source: Global::from(&input.0),
            origin: 0,
            strides: [48, 1],
            valid: [17, 16],
            layout: PanelLayout::Xor8,
        };
        let packets = |panel: Panel<BF16>| panel.supports_packets::<32, 16, 128>(&dst);
        // Whole missing rows can be zero-filled, but a partial packet cannot.
        for origin in [0, 16, 32] {
            let panel = Panel { origin, ..src };
            assert!(packets(panel));
            assert!(!packets(Panel {
                origin: origin + 1,
                ..panel
            }));
            assert!(!packets(Panel {
                valid: [17, 15],
                ..panel
            }));
            assert!(!packets(Panel {
                strides: [47, 1],
                ..panel
            }));
            assert!(!packets(Panel {
                strides: [1, 32],
                ..panel
            }));
            assert!(!panel.supports_packets::<32, 16, 128>(&dst.offset_elements(1)));
        }
    }

    #[test]
    fn wave_pairs_match_for_packet_and_masked_staging() {
        check::<64>();
        check::<128>();

        fn check<const WIDTH: usize>() {
            #[repr(align(16))]
            struct Aligned<const N: usize>([BF16; N]);
            let input = Aligned::<{ 16 * 33 }>(core::array::from_fn(|i| BF16::from_bits(i as u16 + 1)));
            for (pitch, valid, origin) in [
                (32, [16, 32], 0),
                (33, [16, 32], 0),
                (32, [15, 32], 0),
                (33, [15, 31], 0),
                (32, [16, 32], 1),
                (33, [15, 31], 1),
            ] {
                let src = Panel {
                    source: Global::from(&input.0),
                    origin,
                    strides: [pitch, 1],
                    valid,
                    layout: PanelLayout::RowPairs,
                };
                let mut out = Aligned([BF16::from_bits(0xffff); 16 * 32]);
                for lane in 0..WIDTH as u32 {
                    let calls = core::cell::Cell::new(0);
                    // SAFETY: all WIDTH producers, disjoint panels with an even row count.
                    unsafe {
                        Identity::default().fill::<16, 32, WIDTH, false>(lane, src, Global::from(&mut out.0), || {
                            calls.set(calls.get() + 1);
                        });
                    }
                    // Half the lanes have no packet for WIDTH=128. They may still own B.
                    assert_eq!(calls.get(), 1);
                }
                for (i, value) in out.0.iter().enumerate() {
                    let (row, col) = (i / 64 * 2 + i % 2, i / 2 % 32);
                    let inside = row < valid[0] as usize && col < valid[1] as usize;
                    assert_eq!(
                        value.to_bits(),
                        if inside {
                            (origin + row * pitch as usize + col + 1) as u16
                        } else {
                            0
                        }
                    );
                }
            }
        }
    }
}
