//! Weight-side staging for the 32-lane subgroup integer MMQ tile. The tile loop owns the
//! barriers; each format owns which lanes load its codes and group metadata.
use super::{
    super::activation::Scales,
    WEIGHT_PITCH,
};
use crate::{
    F16,
    encoding::{
        IQ1_M,
        IQ1_S,
        IQ2_S,
        IQ2_XS,
        IQ2_XXS,
        IQ3_S,
        IQ3_XXS,
        IQ4_XS,
        Q2_K,
        Q4_K,
        Q5_K,
        Q6_K,
        Q8_0,
        QuantizedBlock,
    },
    memory::{
        Memory,
        Writable,
    },
};

/// Interpretation of the weight and activation metadata for one independently scaled integer dot.
pub trait GroupScale: Copy {
    const ACTIVATION: Scales;
    fn unpack(word: u32) -> Self;
    /// # Safety
    /// For affine weights `base` points at the serialized F16 scale pair staged after the groups.
    #[inline(always)]
    unsafe fn weights(_base: impl Memory<u32>) -> impl Fn(u32) -> Self {
        Self::unpack
    }
    fn add(self, dot: i32, activation: Self, acc: f32) -> f32;
    #[inline(always)]
    fn needs_sum16(_s: u32) -> bool {
        false
    }
    /// # Safety
    /// `x` points at a complete 128-value activation panel; `s < 8` selects a 16-value subgroup.
    /// If `needs_sum16(s)`, `sum` is the signed integer sum of that subgroup.
    #[inline(always)]
    unsafe fn activation16(x: impl Memory<u32>, s: u32, _sum: i32) -> Self {
        Self::unpack(unsafe { x.get((s / 2) as usize) })
    }
}

impl GroupScale for f32 {
    const ACTIVATION: Scales = Scales::D4;
    #[inline(always)]
    fn unpack(word: u32) -> Self {
        Self::from_bits(word)
    }
    #[inline(always)]
    fn add(self, dot: i32, activation: Self, acc: f32) -> f32 {
        core::f32::math::mul_add(dot as f32 * self, activation, acc)
    }
}
impl GroupScale for [f32; 2] {
    const ACTIVATION: Scales = Scales::Ds4;
    #[inline(always)]
    unsafe fn weights(base: impl Memory<u32>) -> impl Fn(u32) -> Self {
        let [scale, min] = Self::unpack(unsafe { base.get(0) });
        // Subgroup products can exceed F16 even for valid finite block scales.
        move |word| {
            [
                scale * f32::from(word as u16),
                (-0.125 * min) * f32::from((word >> 16) as u16),
            ]
        }
    }
    #[inline(always)]
    fn unpack(word: u32) -> Self {
        [
            F16::from_bits(word as u16).to_f32(),
            F16::from_bits((word >> 16) as u16).to_f32(),
        ]
    }
    #[inline(always)]
    fn add(self, dot: i32, activation: Self, acc: f32) -> f32 {
        let acc = core::f32::math::mul_add(self[0] * activation[0], dot as f32, acc);
        core::f32::math::mul_add(self[1], activation[1], acc)
    }
}

/// Q2_K's activation pack has two scales per panel but only six stored sums.
#[derive(Clone, Copy)]
pub struct D2s6([f32; 2]);
impl GroupScale for D2s6 {
    const ACTIVATION: Scales = Scales::D2s6;
    #[inline(always)]
    unsafe fn weights(base: impl Memory<u32>) -> impl Fn(u32) -> Self {
        let decode = unsafe { <[f32; 2]>::weights(base) };
        move |word| Self(decode(word))
    }
    #[inline(always)]
    fn unpack(word: u32) -> Self {
        Self(<[f32; 2]>::unpack(word))
    }
    #[inline(always)]
    fn add(self, dot: i32, x: Self, acc: f32) -> f32 {
        self.0.add(dot, x.0, acc)
    }
    #[inline(always)]
    fn needs_sum16(s: u32) -> bool {
        s >= 6
    }
    #[inline(always)]
    unsafe fn activation16(x: impl Memory<u32>, s: u32, sum: i32) -> Self {
        let h = x.cast::<F16>();
        let d = unsafe { h.get((s / 4) as usize) }.to_f32();
        let sum = if Self::needs_sum16(s) {
            d * sum as f32
        } else {
            unsafe { h.get((2 + s) as usize) }.to_f32()
        };
        Self([d, sum])
    }
}

/// Serialized rows at the same K position. All row offsets are in halfwords.
#[derive(Clone, Copy)]
pub struct WeightTile<W> {
    pub(super) first: W,
    pub(super) stride: usize,
    pub(super) last: u32,
    pub(super) rows: u32,
    pub(super) groups: u32,
}
impl<W: Memory<u16>> WeightTile<W> {
    #[inline(always)]
    fn row(&self, r: u32) -> W {
        self.first.offset_elements(r.min(self.last) as usize * self.stride)
    }
}

/// Stage one tile of up to eight 32-value groups for reuse by integer MMA.
/// Each staged row has 64 code words followed by format-specific metadata and padding.
/// Affine formats use the first alignment word for their block scales.
/// No copy-group or synchronization operations belong to the format.
pub trait MmqWeight: QuantizedBlock {
    type Scale: GroupScale;
    const GROUP_VALUES: u32 = 32;
    const PITCH: u32 = pitch(Self::GROUP_VALUES);
    /// Whether this format stages the opposite half of a 64×32 tile during MMA.
    const LOOKAHEAD_64X32: bool = false;
    /// # Safety
    /// All 256 work items cooperate, with distinct `local_id`s. Source rows start on a
    /// complete block and have `groups` readable groups. `ALIGNED` guarantees a
    /// word-aligned source for formats whose block size preserves that alignment.
    /// `dst` is 16-byte aligned and writable for `rows * Self::PITCH` words.
    /// `prime` is `None` for whole-chunk staging; otherwise it marks the first
    /// chunk of this workgroup's K range, whose first codes have not been prefetched.
    unsafe fn stage<const ALIGNED: bool>(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        local_id: u32,
        prime: Option<bool>,
    );

    /// Load the next panel before MMA; invoke the returned store after MMA.
    /// # Safety
    /// Same participants and destination as `stage`. The source is inside the
    /// workgroup's K range and `panel` is the opposite half of the shared tile.
    #[inline(always)]
    unsafe fn prefetch(
        _src: WeightTile<impl Memory<u16>>,
        _dst: impl Memory<u32, Access: Writable>,
        _panel: u32,
        _tid: u32,
    ) -> impl FnOnce() {
        || {}
    }
}

pub(super) const fn pitch(group_values: u32) -> u32 {
    assert!(matches!(group_values, 16 | 32));
    64 + 256 / group_values + 4
}

impl MmqWeight for IQ1_M {
    type Scale = f32;
    const GROUP_VALUES: u32 = 16;
    #[inline(always)]
    unsafe fn stage<const ALIGNED: bool>(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        local_id: u32,
        _: Option<bool>,
    ) {
        let lane = local_id % 32;
        for r in (local_id / 32..src.rows).step_by(8) {
            let row = src.row(r).cast::<u8>();
            let stage_word = #[inline(always)]
            |word| {
                let q = unsafe { Self::tile_word(&row, (4 * word) as usize) };
                unsafe { dst.set((r * Self::PITCH + word) as usize, q) };
            };
            stage_word(lane);
            stage_word(32 + lane);
        }
        for i in (local_id..src.rows * 16).step_by(256) {
            let (r, g) = (i / 16, i % 16);
            let meta = unsafe { Self::tile_meta(&src.row(r).cast(), g as usize) };
            unsafe { dst.set((r * Self::PITCH + 64 + g) as usize, meta) };
        }
    }
}

impl MmqWeight for Q2_K {
    type Scale = D2s6;
    const GROUP_VALUES: u32 = 16;
    #[inline(always)]
    unsafe fn stage<const ALIGNED: bool>(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        local_id: u32,
        _: Option<bool>,
    ) {
        let lane = local_id % 16;
        for r in (local_id / 16..src.rows).step_by(16) {
            let block = src.row(r).cast::<u8>();
            let planes = unsafe { Self::tile_planes::<ALIGNED>(&block, lane as usize) };
            let meta = unsafe { Self::tile_meta(&block, lane as usize) };
            let row = dst.offset_elements((r * Self::PITCH) as usize);
            // Eight packed words span 128 weights. Their four planes are 32 weights apart.
            let first = 32 * (lane / 8) + lane % 8;
            #[rustc_unroll(full)]
            for plane in 0..4 {
                unsafe { row.set((first + 8 * plane) as usize, planes[plane as usize]) };
            }
            unsafe { row.set((64 + lane) as usize, meta) };
            if lane == 0 {
                let base = unsafe { src.row(r).offset_elements(40).cast::<[u16; 2]>().get(0) };
                unsafe {
                    row.set(
                        (Self::PITCH - 4) as usize,
                        u32::from(base[0]) | (u32::from(base[1]) << 16),
                    )
                };
            }
        }
    }
}

// Each lane expands a complete scale group; shared stores cover 16 weights apiece.
macro_rules! grouped_superblock {
    ($ty:ty, $values:literal, $scale:ty) => {
        impl MmqWeight for $ty {
            type Scale = $scale;
            const GROUP_VALUES: u32 = $values;
            #[inline(always)]
            unsafe fn stage<const ALIGNED: bool>(
                src: WeightTile<impl Memory<u16>>,
                dst: impl Memory<u32, Access: Writable>,
                local_id: u32,
                _: Option<bool>,
            ) {
                const GROUPS: u32 = 256 / $values;
                let group = local_id % GROUPS;
                // A lane-independent trip count lets the GPU overlap grid loads across rows.
                // Forcing this unroll on the host makes optimizing the CPU entries expensive.
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for j in 0..src.rows / $values {
                    let r = j * $values + local_id / GROUPS;
                    let (codes, scale) = unsafe { Self::tile_group(src.row(r), group as usize) };
                    let row = dst.offset_elements((r * Self::PITCH) as usize);
                    unsafe {
                        let quads = row.cast::<[[u32; 2]; 2]>();
                        #[rustc_unroll(full)]
                        for q in 0..$values / 16 {
                            quads.set(
                                group as usize * ($values / 16) + q,
                                [codes[2 * q], codes[2 * q + 1]],
                            );
                        }
                        row.set((64 + group) as usize, scale);
                        if matches!(Self::Scale::ACTIVATION, Scales::Ds4) && group == 0 {
                            let base = u32::from(src.row(r).get(0));
                            row.set((Self::PITCH - 4) as usize, base | (base << 16));
                        }
                    }
                }
            }
        }
    };
}
grouped_superblock!(IQ1_S, 32, [f32; 2]);
grouped_superblock!(IQ2_XXS, 32, f32);
grouped_superblock!(IQ2_XS, 16, f32);
grouped_superblock!(IQ2_S, 16, f32);
grouped_superblock!(IQ3_XXS, 32, f32);
grouped_superblock!(IQ3_S, 32, f32);

impl MmqWeight for IQ4_XS {
    type Scale = f32;
    #[inline(always)]
    unsafe fn stage<const ALIGNED: bool>(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        local_id: u32,
        _: Option<bool>,
    ) {
        let (subgroup, lane) = (local_id / 32, local_id % 32);
        let lane_dst = dst.offset_elements((subgroup * WEIGHT_PITCH + 8 * (lane / 4) + lane % 4) as usize);
        #[rustc_unroll(full)]
        for j in 0..src.rows / 8 {
            let pair = unsafe { Self::matrix_codes(src.row(j * 8 + subgroup), lane) };
            let pos = (j * 8 * WEIGHT_PITCH) as usize;
            unsafe {
                lane_dst.set(pos, pair[0]);
                lane_dst.set(pos + 4, pair[1]);
            }
        }
        for j in 0..src.rows / 32 {
            let r = j * 32 + local_id / 8;
            let g = lane % 8;
            let scale = unsafe { Self::matrix_scale(src.row(r), g) };
            unsafe { dst.set((r * WEIGHT_PITCH + 64 + g) as usize, scale.to_bits()) };
        }
    }
}

impl MmqWeight for Q8_0 {
    type Scale = f32;
    #[cfg(clumsy_hip)]
    const LOOKAHEAD_64X32: bool = super::I8_WMMA_WORDS == 2;
    #[inline(always)]
    unsafe fn stage<const ALIGNED: bool>(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        local_id: u32,
        prime: Option<bool>,
    ) {
        if let Some(first) = prime {
            if first {
                unsafe { Self::prefetch(src, dst, 0, local_id)() };
            }
            unsafe { stage_q8_scales(&src, dst, local_id) };
            return;
        }
        let (subgroup, lane) = (local_id / 32, local_id % 32);
        #[rustc_unroll(full)]
        for j in 0..src.rows / 8 {
            let r = j * 8 + subgroup;
            let row = src.row(r);
            #[rustc_unroll(full)]
            for h in 0..2 {
                // Clamp inactive tail groups so even unused fragment lanes are initialized.
                let g = (4 * h + lane / 8).min(src.groups - 1);
                let [lo, hi] = unsafe { q8_code_pair(row, g, lane) };
                let word = u32::from(lo) | (u32::from(hi) << 16);
                unsafe { dst.set((r * WEIGHT_PITCH + 32 * h + lane) as usize, word) };
            }
        }
        unsafe { stage_q8_scales(&src, dst, local_id) };
    }

    #[inline(always)]
    unsafe fn prefetch(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        panel: u32,
        local_id: u32,
    ) -> impl FnOnce() {
        let codes = unsafe { Q8Panel64::load(&src, panel, local_id) };
        #[inline(always)]
        move || unsafe { codes.store(dst, panel, local_id) }
    }
}

#[inline(always)]
unsafe fn q8_code_pair(row: impl Memory<u16>, group: u32, lane: u32) -> [u16; 2] {
    let i = (group * 17 + 1 + 2 * (lane % 8)) as usize;
    unsafe { [row.get(i), row.get(i + 1)] }
}

#[inline(always)]
unsafe fn stage_q8_scales(src: &WeightTile<impl Memory<u16>>, dst: impl Memory<u32, Access: Writable>, local_id: u32) {
    for j in 0..src.rows / 32 {
        let r = 32 * j + local_id / 8;
        let g = (local_id % 8).min(src.groups - 1);
        let scale = F16::from_bits(unsafe { src.row(r).get((g * 17) as usize) }).to_f32();
        unsafe { dst.set((r * WEIGHT_PITCH + 64 + local_id % 8) as usize, scale.to_bits()) };
    }
}

/// One lane's eight code words from a 64-row Q8_0 tile. Split the global reads
/// from the shared stores so matrix instructions can execute between them.
struct Q8Panel64([[u16; 2]; 8]);
impl Q8Panel64 {
    #[inline(always)]
    unsafe fn load(src: &WeightTile<impl Memory<u16>>, panel: u32, local_id: u32) -> Self {
        let lane = local_id % 32;
        let g = (4 * panel + lane / 8).min(src.groups - 1);
        Self(core::array::from_fn(
            #[inline(always)]
            |j| unsafe { q8_code_pair(src.row(8 * j as u32 + local_id / 32), g, lane) },
        ))
    }

    #[inline(always)]
    unsafe fn store(self, dst: impl Memory<u32, Access: Writable>, panel: u32, local_id: u32) {
        #[rustc_unroll(full)]
        for j in 0..8 {
            let r = j * 8 + local_id / 32;
            let [lo, hi] = self.0[j as usize];
            unsafe {
                dst.set(
                    (r * WEIGHT_PITCH + 32 * panel + local_id % 32) as usize,
                    u32::from(lo) | (u32::from(hi) << 16),
                )
            };
        }
    }
}

/// `local_id` participates in staging its row; a 128-row tile uses all 256 work items.
#[inline(always)]
unsafe fn q4_tile_meta4<const ALIGNED: bool>(src: &WeightTile<impl Memory<u16>>, local_id: u32) -> (u32, [u32; 4]) {
    let block = src.row(local_id / 2);
    let half = local_id % 2;
    #[cfg(clumsy_cuda)]
    if ALIGNED && src.rows == 128 {
        use crate::subgroup::{
            FULL_MASK,
            shuffle,
        };
        // Adjacent lanes share one header. Each loads two of its four words.
        let words = block.cast::<u32>();
        let a = unsafe { words.get(half as usize) };
        let b = unsafe { words.get(2 + half as usize) };
        let header = unsafe {
            [
                shuffle::<2, _>(FULL_MASK, a, 0),
                shuffle::<2, _>(FULL_MASK, a, 1),
                shuffle::<2, _>(FULL_MASK, b, 0),
                b, // Only the odd lane consumes word three.
            ]
        };
        return Q4_K::unpack_meta4(half, |i| header[i]);
    }
    unsafe { Q4_K::matrix_meta4(block, half, ALIGNED) }
}

macro_rules! affine_k_weight {
    ($ty:ty,$high:literal) => {
        impl MmqWeight for $ty {
            type Scale = [f32; 2];
            #[inline(always)]
            unsafe fn stage<const ALIGNED: bool>(
                src: WeightTile<impl Memory<u16>>,
                dst: impl Memory<u32, Access: Writable>,
                local_id: u32,
                _: Option<bool>,
            ) {
                let (subgroup, lane) = (local_id / 32, local_id % 32);
                let lane_dst = dst.offset_elements((subgroup * WEIGHT_PITCH + Q4_K::code_lane(lane)) as usize);
                #[rustc_unroll(full)]
                for j in 0..src.rows / 8 {
                    unsafe {
                        Q4_K::stage_lane::<$high>(
                            src.row(j * 8 + subgroup),
                            lane,
                            lane_dst,
                            j * 8 * WEIGHT_PITCH,
                            ALIGNED,
                        )
                    };
                }
                let r = local_id / 2;
                if src.rows == 128 || r < src.rows {
                    let (base, meta) = unsafe { q4_tile_meta4::<ALIGNED>(&src, local_id) };
                    unsafe {
                        if local_id % 2 == 0 {
                            dst.set(((r + 1) * WEIGHT_PITCH - 4) as usize, base);
                        }
                        dst.cast::<[u32; 4]>()
                            .set(((r * WEIGHT_PITCH + 64) / 4 + lane % 2) as usize, meta)
                    };
                }
            }
        }
    };
}
affine_k_weight!(Q4_K, false);
affine_k_weight!(Q5_K, true);

impl MmqWeight for Q6_K {
    type Scale = f32;
    const GROUP_VALUES: u32 = 16;
    #[inline(always)]
    unsafe fn stage<const ALIGNED: bool>(
        src: WeightTile<impl Memory<u16>>,
        dst: impl Memory<u32, Access: Writable>,
        local_id: u32,
        _: Option<bool>,
    ) {
        let lane = local_id % 32;
        let first = 32 * (lane / 16) + lane % 16;
        for panel in 0..src.rows / 64 {
            let row = |j: usize| panel * 64 + local_id / 32 + 8 * j as u32;
            // Issue the independent high-bit loads for this subgroup's rows before unpacking them.
            let hi: [_; 8] = core::array::from_fn(|j| unsafe { Self::matrix_high(src.row(row(j)), lane) });
            #[rustc_unroll(full)]
            for j in 0..8 {
                let r = row(j);
                let pair = unsafe { Self::matrix_codes(src.row(r), lane, hi[j]) };
                let out = dst.offset_elements((r * Self::PITCH + first) as usize);
                unsafe {
                    out.set(0, pair[0]);
                    out.set(16, pair[1]);
                }
            }
        }
        for i in (local_id..4 * src.rows).step_by(256) {
            let (r, g) = (i / 4, i % 4);
            let row = src.row(r);
            // A Q6_K block is only halfword aligned; preserve four signed scale bytes as one word.
            let at = (96 + 2 * g) as usize;
            unsafe {
                let scales = u32::from(row.get(at)) | (u32::from(row.get(at + 1)) << 16);
                dst.set((r * Self::PITCH + 64 + g) as usize, scales);
                if g == 0 {
                    dst.set(
                        (r * Self::PITCH + 68) as usize,
                        F16::from_bits(row.get(104)).to_f32().to_bits(),
                    );
                }
            }
        }
    }
}
