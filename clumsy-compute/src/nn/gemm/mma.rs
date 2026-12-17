//! Shared MMA with guarded M edges. Physical grid size is independent of tile count.
use super::{
    Dense,
    MmaGemm,
};
use crate::{
    CastImpl,
    layout::{
        ByteOffset,
        Layout,
        Mapping,
        XorSwizzle,
    },
    memory::{
        AsyncCopyTarget,
        CpAsync,
        LoopIndex,
        Memory,
        MemoryInfo,
        ReadWrite,
        TiledCopy,
    },
    mma::MmaAtom,
    workgroup::WorkgroupValue,
};
pub(crate) mod product;

cfg_if::cfg_if! {
    if #[cfg(all(clumsy_cuda, target_feature = "sm_80", not(target_feature = "sm_90"), not(feature = "strict-math")))] {
        /// On SM8.x, nearest-away is native but nearest-even requires emulation.
        pub use crate::mma::Tf32Rna as DenseTf32;
    } else {
        /// TF32 input atom for custom dense GEMM. Strict images and other targets use nearest-even rounding.
        pub use crate::mma::Tf32Rne as DenseTf32;
    }
}

pub(crate) trait TileIndex:
    LoopIndex + From<u32> + core::ops::Div<Output = Self> + core::ops::Rem<Output = Self> + core::ops::Mul<Output = Self>
{
}
impl TileIndex for u32 {}
impl TileIndex for u64 {}

#[derive(Clone, Copy)]
struct BSwizzle {
    row_major_tf32_wide: bool,
    row_major_half_wide: bool,
}

impl BSwizzle {
    #[inline(always)]
    fn for_product<T, P: product::Product<T>>(bt: bool) -> Self {
        Self {
            row_major_tf32_wide: !bt && P::SWIZZLE_WIDE_B,
            row_major_half_wide: !bt && P::SWIZZLE_HALF_WIDE_B,
        }
    }
}

impl Mapping for BSwizzle {
    type Input = usize;
    type Output = usize;

    #[inline(always)]
    fn map(&self, byte: usize) -> usize {
        if self.row_major_tf32_wide {
            // A B fragment reads eight columns across four 512-byte rows.
            // XOR the low two row bits into bank bits 3:4, keeping copies aligned.
            XorSwizzle::<2, 5, 4>.map(byte)
        } else if self.row_major_half_wide {
            // Eight 256-byte rows supply each LDSM matrix. Move their low
            // three row bits into bank bits 2:4, preserving 16-byte packets.
            XorSwizzle::<3, 4, 4>.map(byte)
        } else {
            XorSwizzle::<2, 4, 3>.map(byte)
        }
    }
}

const M_GROUP: u32 = 8;

#[inline(always)]
fn origin<C: TileIndex>(tile: C, columns: C, bm: C, bn: C, grouped_end: C) -> [usize; 2] {
    // Inside each complete strip, adjacent workgroups read the same B panel for
    // different M tiles. An incomplete final strip keeps row-major numbering.
    let group = C::from(M_GROUP);
    let grouped = tile < grouped_end;
    let panel = if grouped { tile / group } else { tile };
    let mut row = panel / columns;
    if grouped {
        row = row * group;
        row += tile % group;
    }
    [(row * bm).size(), (panel % columns * bn).size()]
}

#[inline(always)]
fn advance<C: LoopIndex>(tile: &mut C, total: C, stride: C) -> bool {
    if total - *tile <= stride {
        return false;
    }
    *tile += stride;
    true
}

/// Complete native tiles. This contract remains valid for older device images.
pub fn tiled<T>(args: &impl Dense<T, Dim: Into<u64>>, tile: [usize; 3]) -> bool {
    args.m().into() % tile[0] as u64 == 0 && tiled_m_tail(args, tile)
}

/// Dense native tiles with an optional M edge; N/K panels remain complete.
/// Only entries compiled with M_TAIL may execute the partial M tile.
pub fn tiled_m_tail<T>(args: &impl Dense<T, Dim: Into<u64>>, tile: [usize; 3]) -> bool {
    let [_, bn, bk] = tile;
    let (m, n, k) = (args.m().into(), args.n().into(), args.k().into());
    m > 0
        && n > 0
        && k > 0
        && args.batch_rank() == 0
        && n % bn as u64 == 0
        && k % bk as u64 == 0
        && m.checked_mul(n) == Some(args.len())
        && args.lhs_strides() == [k, 1]
        && (args.rhs_strides() == [n, 1] || args.rhs_strides() == [1, k])
        && args.lhs().is_aligned_by(16)
        && args.rhs().is_aligned_by(16)
}

impl<
    I: MmaAtom,
    const W: usize,
    const WN: usize,
    const MR: usize,
    const NR: usize,
    const BK: usize,
    const STAGES: usize,
> MmaGemm<I, W, WN, MR, NR, BK, STAGES>
{
    /// # Safety
    /// The caller supplies tiles accepted by tiled(), or tiled_m_tail() when
    /// M_TAIL is enabled, and this configuration's workgroup and scratch.
    /// The product must cover MR*16 by NR*8
    /// elements per subgroup and consume I::K input elements per step.
    #[inline(always)]
    pub(crate) unsafe fn run<
        const SHARED_ONLY: bool,
        const M_TAIL: bool,
        C: TileIndex,
        A: Dense<I::Input, Dim = C>,
        S: Memory<u32, Access = ReadWrite>,
    >(
        args: &A,
        scratch: S,
        product: impl product::Product<I::Input>,
    ) where
        I::Output: CastImpl<I::Input>,
        <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<<<A::LhsMemory as Memory<I::Input>>::Rebind<u8> as Memory<u8>>::Rebind<u8>>
            + AsyncCopyTarget<<<A::RhsMemory as Memory<I::Input>>::Rebind<u8> as Memory<u8>>::Rebind<u8>>,
    {
        // The admitted layouts have K-strides 1 and N (N > 1).
        unsafe {
            if args.rhs_strides()[0] == 1 {
                run::<I, W, WN, MR, NR, BK, STAGES, true, SHARED_ONLY, M_TAIL, _, _, _, _>(args, scratch, product)
            } else {
                run::<I, W, WN, MR, NR, BK, STAGES, false, SHARED_ONLY, M_TAIL, _, _, _, _>(args, scratch, product)
            }
        }
    }
}

/// # Safety
/// Valid tiles accepted by tiled() or, with M_TAIL, tiled_m_tail(), disjoint output, exactly W convergent
/// native subgroups with one logical32 atom group each. BT selects column-major B. Scratch is
/// workgroup-private, 16-aligned and at least MmaGemm::SHARED_BYTES bytes. This worker
/// owns publication/reuse and the cp.async completion domain until return.
#[cfg_attr(any(not(feature = "fast-cpu-compile"), clumsy_cuda, clumsy_hip), inline(always))]
#[cfg_attr(all(feature = "fast-cpu-compile", not(any(clumsy_cuda, clumsy_hip))), optimize(none))]
unsafe fn run<
    I: MmaAtom,
    const W: usize,
    const WN: usize,
    const MR: usize,
    const NR: usize,
    const BK: usize,
    const STAGES: usize,
    const BT: bool,
    const SHARED_ONLY: bool,
    const M_TAIL: bool,
    C: TileIndex,
    A: Dense<I::Input, Dim = C>,
    S: Memory<u32, Access = ReadWrite>,
    P: product::Product<I::Input>,
>(
    args: &A,
    scratch: S,
    mma: P,
) where
    I::Output: CastImpl<I::Input>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<<<A::LhsMemory as Memory<I::Input>>::Rebind<u8> as Memory<u8>>::Rebind<u8>>
        + AsyncCopyTarget<<<A::RhsMemory as Memory<I::Input>>::Rebind<u8> as Memory<u8>>::Rebind<u8>>,
{
    type Shape<I, const W: usize, const WN: usize, const MR: usize, const NR: usize, const BK: usize, const ST: usize> =
        MmaGemm<I, W, WN, MR, NR, BK, ST>;
    let bm = Shape::<I, W, WN, MR, NR, BK, STAGES>::M;
    let bn = Shape::<I, W, WN, MR, NR, BK, STAGES>::N;
    let stage = Shape::<I, W, WN, MR, NR, BK, STAGES>::STAGE_BYTES;
    const {
        assert!(STAGES >= 1 && STAGES <= 3 && BK.is_multiple_of(I::K));
    }
    let width = size_of::<I::Input>();
    let (m, n, k) = (args.m(), args.n(), args.k());
    let a = args.lhs().cast::<u8>();
    let b = args.rhs().cast::<u8>();
    let output = args.output();
    let bytes = scratch.cast::<u8>();
    let k_bytes = k.size() * width;
    // Admission bounds the dense input spans, including the last full K
    // panel. Keep the shader free of redundant layout overflow traps.
    let ga = unsafe { Layout::strided_bytes_unchecked([m.size(), k_bytes], [k_bytes, 1]) };
    let gb = unsafe {
        if BT {
            Layout::strided_bytes_unchecked([n.size(), k_bytes], [k_bytes, 1])
        } else {
            let n_bytes = n.size() * width;
            Layout::strided_bytes_unchecked([k.size(), n_bytes], [n_bytes, 1])
        }
    };
    let la = Layout::row_major::<u8>([bm, BK * width]).then(XorSwizzle::<2, 4, 3>);
    let lb = if BT {
        Layout::row_major::<u8>([bn, BK * width])
    } else {
        Layout::row_major::<u8>([BK, bn * width])
    };
    let b_swizzle = BSwizzle::for_product::<I::Input, P>(BT);
    let lb = lb.then(b_swizzle);
    let al = Layout::strided_bytes([bm, BK], [BK * width, width]).then(XorSwizzle::<2, 4, 3>);
    let global_al = unsafe { Layout::strided_bytes_unchecked([bm.min(m.size()), BK], [k_bytes, width]) };
    let pack_b = !BT && P::PACK_B_PAIRS;
    let bl = if BT || pack_b {
        Layout::strided_bytes([BK, bn], [width, BK * width])
    } else {
        Layout::strided_bytes([BK, bn], [bn * width, width])
    };
    let bl = bl.then(b_swizzle);
    let ca = TiledCopy::<u8, W, 16>::new([bm, BK * width]);
    let cb = TiledCopy::<u8, W, 16>::new(if BT { [bn, BK * width] } else { [BK, bn * width] });
    let (tm, tn, tk) = (C::from_size(bm), C::from_size(bn), C::from_size(BK));
    let columns = n / tn;
    if columns == C::from(0) {
        return;
    }
    // Admission guarantees nonzero M; avoid overflowing M + TM - 1.
    let rows = if M_TAIL {
        let mut rows = (m - C::from(1)) / tm;
        rows += C::from(1);
        rows
    } else {
        m / tm
    };
    let total = rows * columns;
    let grouped_end = if (BT && P::GROUP_TRANSPOSED_M) || (!BT && P::GROUP_ROW_MAJOR_M) {
        (rows - rows % C::from(M_GROUP)) * columns
    } else {
        C::from(0)
    };
    let mut tile = C::from(crate::execution::workgroup_id_x());
    let stride = C::from(crate::execution::num_workgroups_x());
    while tile < total {
        let [row, col] = origin(tile, columns, tm, tn, grouped_end);
        let full_m = !M_TAIL || m.size() - row >= bm;
        // Global fragment loads have no row mask. The edge uses padded shared A.
        let direct_a = BT && P::DIRECT_A_WHEN_TRANSPOSED && full_m;
        let mut acc = WorkgroupValue::<_, W>::from_fn(|_| mma.zero());
        unsafe {
            CpAsync::staged_index::<STAGES, SHARED_ONLY, C>(
                k / tk,
                #[inline(always)]
                |step, slot| {
                    let panel = (step * tk).size();
                    if !direct_a {
                        if full_m {
                            ca.copy_async_with_hint(
                                super::COPY_PREFETCH,
                                &a,
                                ga.tile([bm, BK * width], [row, panel * width]),
                                &bytes,
                                la.then(ByteOffset(slot * stage)),
                            );
                        } else {
                            // Match TiledCopy's byte transport rebinding contract.
                            let a = a.cast::<u8>();
                            let bytes = bytes.cast::<u8>();
                            ca.for_each(
                                #[inline(always)]
                                |[r, x]| {
                                    let valid = r < m.size() - row;
                                    // Do not form an address beyond A, even for a zero-byte source.
                                    let source = if valid {
                                        a.offset_elements(ga.map_unchecked([row + r, panel * width + x]))
                                    } else {
                                        a
                                    };
                                    let destination = bytes.offset_elements(slot * stage + la.map_unchecked([r, x]));
                                    source.cp_async_zfill(&destination, 16, if valid { 16 } else { 0 });
                                },
                            );
                        }
                    }
                    let shape = if BT { [bn, BK * width] } else { [BK, bn * width] };
                    let origin = if BT { [col, panel * width] } else { [panel, col * width] };
                    let b_offset = slot * stage + bm * BK * width;
                    if pack_b {
                        // Read eight adjacent columns from each of two rows. The
                        // shared tile contains whole K pairs at their final addresses.
                        let pairs = TiledCopy::<u8, W, 16>::new([BK / 2, bn * 2]);
                        pairs.for_each(
                            #[inline(always)]
                            |[pair, x_bytes]| {
                                let x = x_bytes / 2;
                                let base = ((panel + pair * 2) * n.size() + col + x) * 2;
                                let lo = b
                                    .offset_elements(base)
                                    .load_aligned::<crate::Simd128<u16>>()
                                    .into_buffer();
                                let hi = b
                                    .offset_elements(base + n.size() * 2)
                                    .load_aligned::<crate::Simd128<u16>>()
                                    .into_buffer();
                                for j in 0..8 {
                                    let dst = b_offset + bl.map_unchecked([pair * 2, x + j]);
                                    bytes
                                        .offset_elements(dst)
                                        .cast::<u32>()
                                        .store(u32::from(lo[j]) | (u32::from(hi[j]) << 16));
                                }
                            },
                        );
                    } else if !BT && P::PREOFFSET_B {
                        // Separate the uniform panel base from lane/round row
                        // offsets so their pitch products can stay outside K.
                        let source = b.offset_elements(gb.map_unchecked(origin));
                        cb.copy_async_with_hint(
                            super::COPY_PREFETCH,
                            &source,
                            gb.tile(shape, [0, 0]),
                            &bytes,
                            lb.then(ByteOffset(b_offset)),
                        );
                    } else {
                        cb.copy_async_with_hint(
                            super::COPY_PREFETCH,
                            &b,
                            gb.tile(shape, origin),
                            &bytes,
                            lb.then(ByteOffset(b_offset)),
                        );
                    }
                },
                #[inline(always)]
                |step, slot| {
                    let sa = bytes.offset_elements(slot * stage);
                    let sb = bytes.offset_elements(slot * stage + bm * BK * width);
                    acc.for_each_mut(
                        #[inline(always)]
                        |subgroup, c| {
                            let r = (subgroup / WN as u32) as usize * (MR * 16);
                            let x = (subgroup % WN as u32) as usize * (NR * 8);
                            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                            for chunk in 0..BK / I::K {
                                if direct_a {
                                    // Keep B's LDS panel and its barriers. Each subgroup reads its own
                                    // A row fragments and reuses them across its output columns.
                                    let panel = a.offset_elements(row * k_bytes + (step * tk).size() * width);
                                    mma.step::<true>(c, &panel, &sb, global_al, bl, [r, x, chunk * I::K]);
                                } else if BT || pack_b {
                                    mma.step::<true>(c, &sa, &sb, al, bl, [r, x, chunk * I::K]);
                                } else {
                                    mma.step::<false>(c, &sa, &sb, al, bl, [r, x, chunk * I::K]);
                                }
                            }
                        },
                    );
                },
            );
        }
        acc.for_each(
            #[inline(always)]
            |subgroup, c| unsafe {
                let origin = [
                    row + (subgroup / WN as u32) as usize * (MR * 16),
                    col + (subgroup % WN as u32) as usize * (NR * 8),
                ];
                if full_m {
                    mma.store::<BT, false>(c, &output, n.size(), origin, m.size());
                } else {
                    mma.store::<BT, true>(c, &output, n.size(), origin, m.size());
                }
            },
        );
        if !advance(&mut tile, total, stride) {
            break;
        }
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use product::{
        AtomProduct,
        AtomStaging,
    };

    type Bf16Atom = crate::mma::FloatMma<crate::BF16, f32>;
    type Bf16WideProduct = AtomProduct<Bf16Atom, 2, 8, { AtomStaging::HalfWideBPreoffset }>;

    #[test]
    fn half_wide_b_preserves_packets_and_separates_ldmatrix_banks() {
        let swizzle = BSwizzle::for_product::<crate::BF16, Bf16WideProduct>(false);
        let transposed = BSwizzle::for_product::<crate::BF16, Bf16WideProduct>(true);
        for bk in [32, 64] {
            let producer = Layout::row_major::<u8>([bk, 256]).then(swizzle);
            let consumer = Layout::strided_bytes([bk, 128], [256, 2]).then(swizzle);
            let mut seen = [false; 16384];
            for byte in 0..bk * 256 {
                let mapped = swizzle.map(byte);
                assert!(mapped < bk * 256);
                assert!(!core::mem::replace(&mut seen[mapped], true));
                assert_eq!(mapped, swizzle.map(byte & !15) + byte % 16);
                assert_eq!(transposed.map(byte), XorSwizzle::<2, 4, 3>.map(byte));
            }
            for k in 0..bk {
                for n in 0..128 {
                    assert_eq!(producer.map([k, 2 * n]), consumer.map([k, n]));
                }
            }
            // Each x4 load uses four 8-row address cohorts: two K halves
            // and two adjacent groups of eight BF16 columns.
            for k in (0..bk).step_by(16) {
                for n in (0..128).step_by(16) {
                    for kh in [0, 8] {
                        for nh in [0, 8] {
                            let mut banks = [false; 8];
                            for row in 0..8 {
                                let address = consumer.map([k + kh + row, n + nh]);
                                assert_eq!(address % 16, 0);
                                assert!(!core::mem::replace(&mut banks[(address / 16) % 8], true));
                            }
                            assert!(banks.into_iter().all(|visited| visited));
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn bf16_atom_staging_and_grouped_tiles_match_exact_contraction() {
        use crate::{
            BF16,
            memory::{
                CpuScratch,
                Global,
            },
        };
        struct Matrix<'a> {
            a: &'a [BF16],
            b: &'a [BF16],
            c: *mut BF16,
            bt: bool,
            m: usize,
            k: usize,
        }
        impl Dense<BF16> for Matrix<'_> {
            type Dim = u64;
            type LhsMemory = Global<BF16>;
            type RhsMemory = Global<BF16>;
            type OutputMemory = Global<BF16, ReadWrite>;
            type AxesMemory = Global<u64>;
            fn lhs(&self) -> Self::LhsMemory {
                Global::new(self.a.as_ptr())
            }
            fn rhs(&self) -> Self::RhsMemory {
                Global::new(self.b.as_ptr())
            }
            fn output(&self) -> Self::OutputMemory {
                Global::new_mut(self.c)
            }
            fn len(&self) -> u64 {
                self.m as u64 * 256
            }
            fn m(&self) -> u64 {
                self.m as u64
            }
            fn n(&self) -> u64 {
                256
            }
            fn k(&self) -> u64 {
                self.k as u64
            }
            fn lhs_strides(&self) -> [u64; 2] {
                [self.k as u64, 1]
            }
            fn rhs_strides(&self) -> [u64; 2] {
                if self.bt { [1, self.k as u64] } else { [256, 1] }
            }
            fn axes(&self) -> Self::AxesMemory {
                Global::new(core::ptr::null())
            }
            fn batch_rank(&self) -> u64 {
                0
            }
        }
        // Products and sums are exact in FP32; only the final BF16 store rounds.
        let value_a = |row: usize, k: usize| ((row * 17 + k * 7 + row * k) % 7) as i32 - 3;
        let value_b = |k: usize, col: usize| ((k * 11 + col * 13 + k * col) % 5) as i32 - 2;
        // Large has nine M tiles: one complete group and a trailing row.
        // Two N tiles distinguish grouped traversal from row-major traversal.
        for (m, k, large) in [
            (128, 96, false),
            (42, 96, false),
            (65, 96, false),
            (1152, 32, true),
            (1151, 32, true),
        ] {
            let a: alloc::boxed::Box<[_]> = (0..m * k)
                .map(|i| BF16::from_f32(value_a(i / k, i % k) as f32 / 8.))
                .collect();
            for bt in [false, true] {
                let b: alloc::boxed::Box<[_]> = (0..k * 256)
                    .map(|i| {
                        let (p, col) = if bt { (i % k, i / k) } else { (i / 256, i % 256) };
                        BF16::from_f32(value_b(p, col) as f32 / 8.)
                    })
                    .collect();
                let guard = BF16::from_f32(-17.);
                let mut c = alloc::vec![guard; m * 256 + 16].into_boxed_slice();
                let args = Matrix {
                    a: &a,
                    b: &b,
                    c: unsafe { c.as_mut_ptr().add(8) },
                    bt,
                    m,
                    k,
                };
                assert!(args.lhs().is_aligned_by(16) && args.rhs().is_aligned_by(16));
                let mut scratch = CpuScratch::<u32, 12288>::uninit();
                // Ordinary host BF16 dispatch uses HalfProduct. Explicitly exercise
                // the CUDA AtomProduct and its coupled copy/fragment mapping here.
                unsafe {
                    if large {
                        type Large = AtomProduct<Bf16Atom, 4, 8, { AtomStaging::HalfWideBGrouped }>;
                        const { assert!(<Large as product::Product<BF16>>::GROUP_ROW_MAJOR_M) };
                        MmaGemm::<Bf16Atom, 4, 2, 4, 8, 32, 3>::run::<false, true, _, _, _>(
                            &args,
                            scratch.view_mut(),
                            AtomProduct::<Bf16Atom, 4, 8, { AtomStaging::HalfWideBGrouped }>(
                                crate::mma::TiledMma::new(),
                            ),
                        );
                    } else {
                        MmaGemm::<Bf16Atom, 4, 2, 2, 8, 32, 3>::run::<false, true, _, _, _>(
                            &args,
                            scratch.view_mut(),
                            AtomProduct::<Bf16Atom, 2, 8, { AtomStaging::HalfWideBPreoffset }>(
                                crate::mma::TiledMma::new(),
                            ),
                        );
                    }
                }
                assert!(c[..8].iter().chain(c[8 + m * 256..].iter()).all(|&v| v == guard));
                for row in 0..m {
                    for col in 0..256 {
                        let sum: i32 = (0..k).map(|p| value_a(row, p) * value_b(p, col)).sum();
                        assert_eq!(c[8 + row * 256 + col], BF16::from_f32(sum as f32 / 64.));
                    }
                }
            }
        }
    }

    #[test]
    fn narrow_coordinates_keep_wide_addresses_and_finish_without_wrap() {
        let (s, h) = (1u32 << 20, 4096u32);
        let columns = h / 128;
        let [row, col] = origin((s / 64) * columns, columns, 64, 128, 0);
        let lhs = Layout::row_major::<crate::BF16>([(8 * s) as usize, h as usize]);
        assert_eq!(lhs.offset([row, col]), 1usize << 33);
        let mut tile = u32::MAX - 17;
        assert!(advance(&mut tile, u32::MAX, 16));
        assert_eq!(tile, u32::MAX - 1);
        assert!(!advance(&mut tile, u32::MAX, 16));
    }

    #[test]
    fn grouped_tiles_cover_complete_and_partial_strips_across_grid_strides() {
        let (rows, cols, stride) = (19u64, 5u64, 7u64);
        let grouped_end = (rows - rows % u64::from(M_GROUP)) * cols;
        let mut seen = [[false; 5]; 19];
        for workgroup_id in 0..stride {
            let mut tile = workgroup_id;
            loop {
                let [r, c] = origin(tile, cols, 1, 1, grouped_end);
                if tile < u64::from(M_GROUP) {
                    assert_eq!([r, c], [tile as usize, 0]);
                } else if tile >= grouped_end {
                    assert_eq!([r, c], [(tile / cols) as usize, (tile % cols) as usize]);
                }
                assert!(!core::mem::replace(&mut seen[r][c], true));
                if !advance(&mut tile, rows * cols, stride) {
                    break;
                }
            }
        }
        assert!(seen.into_iter().flatten().all(|visited| visited));
    }
}
