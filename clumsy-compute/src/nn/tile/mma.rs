//! Packed matrix steps. A lane holds four words per operand and eight output cells.
use super::Memory;
#[cfg(not(clumsy_spirv))]
use super::{
    Atom,
    PanelLayout,
};
use crate::BF16;

#[cfg(clumsy_cuda)]
use cuda::Operand;
#[cfg(clumsy_hip)]
type Multiply<A> = unsafe fn([u32; 4], [u32; 4], [A; 8]) -> [A; 8];

#[cfg(any(clumsy_host, clumsy_hip))]
trait Operand<A>: super::MemoryValue + crate::CastImpl<A> {
    #[cfg(clumsy_host)]
    #[inline(always)]
    fn expand(self) -> A {
        self.cast_into()
    }
    #[cfg(clumsy_hip)]
    const MULTIPLY: Multiply<A>;
}

#[cfg(clumsy_host)]
impl Operand<f32> for BF16 {}
#[cfg(clumsy_host)]
impl Operand<f32> for crate::F16 {}
#[cfg(clumsy_host)]
impl Operand<crate::F16> for crate::F16 {}
#[cfg(clumsy_host)]
impl Operand<f32> for f32 {
    #[inline(always)]
    fn expand(self) -> f32 {
        f32::from_bits(tf32(self.to_bits()))
    }
}
#[cfg(clumsy_host)]
impl Operand<f32> for crate::F8E4M3FN {}
#[cfg(clumsy_host)]
impl Operand<f32> for crate::F8E5M2 {}
#[cfg(clumsy_host)]
impl Operand<crate::F16> for crate::F8E4M3FN {}
#[cfg(clumsy_host)]
impl Operand<crate::F16> for crate::F8E5M2 {}

// The custom SM8.x product uses native nearest-away unless strict math
// requests ties-to-even. Keep non-finite payloads out of the rounding add.
#[cfg(any(clumsy_host, clumsy_cuda))]
#[inline(always)]
fn tf32(bits: u32) -> u32 {
    cfg_if::cfg_if! {
        if #[cfg(all(clumsy_cuda_cap = "tf32_rna_conversion", not(target_feature = "sm_90"), not(feature = "strict-math")))] {
            unsafe { clumsy_gpu_intrinsics::nvvm::f2tf32_rna(f32::from_bits(bits)) }
        } else {
            if f32::from_bits(bits).is_finite() {
                bits.wrapping_add(0xfff + ((bits >> 13) & 1)) & !0x1fff
            } else {
                bits
            }
        }
    }
}

#[cfg(clumsy_host)]
#[test]
fn tf32_rounds_ties_to_even_and_preserves_nonfinite_values() {
    assert_eq!(tf32(0x3f80_1000), 0x3f80_0000);
    assert_eq!(tf32(0x3f80_3000), 0x3f80_4000);
    assert_eq!(tf32(0xbf80_1000), 0xbf80_0000);
    for bits in [
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0x7f80_0001,
        0xffff_ffff,
    ] {
        assert_eq!(tf32(bits), bits);
    }
}

#[cfg(clumsy_cuda)]
mod cuda {
    use crate::{
        F16,
        F16x2,
        nn::tile::Fragment,
    };
    use clumsy_gpu_intrinsics::nvvm;

    pub trait Operand<A>: crate::memory::MemoryValue + crate::CastImpl<A> {
        type Acc: Copy;
        const ZERO: Self::Acc;
        /// # Safety
        /// Execute both halves with all warp lanes as required by `Atom::mac`.
        unsafe fn mac(a: [u32; 4], b: [u32; 4], acc: &mut Self::Acc);
    }

    // CUDA takes and returns pairs of half accumulators in single registers.
    // Splitting them between steps doubles the loop state and can force spills.
    impl<const R: usize, const C: usize> Fragment<F16> for [[[F16x2; 4]; C]; R] {
        const CELLS: usize = R * C * 8;

        #[inline(always)]
        fn get(&self, cell: usize) -> F16 {
            self[cell / (C * 8)][cell / 8 % C][cell / 2 % 4].lanes()[cell % 2]
        }
    }

    macro_rules! operand {
        ($ty:ty, f32, $multiply:ident) => {
            impl Operand<f32> for $ty {
                type Acc = [f32; 8];
                const ZERO: Self::Acc = [0.; 8];

                #[inline(always)]
                unsafe fn mac(a: [u32; 4], b: [u32; 4], acc: &mut Self::Acc) {
                    #[rustc_unroll(full)]
                    for half in 0..2 {
                        let i = half * 4;
                        let j = half * 2;
                        [acc[i], acc[i + 1], acc[i + 2], acc[i + 3]] = unsafe {
                            nvvm::$multiply(
                                a[0],
                                a[1],
                                a[2],
                                a[3],
                                b[j],
                                b[j + 1],
                                acc[i],
                                acc[i + 1],
                                acc[i + 2],
                                acc[i + 3],
                            )
                        };
                    }
                }
            }
        };
        ($ty:ident, F16, $multiply:ident) => {
            impl Operand<F16> for crate::$ty {
                type Acc = [F16x2; 4];
                const ZERO: Self::Acc = [F16x2::from_bits(0); 4];

                #[inline(always)]
                unsafe fn mac(a: [u32; 4], b: [u32; 4], acc: &mut Self::Acc) {
                    #[rustc_unroll(full)]
                    for half in 0..2 {
                        let j = half * 2;
                        let [x, y] = unsafe {
                            nvvm::$multiply(
                                a[0],
                                a[1],
                                a[2],
                                a[3],
                                b[j],
                                b[j + 1],
                                acc[j].to_bits(),
                                acc[j + 1].to_bits(),
                            )
                        };
                        [acc[j], acc[j + 1]] = [F16x2::from_bits(x), F16x2::from_bits(y)];
                    }
                }
            }
        };
    }

    #[cfg(clumsy_cuda_cap = "mma_m16n8k16_bf16_f32")]
    operand!(crate::BF16, f32, mma_m16n8k16_row_col_bf16);
    #[cfg(clumsy_cuda_cap = "mma_m16n8k8_tf32")]
    operand!(f32, f32, mma_m16n8k8_row_col_tf32);
    // NVVM names the F16-input instructions by result and accumulator.
    #[cfg(clumsy_cuda_cap = "mma_m16n8k16_f16_f32")]
    operand!(F16, f32, mma_m16n8k16_row_col_f32_f32);
    #[cfg(clumsy_cuda_cap = "mma_m16n8k16_f16_f16")]
    operand!(F16, F16, mma_m16n8k16_row_col_f16_f16);
    #[cfg(clumsy_cuda_cap = "mma_m16n8k32_fp8_f32")]
    operand!(crate::F8E4M3FN, f32, mma_m16n8k32_row_col_f32_e4m3_e4m3_f32);
    // Older PTX on SM89+ can load the same K32 fragments but cannot issue
    // FP8 MMA. Widen each K16 half in registers. Each lane's four adjacent
    // K terms become two pairs in the same permutation for A and B, so the
    // F16 instructions keep the FP8 output layout without a lane exchange.
    #[cfg(all(target_feature = "sm_89", not(clumsy_cuda_cap = "mma_m16n8k32_fp8_f32")))]
    impl Operand<f32> for crate::F8E4M3FN {
        type Acc = [f32; 8];
        const ZERO: Self::Acc = [0.; 8];

        #[inline(always)]
        unsafe fn mac(a: [u32; 4], b: [u32; 4], acc: &mut Self::Acc) {
            use crate::{
                Cast,
                F8E4M3FNx2,
            };
            let widen = |word: u32| {
                [word as u16, (word >> 16) as u16].map(|pair| F8E4M3FNx2::from_bits(pair).conv::<F16x2>().to_bits())
            };
            #[rustc_unroll(full)]
            for k in 0..2 {
                let [x0, x1] = widen(a[2 * k]);
                let [y0, y1] = widen(a[2 * k + 1]);
                let [u0, u1] = widen(b[k]);
                let [v0, v1] = widen(b[k + 2]);
                unsafe { <F16 as Operand<f32>>::mac([x0, y0, x1, y1], [u0, u1, v0, v1], acc) };
            }
        }
    }
    #[cfg(clumsy_cuda_cap = "mma_m16n8k32_fp8_f32")]
    operand!(crate::F8E5M2, f32, mma_m16n8k32_row_col_f32_e5m2_e5m2_f32);
    #[cfg(clumsy_cuda_cap = "mma_m16n8k32_fp8_f16")]
    operand!(F8E4M3FN, F16, mma_m16n8k32_row_col_f16_e4m3_e4m3_f16);
    #[cfg(clumsy_cuda_cap = "mma_m16n8k32_fp8_f16")]
    operand!(F8E5M2, F16, mma_m16n8k32_row_col_f16_e5m2_e5m2_f16);
}

#[cfg(clumsy_gfx12_wave32_wmma)]
mod hip {
    use super::{
        Multiply,
        Operand,
    };
    use clumsy_gpu_intrinsics::amdgpu;

    impl Operand<f32> for crate::BF16 {
        const MULTIPLY: Multiply<f32> = amdgpu::wmma_f32_16x16x16_bf16;
    }
    impl Operand<f32> for crate::F16 {
        const MULTIPLY: Multiply<f32> = amdgpu::wmma_f32_16x16x16_f16;
    }
    impl Operand<crate::F16> for crate::F16 {
        const MULTIPLY: Multiply<crate::F16> = |a, b, acc| unsafe {
            // gfx12 packs the same eight consecutive half lanes in four
            // words for C and D. All bit patterns are valid in both forms.
            let c = core::mem::transmute::<[crate::F16; 8], [u32; 4]>(acc);
            let d = amdgpu::wmma_f16_16x16x16_f16::<0>(a, b, c);
            core::mem::transmute::<[u32; 4], [crate::F16; 8]>(d)
        };
    }
    // Two consecutive K16 instructions consume the same K32 panel as CUDA.
    impl Operand<f32> for crate::F8E4M3FN {
        const MULTIPLY: Multiply<f32> = |[a, b, c, d], [e, f, g, h], acc| unsafe {
            let acc = amdgpu::wmma_f32_16x16x16_fp8_fp8([a, b], [e, f], acc);
            amdgpu::wmma_f32_16x16x16_fp8_fp8([c, d], [g, h], acc)
        };
    }
    impl Operand<f32> for crate::F8E5M2 {
        const MULTIPLY: Multiply<f32> = |[a, b, c, d], [e, f, g, h], acc| unsafe {
            let acc = amdgpu::wmma_f32_16x16x16_bf8_bf8([a, b], [e, f], acc);
            amdgpu::wmma_f32_16x16x16_bf8_bf8([c, d], [g, h], acc)
        };
    }
}

/// A 16×16 step over 32 bytes of K: 8 TF32, 16 F16/BF16 or 32 FP8 values.
/// `Mma<f32>` explicitly rounds both inputs to TF32. For full F32 use `Fma`.
/// The CPU emulates the wave32 output layout in K16 steps.
/// A rows, CUDA B packets and K-major or FP8 B columns start on 16-byte boundaries.
/// `K_MAJOR` keeps transposed 16-bit or TF32 B in K16 columns, or FP8 B in K64
/// groups on CPU and CUDA. HIP otherwise interleaves FP8 in groups of
/// 16 rows or half inputs in pairs with 4-byte alignment.
/// All lanes take part in the loads, even for a partially valid output tile.
/// SPIR-V supports BF16 only, using a complete 64-invocation workgroup,
/// 16-byte aligned, tightly packed panels and a barrier between steps.
pub struct Mma<T, A = f32, const K_MAJOR: bool = false>(core::marker::PhantomData<(T, A)>);

impl Mma<BF16> {
    /// Load a wave32 B fragment from adjacent columns of a row-major BF16 tile.
    /// # Safety
    /// All lanes participate with `item` equal to their lane index. `rows`
    /// starts at the lane's word-aligned column pair, in the even K row for
    /// the even lane and the next row for its peer. Four such pairs, two
    /// `pitch` strides apart, must be readable.
    #[cfg(clumsy_gfx12_wave32_wmma)]
    #[inline(always)]
    pub unsafe fn column_words(rows: impl Memory<BF16>, pitch: usize, item: u32) -> [u32; 4] {
        use clumsy_gpu_intrinsics::amdgpu;

        // Transpose a 2×2 patch. Bytes 0..3 are ours, 4..7 our neighbor's.
        // Pick the low column in even lanes and high in odd, low K first.
        let select = if item & 1 == 0 { 0x0504_0100 } else { 0x0302_0706 };
        core::array::from_fn(|i| unsafe {
            let word = rows.offset_elements(2 * i * pitch).load_aligned::<u32>();
            let peer = amdgpu::wave_shuffle_i32(word, item ^ 1);
            amdgpu::perm(peer, word, select)
        })
    }

    /// KHR cooperative matrix rows and columns.
    pub const SHADER_SIDE: usize = 16;
    /// Enough invocations for one complete subgroup on wave32 and wave64.
    pub const SHADER_ITEMS: usize = 64;
}

#[cfg(not(clumsy_spirv))]
// SAFETY: per 8-column half, CUDA four-lane groups cover two rows each;
// each HIP half-wave covers eight rows. FP8 columns consist of aligned
// K16 packets, so the right and left fragments can use the same load width.
unsafe impl<T: Operand<A>, A: crate::FloatConstants + crate::FusedMulAdd, const K_MAJOR: bool> Atom
    for Mma<T, A, K_MAJOR>
{
    type A = T;
    type B = T;
    // A K32 BF16 panel has a 64-byte row stride. Spread the lanes of
    // each transposed-B WMMA over the banks without splitting K8 loads.
    #[cfg(clumsy_hip)]
    const A_LAYOUT: PanelLayout = if K_MAJOR && size_of::<T>() == 2 {
        PanelLayout::Xor8
    } else {
        PanelLayout::Rows
    };
    #[cfg(any(clumsy_cuda, clumsy_host))]
    const A_LAYOUT: PanelLayout = if size_of::<T>() >= 2 {
        PanelLayout::Xor8
    } else if K_MAJOR || size_of::<A>() == 4 {
        PanelLayout::Xor16
    } else {
        // Keep the packed half tile within the two-block register budget.
        PanelLayout::Rows
    };
    const B_LAYOUT: PanelLayout = if size_of::<T>() == 4 {
        if K_MAJOR {
            PanelLayout::Columns16Xor4
        } else {
            PanelLayout::Xor8
        }
    } else if size_of::<T>() == 1 {
        if K_MAJOR && !cfg!(clumsy_hip) {
            PanelLayout::Columns64
        } else {
            PanelLayout::Columns16
        }
    } else if K_MAJOR {
        PanelLayout::Columns16Xor8
    } else if cfg!(clumsy_hip) {
        PanelLayout::RowPairs
    } else {
        PanelLayout::Xor8
    };
    #[cfg(clumsy_host)]
    type Left = [[A; 16]; 8];
    #[cfg(clumsy_host)]
    type Right = [A; 16];
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    type Left = [u32; 4];
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    type Right = [u32; 4];
    #[cfg(clumsy_cuda)]
    type Acc = T::Acc;
    #[cfg(not(clumsy_cuda))]
    type Acc = [A; 8];
    const ITEMS: usize = 32;
    const M: usize = 16;
    const N: usize = 16;
    // CPU consumes a packed K32 panel in two K16 steps.
    const K: usize = if cfg!(clumsy_host) { 16 } else { 32 / size_of::<T>() };

    #[inline(always)]
    fn zero() -> Self::Acc {
        #[cfg(clumsy_cuda)]
        {
            T::ZERO
        }
        #[cfg(not(clumsy_cuda))]
        {
            [A::ZERO; 8]
        }
    }

    #[inline(always)]
    fn cell(item: u32, cell: usize) -> (u32, u32) {
        let i = cell as u32;
        #[cfg(clumsy_cuda)]
        {
            (item / 4 + i % 4 / 2 * 8, i / 4 * 8 + item % 4 * 2 + i % 2)
        }
        #[cfg(any(clumsy_host, clumsy_hip))]
        {
            (item / 16 * 8 + i, item % 16)
        }
    }

    #[inline(always)]
    unsafe fn left<const PITCH: usize>(item: u32, a: impl Memory<T>, origin: usize) -> Self::Left {
        let layout = Self::A_LAYOUT;
        #[cfg(clumsy_host)]
        {
            core::array::from_fn(|i| {
                let row = item as usize / 16 * 8 + i;
                core::array::from_fn(|k| unsafe { a.get(layout.index::<PITCH>(origin + row * PITCH + k)).expand() })
            })
        }
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        {
            let half = if cfg!(clumsy_cuda) { Self::K / 2 } else { 8 };
            let (r, k) = (item as usize % 16, item as usize / 16 * half);
            let row = a.offset_elements(layout.index::<PITCH>(origin + r * PITCH + k));
            #[cfg(clumsy_cuda)]
            // A lane receives four words, each containing one TF32 input,
            // two halves or four FP8 codes. Round before register reuse.
            unsafe {
                let words = clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_b16(row.as_ptr().cast());
                if size_of::<T>() == 4 { words.map(tf32) } else { words }
            }
            #[cfg(clumsy_hip)]
            unsafe {
                if size_of::<T>() == 1 {
                    let [a, b] = row.load_aligned::<[u32; 2]>();
                    let [c, d] = row.offset_elements(16).load_aligned::<[u32; 2]>();
                    [a, b, c, d]
                } else {
                    row.load_aligned()
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn right<const PITCH: usize>(item: u32, b: impl Memory<T>, origin: usize) -> Self::Right {
        #[cfg(clumsy_host)]
        {
            core::array::from_fn(|k| unsafe {
                b.get(Self::B_LAYOUT.index::<PITCH>(origin + k * PITCH + item as usize % 16))
                    .expand()
            })
        }
        #[cfg(clumsy_cuda)]
        if size_of::<T>() == 4 && !K_MAJOR {
            // Transposing 16-bit cells would split a TF32 input. Each
            // four-lane group reads one column per 16×8 instruction.
            let lane = item as usize;
            return core::array::from_fn(|i| {
                let (k, col) = (lane % 4 + i % 2 * 4, lane / 4 + i / 2 * 8);
                let offset = Self::B_LAYOUT.index::<PITCH>(origin + k * PITCH + col);
                tf32(unsafe { b.offset_elements(offset).load_aligned() })
            });
        }
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        if size_of::<T>() == 1 || K_MAJOR {
            let lane = item as usize;
            #[cfg(clumsy_cuda)]
            {
                // Two K halves for each of the two eight-column instructions.
                let col = lane % 8 + lane / 16 * 8;
                let k = lane / 8 % 2 * (Self::K / 2);
                let at = Self::B_LAYOUT.index::<PITCH>(origin + k * PITCH + col);
                let words = unsafe {
                    clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_b16(
                        b.offset_elements(at).as_ptr().cast(),
                    )
                };
                return if size_of::<T>() == 4 { words.map(tf32) } else { words };
            }
            #[cfg(clumsy_hip)]
            unsafe {
                let at = Self::B_LAYOUT.index::<PITCH>(origin + lane / 16 * 8 * PITCH + lane % 16);
                if size_of::<T>() == 2 {
                    return b.offset_elements(at).load_aligned();
                }
                let [a, c] = b.offset_elements(at).load_aligned::<[u32; 2]>();
                let [d, e] = b.offset_elements(at + 16 * PITCH).load_aligned::<[u32; 2]>();
                return [a, c, d, e];
            }
        }
        #[cfg(clumsy_cuda)]
        // Each half-warp supplies both K halves for eight adjacent columns.
        unsafe {
            let at = origin + item as usize % 16 * PITCH + item as usize / 16 * 8;
            let row = b.offset_elements(Self::B_LAYOUT.index::<PITCH>(at));
            clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_trans_b16(row.as_ptr().cast())
        }
        #[cfg(clumsy_hip)]
        {
            let (col, k) = (item as usize % 16, item as usize / 16 * 8);
            core::array::from_fn(|i| unsafe {
                let at = Self::B_LAYOUT.index::<PITCH>(origin + (k + i * 2) * PITCH + col);
                b.offset_elements(at).load_aligned()
            })
        }
    }

    #[inline(always)]
    unsafe fn mac(a: Self::Left, b: Self::Right, acc: &mut Self::Acc) {
        #[cfg(clumsy_host)]
        for (row, value) in a.into_iter().zip(acc) {
            for (x, y) in row.into_iter().zip(b) {
                *value = crate::FusedMulAdd::mul_add(x, y, *value);
            }
        }
        #[cfg(clumsy_cuda)]
        unsafe {
            T::mac(a, b, acc);
        }
        #[cfg(clumsy_hip)]
        unsafe {
            *acc = T::MULTIPLY(a, b, *acc);
        }
    }
}

/// Opaque subgroup accumulator. Its lane layout is up to the device.
#[cfg(clumsy_spirv)]
#[derive(Clone, Copy)]
pub struct ShaderSum(u32);

#[cfg(clumsy_spirv)]
// SAFETY: one whole hardware subgroup consumes the two staged 16×16 panels.
// The final exchange gives each invocation four disjoint adjacent columns.
unsafe impl super::Tile for Mma<BF16> {
    type A = BF16;
    type B = BF16;
    type Acc = ShaderSum;
    type Cells = [f32; 4];
    const ITEMS: usize = Self::SHADER_ITEMS;
    const M: usize = Self::SHADER_SIDE;
    const N: usize = Self::SHADER_SIDE;
    const K: usize = 16;
    #[inline(always)]
    fn zero() -> Self::Acc {
        ShaderSum(crate::spirv::bf16_zero())
    }
    #[inline(always)]
    unsafe fn distribute(item: u32, acc: Self::Acc) -> Self::Cells {
        // KHR leaves the lane layout unspecified. Exchange just the final
        // matrix, before the epilogue masks or converts any cells.
        crate::shared_memory!(tile: [f32; 256]);
        unsafe {
            if crate::spirv::subgroups().0 == 0 {
                crate::spirv::bf16_store(acc.0, tile.as_mut_ptr());
            }
            crate::workgroup::shared_barrier();
            let cells = core::array::from_fn(|i| tile.get(item as usize * 4 + i));
            // A grid-stride successor can have no K panels (and no barriers).
            crate::workgroup::shared_barrier();
            cells
        }
    }
    #[inline(always)]
    fn cell(item: u32, cell: usize) -> (u32, u32) {
        (item / 4, item % 4 * 4 + cell as u32)
    }
    #[inline(always)]
    unsafe fn step<const A_PITCH: usize, const B_PITCH: usize>(
        _: u32,
        acc: &mut Self::Acc,
        a: impl Memory<BF16>,
        b: impl Memory<BF16>,
        a_origin: usize,
        b_origin: usize,
    ) {
        let a = a.offset_elements(a_origin);
        let b = b.offset_elements(b_origin);
        const { assert!(A_PITCH == 16 && B_PITCH == 16) };
        if crate::spirv::subgroups().0 == 0 {
            acc.0 = unsafe { crate::spirv::bf16_step(acc.0, a.as_ptr(), b.as_ptr()) };
        }
    }
}
