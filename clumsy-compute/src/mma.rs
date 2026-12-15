//! Typed register-level MMA atoms and one-subgroup fragment tiles.
//! The atom fixes logical lane geometry and arithmetic; tiling never chooses
//! implicit precision, global-memory staging, workgroup membership or launch policy.
//! Uses the existing clumsy-compute SubgroupValue and Memory APIs.
//! Cross-backend tile algorithms use [`crate::matrix::MatrixEngine`] instead
//! of requiring every backend to adopt this logical32 instruction layout.
use crate::layout::Mapping;
use crate::{
    Cast,
    CastImpl,
    memory::{
        Memory,
        MemoryValue,
        RelativeOffset,
        Writable,
    },
    subgroup::SubgroupValue,
};
use core::marker::PhantomData;
mod narrow;
pub use narrow::FloatMma;

/// Fixed logical32 atom with one unambiguous operand/accumulator representation.
/// A kernel selects a concrete atom rather than implicitly narrowing inputs.
pub trait MmaAtom: Copy {
    /// Instructions implemented by this atom in the current compilation.
    /// A family may have a separate worker with different native eligibility.
    const IMPLEMENTATION: crate::image::MmaImplementation = crate::image::MmaImplementation::Software;
    const M: usize;
    const N: usize;
    const K: usize;
    type Input: MemoryValue;
    type Output: MemoryValue;
    type A: Copy;
    type B: Copy;
    type C: Copy;
    fn a_cell(lane: u32, element: u32) -> [u32; 2];
    fn b_cell(lane: u32, element: u32) -> [u32; 2];
    fn c_cell(lane: u32, element: u32) -> [u32; 2];
    fn from_a(words: [u32; 4]) -> Self::A;
    fn from_b(words: [u32; 2]) -> Self::B;
    fn zero() -> Self::C;
    fn output(values: Self::C) -> [Self::Output; 4];
    fn unpack(word: u32, element: usize) -> f32;
    /// # Safety
    /// The lower 32 lanes of each native subgroup execute convergently with correctly
    /// partitioned fragments and that same active domain on every operand.
    unsafe fn mma(
        a: SubgroupValue<Self::A>,
        b: SubgroupValue<Self::B>,
        c: SubgroupValue<Self::C>,
    ) -> SubgroupValue<Self::C>;
    /// Accumulate one logical row, reusing the same A fragment.
    /// # Safety
    /// Every column satisfies [`Self::mma`] with the same convergent domain.
    #[inline(always)]
    unsafe fn mma_row<const NR: usize>(
        a: SubgroupValue<Self::A>,
        b: &[SubgroupValue<Self::B>; NR],
        c: &mut [SubgroupValue<Self::C>; NR],
    ) {
        #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
        for n in 0..NR {
            c[n] = unsafe { Self::mma(a, b[n], c[n]) };
        }
    }
}

// On `sm_89` every atom runs a matrix instruction from PTX 8.4, which leaves
// the software atom without a caller; below that level the FP8 atoms use it.
#[cfg(any(
    test,
    not(all(
        clumsy_cuda,
        target_feature = "sm_80",
        target_feature = "sm_89",
        clumsy_min_ptx = "84"
    ))
))]
const MEMBERS: crate::subgroup::LaneMask<{ crate::subgroup::DEFAULT_LANES }> = 0xffff_ffff;

/// Software m16n8 atom for the shared packed fragment layouts. Each lane keeps
/// its four accumulators; shuffles gather operands without reconstructing matrices.
/// Input conversion happens in from_a/from_b, and output rounding at the atom boundary.
#[cfg(not(all(
    clumsy_cuda,
    target_feature = "sm_80",
    target_feature = "sm_89",
    clumsy_min_ptx = "84"
)))]
#[inline(always)]
fn software<I: MmaAtom<A = [u32; 4], B = [u32; 2]>>(
    a: SubgroupValue<I::A>,
    b: SubgroupValue<I::B>,
    mut c: SubgroupValue<[f32; 4]>,
) -> SubgroupValue<[f32; 4]> {
    let packed = 4 / size_of::<I::Input>();
    let members = SubgroupValue::splat_prefix::<32>(MEMBERS);
    for k in 0..I::K {
        for i in 0..4 {
            let aw = a.map(
                #[inline(always)]
                |v| v[i / 2 + 2 * (k / (4 * packed))],
            );
            let bw = b.map(
                #[inline(always)]
                |v| v[k / (4 * packed)],
            );
            let av = unsafe {
                aw.shuffle::<32>(
                    members,
                    SubgroupValue::from_prefix::<32>(
                        #[inline(always)]
                        |lane| lane / 4 * 4 + ((k / packed) % 4) as u32,
                    ),
                )
            }
            .map(
                #[inline(always)]
                |v| I::unpack(v, k % packed),
            );
            let bv = unsafe {
                bw.shuffle::<32>(
                    members,
                    SubgroupValue::from_prefix::<32>(
                        #[inline(always)]
                        |lane| (2 * (lane % 4) + (i % 2) as u32) * 4 + ((k / packed) % 4) as u32,
                    ),
                )
            }
            .map(
                #[inline(always)]
                |v| I::unpack(v, k % packed),
            );
            c = c.zip(
                av.zip(
                    bv,
                    #[inline(always)]
                    |a, b| (a, b),
                ),
                #[inline(always)]
                |mut values, (a, b)| {
                    values[i] = crate::FusedMulAdd::mul_add(a, b, values[i]);
                    values
                },
            );
        }
    }
    c
}

/// An SM80+ `m16n8k8.f32.tf32.tf32.f32` atom; input FP32 is rounded to
/// TF32 using the hardware's `.rna` rule. FP32 accumulation is retained.
/// This is NOT IEEE-FP32 multiplication. No opaque "fast FP32" fallback.
#[derive(Clone, Copy, Debug)]
pub struct Tf32Rna;
impl Tf32Rna {
    #[inline(always)]
    pub fn convert(value: f32) -> u32 {
        cfg_if::cfg_if! {
            if #[cfg(all(clumsy_cuda,target_feature="sm_80"))] {
                unsafe {clumsy_gpu_intrinsics::nvvm::f2tf32_rna(value)}
            }else{
                let bits=value.to_bits();
                if value.is_finite() {(bits.wrapping_add(0x1000))&!0x1fff}else{bits}
            }
        }
    }
}
impl MmaAtom for Tf32Rna {
    const IMPLEMENTATION: crate::image::MmaImplementation = if cfg!(all(clumsy_cuda, target_feature = "sm_80")) {
        crate::image::MmaImplementation::Native
    } else {
        crate::image::MmaImplementation::Software
    };
    const M: usize = 16;
    const N: usize = 8;
    const K: usize = 8;
    type Input = f32;
    type Output = f32;
    type A = [u32; 4];
    type B = [u32; 2];
    type C = [f32; 4];
    #[inline(always)]
    fn a_cell(lane: u32, i: u32) -> [u32; 2] {
        [lane / 4 + 8 * (i % 2), lane % 4 + 4 * (i / 2)]
    }
    #[inline(always)]
    fn b_cell(lane: u32, i: u32) -> [u32; 2] {
        [lane % 4 + 4 * i, lane / 4]
    }
    #[inline(always)]
    fn c_cell(lane: u32, i: u32) -> [u32; 2] {
        [lane / 4 + 8 * (i / 2), 2 * (lane % 4) + (i % 2)]
    }
    #[inline(always)]
    fn from_a(values: [u32; 4]) -> Self::A {
        values.map(
            #[inline(always)]
            |v| Self::convert(f32::from_bits(v)),
        )
    }
    #[inline(always)]
    fn from_b(values: [u32; 2]) -> Self::B {
        values.map(
            #[inline(always)]
            |v| Self::convert(f32::from_bits(v)),
        )
    }
    #[inline(always)]
    fn zero() -> Self::C {
        [0.; 4]
    }
    #[inline(always)]
    fn output(values: Self::C) -> [f32; 4] {
        values
    }
    #[inline(always)]
    fn unpack(word: u32, _: usize) -> f32 {
        f32::from_bits(word)
    }
    #[inline(always)]
    unsafe fn mma(
        a: SubgroupValue<Self::A>,
        b: SubgroupValue<Self::B>,
        c: SubgroupValue<Self::C>,
    ) -> SubgroupValue<Self::C> {
        cfg_if::cfg_if! {
            if #[cfg(all(clumsy_cuda,target_feature="sm_80"))] {
                a.zip(b,#[inline(always)] |a,b|(a,b)).zip(c,#[inline(always)] |(a,b),c|{
                    unsafe {clumsy_gpu_intrinsics::nvvm::mma_m16n8k8_row_col_tf32(
                        a[0],a[1],a[2],a[3],b[0],b[1],c[0],c[1],c[2],c[3])}
                })
            }else{
                software::<Self>(a,b,c)
            }
        }
    }
}

/// Register fragments for a subgroup tile `MR*16 x NR*8`. Shared-memory
/// producers, copy ordering and stores remain caller owned.
#[derive(Clone, Copy)]
pub struct TiledMma<I, const MR: usize, const NR: usize>(PhantomData<I>);
impl<I: MmaAtom, const MR: usize, const NR: usize> Default for TiledMma<I, MR, NR> {
    fn default() -> Self {
        Self::new()
    }
}
impl<I: MmaAtom, const MR: usize, const NR: usize> TiledMma<I, MR, NR> {
    pub const fn new() -> Self {
        assert!(
            MR > 0
                && NR > 0
                && I::M == 16
                && I::N == 8
                && matches!(size_of::<I::Input>(), 1 | 2 | 4)
                && I::K * size_of::<I::Input>() == 32
        );
        Self(PhantomData)
    }
    #[inline(always)]
    pub fn zero(&self) -> [[SubgroupValue<I::C>; NR]; MR] {
        core::array::from_fn(
            #[inline(always)]
            |_| {
                core::array::from_fn(
                    #[inline(always)]
                    |_| SubgroupValue::splat_prefix::<32>(I::zero()),
                )
            },
        )
    }
    /// Load row-major A through a byte mapping, including an optional swizzle.
    /// # Safety
    /// Complete visible shared tiles; every 16-byte K segment stays contiguous
    /// and aligned in the mapping. All 32 lanes participate convergently.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "explicit unrolled fragment slots shared with native LDSM branches"
    )]
    pub unsafe fn load_a_mapped(
        &self,
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> [SubgroupValue<I::A>; MR] {
        let mut fragments = [SubgroupValue::splat_prefix::<32>(I::from_a([0; 4])); MR];
        #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
        for m in 0..MR {
            fragments[m] = {
                #[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
                // LDSM moves raw words. For TF32 each word is one F32 input;
                // from_a still applies the atom's rounding mode after loading.
                if size_of::<I::Input>() < 4 || (I::K == 8 && size_of::<I::Input>() == 4 && MR >= 4) {
                    fragments[m] = SubgroupValue::from_prefix::<32>(
                        #[inline(always)]
                        |lane| {
                            let offset = unsafe {
                                layout.map_unchecked([
                                    origin[0] + m * 16 + (lane % 16) as usize,
                                    origin[1] + (lane / 16) as usize * (I::K / 2),
                                ])
                            };
                            I::from_a(unsafe { narrow::load_matrix_a(source.offset_elements(offset).as_ptr()) })
                        },
                    );
                    continue;
                }
                SubgroupValue::from_prefix::<32>(
                    #[inline(always)]
                    |lane| {
                        I::from_a(core::array::from_fn(
                            #[inline(always)]
                            |word| {
                                let [r, k] = I::a_cell(lane, (word * (4 / size_of::<I::Input>())) as u32);
                                let offset = unsafe {
                                    layout.map_unchecked([origin[0] + m * 16 + r as usize, origin[1] + k as usize])
                                };
                                unsafe { source.cast::<u32>().get(RelativeOffset::Bytes(offset)) }
                            },
                        ))
                    },
                )
            };
        }
        fragments
    }
    /// Load a transposed 16-bit A tile without materializing a second shared tile.
    /// # Safety
    /// Full visible shared-memory tiles and convergent subgroups; each mapped
    /// eight-element M segment is contiguous and 16-byte aligned. The atom uses
    /// 16-bit inputs. CUDA loads require addresses in the block's shared memory.
    #[inline(always)]
    pub unsafe fn load_a_transposed_mapped(
        &self,
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> [SubgroupValue<I::A>; MR] {
        const {
            assert!(size_of::<I::Input>() == 2);
        }
        core::array::from_fn(
            #[inline(always)]
            |m| {
                SubgroupValue::from_prefix::<32>(
                    #[inline(always)]
                    |lane| {
                        #[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
                        {
                            let offset = unsafe {
                                layout.map_unchecked([
                                    origin[0] + m * 16 + 8 * ((lane as usize / 8) % 2),
                                    origin[1] + 8 * (lane as usize / 16) + lane as usize % 8,
                                ])
                            };
                            I::from_a(unsafe {
                                narrow::load_matrix_b_pair::<false>(source.offset_elements(offset).as_ptr())
                            })
                        }
                        #[cfg(not(all(clumsy_cuda, target_feature = "sm_75")))]
                        I::from_a(core::array::from_fn(
                            #[inline(always)]
                            |word| {
                                let [r, k] = I::a_cell(lane, (word * 2) as u32);
                                let lo = unsafe {
                                    layout.map_unchecked([origin[0] + m * 16 + r as usize, origin[1] + k as usize])
                                };
                                let hi = unsafe {
                                    layout.map_unchecked([origin[0] + m * 16 + r as usize, origin[1] + k as usize + 1])
                                };
                                unsafe {
                                    u32::from(source.cast::<u16>().get(RelativeOffset::Bytes(lo)))
                                        | (u32::from(source.cast::<u16>().get(RelativeOffset::Bytes(hi))) << 16)
                                }
                            },
                        ))
                    },
                )
            },
        )
    }
    /// Load B through a byte mapping. Native m16n8 uses LDSM for contiguous K;
    /// only half/BF16 can also use its 16-bit transpose for row-major B.
    /// # Safety
    /// Complete visible shared tiles and convergent full subgroups. With
    /// CONTIGUOUS_K, each 16-byte K segment is contiguous and aligned.
    /// Row-major half/BF16 instead requires contiguous aligned eight-column rows.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "explicit unrolled fragment slots shared with native LDSM branches"
    )]
    pub unsafe fn load_b_mapped<const CONTIGUOUS_K: bool>(
        &self,
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> [SubgroupValue<I::B>; NR] {
        let mut fragments = [SubgroupValue::splat_prefix::<32>(I::from_b([0; 2])); NR];
        #[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
        if NR.is_multiple_of(2) && (CONTIGUOUS_K && I::K * size_of::<I::Input>() == 32 || size_of::<I::Input>() == 2) {
            // Each half-warp supplies one adjacent B fragment's two matrices.
            #[rustc_unroll(full)]
            for pair in 0..NR / 2 {
                let words = SubgroupValue::from_prefix::<32>(
                    #[inline(always)]
                    |lane| {
                        let cell = if CONTIGUOUS_K {
                            [
                                origin[0] + (lane % 16 / 8) as usize * (I::K / 2),
                                origin[1] + pair * 16 + (lane / 16 * 8 + lane % 8) as usize,
                            ]
                        } else {
                            [
                                origin[0] + (lane % 16) as usize,
                                origin[1] + pair * 16 + (lane / 16 * 8) as usize,
                            ]
                        };
                        let offset = unsafe { layout.map_unchecked(cell) };
                        unsafe { narrow::load_matrix_b_pair::<CONTIGUOUS_K>(source.offset_elements(offset).as_ptr()) }
                    },
                );
                fragments[2 * pair] = words.map(
                    #[inline(always)]
                    |v| I::from_b([v[0], v[1]]),
                );
                fragments[2 * pair + 1] = words.map(
                    #[inline(always)]
                    |v| I::from_b([v[2], v[3]]),
                );
            }
            return fragments;
        }
        #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
        for n in 0..NR {
            // A common loop backedge lets native fragment slots fully unroll;
            // an addressable B array otherwise forces local-memory pipeline copies.
            fragments[n] = SubgroupValue::from_prefix::<32>(
                #[inline(always)]
                |lane| {
                    #[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
                    if CONTIGUOUS_K && I::K * size_of::<I::Input>() == 32 {
                        let lane = lane % 16;
                        let offset = unsafe {
                            layout.map_unchecked([
                                origin[0] + (lane / 8) as usize * (I::K / 2),
                                origin[1] + n * 8 + (lane % 8) as usize,
                            ])
                        };
                        return I::from_b(unsafe { narrow::load_matrix_b(source.offset_elements(offset).as_ptr()) });
                    }
                    #[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
                    if !CONTIGUOUS_K && size_of::<I::Input>() == 2 {
                        let offset =
                            unsafe { layout.map_unchecked([origin[0] + (lane % 16) as usize, origin[1] + n * 8]) };
                        return I::from_b(unsafe {
                            narrow::load_matrix_b_transposed(source.offset_elements(offset).as_ptr())
                        });
                    }
                    I::from_b(core::array::from_fn(
                        #[inline(always)]
                        |word| {
                            let width = size_of::<I::Input>();
                            let [k, c] = I::b_cell(lane, (word * (4 / width)) as u32);
                            if CONTIGUOUS_K || width == 4 {
                                let offset = unsafe {
                                    layout.map_unchecked([origin[0] + k as usize, origin[1] + n * 8 + c as usize])
                                };
                                unsafe { source.cast::<u32>().get(RelativeOffset::Bytes(offset)) }
                            } else {
                                let mut packed = 0u32;
                                for e in 0..4 / width {
                                    let [k, c] = I::b_cell(lane, (word * (4 / width) + e) as u32);
                                    let offset = unsafe {
                                        layout.map_unchecked([origin[0] + k as usize, origin[1] + n * 8 + c as usize])
                                    };
                                    let p = source.offset_elements(offset);
                                    let bits = if width == 2 {
                                        unsafe { p.cast::<u16>().load::<u16>() as u32 }
                                    } else {
                                        unsafe { p.load::<u8>() as u32 }
                                    };
                                    packed |= bits << (e * width * 8);
                                }
                                packed
                            }
                        },
                    ))
                },
            );
        }
        fragments
    }
    /// # Safety
    /// The lower 32 lanes execute convergently with fragments satisfying [`MmaAtom::mma`].
    #[inline(always)]
    pub unsafe fn accumulate(
        &self,
        c: &mut [[SubgroupValue<I::C>; NR]; MR],
        a: [SubgroupValue<I::A>; MR],
        b: [SubgroupValue<I::B>; NR],
    ) {
        #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
        for m in 0..MR {
            unsafe { I::mma_row(a[m], &b, &mut c[m]) };
        }
    }
    /// Store C fragments using a pitch and origin in output elements.
    /// # Safety
    /// Every addressed element must satisfy [`Memory::store`] for O. Lane
    /// destinations must not overlap, and offset calculations must not overflow.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "explicit unrolled fragment-to-output address mapping"
    )]
    pub unsafe fn store<O: MemoryValue>(
        &self,
        c: &[[SubgroupValue<I::C>; NR]; MR],
        output: &impl Memory<O, Access: Writable>,
        pitch: usize,
        origin: [usize; 2],
    ) where
        I::Output: CastImpl<O>,
    {
        unsafe { self.store_rows::<false, _>(c, output, pitch, origin, usize::MAX) }
    }
    /// Store a fragment tile with an optional upper bound on output rows.
    /// # Safety
    /// The obligations of store() apply to every unmasked destination.
    #[inline(always)]
    #[allow(
        clippy::needless_range_loop,
        reason = "explicit unrolled fragment-to-output address mapping"
    )]
    pub(crate) unsafe fn store_rows<const MASK_M: bool, O: MemoryValue>(
        &self,
        c: &[[SubgroupValue<I::C>; NR]; MR],
        output: &impl Memory<O, Access: Writable>,
        pitch: usize,
        origin: [usize; 2],
        rows: usize,
    ) where
        I::Output: CastImpl<O>,
    {
        #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
        for m in 0..MR {
            #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
            for n in 0..NR {
                c[m][n].for_each(
                    #[inline(always)]
                    |lane, fragment| {
                        let values = I::output(fragment);
                        #[cfg_attr(any(clumsy_cuda, clumsy_spirv), rustc_unroll(full))]
                        for i in 0..4 {
                            let [r, col] = I::c_cell(lane, i);
                            let row = origin[0] + m * I::M + r as usize;
                            if !MASK_M || row < rows {
                                unsafe {
                                    output.set(
                                        row * pitch + origin[1] + n * I::N + col as usize,
                                        values[i as usize].conv::<O>(),
                                    );
                                }
                            }
                        }
                    },
                );
            }
        }
    }
}

/// TF32 with round-to-nearest, ties-to-even input conversion.
/// Storage and accumulation remain F32.
#[derive(Clone, Copy, Debug)]
pub struct Tf32Rne;
impl Tf32Rne {
    #[inline(always)]
    pub fn convert(value: f32) -> u32 {
        let bits = value.to_bits();
        if value.is_finite() {
            bits.wrapping_add(0xfff + ((bits >> 13) & 1)) & !0x1fff
        } else {
            bits
        }
    }
}
impl MmaAtom for Tf32Rne {
    const IMPLEMENTATION: crate::image::MmaImplementation = Tf32Rna::IMPLEMENTATION;
    const M: usize = 16;
    const N: usize = 8;
    const K: usize = 8;
    type Input = f32;
    type Output = f32;
    type A = [u32; 4];
    type B = [u32; 2];
    type C = [f32; 4];
    #[inline(always)]
    fn a_cell(l: u32, i: u32) -> [u32; 2] {
        Tf32Rna::a_cell(l, i)
    }
    #[inline(always)]
    fn b_cell(l: u32, i: u32) -> [u32; 2] {
        Tf32Rna::b_cell(l, i)
    }
    #[inline(always)]
    fn c_cell(l: u32, i: u32) -> [u32; 2] {
        Tf32Rna::c_cell(l, i)
    }
    #[inline(always)]
    fn from_a(v: [u32; 4]) -> Self::A {
        v.map(
            #[inline(always)]
            |x| Self::convert(f32::from_bits(x)),
        )
    }
    #[inline(always)]
    fn from_b(v: [u32; 2]) -> Self::B {
        v.map(
            #[inline(always)]
            |x| Self::convert(f32::from_bits(x)),
        )
    }
    #[inline(always)]
    fn zero() -> Self::C {
        [0.; 4]
    }
    #[inline(always)]
    fn output(v: Self::C) -> [f32; 4] {
        v
    }
    #[inline(always)]
    fn unpack(word: u32, _: usize) -> f32 {
        f32::from_bits(word)
    }
    #[inline(always)]
    unsafe fn mma(
        a: SubgroupValue<Self::A>,
        b: SubgroupValue<Self::B>,
        c: SubgroupValue<Self::C>,
    ) -> SubgroupValue<Self::C> {
        unsafe { Tf32Rna::mma(a, b, c) }
    }
}
