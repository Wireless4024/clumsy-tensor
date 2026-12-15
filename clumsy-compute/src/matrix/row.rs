//! Row-oriented native tiles. AMD computes B^T A^T and interprets C transposed,
//! leaving each lane's accumulator in logical row order for the entire chain.
//! Hardware-coordinate references: ROCm/rocm-libraries eb9b307c4d56d5df63bd3bc60603d33aaa3abbc5,
//! CK warp_gemm_attribute_{wmma,mfma}.hpp and WMMA/MFMA implementation traits.
//! Layout interpretation and gfx11 C-to-A handoff adapted to Rust/SubgroupValue.
//! Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
//! MIT-licensed portions; see LICENSE-CK and THIRD_PARTY_NOTICES.md.
use super::{
    Mapping,
    MatrixEngine,
    Memory,
    SubgroupValue,
    SubgroupWidth,
    Width,
    Writable,
};
use crate::{
    BF16,
    FusedMulAdd,
    memory::RelativeOffset,
};
use core::marker::PhantomData;

pub struct Rdna3;
pub struct Rdna4<T = BF16>(PhantomData<T>);
pub struct Cdna;
/// Operand encoding; FP16 and BF16 share the gfx12 register coordinates, not the instruction.
#[doc(hidden)]
pub trait HalfOperand: crate::memory::MemoryValue {
    fn encode(value: f32) -> u16;
    fn decode(bits: u16) -> f32;
    #[cfg(clumsy_hip)]
    unsafe fn gfx12(a: [u32; 4], b: [u32; 4], c: [f32; 8]) -> [f32; 8];
}
macro_rules! operand {
    ($t:ty, $wmma:ident) => {
        impl HalfOperand for $t {
            #[inline(always)]
            fn encode(value: f32) -> u16 {
                Self::from_f32(value).to_bits()
            }
            #[inline(always)]
            fn decode(bits: u16) -> f32 {
                Self::from_bits(bits).to_f32()
            }
            #[cfg(clumsy_hip)]
            #[inline(always)]
            unsafe fn gfx12(a: [u32; 4], b: [u32; 4], c: [f32; 8]) -> [f32; 8] {
                unsafe { clumsy_gpu_intrinsics::amdgpu::$wmma(a, b, c) }
            }
        }
    };
}
operand!(crate::F16, wmma_f32_16x16x16_f16);
operand!(BF16, wmma_f32_16x16x16_bf16);
/// Physical registers and coordinates of a row-oriented 16x16x16 product.
#[doc(hidden)]
pub trait Format {
    type Input: HalfOperand;
    const KIND: u8;
    const GROUP: usize;
    const VALUES: usize;
    type Operand: Copy + Default + AsRef<[u32]> + AsMut<[u32]>;
    type Acc: Copy + Default + AsRef<[f32]> + AsMut<[f32]>;
    fn column(lane: u32, i: usize) -> usize;
    #[cfg(clumsy_hip)]
    unsafe fn instruction(a: Self::Operand, b: Self::Operand, c: Self::Acc) -> Self::Acc;
}
impl Format for Rdna3 {
    type Input = BF16;
    const KIND: u8 = 1;
    const GROUP: usize = 16;
    const VALUES: usize = 8;
    type Operand = [u32; 8];
    type Acc = [f32; 8];
    #[inline(always)]
    fn column(lane: u32, i: usize) -> usize {
        2 * i + lane as usize / 16
    }
    #[cfg(clumsy_hip)]
    #[inline(always)]
    unsafe fn instruction(a: Self::Operand, b: Self::Operand, c: Self::Acc) -> Self::Acc {
        unsafe { clumsy_gpu_intrinsics::amdgpu::wmma_f32_16x16x16_bf16_gfx11(a, b, c) }
    }
}
impl<T: HalfOperand> Format for Rdna4<T> {
    type Input = T;
    const KIND: u8 = 2;
    const GROUP: usize = 8;
    const VALUES: usize = 8;
    type Operand = [u32; 4];
    type Acc = [f32; 8];
    #[inline(always)]
    fn column(lane: u32, i: usize) -> usize {
        8 * (lane as usize / 16) + i
    }
    #[cfg(clumsy_hip)]
    #[inline(always)]
    unsafe fn instruction(a: Self::Operand, b: Self::Operand, c: Self::Acc) -> Self::Acc {
        unsafe { T::gfx12(a, b, c) }
    }
}
impl Format for Cdna {
    type Input = BF16;
    const KIND: u8 = 3;
    const GROUP: usize = 4;
    const VALUES: usize = 4;
    type Operand = [u32; 2];
    type Acc = [f32; 4];
    #[inline(always)]
    fn column(lane: u32, i: usize) -> usize {
        4 * (lane as usize / 16) + i
    }
    #[cfg(clumsy_hip)]
    #[inline(always)]
    unsafe fn instruction(a: Self::Operand, b: Self::Operand, c: Self::Acc) -> Self::Acc {
        unsafe { clumsy_gpu_intrinsics::amdgpu::mfma_f32_16x16x16bf16_1k::<0, 0, 0>(a, b, c) }
    }
}

/// Opaque row-oriented engine. HARDWARE=false widens operands and uses F32 FMA;
/// host execution also emulates the selected hardware distribution, not a
/// different attention algorithm. L matches the format's complete native subgroup.
pub struct RowEngine<F, const L: usize, const HARDWARE: bool>(PhantomData<F>);
pub type Rdna3Bf16 = RowEngine<Rdna3, 32, true>;
pub type Rdna4Bf16 = RowEngine<Rdna4, 32, true>;
#[cfg(any(clumsy_host, clumsy_hip))]
pub(crate) type Rdna4Half<T> = RowEngine<Rdna4<T>, 32, true>;

#[cfg(any(clumsy_host, clumsy_hip))]
#[inline(always)]
unsafe fn load_k_packet_lane<const K_FIRST: bool>(
    source: &impl Memory<u8>,
    layout: &impl Mapping<Input = [usize; 2], Output = usize>,
    [outer, k]: [usize; 2],
    lane: u32,
) -> [u32; 4] {
    let outer = outer + lane as usize % 16;
    let k = k + 8 * (lane as usize / 16);
    let offset = unsafe { layout.map_unchecked(if K_FIRST { [k, outer] } else { [outer, k] }) };
    unsafe {
        source
            .offset_elements(offset)
            .load_aligned::<crate::Simd128<u32>>()
            .into_buffer()
    }
}

#[cfg(any(clumsy_host, clumsy_hip))]
impl<T: HalfOperand> Rdna4Half<T> {
    /// Load eight consecutive K values per lane, for A or column-major B.
    /// `K_FIRST` selects `[k, column]` rather than `[row, k]` in the byte map.
    ///
    /// # Safety
    /// The complete 16×16 fragment is visible. Each eight-element K group is
    /// contiguous and 16-byte aligned after applying the byte mapping.
    #[inline(always)]
    pub(crate) unsafe fn load_k_packet<const K_FIRST: bool>(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        [outer, k]: [usize; 2],
    ) -> SubgroupValue<[u32; 4], 32> {
        SubgroupValue::from_fn(
            #[inline(always)]
            |lane| unsafe { load_k_packet_lane::<K_FIRST>(source, &layout, [outer, k], lane) },
        )
    }

    /// Four interleaved N fragments: lane `x` fetches columns `4*x..4*x+4`
    /// of each K row. Their accumulator columns must use the same permutation.
    ///
    /// # Safety
    /// The complete 16×64 B panel is visible. Every four-column group is
    /// contiguous and 8-byte aligned even after applying the LDS mapping.
    #[inline(always)]
    pub(crate) unsafe fn load_b_interleaved4(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        [k, col]: [usize; 2],
    ) -> [SubgroupValue<[u32; 4], 32>; 4] {
        #[inline(always)]
        fn column<const J: usize>(rows: [u64; 8]) -> [u32; 4] {
            #[inline(always)]
            fn pair<const J: usize>(lo: u64, hi: u64) -> u32 {
                let lo = (lo >> (32 * (J / 2))) as u32;
                let hi = (hi >> (32 * (J / 2))) as u32;
                cfg_if::cfg_if! {
                    if #[cfg(clumsy_hip)] {
                        // Bytes 0..3 select lo, 4..7 select hi. Each selector packs
                        // one unchanged halfword from each row into a K pair.
                        // SAFETY: the native engine requires gfx12 WMMA, which
                        // also supports this lane-local byte permutation.
                        unsafe {
                            clumsy_gpu_intrinsics::amdgpu::perm(
                                hi,
                                lo,
                                if J % 2 == 0 { 0x05040100 } else { 0x07060302 },
                            )
                        }
                    } else {
                        if J % 2 == 0 { (lo & 0xffff) | (hi << 16) } else { (lo >> 16) | (hi & 0xffff0000) }
                    }
                }
            }
            [
                pair::<J>(rows[0], rows[1]),
                pair::<J>(rows[2], rows[3]),
                pair::<J>(rows[4], rows[5]),
                pair::<J>(rows[6], rows[7]),
            ]
        }
        let rows = SubgroupValue::<_, 32>::from_fn(
            #[inline(always)]
            |lane| {
                let x = col + 4 * (lane as usize % 16);
                let k = k + 8 * (lane as usize / 16);
                let load = |i| unsafe {
                    let offset = layout.map_unchecked([k + i, x]);
                    source.offset_elements(offset).load_aligned::<u64>()
                };
                [load(0), load(1), load(2), load(3), load(4), load(5), load(6), load(7)]
            },
        );
        [
            rows.map(column::<0>),
            rows.map(column::<1>),
            rows.map(column::<2>),
            rows.map(column::<3>),
        ]
    }
}

pub type CdnaBf16 = RowEngine<Cdna, 64, true>;
pub type AluBf16 = RowEngine<Rdna4, 32, false>;
#[cfg(clumsy_hip)]
#[doc(hidden)]
pub struct Select<const KIND: u8>;
#[cfg(clumsy_hip)]
#[doc(hidden)]
pub trait Selection {
    type Engine: MatrixEngine;
}
#[cfg(clumsy_hip)]
impl Selection for Select<0> {
    #[cfg(all(clumsy_hip, not(clumsy_amdgpu_wave = "32")))]
    type Engine = RowEngine<Cdna, 64, false>;
    #[cfg(not(all(clumsy_hip, not(clumsy_amdgpu_wave = "32"))))]
    type Engine = AluBf16;
}
#[cfg(clumsy_hip)]
impl Selection for Select<1> {
    type Engine = Rdna3Bf16;
}
#[cfg(clumsy_hip)]
impl Selection for Select<2> {
    type Engine = Rdna4Bf16;
}
#[cfg(clumsy_hip)]
impl Selection for Select<3> {
    type Engine = CdnaBf16;
}

#[inline(always)]
fn pack<T: HalfOperand>(a: f32, b: f32) -> u32 {
    u32::from(T::encode(a)) | (u32::from(T::encode(b)) << 16)
}
#[inline(always)]
fn unpack<T: HalfOperand>(word: u32, i: usize) -> f32 {
    T::decode((word >> (16 * (i % 2))) as u16)
}

#[doc(hidden)]
pub trait FullSubgroup<const L: usize>: SubgroupWidth
where
    Width<L>: SubgroupWidth,
{
    unsafe fn gather<T: crate::subgroup::ShuffleValue>(
        v: SubgroupValue<T, L>,
        source: SubgroupValue<u32, L>,
    ) -> SubgroupValue<T, L>;
}
macro_rules! full_subgroup {
    ($lanes:literal) => {
        impl FullSubgroup<$lanes> for Width<$lanes> {
            #[inline(always)]
            unsafe fn gather<T: crate::subgroup::ShuffleValue>(
                v: SubgroupValue<T, $lanes>,
                source: SubgroupValue<u32, $lanes>,
            ) -> SubgroupValue<T, $lanes> {
                unsafe { v.shuffle::<$lanes>(SubgroupValue::full_mask(), source) }
            }
        }
    };
}
full_subgroup!(32);
#[cfg(not(any(clumsy_cuda, clumsy_spirv)))]
full_subgroup!(64);
#[inline(always)]
unsafe fn gather<T: crate::subgroup::ShuffleValue, const L: usize>(
    v: SubgroupValue<T, L>,
    source: SubgroupValue<u32, L>,
) -> SubgroupValue<T, L>
where
    Width<L>: FullSubgroup<L>,
{
    unsafe { Width::<L>::gather(v, source) }
}

unsafe impl<F: Format, const L: usize, const HARDWARE: bool> MatrixEngine for RowEngine<F, L, HARDWARE>
where
    Width<L>: FullSubgroup<L>,
{
    const M: usize = 16;
    const N: usize = 16;
    const K: usize = 16;
    const LANES: usize = L;
    type Input = F::Input;
    type A = SubgroupValue<F::Operand, L>;
    type B<const T: usize> = [SubgroupValue<F::Operand, L>; T];
    type Acc<const T: usize> = [SubgroupValue<F::Acc, L>; T];
    type Rows = SubgroupValue<[f32; 1], L>;
    #[inline(always)]
    fn zero<const T: usize>() -> Self::Acc<T> {
        const {
            assert!(L * F::VALUES == 256 && (F::KIND != 1 || L == 32));
        }
        [SubgroupValue::splat(F::Acc::default()); T]
    }
    #[inline(always)]
    unsafe fn load_a(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A {
        SubgroupValue::from_fn(
            #[inline(always)]
            |lane| {
                let mut a = F::Operand::default();
                for (word, value) in a.as_mut().iter_mut().enumerate() {
                    let k = if F::KIND == 1 {
                        word * 2
                    } else {
                        F::GROUP * (lane as usize / 16) + word * 2
                    };
                    let offset = unsafe { layout.map_unchecked([origin[0] + lane as usize % 16, origin[1] + k]) };
                    *value = unsafe { source.cast::<u32>().get(RelativeOffset::Bytes(offset)) };
                }
                a
            },
        )
    }
    #[inline(always)]
    unsafe fn load_a_transposed(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A {
        SubgroupValue::from_fn(
            #[inline(always)]
            |lane| {
                let mut a = F::Operand::default();
                for (word, value) in a.as_mut().iter_mut().enumerate() {
                    let k = if F::KIND == 1 {
                        word * 2
                    } else {
                        F::GROUP * (lane as usize / 16) + word * 2
                    };
                    let lo = unsafe { layout.map_unchecked([origin[0] + lane as usize % 16, origin[1] + k]) };
                    let hi = unsafe { layout.map_unchecked([origin[0] + lane as usize % 16, origin[1] + k + 1]) };
                    *value = unsafe {
                        u32::from(source.cast::<u16>().get(RelativeOffset::Bytes(lo)))
                            | (u32::from(source.cast::<u16>().get(RelativeOffset::Bytes(hi))) << 16)
                    };
                }
                a
            },
        )
    }
    #[cfg(clumsy_hip)]
    #[inline(always)]
    unsafe fn load_a_packet(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A {
        if HARDWARE && L == 32 && F::KIND == 2 && F::KIND == clumsy_gpu_intrinsics::amdgpu::BF16_MATRIX_KIND {
            SubgroupValue::from_fn(
                #[inline(always)]
                |lane| {
                    let words = unsafe { load_k_packet_lane::<false>(source, &layout, origin, lane) };
                    let mut operand = F::Operand::default();
                    operand.as_mut().copy_from_slice(&words);
                    operand
                },
            )
        } else {
            unsafe { Self::load_a(source, layout, origin) }
        }
    }
    #[inline(always)]
    unsafe fn load_b<const T: usize, const CK: bool>(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::B<T> {
        let mut b = [SubgroupValue::splat(F::Operand::default()); T];
        for n in 0..T {
            b[n] = SubgroupValue::from_fn(
                #[inline(always)]
                |lane| {
                    let mut b = F::Operand::default();
                    for (word, value) in b.as_mut().iter_mut().enumerate() {
                        let k = if F::KIND == 1 {
                            word * 2
                        } else {
                            F::GROUP * (lane as usize / 16) + word * 2
                        };
                        let col = origin[1] + n * 16 + lane as usize % 16;
                        let offset = unsafe { layout.map_unchecked([origin[0] + k, col]) };
                        *value = if CK {
                            unsafe { source.cast::<u32>().get(RelativeOffset::Bytes(offset)) }
                        } else {
                            let next = unsafe { layout.map_unchecked([origin[0] + k + 1, col]) };
                            unsafe {
                                source.cast::<u16>().get(RelativeOffset::Bytes(offset)) as u32
                                    | ((source.cast::<u16>().get(RelativeOffset::Bytes(next)) as u32) << 16)
                            }
                        };
                    }
                    b
                },
            );
        }
        b
    }
    #[cfg(clumsy_hip)]
    #[inline(always)]
    unsafe fn load_b_k_packet<const T: usize>(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::B<T> {
        if HARDWARE && L == 32 && F::KIND == 2 && F::KIND == clumsy_gpu_intrinsics::amdgpu::BF16_MATRIX_KIND {
            let mut b = [SubgroupValue::splat(F::Operand::default()); T];
            for (n, operand) in b.iter_mut().enumerate() {
                *operand = SubgroupValue::from_fn(
                    #[inline(always)]
                    |lane| {
                        let words = unsafe {
                            load_k_packet_lane::<true>(source, &layout, [origin[1] + n * 16, origin[0]], lane)
                        };
                        let mut operand = F::Operand::default();
                        operand.as_mut().copy_from_slice(&words);
                        operand
                    },
                );
            }
            b
        } else {
            unsafe { Self::load_b::<T, true>(source, layout, origin) }
        }
    }
    #[inline(always)]
    unsafe fn accumulate<const T: usize>(c: &mut Self::Acc<T>, a: Self::A, b: Self::B<T>) {
        #[cfg(clumsy_hip)]
        if HARDWARE && F::KIND == clumsy_gpu_intrinsics::amdgpu::BF16_MATRIX_KIND {
            for n in 0..T {
                c[n] = a
                    .zip(
                        b[n],
                        #[inline(always)]
                        |a, b| (a, b),
                    )
                    .zip(
                        c[n],
                        #[inline(always)]
                        |(a, b), c| unsafe { F::instruction(b, a, c) },
                    );
            }
            return;
        }
        for k in 0..16 {
            let word = k % F::GROUP / 2;
            let av = unsafe {
                gather(
                    a.map(
                        #[inline(always)]
                        |v| v.as_ref()[word],
                    ),
                    SubgroupValue::from_fn(
                        #[inline(always)]
                        |lane| lane % 16 + 16 * (k / F::GROUP) as u32,
                    ),
                )
            }
            .map(
                #[inline(always)]
                |v| unpack::<F::Input>(v, k),
            );
            for n in 0..T {
                for i in 0..F::VALUES {
                    let bv = unsafe {
                        gather(
                            b[n].map(
                                #[inline(always)]
                                |v| v.as_ref()[word],
                            ),
                            SubgroupValue::from_fn(
                                #[inline(always)]
                                |lane| F::column(lane, i) as u32 + 16 * (k / F::GROUP) as u32,
                            ),
                        )
                    }
                    .map(
                        #[inline(always)]
                        |v| unpack::<F::Input>(v, k),
                    );
                    c[n].zip_mut(
                        av.zip(
                            bv,
                            #[inline(always)]
                            |a, b| (a, b),
                        ),
                        #[inline(always)]
                        |_, v, (a, b)| {
                            v.as_mut()[i] = FusedMulAdd::mul_add(a, b, v.as_ref()[i]);
                        },
                    );
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn narrow<const T: usize>(c: &Self::Acc<T>, column: usize) -> Self::A {
        let index = column / 16;
        assert!(index < T);
        // Select values from constant-indexed fragments; dynamic indexing keeps
        // the accumulator aggregate in addressable private memory on GPUs.
        let mut values = c[0];
        #[rustc_unroll(full)]
        for n in 1..T {
            if n == index {
                values = c[n];
            }
        }
        if F::KIND == 1 {
            // Gfx11 stores alternating columns, but A requires the full row in
            // both half-waves. Exchange narrowed pairs, then interleave by value.
            let mut result = SubgroupValue::<F::Operand, L>::splat(F::Operand::default());
            for word in 0..4 {
                let local = values.map(
                    #[inline(always)]
                    |v| pack::<F::Input>(v.as_ref()[2 * word], v.as_ref()[2 * word + 1]),
                );
                let peer = unsafe {
                    gather(
                        local,
                        SubgroupValue::from_fn(
                            #[inline(always)]
                            |lane| lane ^ 16,
                        ),
                    )
                };
                result.zip_mut(
                    local.zip(
                        peer,
                        #[inline(always)]
                        |a, b| (a, b),
                    ),
                    #[inline(always)]
                    |lane, v, (a, b)| {
                        let (even, odd) = if lane < 16 { (a, b) } else { (b, a) };
                        v.as_mut()[2 * word] = (even & 0xffff) | (odd << 16);
                        v.as_mut()[2 * word + 1] = (even >> 16) | (odd & 0xffff0000);
                    },
                );
            }
            result
        } else {
            values.map(
                #[inline(always)]
                |v| {
                    let mut a = F::Operand::default();
                    for (i, word) in a.as_mut().iter_mut().enumerate() {
                        *word = pack::<F::Input>(v.as_ref()[2 * i], v.as_ref()[2 * i + 1]);
                    }
                    a
                },
            )
        }
    }
    #[inline(always)]
    unsafe fn store_narrowed<const T: usize, const UNROLL: bool>(
        c: &Self::Acc<T>,
        destination: &impl Memory<u8, Access: Writable>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) {
        super::for_each_index::<UNROLL>(
            T,
            #[inline(always)]
            |n| {
                c[n].for_each(
                    #[inline(always)]
                    |lane, values| {
                        let row = origin[0] + lane as usize % 16;
                        if F::KIND == 1 {
                            // Gfx11 owns alternating columns; adjacent values are on
                            // different lanes, so this adapter keeps scalar stores.
                            super::for_each_index::<UNROLL>(
                                F::VALUES,
                                #[inline(always)]
                                |i| unsafe {
                                    let col = origin[1] + n * 16 + F::column(lane, i);
                                    destination
                                        .offset_elements(layout.map_unchecked([row, col]))
                                        .cast::<u16>()
                                        .store(F::Input::encode(values.as_ref()[i]));
                                },
                            );
                        } else {
                            super::for_each_index::<UNROLL>(
                                F::VALUES / 2,
                                #[inline(always)]
                                |pair| unsafe {
                                    let i = pair * 2;
                                    let col = origin[1] + n * 16 + F::column(lane, i);
                                    destination
                                        .offset_elements(layout.map_unchecked([row, col]))
                                        .cast::<u32>()
                                        .store(pack::<F::Input>(values.as_ref()[i], values.as_ref()[i + 1]));
                                },
                            );
                        }
                    },
                );
            },
        );
    }
    #[inline(always)]
    fn for_each<const T: usize, const UNROLL: bool>(c: &Self::Acc<T>, mut f: impl FnMut([usize; 2], f32)) {
        super::for_each_index::<UNROLL>(
            T,
            #[inline(always)]
            |n| {
                c[n].for_each(
                    #[inline(always)]
                    |lane, v| {
                        super::for_each_index::<UNROLL>(
                            F::VALUES,
                            #[inline(always)]
                            |i| {
                                f([lane as usize % 16, n * 16 + F::column(lane, i)], v.as_ref()[i]);
                            },
                        );
                    },
                );
            },
        );
    }
    #[inline(always)]
    fn for_each_mut<const T: usize, const UNROLL: bool>(c: &mut Self::Acc<T>, f: impl Fn([usize; 2], &mut f32)) {
        super::for_each_index::<UNROLL>(
            T,
            #[inline(always)]
            |n| {
                c[n].for_each_mut(
                    #[inline(always)]
                    |lane, v| {
                        super::for_each_index::<UNROLL>(
                            F::VALUES,
                            #[inline(always)]
                            |i| {
                                f([lane as usize % 16, n * 16 + F::column(lane, i)], &mut v.as_mut()[i]);
                            },
                        );
                    },
                );
            },
        );
    }
    #[inline(always)]
    fn for_each_pair_mut<const T: usize, const UNROLL: bool>(
        c: &mut Self::Acc<T>,
        other: &Self::Acc<T>,
        f: impl Fn([usize; 2], &mut f32, f32),
    ) {
        super::for_each_index::<UNROLL>(
            T,
            #[inline(always)]
            |n| {
                c[n].zip_mut(
                    other[n],
                    #[inline(always)]
                    |lane, values, other| {
                        super::for_each_index::<UNROLL>(
                            F::VALUES,
                            #[inline(always)]
                            |i| {
                                f(
                                    [lane as usize % 16, n * 16 + F::column(lane, i)],
                                    &mut values.as_mut()[i],
                                    other.as_ref()[i],
                                );
                            },
                        );
                    },
                );
            },
        );
    }
    #[inline(always)]
    fn accumulator_slot([row, col]: [usize; 2]) -> [usize; 2] {
        let x = col % 16;
        let (lane, element) = if F::KIND == 1 {
            (x % 2, x / 2)
        } else {
            (x / F::VALUES, x % F::VALUES)
        };
        [row + 16 * lane, F::VALUES * (col / 16) + element]
    }
    #[inline(always)]
    fn load_rows(f: impl Fn(usize) -> f32) -> Self::Rows {
        SubgroupValue::from_fn(
            #[inline(always)]
            |lane| [f(lane as usize % 16)],
        )
    }
    #[inline(always)]
    fn fold_rows<const T: usize>(rows: &mut Self::Rows, c: &Self::Acc<T>, f: impl Fn(f32, f32) -> f32) {
        for n in 0..T {
            rows.zip_mut(
                c[n],
                #[inline(always)]
                |_, r, v| {
                    for i in 0..F::VALUES {
                        r[0] = f(r[0], v.as_ref()[i]);
                    }
                },
            );
        }
    }
    #[inline(always)]
    fn sum_rows_scaled<const T: usize>(rows: &mut Self::Rows, c: &Self::Acc<T>, scale: Self::Rows) {
        const {
            assert!(T > 0);
        }
        for n in 0..T {
            rows.zip_mut(
                c[n].zip(
                    scale,
                    #[inline(always)]
                    |v, s| (v, s),
                ),
                #[inline(always)]
                |_, r, (v, s)| {
                    for i in 0..F::VALUES {
                        r[0] = if n == 0 && i == 0 {
                            r[0].mul_add(s[0], v.as_ref()[i])
                        } else {
                            r[0] + v.as_ref()[i]
                        };
                    }
                },
            );
        }
    }
    #[inline(always)]
    unsafe fn reduce_rows(rows: &mut Self::Rows, f: impl Fn(f32, f32) -> f32) {
        let mut reduced = rows.map(
            #[inline(always)]
            |v| v[0],
        );
        let mut offset = 16;
        while offset < L as u32 {
            let peer = unsafe {
                gather(
                    reduced,
                    SubgroupValue::from_fn(
                        #[inline(always)]
                        |lane| lane ^ offset,
                    ),
                )
            };
            reduced = reduced.zip(peer, &f);
            offset *= 2;
        }
        rows.zip_mut(
            reduced,
            #[inline(always)]
            |_, r, v| r[0] = v,
        );
    }
    #[inline(always)]
    fn broadcast_rows<const T: usize>(c: &mut Self::Acc<T>, rows: Self::Rows, f: impl Fn(&mut f32, f32)) {
        for n in 0..T {
            c[n].zip_mut(
                rows,
                #[inline(always)]
                |_, v, r| {
                    for i in 0..F::VALUES {
                        f(&mut v.as_mut()[i], r[0]);
                    }
                },
            );
        }
    }
    #[inline(always)]
    fn add_scaled<const T: usize>(c: &mut Self::Acc<T>, other: &Self::Acc<T>, scale: Self::Rows) {
        for n in 0..T {
            c[n].zip_mut(
                other[n].zip(
                    scale,
                    #[inline(always)]
                    |v, s| (v, s),
                ),
                #[inline(always)]
                |_, c, (v, s)| {
                    for i in 0..F::VALUES {
                        c.as_mut()[i] += v.as_ref()[i] * s[0];
                    }
                },
            );
        }
    }
    #[inline(always)]
    fn for_each_row(rows: Self::Rows, mut f: impl FnMut(usize, f32)) {
        rows.for_each(
            #[inline(always)]
            |lane, v| {
                if lane < 16 {
                    f(lane as usize, v[0]);
                }
            },
        );
    }
}
