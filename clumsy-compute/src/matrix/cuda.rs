//! CUDA's instruction atoms and LDSM tiling stay below the matrix-engine seam.
use super::{
    Mapping,
    MatrixEngine,
    Memory,
    SubgroupValue,
    Writable,
};
use crate::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    FusedMulAdd,
    mma::{
        FloatMma,
        MmaAtom,
        TiledMma,
    },
};

pub trait PackedInput: crate::memory::MemoryValue {
    type Atom: MmaAtom<Input = Self, Output = f32, A = [u32; 4], B = [u32; 2], C = [f32; 4]>;
    fn pair(a: f32, b: f32) -> u32;
}
impl PackedInput for BF16 {
    type Atom = FloatMma<Self, f32>;
    #[inline(always)]
    fn pair(a: f32, b: f32) -> u32 {
        Self::from_f32(a).to_bits() as u32 | ((Self::from_f32(b).to_bits() as u32) << 16)
    }
}
macro_rules! fp8 {
    ($ty:ty) => {
        impl PackedInput for $ty {
            type Atom = FloatMma<Self, f32>;
            #[inline(always)]
            fn pair(a: f32, b: f32) -> u32 {
                Self::from_f32_saturating(a).to_bits() as u32 | ((Self::from_f32_saturating(b).to_bits() as u32) << 8)
            }
        }
    };
}
fp8!(F8E4M3FN);
fp8!(F8E5M2);

/// Packed m16n8 instruction layout. FP8 uses CUDA MMA or qualified gfx12
/// wave32 WMMA, with a software atom elsewhere. Only the lower 32 lanes
/// of a native wave own matrix elements.
pub struct Packed<S>(core::marker::PhantomData<S>);
pub type CudaBf16 = Packed<BF16>;
pub type Fp8E4M3Engine = Packed<F8E4M3FN>;
pub type Fp8E5M2Engine = Packed<F8E5M2>;
#[derive(Clone, Copy)]
pub struct PackedRows(SubgroupValue<[f32; 2]>);
impl super::RowTile for PackedRows {
    #[inline(always)]
    fn splat_row(value: f32) -> Self {
        Self(SubgroupValue::splat_prefix::<32>([value; 2]))
    }
    #[inline(always)]
    fn map_rows(self, f: impl Fn(f32) -> f32) -> Self {
        Self(self.0.map(
            #[inline(always)]
            |x| x.map(&f),
        ))
    }
    #[inline(always)]
    fn zip_rows(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        Self(self.0.zip(
            other.0,
            #[inline(always)]
            |x, y| [f(x[0], y[0]), f(x[1], y[1])],
        ))
    }
    #[inline(always)]
    fn zip_rows_mut(&mut self, other: Self, f: impl Fn(&mut f32, f32)) {
        self.0.zip_mut(
            other.0,
            #[inline(always)]
            |_, x, y| {
                f(&mut x[0], y[0]);
                f(&mut x[1], y[1]);
            },
        );
    }
}
unsafe impl<S: PackedInput> MatrixEngine for Packed<S> {
    const M: usize = 16;
    const N: usize = 8;
    const K: usize = S::Atom::K;
    const LANES: usize = crate::subgroup::DEFAULT_LANES;
    type Input = S;
    type A = [SubgroupValue<[u32; 4]>; 1];
    type B<const T: usize> = [SubgroupValue<[u32; 2]>; T];
    type Acc<const T: usize> = [[SubgroupValue<[f32; 4]>; T]; 1];
    type Rows = PackedRows;
    #[inline(always)]
    fn zero<const T: usize>() -> Self::Acc<T> {
        TiledMma::<S::Atom, 1, T>::new().zero()
    }
    #[inline(always)]
    unsafe fn load_a(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A {
        unsafe { TiledMma::<S::Atom, 1, 1>::new().load_a_mapped(source, layout, origin) }
    }
    #[inline(always)]
    unsafe fn load_b<const T: usize, const CK: bool>(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::B<T> {
        unsafe { TiledMma::<S::Atom, 1, T>::new().load_b_mapped::<CK>(source, layout, origin) }
    }
    #[inline(always)]
    unsafe fn load_a_transposed(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A {
        unsafe { TiledMma::<S::Atom, 1, 1>::new().load_a_transposed_mapped(source, layout, origin) }
    }
    #[inline(always)]
    unsafe fn accumulate<const T: usize>(c: &mut Self::Acc<T>, a: Self::A, b: Self::B<T>) {
        unsafe { TiledMma::<S::Atom, 1, T>::new().accumulate(c, a, b) }
    }
    #[inline(always)]
    unsafe fn narrow<const T: usize>(c: &Self::Acc<T>, column: usize) -> Self::A {
        let chunk = column / 8;
        if size_of::<S>() == 2 {
            return [c[0][chunk].zip(
                c[0][chunk + 1],
                #[inline(always)]
                |x, y| {
                    [
                        S::pair(x[0], x[1]),
                        S::pair(x[2], x[3]),
                        S::pair(y[0], y[1]),
                        S::pair(y[2], y[3]),
                    ]
                },
            )];
        }
        let members = SubgroupValue::splat_prefix::<32>(0xffff_ffff);
        let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
        let low = lanes.map(
            #[inline(always)]
            |lane| lane / 4 * 4 + 2 * (lane % 2),
        );
        let high = low.map(
            #[inline(always)]
            |lane| lane + 1,
        );
        let mut output = SubgroupValue::splat_prefix::<32>([0u32; 4]);
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for half in 0..2 {
            #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
            for row in 0..2 {
                let a = c[0][chunk + 2 * half].map(
                    #[inline(always)]
                    |x| S::pair(x[2 * row], x[2 * row + 1]),
                );
                let b = c[0][chunk + 2 * half + 1].map(
                    #[inline(always)]
                    |x| S::pair(x[2 * row], x[2 * row + 1]),
                );
                let a = unsafe { a.shuffle::<32>(members, low) }.zip(
                    unsafe { a.shuffle::<32>(members, high) },
                    #[inline(always)]
                    |lo, hi| lo | hi << 16,
                );
                let b = unsafe { b.shuffle::<32>(members, low) }.zip(
                    unsafe { b.shuffle::<32>(members, high) },
                    #[inline(always)]
                    |lo, hi| lo | hi << 16,
                );
                output.zip_mut(
                    a.zip(
                        b,
                        #[inline(always)]
                        |a, b| (a, b),
                    ),
                    #[inline(always)]
                    |lane, x, (a, b)| {
                        x[2 * half + row] = if lane % 4 < 2 { a } else { b };
                    },
                );
            }
        }
        [output]
    }
    #[inline(always)]
    unsafe fn store_narrowed<const T: usize, const UNROLL: bool>(
        c: &Self::Acc<T>,
        destination: &impl Memory<u8, Access: Writable>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) {
        const {
            assert!(matches!(size_of::<S>(), 1 | 2));
        }
        super::for_each_index::<UNROLL>(
            T,
            #[inline(always)]
            |n| {
                c[0][n].for_each(
                    #[inline(always)]
                    |lane, values| {
                        super::for_each_index::<UNROLL>(
                            2,
                            #[inline(always)]
                            |pair| {
                                let i = pair * 2;
                                let [row, col] = S::Atom::c_cell(lane, i as u32);
                                let bits = S::pair(values[i], values[i + 1]);
                                unsafe {
                                    let offset = layout
                                        .map_unchecked([origin[0] + row as usize, origin[1] + n * 8 + col as usize]);
                                    let output = destination.offset_elements(offset);
                                    if size_of::<S>() == 2 {
                                        output.cast::<u32>().store(bits);
                                    } else {
                                        output.cast::<u16>().store(bits as u16);
                                    }
                                }
                            },
                        );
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
                c[0][n].for_each(
                    #[inline(always)]
                    |lane, values| {
                        super::for_each_index::<UNROLL>(
                            4,
                            #[inline(always)]
                            |i| {
                                let [r, col] = S::Atom::c_cell(lane, i as u32);
                                f([r as usize, n * 8 + col as usize], values[i]);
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
                c[0][n].for_each_mut(
                    #[inline(always)]
                    |lane, values| {
                        super::for_each_index::<UNROLL>(
                            4,
                            #[inline(always)]
                            |i| {
                                let [r, col] = S::Atom::c_cell(lane, i as u32);
                                f([r as usize, n * 8 + col as usize], &mut values[i]);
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
                c[0][n].zip_mut(
                    other[0][n],
                    #[inline(always)]
                    |lane, values, other| {
                        super::for_each_index::<UNROLL>(
                            4,
                            #[inline(always)]
                            |i| {
                                let [r, col] = S::Atom::c_cell(lane, i as u32);
                                f([r as usize, n * 8 + col as usize], &mut values[i], other[i]);
                            },
                        );
                    },
                );
            },
        );
    }
    #[inline(always)]
    fn accumulator_slot([row, col]: [usize; 2]) -> [usize; 2] {
        [4 * (row % 8) + (col % 8) / 2, 4 * (col / 8) + 2 * (row / 8) + col % 2]
    }
    #[inline(always)]
    fn load_rows(f: impl Fn(usize) -> f32) -> Self::Rows {
        PackedRows(SubgroupValue::from_prefix::<32>(
            #[inline(always)]
            |lane| [f(lane as usize / 4), f(lane as usize / 4 + 8)],
        ))
    }
    #[inline(always)]
    fn fold_rows<const T: usize>(rows: &mut Self::Rows, c: &Self::Acc<T>, f: impl Fn(f32, f32) -> f32) {
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for n in 0..T {
            rows.0.zip_mut(
                c[0][n],
                #[inline(always)]
                |_, r, v| {
                    r[0] = f(f(r[0], v[0]), v[1]);
                    r[1] = f(f(r[1], v[2]), v[3]);
                },
            );
        }
    }
    #[inline(always)]
    fn sum_rows_scaled<const T: usize>(rows: &mut Self::Rows, c: &Self::Acc<T>, scale: Self::Rows) {
        const {
            assert!(T > 0);
        }
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for n in 0..T {
            rows.0.zip_mut(
                c[0][n].zip(
                    scale.0,
                    #[inline(always)]
                    |v, s| (v, s),
                ),
                #[inline(always)]
                |_, r, (v, s)| {
                    r[0] = if n == 0 {
                        FusedMulAdd::mul_add(r[0], s[0], v[0])
                    } else {
                        r[0] + v[0]
                    };
                    r[0] += v[1];
                    r[1] = if n == 0 {
                        FusedMulAdd::mul_add(r[1], s[1], v[2])
                    } else {
                        r[1] + v[2]
                    };
                    r[1] += v[3];
                },
            );
        }
    }
    #[inline(always)]
    unsafe fn reduce_rows(rows: &mut Self::Rows, f: impl Fn(f32, f32) -> f32) {
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for r in 0..2 {
            let reduced = unsafe {
                rows.0
                    .map(
                        #[inline(always)]
                        |x| x[r],
                    )
                    .fold_shuffle_xor::<32>(
                        SubgroupValue::splat_prefix::<32>(0xffff_ffff),
                        2,
                        #[inline(always)]
                        |offset| offset / 2,
                        &f,
                    )
            };
            rows.0.zip_mut(
                reduced,
                #[inline(always)]
                |_, x, v| x[r] = v,
            );
        }
    }
    #[inline(always)]
    fn broadcast_rows<const T: usize>(c: &mut Self::Acc<T>, rows: Self::Rows, f: impl Fn(&mut f32, f32)) {
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for n in 0..T {
            c[0][n].zip_mut(
                rows.0,
                #[inline(always)]
                |_, v, r| {
                    for i in 0..4 {
                        f(&mut v[i], r[i / 2]);
                    }
                },
            );
        }
    }
    #[inline(always)]
    fn add_scaled<const T: usize>(c: &mut Self::Acc<T>, other: &Self::Acc<T>, scale: Self::Rows) {
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for n in 0..T {
            c[0][n].zip_mut(
                other[0][n].zip(
                    scale.0,
                    #[inline(always)]
                    |v, s| (v, s),
                ),
                #[inline(always)]
                |_, c, (v, s)| {
                    for i in 0..4 {
                        c[i] += v[i] * s[i / 2];
                    }
                },
            );
        }
    }
    #[inline(always)]
    fn for_each_row(rows: Self::Rows, mut f: impl FnMut(usize, f32)) {
        rows.0.for_each(
            #[inline(always)]
            |lane, v| {
                if lane % 4 == 0 {
                    for r in 0..2 {
                        f(lane as usize / 4 + r * 8, v[r]);
                    }
                }
            },
        );
    }
}
