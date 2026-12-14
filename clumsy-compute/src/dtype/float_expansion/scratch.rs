//! Memory-backed temporary expansions. Arithmetic order matches the scalar
//! algorithm; only workspace placement changes. Accesses never require a raw
//! pointer, so descriptor-backed Memory can use the same implementation.
use super::{
    ExpansionBase,
    FloatExpansion,
    two_sum,
};
use crate::{
    FusedMulAdd,
    Scalar,
    memory::{
        Memory,
        ReadWrite,
    },
    ops::{
        Add,
        BinaryOp,
        Div,
        Fma,
        Mul,
        Rounding,
        Sub,
        TernaryOp,
    },
};
use core::{
    marker::PhantomData,
    mem::{
        MaybeUninit,
        offset_of,
    },
};

pub(super) unsafe fn normalize<T: ExpansionBase, const N: usize, M: Memory<[T; N], Access = ReadWrite>>(
    value: FloatExpansion<T, N>,
    scratch: M,
) -> FloatExpansion<T, N> {
    let _ = FloatExpansion::<T, N>::DTYPE;
    let mut sum = unsafe { Expansion::new(scratch.cast::<T>(), N) };
    for limb in value.limbs {
        sum.push(limb);
    }
    sum.finish()
}

macro_rules! sum {
    ($op:ident,$negative:literal) => {
        impl<T: ExpansionBase, const N: usize> BinaryOp<FloatExpansion<T, N>> for $op {
            type Scratch = [[T; N]; 2];
            #[inline(always)]
            unsafe fn scalar_with_scratch<M: Memory<[[T; N]; 2], Access = ReadWrite>>(
                &self,
                lhs: FloatExpansion<T, N>,
                rhs: FloatExpansion<T, N>,
                scratch: M,
            ) -> Self::Output {
                let _ = FloatExpansion::<T, N>::DTYPE;
                let mut sum =
                    unsafe { Expansion::new(scratch.cast::<T>(), size_of::<Self::Scratch>() / size_of::<T>()) };
                for limb in lhs.limbs {
                    sum.push(limb);
                }
                for limb in rhs.limbs {
                    sum.push(if $negative { -limb } else { limb });
                }
                sum.finish()
            }
        }
    };
}
sum!(Add, false);
sum!(Sub, true);

impl<T: ExpansionBase, const N: usize> BinaryOp<FloatExpansion<T, N>> for Mul {
    type Scratch = [[[T; N]; N]; 2];
    #[inline(always)]
    unsafe fn scalar_with_scratch<M: Memory<[[[T; N]; N]; 2], Access = ReadWrite>>(
        &self,
        lhs: FloatExpansion<T, N>,
        rhs: FloatExpansion<T, N>,
        scratch: M,
    ) -> Self::Output {
        let _ = FloatExpansion::<T, N>::DTYPE;
        // Each product contributes its rounded value and its FMA residual.
        let mut product = unsafe { Expansion::new(scratch.cast::<T>(), size_of::<Self::Scratch>() / size_of::<T>()) };
        for a in lhs.limbs {
            for b in rhs.limbs {
                product.push_product(a, b);
            }
        }
        product.finish()
    }
}
impl<T: ExpansionBase, const N: usize> TernaryOp<FloatExpansion<T, N>> for Fma {
    type Scratch = [[[T; N]; N]; 3];
    #[inline(always)]
    unsafe fn scalar_with_scratch<M: Memory<[[[T; N]; N]; 3], Access = ReadWrite>>(
        &self,
        lhs: FloatExpansion<T, N>,
        multiplier: FloatExpansion<T, N>,
        addend: FloatExpansion<T, N>,
        scratch: M,
    ) -> Self::Output {
        let _ = FloatExpansion::<T, N>::DTYPE;
        // Full and Approx share the expansion algorithm. Keep all
        // 2*N*N product terms and N addend terms until the single final finish.
        let mut sum = unsafe { Expansion::new(scratch.cast::<T>(), size_of::<Self::Scratch>() / size_of::<T>()) };
        for a in lhs.limbs {
            for b in multiplier.limbs {
                sum.push_product(a, b);
            }
        }
        for limb in addend.limbs {
            sum.push(limb);
        }
        sum.finish()
    }
}

// Tuple field offsets are obtained from the actual layout, never assumed.
// Remainder and quotient coexist; normalization is reused sequentially.
type DivisionScratch<T, const N: usize> = ([[[T; N]; N]; 7], [[T; N]; 3], [T; N]);
impl<T: ExpansionBase, const N: usize> BinaryOp<FloatExpansion<T, N>> for Div {
    type Scratch = DivisionScratch<T, N>;
    #[inline(always)]
    fn scalar(&self, lhs: FloatExpansion<T, N>, rhs: FloatExpansion<T, N>) -> Self::Output {
        let mut backing = MaybeUninit::<Self::Scratch>::uninit();
        unsafe { self.scalar_with_scratch(lhs, rhs, backing.as_mut_ptr()) }
    }
    #[inline(always)]
    unsafe fn scalar_with_scratch<M: Memory<DivisionScratch<T, N>, Access = ReadWrite>>(
        &self,
        lhs: FloatExpansion<T, N>,
        rhs: FloatExpansion<T, N>,
        scratch: M,
    ) -> Self::Output {
        assert!(
            self.1 == Rounding::Default,
            "division rounding requires an integer dtype"
        );
        let bytes = scratch.cast::<u8>();
        let normalization = bytes
            .offset_elements(offset_of!(DivisionScratch<T,N>,2))
            .cast::<[T; N]>();
        let a = unsafe { lhs.normalized_with_scratch(normalization) };
        let b = unsafe { rhs.normalized_with_scratch(normalization) };
        crate::device_assert!(b.limbs[0] != T::ZERO, "FloatExpansion::div");
        let mut remainder = unsafe {
            Expansion::new(
                bytes.offset_elements(offset_of!(DivisionScratch<T,N>,0)).cast::<T>(),
                size_of::<[[[T; N]; N]; 7]>() / size_of::<T>(),
            )
        };
        for limb in a.limbs {
            remainder.push(limb);
        }
        let mut quotient = unsafe {
            Expansion::new(
                bytes.offset_elements(offset_of!(DivisionScratch<T,N>,1)).cast::<T>(),
                size_of::<[[T; N]; 3]>() / size_of::<T>(),
            )
        };
        for _ in 0..N + 2 {
            remainder.compress();
            let leading = if remainder.len == 0 {
                T::ZERO
            } else {
                remainder.read(remainder.len - 1)
            };
            let q = leading / b.limbs[0];
            if q == T::ZERO {
                break;
            }
            quotient.push(q);
            for limb in b.limbs {
                remainder.push_product(-q, limb);
            }
        }
        quotient.finish()
    }
}

// Low-to-high, zero-eliminating expansion. Each push adds at most one limb.
// Construction guarantees a live exclusive region; len tracks initialized data.
struct Expansion<T: ExpansionBase, M: Memory<T, Access = ReadWrite>> {
    limbs: M,
    len: usize,
    capacity: usize,
    marker: PhantomData<T>,
}
impl<T: ExpansionBase, M: Memory<T, Access = ReadWrite>> Expansion<T, M> {
    /// Memory covers capacity aligned writable components and remains exclusive
    /// until finish. No initial payload contents are required.
    unsafe fn new(limbs: M, capacity: usize) -> Self {
        Self {
            limbs,
            len: 0,
            capacity,
            marker: PhantomData,
        }
    }
    #[inline(always)]
    fn read(&self, index: usize) -> T {
        assert!(index < self.capacity, "expansion scratch read out of bounds");
        unsafe { self.limbs.get(index) }
    }
    #[inline(always)]
    fn write(&self, index: usize, value: T) {
        assert!(index < self.capacity, "expansion scratch write out of bounds");
        unsafe {
            self.limbs.set(index, value);
        }
    }
    fn push(&mut self, mut q: T) {
        crate::device_assert!(q.is_finite(), "Expansion::push");
        let mut next = 0;
        for i in 0..self.len {
            let (sum, error) = two_sum(q, self.read(i));
            if error != T::ZERO {
                self.write(next, error);
                next += 1;
            }
            q = sum;
        }
        if q != T::ZERO {
            self.write(next, q);
            next += 1;
        }
        self.len = next;
    }
    fn push_product(&mut self, a: T, b: T) {
        let product = a * b;
        self.push(product);
        self.push(FusedMulAdd::mul_add_full(a, b, -product));
    }
    fn compress(&mut self) {
        if self.len == 0 {
            return;
        }
        let mut q = self.read(self.len - 1);
        let mut bottom = self.len;
        // Preserve the two-pass order and consume each component before reuse.
        for i in (0..self.len - 1).rev() {
            let (sum, error) = two_sum(q, self.read(i));
            if error != T::ZERO {
                bottom -= 1;
                self.write(bottom, sum);
                q = error;
            } else {
                q = sum;
            }
        }
        bottom -= 1;
        self.write(bottom, q);
        let mut next = 0;
        for i in bottom + 1..self.len {
            let (sum, error) = two_sum(self.read(i), q);
            if error != T::ZERO {
                self.write(next, error);
                next += 1;
            }
            q = sum;
        }
        if q != T::ZERO {
            self.write(next, q);
            next += 1;
        }
        self.len = next;
    }
    fn finish<const N: usize>(mut self) -> FloatExpansion<T, N> {
        self.compress();
        let mut limbs = [T::ZERO; N];
        for (index, out) in limbs.iter_mut().take(self.len).enumerate() {
            *out = self.read(self.len - 1 - index);
        }
        FloatExpansion { limbs }
    }
}
