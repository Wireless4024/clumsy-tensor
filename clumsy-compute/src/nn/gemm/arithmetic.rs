//! GEMM working precision is independent of scalar storage arithmetic.
//! A register pair owns two output columns, never two reduction terms.
use crate::{
    Cast,
    CastImpl,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E5M2,
    F8E5M2x2,
    F16,
    F16x2,
    FloatConstants,
    FusedMulAdd,
    memory::MemoryValue,
};
use core::marker::PhantomData;

pub trait AluMath {
    type Storage: FloatConstants + MemoryValue;
    type Operand: Copy;
    type Accumulator: Copy;
    fn zero() -> Self::Accumulator;
    fn pair(a: Self::Storage, b: Self::Storage) -> Self::Operand;
    #[inline(always)]
    fn splat(value: Self::Storage) -> Self::Operand {
        Self::pair(value, value)
    }
    fn madd(a: Self::Operand, b: Self::Operand, c: Self::Accumulator) -> Self::Accumulator;
    fn finish(value: Self::Accumulator) -> [Self::Storage; 2];
}

/// Full-width scalar FMA, retaining the accumulator until the output store.
#[derive(Clone, Copy)]
pub struct Widen<S, A>(PhantomData<(S, A)>);
impl<S, A> AluMath for Widen<S, A>
where
    S: FloatConstants + MemoryValue + CastImpl<A>,
    A: FloatConstants + FusedMulAdd + CastImpl<S>,
{
    type Storage = S;
    type Operand = [A; 2];
    type Accumulator = [A; 2];
    #[inline(always)]
    fn zero() -> [A; 2] {
        [A::ZERO; 2]
    }
    #[inline(always)]
    fn pair(a: S, b: S) -> [A; 2] {
        [a.conv(), b.conv()]
    }
    #[inline(always)]
    fn madd(a: [A; 2], b: [A; 2], c: [A; 2]) -> [A; 2] {
        [a[0].mul_add(b[0], c[0]), a[1].mul_add(b[1], c[1])]
    }
    #[inline(always)]
    fn finish(value: [A; 2]) -> [S; 2] {
        [value[0].conv(), value[1].conv()]
    }
}

/// Explicit half accumulation, including the existing Full/Approx FMA contract
/// on targets without native half. Output conversion happens only after K.
#[derive(Clone, Copy)]
pub struct Half<S>(PhantomData<S>);
macro_rules! half {
    ($scalar:ty,$pack:ty) => {
        impl AluMath for Half<$scalar> {
            type Storage = $scalar;
            type Operand = F16x2;
            type Accumulator = F16x2;
            #[inline(always)]
            fn zero() -> F16x2 {
                F16x2::from_bits(0)
            }
            #[inline(always)]
            fn pair(a: $scalar, b: $scalar) -> F16x2 {
                <$pack>::from_lanes([a, b]).conv()
            }
            #[inline(always)]
            fn madd(a: F16x2, b: F16x2, c: F16x2) -> F16x2 {
                a.mul_add(b, c)
            }
            #[inline(always)]
            fn finish(value: F16x2) -> [$scalar; 2] {
                value.conv::<$pack>().lanes()
            }
        }
    };
}
half!(F16, F16x2);
half!(F8E4M3FN, F8E4M3FNx2);
half!(F8E5M2, F8E5M2x2);
