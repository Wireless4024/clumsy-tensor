//! Portable decimal GEMM with explicit coefficient and scale guard capacity.
use super::Dense;
use crate::{
    BigDecimal,
    memory::Memory,
};

/// Widen stored parts before multiplication. Products and additions use A's
/// half-even context and I64 scale, followed by one output-precision rounding.
/// The native catalogue chooses A=2*N+3: full stored coefficient products and
/// U64 contraction-count magnitude growth fit at a common product scale.
/// Finite guard precision does not make arbitrary-scale dot products exact.
/// # Safety
/// The complete input/output/metadata, stride and nonaliasing contract of
/// reference::map applies. N must be positive and A must be at least N.
#[inline(always)]
pub unsafe fn map<const N: usize, const A: usize>(args: &impl Dense<BigDecimal<N>, Dim = u64>) {
    super::reference::generate(
        args,
        #[inline(always)]
        |left, right, k, strides| {
            let mut sum = BigDecimal::<A, i64>::ZERO;
            for p in 0..k {
                let (a, sa) = BigDecimal::<N>::load_widened_parts::<A>(left.offset_elements(p * strides[0]));
                let (b, sb) = BigDecimal::<N>::load_widened_parts::<A>(right.offset_elements(p * strides[1]));
                let a = BigDecimal::<A, i64>::from_parts(a, i64::from(sa));
                let b = BigDecimal::<A, i64>::from_parts(b, i64::from(sb));
                sum += a * b;
            }
            sum.round_then_narrow::<N>().expect("decimal GEMM result out of range")
        },
    );
}
