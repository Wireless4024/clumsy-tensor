//! Type-owned fused multiply-add with explicit full and approximate leaves.
use crate::VectorElement;

mod narrow;

/// Fuse multiplication and addition in the implementation's documented working
/// format. F32/F64 normally round once to their own format. NaN payload/sign are
/// not promised. Packed or narrow types must explicitly define their working
/// precision before implementing it.
/// There is deliberately no default `self * multiplier + addend` implementation.
/// `mul_add_full` is the type's full working-format leaf; `mul_add_approx` is the
/// target's cheaper leaf where one exists and `mul_add_full` elsewhere. `mul_add`
/// follows `clumsy.math.fma.policy`, then `clumsy.math.policy` (Full in source).
/// FP16 and FP8 first check
/// `clumsy.fp16.fma.policy` and `clumsy.fp8.fma.policy`, respectively; their
/// source defaults are both Full when all keys are missing/null.
/// Explicit leaves and `ops::Fma`'s stored policy ignore these type defaults.
/// F16 uses binary16 fused rounding, except its portable
/// approximate fallback fuses in F32 before half rounding; native half FMA has
/// no approximate form.
/// BF16 uses F32 FMA followed by BF16 rounding.
/// E4M3FN/E5M2 Full uses F32 FMA and converts directly to FP8. Approx uses F16
/// FMA when FP16_NATIVE is true, otherwise F32. Both retain finite-saturating conversion.
/// Pair/quad implementations act lane-wise and packets preserve that contract.
///
/// DECIMAL128 and DECIMAL512 align the exact product and addend, then round
/// once, half-even, to 28 or 144 significant digits respectively. Both
/// policies use the same leaf. As for decimal `Mul`, an unrepresentable
/// final scale panics.
///
/// <https://doc.rust-lang.org/nightly/core/f32/math/fn.mul_add.html>
///
/// ```
/// use clumsy_compute::{FusedMulAdd, Simd128};
/// let a = 1.0f32 + f32::EPSILON;
/// let b = 1.0f32 - f32::EPSILON;
/// assert_eq!(FusedMulAdd::mul_add(a, b, -1.0), -f32::EPSILON * f32::EPSILON);
/// let v = Simd128::splat(a).mul_add(Simd128::splat(b), Simd128::splat(-1.0));
/// assert_eq!(v.into_buffer(), [-f32::EPSILON * f32::EPSILON; 4]);
/// ```
/// ```compile_fail
/// use clumsy_compute::FusedMulAdd;
/// let _ = FusedMulAdd::mul_add(1u32, 2u32, 3u32);
/// ```
/// ```
/// use clumsy_compute::{Cast, FusedMulAdd, F16x2, F8E4M3FNx2, Simd128};
/// let a = F16x2::from_lanes([1.5f32.conv(), 2.0f32.conv()]);
/// assert_eq!(a.mul_add(a, a).lanes().map(|v| v.to_f32()), [3.75, 6.0]);
/// let pair: F8E4M3FNx2 = a.conv();
/// let packet = Simd128::splat(pair);
/// assert_eq!(packet.mul_add(packet, packet).into_buffer().len(), 8);
/// ```
pub trait FusedMulAdd: Copy {
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self;
    #[inline(always)]
    fn mul_add_approx(self, multiplier: Self, addend: Self) -> Self {
        self.mul_add_full(multiplier, addend)
    }
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        crate::ops::TernaryOp::scalar(&crate::ops::Fma::default(), self, multiplier, addend)
    }
}
impl FusedMulAdd for f32 {
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        core::f32::math::mul_add(self, multiplier, addend)
    }
}
impl FusedMulAdd for f64 {
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        core::f64::math::mul_add(self, multiplier, addend)
    }
}
macro_rules! packet_fma {
    ($packet:ident, $raw:ident, $bytes:literal, $words:literal) => {
        packet_fma!(@impl $packet, $bytes; mul_add, mul_add_full, mul_add_approx);
    };
    (@impl $packet:ident, $bytes:literal; $($method:ident),+) => {
        impl<T: VectorElement<$bytes> + FusedMulAdd> FusedMulAdd for crate::$packet<T> {
            $(
                #[inline(always)]
                fn $method(self, multiplier: Self, addend: Self) -> Self {
                    let values = self.into_buffer();
                    let b = multiplier.into_buffer();
                    let c = addend.into_buffer();
                    Self::from_buffer(<T as VectorElement<$bytes>>::gather(
                        #[inline(always)]
                        |i| values.as_ref()[i].$method(b.as_ref()[i], c.as_ref()[i]),
                    ))
                }
            )+
        }
    };
}
crate::simd::for_packet_widths!(packet_fma);
