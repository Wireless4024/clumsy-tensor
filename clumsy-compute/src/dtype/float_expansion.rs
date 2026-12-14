use super::{
    DType,
    OptionalDType,
    Scalar,
    sealed,
};
use crate::{
    FloatConstants,
    FusedMulAdd,
    memory::{
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::{
        BinaryOp,
        TernaryOp,
    },
};
use core::num::NonZeroU32;
use core::ops::{
    Add,
    Div,
    Mul,
    Neg,
    Sub,
};

mod base;
mod scratch;
// Generated families keep extra decimal digits and may be unused on some targets.
#[allow(dead_code, clippy::excessive_precision, clippy::approx_constant)]
mod constants;
mod math;
mod operations;
mod real;
mod text;
mod trig;
pub use text::ParseFloatExpansionError;

/// Native component formats for [`FloatExpansion`], sealed to F32 and F64.
/// Arithmetic stays in the component format, including the fused product residual.
pub trait ExpansionBase:
    base::Base
    + MemoryValue
    + FloatConstants
    + FusedMulAdd
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
}
impl ExpansionBase for f32 {}
impl ExpansionBase for f64 {}

/// Fixed-size floating-point expansion with prototype scalar arithmetic.
///
/// The representation is exactly `[T; N]`, with the same size, alignment and
/// component order. Its numerical value is the unevaluated sum of its limbs.
/// Public limbs may be unordered or overlapping; [`normalized`](Self::normalized)
/// and `+`, `-`, `*`, `/`, [`FusedMulAdd`] return compressed expansions,
/// most-significant limb first, with unused trailing limbs set to zero.
///
/// Components may be F32 or F64. [`FloatExpansion32`] and [`FloatExpansion64`]
/// are aliases for those two bases; both use the same arithmetic implementation.
/// Scalar identity and arithmetic require `1..=u32::MAX` components. Every
/// instantiation has compile-time-known storage. Ordinary arithmetic uses local
/// scratch derived from `N`; the operation markers also accept caller-provided
/// [`Memory`] scratch. Neither path requires `std` or allocation. Scratch
/// grows quadratically for multiplication, FMA and division, so large counts can
/// exceed the target's storage or stack limits. This is a CPU-oriented precision
/// prototype, not an optimized kernel implementation.
///
/// # Numerical limits
///
/// Operations retain sum/product residuals before compressing and keeping the
/// largest `N` components. Division uses `N + 2` quotient corrections. There is
/// no correct-rounding or guaranteed-precision contract. Error-free transforms
/// require round-to-nearest base arithmetic and a genuinely fused base multiply-add;
/// the target qualifications on [`FusedMulAdd`] still apply. No GPU accuracy
/// guarantee is made.
///
/// Fused multiply-add retains the product residuals and addend until a single
/// final compression/truncation, unlike a separate `self * multiplier + addend`.
/// `mul_add_approx` reuses `mul_add_full`; no cheaper expansion leaf is provided.
///
/// Inputs and intermediates must be finite, and divisors must be nonzero.
/// These preconditions are checked by [`crate::device_assert!`] only when
/// debug assertions are enabled; otherwise violations are outside the numerical
/// contract. The exponent range is not extended: underflow can discard product
/// residuals, and intermediates can overflow even when the final exact sum is
/// finite. F32 expansions retain F32's narrower exponent range; more components
/// do not provide unlimited useful precision for either base.
/// Signed zero is not preserved by normalization or arithmetic. Conversions
/// decide it by the leading limb: an exactly zero value whose leading limb is
/// `-0` converts to `-0`, any other exact zero to `+0`.
///
/// The implementation uses TwoSum and grow/compress expansion arithmetic from
/// [Shewchuk](https://www.cs.cmu.edu/~quake/robust.html), FMA product residuals,
/// and remainder-correction division as in
/// [Hida, Li and Bailey's QD arithmetic report](https://www.davidhbailey.com/dhbpapers/qd.pdf).
///
/// ```
/// use clumsy_compute::{FloatExpansion, FloatExpansion32, FloatExpansion64, Scalar, DType};
/// use core::num::NonZeroU32;
/// let value = FloatExpansion::<f64, 3> { limbs: [1.0, 0.0, 0.0] };
/// assert_eq!(size_of_val(&value), 24);
/// assert_eq!(FloatExpansion64::<3>::DTYPE,
///     DType::FloatExpansion64 { limbs: NonZeroU32::new(3).unwrap() });
/// let tiny = FloatExpansion64::<3>::from(2.0f64.powi(-100));
/// let one = FloatExpansion64::<3>::from(1.0);
/// assert_eq!(((one + tiny) - one).limbs, tiny.limbs);
/// let small = FloatExpansion32::<3>::from(1.0);
/// assert_eq!(size_of_val(&small), 12);
/// assert_eq!(FloatExpansion::<f32, 3>::DTYPE,
///     DType::FloatExpansion32 { limbs: NonZeroU32::new(3).unwrap() });
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{FloatExpansion, Scalar, DType};
/// const INVALID: DType = FloatExpansion::<f32, 0>::DTYPE;
/// ```
///
/// ```compile_fail
/// use clumsy_compute::FloatExpansion64;
/// let _ = FloatExpansion64 { limbs: [] }.normalized();
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{FloatExpansion64, Scalar, DType};
/// const INVALID: DType = FloatExpansion64::<{ u32::MAX as usize + 1 }>::DTYPE;
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{FloatExpansion, F16};
/// fn unsupported(_: FloatExpansion<F16, 2>) {}
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("float_expansion/MATH.md")]
pub struct FloatExpansion<T: ExpansionBase, const N: usize> {
    pub limbs: [T; N],
}

/// Fixed-size expansion of F32 components; see [`FloatExpansion`] for its limits.
pub type FloatExpansion32<const N: usize> = FloatExpansion<f32, N>;
/// Fixed-size expansion of F64 components; see [`FloatExpansion`] for its limits.
pub type FloatExpansion64<const N: usize> = FloatExpansion<f64, N>;

impl<T: ExpansionBase, const N: usize> FloatExpansion<T, N> {
    /// Compress the sum of the raw limbs without changing the backing layout.
    ///
    /// The finite-input and intermediate-range requirements of the type apply.
    pub fn normalized(self) -> Self {
        let mut backing = core::mem::MaybeUninit::<[T; N]>::uninit();
        unsafe { self.normalized_with_scratch(backing.as_mut_ptr()) }
    }
    /// Normalize using caller-provided temporary storage, reusable between calls.
    /// # Safety
    /// Scratch covers one writable `[T;N]` at its alignment and is exclusive to
    /// this operation. It may be uninitialized; no scratch reference is formed.
    #[inline(always)]
    pub unsafe fn normalized_with_scratch<M: Memory<[T; N], Access = ReadWrite>>(self, scratch: M) -> Self {
        unsafe { scratch::normalize(self, scratch) }
    }
}

impl<T: ExpansionBase, const N: usize> From<T> for FloatExpansion<T, N> {
    /// Embed one finite base value exactly, with zero trailing limbs.
    fn from(value: T) -> Self {
        let _ = Self::DTYPE;
        crate::device_assert!(value.is_finite(), "FloatExpansion::from");
        let mut limbs = [T::ZERO; N];
        limbs[0] = value;
        Self { limbs }
    }
}

impl<T: ExpansionBase, const N: usize> Add for FloatExpansion<T, N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        crate::ops::Add.scalar(self, rhs)
    }
}
impl<T: ExpansionBase, const N: usize> Sub for FloatExpansion<T, N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        crate::ops::Sub.scalar(self, rhs)
    }
}
impl<T: ExpansionBase, const N: usize> Mul for FloatExpansion<T, N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        crate::ops::Mul.scalar(self, rhs)
    }
}
impl<T: ExpansionBase, const N: usize> FusedMulAdd for FloatExpansion<T, N> {
    /// Accumulate the full product expansion and addend before retaining `N` limbs.
    ///
    /// This avoids intermediate product truncation, but does not promise correctly
    /// rounded expansion results. The type's finite-input and range limits apply.
    #[inline(always)]
    fn mul_add_full(self, multiplier: Self, addend: Self) -> Self {
        crate::ops::Fma(crate::ops::Policy::Full).scalar(self, multiplier, addend)
    }
}
impl<T: ExpansionBase, const N: usize> Div for FloatExpansion<T, N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        crate::ops::Div::default().scalar(self, rhs)
    }
}

fn two_sum<T: ExpansionBase>(a: T, b: T) -> (T, T) {
    let sum = a + b;
    let b_virtual = sum - a;
    let error = (a - (sum - b_virtual)) + (b - b_virtual);
    crate::device_assert!(sum.is_finite() && error.is_finite(), "float_expansion::two_sum");
    (sum, error)
}

impl<T: ExpansionBase, const N: usize> sealed::Scalar for FloatExpansion<T, N> {}
impl<T: ExpansionBase, const N: usize> Scalar for FloatExpansion<T, N> {
    const DTYPE: DType = {
        assert!(
            N > 0 && N <= u32::MAX as usize,
            "expansion limb count must fit a nonzero u32"
        );
        match T::DTYPE {
            DType::F32 => DType::FloatExpansion32 {
                limbs: NonZeroU32::new(N as u32).unwrap(),
            },
            DType::F64 => DType::FloatExpansion64 {
                limbs: NonZeroU32::new(N as u32).unwrap(),
            },
            _ => panic!("expansion bases are sealed to F32 and F64"),
        }
    };
}
impl<T: ExpansionBase, const N: usize> OptionalDType for FloatExpansion<T, N> {
    fn dtype() -> Option<DType> {
        Some(Self::DTYPE)
    }
}
// Transparent arrays contain only initialized, padding-free F32/F64 components.
unsafe impl<T: ExpansionBase, const N: usize> crate::memory::MemoryValue for FloatExpansion<T, N> {}
