use super::big_integer::limbs as uint;
use super::{
    BigInteger,
    DType,
    OptionalDType,
    Scalar,
    sealed,
};
use core::{
    cmp::Ordering,
    num::NonZeroU32,
    ops::{
        Add,
        AddAssign,
        Div,
        DivAssign,
        Mul,
        MulAssign,
        Neg,
        Sub,
        SubAssign,
    },
};
mod arithmetic;
mod certify;
mod complex;
mod cooperative;
mod scale;
pub use arithmetic::DecimalScratch;
mod conversion;
mod elementary;
mod special;
mod text;
mod width;
pub use special::{
    BernoulliCoefficients,
    DecimalCoefficientScratch,
    DecimalSpecialFunctions,
};
mod constants;
#[cfg(feature = "serde")]
mod serde_impl;
pub use conversion::DecimalCastError;
use scale::Scale;

/// Signed decimal scale representations, sealed to `i32` and `i64`.
pub trait DecimalScale: scale::Base + crate::memory::MemoryValue {}
pub use elementary::DecimalElementary;

/// Registered I32-scale decimals with a default arithmetic context.
pub trait RegisteredDecimal: super::ArithmeticIdentity {
    fn default_context() -> MathContext;
}

/// Invoke a macro for each registered decimal, passing the stored limb count,
/// elementary, cube-root and special guard limb counts, and kernel name suffix.
/// Guard sizes are numerical bounds, not derived from the storage layout.
#[macro_export]
macro_rules! registered_decimal_widths {
    ($row:ident) => {
        $row!(3, 9, 10, 15, decimal128);
        $row!(15, 33, 46, 33, decimal512);
    };
}
macro_rules! register_width {
    ($n:literal, $($_rest:tt)*) => {
        impl RegisteredDecimal for BigDecimal<$n> {
            fn default_context() -> MathContext {
                BigDecimal::<$n>::default_context()
            }
        }
    };
}
registered_decimal_widths!(register_width);

/// How an inexact result is rounded. Directed modes apply to the signed value.
///
/// The policy choices are inspired by Java's `java.math.RoundingMode`; see this
/// package's `THIRD_PARTY_NOTICES.md` for the design acknowledgment.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RoundingMode {
    /// Nearest, with exact ties going to an even retained digit.
    #[default]
    HalfEven,
    /// Nearest, with exact ties going away from zero.
    HalfUp,
    /// Nearest, with exact ties going toward zero.
    HalfDown,
    TowardZero,
    AwayFromZero,
    TowardPositive,
    TowardNegative,
    /// Reject any nonzero discarded digits instead of rounding.
    Unnecessary,
}

macro_rules! decimal_errors {
    ($($variant:ident = $code:literal => $message:literal),+ $(,)?) => {
        /// Decimal arithmetic failure; no operation returns a wrapped coefficient.
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
        pub enum DecimalError {
            $(#[error($message)] $variant = $code,)+
        }
        impl DecimalError {
            /// Cooperative status code. Zero is reserved for success.
            pub const fn code(self) -> u8 { self as u8 }
            /// Return `None` for success (zero) or an unrecognized code.
            pub const fn from_code(code: u8) -> Option<Self> {
                match code {
                    $($code => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
        const _: () = { $(assert!($code > 0 && $code < 1 << DecimalError::STATUS_BITS);)+ };
    };
}
decimal_errors! {
    InvalidPrecision = 1 => "decimal precision must be positive and fit the coefficient capacity",
    InvalidOrder = 2 => "decimal special-function derivative order exceeds its scratch capacity",
    CoefficientOverflow = 3 => "decimal coefficient overflow",
    ScaleOverflow = 4 => "decimal scale overflow",
    Inexact = 5 => "decimal result cannot be represented exactly",
    DivisionByZero = 6 => "decimal division by zero",
    RoundingUncertain = 7 => "decimal guard precision cannot certify rounding",
    Domain = 8 => "decimal operation is outside its finite real domain",
}
impl DecimalError {
    const STATUS_BITS: u32 = 4;

    /// Classify a failure to restore the coefficient zeros that bring a scale
    /// up to the stored minimum. The coefficient fit before those zeros, so
    /// the value is outside the scale range, not too wide.
    pub(crate) fn below_scale_floor(self) -> Self {
        match self {
            Self::CoefficientOverflow => Self::ScaleOverflow,
            other => other,
        }
    }
}

/// Per-operation significant-digit precision and rounding, not part of a value.
/// There is no unlimited-precision setting. Operations additionally require
/// `precision <= BigDecimal::<N, S>::max_precision()` for their coefficient size.
///
/// The interface design is inspired by Java's `java.math.MathContext`; no
/// Java/OpenJDK implementation source was consulted. See this package's
/// `THIRD_PARTY_NOTICES.md` for design and validation references.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MathContext {
    precision: NonZeroU32,
    rounding: RoundingMode,
}

impl MathContext {
    pub fn new(precision: u32, rounding: RoundingMode) -> Result<Self, DecimalError> {
        Ok(Self {
            precision: NonZeroU32::new(precision).ok_or(DecimalError::InvalidPrecision)?,
            rounding,
        })
    }
    pub fn precision(self) -> u32 {
        self.precision.get()
    }
    pub fn rounding(self) -> RoundingMode {
        self.rounding
    }
}

/// A finite fixed-capacity decimal: `coefficient * 10^(-scale)`.
///
/// The signed coefficient has `32 * LIMBS` bits; the signed scale defaults to
/// I32, with I64 available explicitly. Negative scales compactly represent large
/// integer magnitudes. Construction preserves the supplied coefficient and scale;
/// arithmetic removes redundant trailing coefficient zeros, and canonicalizes
/// zero to scale zero. Rescaling instead preserves the requested scale.
/// Associated value constants are exact, use scale zero, and require no context.
///
/// With I32 scale, `repr(C)` stores the signed coefficient's least-significant-first
/// U32 limbs followed by the I32 scale, without padding: size `4 * (LIMBS + 1)`,
/// alignment four. This form implements [`Scalar`] and [`crate::memory::MemoryValue`].
/// I64-scale values remain standalone numeric values without those registrations.
///
/// `exact_*` arithmetic either preserves the exact value or returns an error.
/// Context operations behave as exact arithmetic followed by one rounding to at
/// most the requested significant digits. Precision is not a fractional-place
/// count: use [`Self::rescale`] for that. `+`, `-`, `*`, `/` and their assignment
/// forms use `max_precision()` significant digits with half-even rounding.
/// `try_add`, `try_sub`, `try_mul`, `try_div` and `try_neg` return those
/// rounded results or an error; the corresponding operators panic on error.
/// Absolute value uses the same default context.
/// No allocation, unlimited precision, infinities, or NaNs are provided.
///
/// Value arithmetic uses local scratch proportional to `LIMBS`. Add/Sub/Mul also
/// expose destination-writing methods with caller-owned DecimalScratch; their
/// field-wise body uses bounded U64 intermediates. Large local coefficients can
/// exhaust per-work-item storage. Work is bounded by coefficient capacity rather
/// than the raw scale difference. Scalar identity and raw memory transport do
/// not imply tensor arithmetic, a serialized value codec, or GPU kernel support.
///
/// Implementation, design and numerical-validation acknowledgments are recorded
/// in this package's `THIRD_PARTY_NOTICES.md`.
///
/// ```
/// use clumsy_compute::{BigDecimal, BigInteger, MathContext, RoundingMode};
/// let value = BigDecimal::<2>::from_parts(BigInteger::from(123456i32), 3);
/// let context = MathContext::new(4, RoundingMode::HalfEven).unwrap();
/// assert_eq!(value.round(&context).unwrap().to_string(), "123.5");
/// let one = BigDecimal::<2>::ONE;
/// let three = BigDecimal::<2>::from(BigInteger::from(3i32));
/// assert_eq!(one.div_with_context(three, &context).unwrap().to_string(), "0.3333");
/// assert_eq!((one + three).to_string(), "4");
/// assert_eq!((one - three).to_string(), "-2");
/// let mut product = one;
/// product *= three;
/// assert_eq!(product.to_string(), "3");
/// ```
///
/// ```compile_fail
/// use clumsy_compute::BigDecimal;
/// fn unsigned_scale(_: BigDecimal<2, u32>) {}
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{BigDecimal, Scalar, DType};
/// const INVALID: DType = BigDecimal::<0>::DTYPE;
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{BigDecimal, Scalar, DType};
/// const UNREGISTERED: DType = BigDecimal::<2, i64>::DTYPE;
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{BigDecimal, memory::MemoryValue};
/// fn transport<T: MemoryValue>() {}
/// transport::<BigDecimal<2, i64>>();
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BigDecimal<const LIMBS: usize, S: DecimalScale = i32> {
    coefficient: BigInteger<LIMBS>,
    scale: S,
}

impl<const N: usize> sealed::Scalar for BigDecimal<N, i32> {}
impl<const N: usize> Scalar for BigDecimal<N, i32> {
    const DTYPE: DType = {
        let _ = BigInteger::<N>::DTYPE;
        DType::BigDecimal {
            limbs: NonZeroU32::new(N as u32).unwrap(),
        }
    };
}
impl<const N: usize> super::ArithmeticIdentity for BigDecimal<N, i32> {
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;
}
impl<const N: usize> OptionalDType for BigDecimal<N, i32> {
    fn dtype() -> Option<DType> {
        Some(Self::DTYPE)
    }
}
// The C layout contains only U32 coefficient limbs and an I32 scale, with no padding.
unsafe impl<const N: usize> crate::memory::MemoryValue for BigDecimal<N, i32> {}

// Four coefficient widths hold an aligned sum (at most 3D+2 decimal digits),
// a full product, and a precision-sized quotient numerator. N=1 also has room
// for the carry/guard digits. No generic-const-expression or heap backing.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Magnitude<const N: usize>([[u32; N]; 4]);

#[derive(Clone, Copy)]
enum ArithmeticMode {
    Exact,
    Context(usize, RoundingMode),
}

impl<const N: usize> Magnitude<N> {
    fn zero() -> Self {
        Self([[0; N]; 4])
    }
    fn words(&self) -> &[u32] {
        self.0.as_flattened()
    }
    fn words_mut(&mut self) -> &mut [u32] {
        self.0.as_flattened_mut()
    }
    fn is_zero(&self) -> bool {
        self.words().iter().all(|&x| x == 0)
    }
    fn from_signed(value: BigInteger<N>) -> (Self, bool) {
        let negative = value.limbs[N - 1] >> 31 != 0;
        let mut result = Self::zero();
        result.0[0] = if negative { (-value).limbs } else { value.limbs };
        (result, negative)
    }
    fn digits(mut self) -> usize {
        let mut count = 0;
        loop {
            let mut chunk = uint::div_small(self.words_mut(), 1_000_000_000);
            if self.is_zero() {
                count += 1;
                while chunk >= 10 {
                    chunk /= 10;
                    count += 1;
                }
                return count;
            }
            count += 9;
        }
    }
    fn mul_pow10(&mut self, mut count: usize) -> Result<(), DecimalError> {
        // Every caller bounds count by coefficient-derived storage limits.
        while count != 0 {
            let step = count.min(9);
            if uint::mul_small(self.words_mut(), 10u32.pow(step as u32)) != 0 {
                return Err(DecimalError::CoefficientOverflow);
            }
            count -= step;
        }
        Ok(())
    }
    fn discard(
        &mut self,
        places: Option<usize>,
        negative: bool,
        mode: RoundingMode,
        mut sticky: bool,
    ) -> Result<(), DecimalError> {
        if places == Some(0) {
            assert!(!sticky, "a fractional tail requires a guard digit");
            return Ok(());
        }
        let mut leading = 0;
        if places.is_none_or(|n| n > self.digits()) {
            sticky |= !self.is_zero();
            *self = Self::zero();
        } else {
            for _ in 0..places.unwrap() {
                sticky |= leading != 0;
                leading = uint::div_small(self.words_mut(), 10);
            }
        }
        let inexact = leading != 0 || sticky;
        if !inexact {
            return Ok(());
        }
        let half = leading
            .cmp(&5)
            .then_with(|| if sticky { Ordering::Greater } else { Ordering::Equal });
        let increment = match mode {
            RoundingMode::Unnecessary => return Err(DecimalError::Inexact),
            RoundingMode::TowardZero => false,
            RoundingMode::AwayFromZero => true,
            RoundingMode::TowardPositive => !negative,
            RoundingMode::TowardNegative => negative,
            RoundingMode::HalfUp => half != Ordering::Less,
            RoundingMode::HalfDown => half == Ordering::Greater,
            RoundingMode::HalfEven => half == Ordering::Greater || (half == Ordering::Equal && self.0[0][0] & 1 != 0),
        };
        if increment {
            assert!(!uint::add(self.words_mut(), &[1]), "decimal guard capacity");
        }
        Ok(())
    }
}

impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
    /// Exact zero at scale zero.
    ///
    /// ```compile_fail
    /// use clumsy_compute::BigDecimal;
    /// const INVALID: BigDecimal<0> = BigDecimal::ZERO;
    /// ```
    pub const ZERO: Self = Self::from_parts(BigInteger::ZERO, S::ZERO);
    /// Exact one at scale zero.
    pub const ONE: Self = Self::from_parts(BigInteger::ONE, S::ZERO);
    /// Exact two at scale zero.
    pub const TWO: Self = Self::from_parts(BigInteger::TWO, S::ZERO);
    /// Exact ten, with coefficient ten and scale zero.
    pub const TEN: Self = Self::from_parts(BigInteger::TEN, S::ZERO);
    /// Exact minus one at scale zero.
    pub const NEG_ONE: Self = Self::from_parts(BigInteger::NEG_ONE, S::ZERO);

    /// Preserve the supplied parts exactly. The coefficient is already a bigint;
    /// its primitive `From` conversions retain their own truncating semantics.
    pub const fn from_parts(coefficient: BigInteger<N>, scale: S) -> Self {
        let _ = BigInteger::<N>::DTYPE;
        Self { coefficient, scale }
    }
    pub fn coefficient(&self) -> BigInteger<N> {
        self.coefficient
    }
    pub fn scale(&self) -> S {
        self.scale
    }

    // Exact per-width metadata. Evaluate the radix-1e9 digit count at
    // compile time so memory-owned arithmetic needs no hidden wide temporary.
    const COEFFICIENT_DIGITS: usize = {
        let _ = BigInteger::<N>::DTYPE;
        let mut words = [0u32; N];
        words[N - 1] = 1 << 31;
        let mut count = 0;
        loop {
            let mut remainder = 0u64;
            let mut nonzero = false;
            let mut at = N;
            while at != 0 {
                at -= 1;
                let pair = (remainder << 32) | words[at] as u64;
                words[at] = (pair / 1_000_000_000) as u32;
                remainder = pair % 1_000_000_000;
                nonzero |= words[at] != 0;
            }
            if !nonzero {
                count += 1;
                while remainder >= 10 {
                    remainder /= 10;
                    count += 1;
                }
                break count;
            }
            count += 9;
        }
    };
    fn coefficient_digits() -> usize {
        Self::COEFFICIENT_DIGITS
    }
    /// Largest context precision for which every signed coefficient fits.
    /// Some larger coefficients also fit, but are not promised by a context.
    /// For example, one U32 limb supports nine digits; four support 38.
    pub fn max_precision() -> u32 {
        (Self::coefficient_digits() - 1).min(u32::MAX as usize) as u32
    }

    /// The uniform significant-digit context used by ordinary arithmetic.
    pub fn default_context() -> MathContext {
        MathContext::new(Self::max_precision(), RoundingMode::HalfEven).expect("decimal precision")
    }
    fn default_mode() -> ArithmeticMode {
        ArithmeticMode::Context(Self::max_precision() as usize, RoundingMode::HalfEven)
    }

    fn context_mode(context: &MathContext) -> Result<ArithmeticMode, DecimalError> {
        if context.precision() > Self::max_precision() {
            return Err(DecimalError::InvalidPrecision);
        }
        Ok(ArithmeticMode::Context(context.precision() as usize, context.rounding))
    }
    fn build(mut magnitude: Magnitude<N>, negative: bool, scale: S) -> Result<Self, DecimalError> {
        let mut output = core::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            arithmetic::build_into::<N, S, crate::memory::ReadWrite, _>(
                &arithmetic::Words::new(magnitude.words_mut().as_mut_ptr(), 4 * N),
                negative,
                scale,
                output.as_mut_ptr(),
            )?;
            Ok(output.assume_init())
        }
    }
    fn finish(
        mut magnitude: Magnitude<N>,
        negative: bool,
        scale: Scale<S>,
        mode: ArithmeticMode,
        sticky: bool,
    ) -> Result<Self, DecimalError> {
        let mut probe = core::mem::MaybeUninit::<Magnitude<N>>::uninit();
        let mut output = core::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            arithmetic::finish_into::<N, S, crate::memory::ReadWrite, _>(
                arithmetic::Words::new(magnitude.words_mut().as_mut_ptr(), 4 * N),
                arithmetic::Words::new(probe.as_mut_ptr().cast::<u32>(), 4 * N),
                negative,
                scale,
                mode,
                sticky,
                output.as_mut_ptr(),
            )?;
            Ok(output.assume_init())
        }
    }

    /// Round once to the context's significant-digit precision.
    pub fn round(self, context: &MathContext) -> Result<Self, DecimalError> {
        let mode = Self::context_mode(context)?;
        let (magnitude, negative) = Magnitude::from_signed(self.coefficient);
        Self::finish(magnitude, negative, Scale::new(self.scale), mode, false)
    }
    /// Change the scale, preserving its requested value even for zero. This
    /// controls fractional places, not significant digits. Leading digits never wrap.
    pub fn rescale(self, scale: S, mode: RoundingMode) -> Result<Self, DecimalError> {
        let (mut magnitude, negative) = Magnitude::from_signed(self.coefficient);
        if magnitude.is_zero() {
            return Ok(Self::from_parts(self.coefficient, scale));
        }
        let old = Scale::new(self.scale);
        let new = Scale::new(scale);
        if new > old {
            let places = new.distance(old).ok_or(DecimalError::CoefficientOverflow)?;
            if places > Self::coefficient_digits() {
                return Err(DecimalError::CoefficientOverflow);
            }
            magnitude.mul_pow10(places)?;
        } else if new < old {
            magnitude.discard(old.distance(new), negative, mode, false)?;
        }
        Self::build(magnitude, negative, scale)
    }
    pub fn exact_rescale(self, scale: S) -> Result<Self, DecimalError> {
        self.rescale(scale, RoundingMode::Unnecessary)
    }
    fn neg_impl(self, mode: ArithmeticMode) -> Result<Self, DecimalError> {
        let (magnitude, negative) = Magnitude::from_signed(self.coefficient);
        Self::finish(magnitude, !negative, Scale::new(self.scale), mode, false)
    }
    pub fn exact_neg(self) -> Result<Self, DecimalError> {
        self.neg_impl(ArithmeticMode::Exact)
    }
    pub fn try_neg(self) -> Result<Self, DecimalError> {
        self.neg_impl(Self::default_mode())
    }

    /// Negate, rounding once to the requested significant-digit precision.
    pub fn neg_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
        self.neg_impl(Self::context_mode(context)?)
    }
    /// Absolute value, rounding positive inputs to the context as well.
    pub fn abs_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
        let mode = Self::context_mode(context)?;
        let (magnitude, _) = Magnitude::from_signed(self.coefficient);
        Self::finish(magnitude, false, Scale::new(self.scale), mode, false)
    }
    /// Absolute value with the default half-even context. Panics on range failure.
    pub fn abs(self) -> Self {
        let (magnitude, _) = Magnitude::from_signed(self.coefficient);
        Self::finish(magnitude, false, Scale::new(self.scale), Self::default_mode(), false)
            .expect("decimal absolute value failed")
    }

    fn add_impl(self, rhs: Self, subtract: bool, mode: ArithmeticMode) -> Result<Self, DecimalError> {
        if subtract {
            arithmetic::value::<1, N, S>(self, rhs, Some(mode))
        } else {
            arithmetic::value::<0, N, S>(self, rhs, Some(mode))
        }
    }
    pub fn exact_add(self, rhs: Self) -> Result<Self, DecimalError> {
        self.add_impl(rhs, false, ArithmeticMode::Exact)
    }
    pub fn exact_sub(self, rhs: Self) -> Result<Self, DecimalError> {
        self.add_impl(rhs, true, ArithmeticMode::Exact)
    }
    pub fn try_add(self, rhs: Self) -> Result<Self, DecimalError> {
        arithmetic::value::<0, N, S>(self, rhs, None)
    }
    pub fn try_sub(self, rhs: Self) -> Result<Self, DecimalError> {
        arithmetic::value::<1, N, S>(self, rhs, None)
    }
    pub fn add_with_context(self, rhs: Self, context: &MathContext) -> Result<Self, DecimalError> {
        self.add_impl(rhs, false, Self::context_mode(context)?)
    }
    pub fn sub_with_context(self, rhs: Self, context: &MathContext) -> Result<Self, DecimalError> {
        self.add_impl(rhs, true, Self::context_mode(context)?)
    }

    fn mul_impl(self, rhs: Self, mode: ArithmeticMode) -> Result<Self, DecimalError> {
        arithmetic::value::<2, N, S>(self, rhs, Some(mode))
    }
    pub fn exact_mul(self, rhs: Self) -> Result<Self, DecimalError> {
        self.mul_impl(rhs, ArithmeticMode::Exact)
    }
    pub fn try_mul(self, rhs: Self) -> Result<Self, DecimalError> {
        arithmetic::value::<2, N, S>(self, rhs, None)
    }
    pub fn mul_with_context(self, rhs: Self, context: &MathContext) -> Result<Self, DecimalError> {
        self.mul_impl(rhs, Self::context_mode(context)?)
    }

    fn div_impl(self, rhs: Self, mode: ArithmeticMode) -> Result<Self, DecimalError> {
        let precision = match mode {
            ArithmeticMode::Context(precision, _) => precision,
            _ => Self::coefficient_digits(),
        };
        let mode = match mode {
            ArithmeticMode::Exact => ArithmeticMode::Context(precision, RoundingMode::Unnecessary),
            _ => mode,
        };
        let (mut numerator, a_negative) = Magnitude::from_signed(self.coefficient);
        let (mut denominator, b_negative) = Magnitude::from_signed(rhs.coefficient);
        if denominator.is_zero() {
            return Err(DecimalError::DivisionByZero);
        }
        if numerator.is_zero() {
            return Ok(Self::ZERO);
        }
        // Determine floor(log10(numerator/denominator)) by an exact comparison.
        let mut exponent = numerator.digits() as isize - denominator.digits() as isize;
        let mut aligned = if exponent >= 0 { denominator } else { numerator };
        aligned.mul_pow10(exponent.unsigned_abs())?;
        let order = if exponent >= 0 {
            uint::cmp(numerator.words(), aligned.words())
        } else {
            uint::cmp(aligned.words(), denominator.words())
        };
        if order == Ordering::Less {
            exponent -= 1;
        }
        // Generate p+1 digits, then use the exact remainder as sticky information.
        let shift = precision as isize - exponent;
        if shift >= 0 {
            numerator.mul_pow10(shift as usize)?;
        } else {
            denominator.mul_pow10(shift.unsigned_abs())?;
        }
        let mut quotient = Magnitude::zero();
        uint::div_rem(numerator.words_mut(), denominator.words_mut(), quotient.words_mut());
        let scale = Scale::new(self.scale)
            .sub(rhs.scale)
            .offset(shift.unsigned_abs(), shift < 0);
        let negative = a_negative != b_negative;
        Self::finish(quotient, negative, scale, mode, !numerator.is_zero())
    }
    /// Exact division. `Inexact` covers recurring quotients and terminating
    /// quotients with more than `max_precision() + 1` significant digits. A
    /// quotient with exactly that many digits is returned when its coefficient
    /// fits and is a `CoefficientOverflow` otherwise.
    pub fn exact_div(self, rhs: Self) -> Result<Self, DecimalError> {
        self.div_impl(rhs, ArithmeticMode::Exact)
    }
    pub fn try_div(self, rhs: Self) -> Result<Self, DecimalError> {
        self.div_impl(rhs, Self::default_mode())
    }
    pub fn div_with_context(self, rhs: Self, context: &MathContext) -> Result<Self, DecimalError> {
        self.div_impl(rhs, Self::context_mode(context)?)
    }
    /// Reciprocal with the same single-rounding and finite-range contract as division.
    pub fn recip_with_context(self, context: &MathContext) -> Result<Self, DecimalError> {
        Self::ONE.div_with_context(self, context)
    }
    /// Reciprocal in the default half-even context; panics on numerical failure.
    pub fn recip(self) -> Self {
        self.recip_with_context(&Self::default_context())
            .expect("decimal reciprocal failed")
    }
}

impl<const N: usize, S: DecimalScale> Neg for BigDecimal<N, S> {
    type Output = Self;
    fn neg(self) -> Self {
        self.try_neg().expect("decimal negation failed")
    }
}

impl<const N: usize, S: DecimalScale> Add for BigDecimal<N, S> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.try_add(rhs).expect("decimal addition failed")
    }
}
impl<const N: usize, S: DecimalScale> AddAssign for BigDecimal<N, S> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<const N: usize, S: DecimalScale> Sub for BigDecimal<N, S> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.try_sub(rhs).expect("decimal subtraction failed")
    }
}
impl<const N: usize, S: DecimalScale> SubAssign for BigDecimal<N, S> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl<const N: usize, S: DecimalScale> Mul for BigDecimal<N, S> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.try_mul(rhs).expect("decimal multiplication failed")
    }
}
impl<const N: usize, S: DecimalScale> MulAssign for BigDecimal<N, S> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Divide with [`Self::max_precision`] significant digits and half-even rounding.
/// Trailing coefficient zeros are removed when the scale permits it.
///
/// # Panics
/// Panics on division by zero or a result outside the scale/coefficient range.
/// Inexact division alone does not panic. Use [`Self::exact_div`] for exact
/// fallible division or [`Self::div_with_context`] for explicit precision/rounding.
///
/// ```
/// use clumsy_compute::{BigDecimal, BigInteger, ops::{BinaryOp, Div}};
/// type Decimal = BigDecimal<1>;
/// let three = Decimal::from(BigInteger::from(3u8));
/// assert_eq!((Decimal::ONE / three).to_string(), "0.333333333");
/// assert_eq!((Decimal::NEG_ONE / three).to_string(), "-0.333333333");
/// assert_eq!(Div::default().scalar(Decimal::ONE, three), Decimal::ONE / three);
/// let mut half = Decimal::ONE;
/// half /= Decimal::TWO;
/// assert_eq!(half.to_string(), "0.5");
/// ```
impl<const N: usize, S: DecimalScale> Div for BigDecimal<N, S> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.try_div(rhs).expect("decimal division failed")
    }
}
impl<const N: usize, S: DecimalScale> DivAssign for BigDecimal<N, S> {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<const N: usize, S: DecimalScale> From<BigInteger<N>> for BigDecimal<N, S> {
    fn from(value: BigInteger<N>) -> Self {
        Self::from_parts(value, S::ZERO)
    }
}
impl<const N: usize, S: DecimalScale> PartialEq for BigDecimal<N, S> {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl<const N: usize, S: DecimalScale> Eq for BigDecimal<N, S> {}
impl<const N: usize, S: DecimalScale> PartialOrd for BigDecimal<N, S> {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl<const N: usize, S: DecimalScale> Ord for BigDecimal<N, S> {
    fn cmp(&self, rhs: &Self) -> Ordering {
        let mut scratch = core::mem::MaybeUninit::<DecimalScratch<N>>::uninit();
        unsafe {
            arithmetic::RoundingScratch::new(scratch.as_mut_ptr().cast::<u32>(), 4 * N)
                .compare(self as *const Self, rhs as *const Self)
        }
    }
}
