use super::{
    DType,
    OptionalDType,
    Scalar,
    sealed,
};
use core::cmp::Ordering;
use core::fmt;
use core::num::NonZeroU32;
use core::ops::{
    Add,
    BitAnd,
    BitOr,
    BitXor,
    Div,
    Mul,
    Neg,
    Not,
    Rem,
    Shl,
    Shr,
    Sub,
};
pub(super) mod limbs;

/// Fixed-width signed integer in two's-complement representation.
///
/// The representation is exactly `[u32; LIMBS]`, with the same size and
/// alignment. Limbs are least-significant first; the highest bit of the last
/// limb is the sign bit. Signedness belongs to the complete `32 * LIMBS`-bit
/// pattern, not to each `u32`. There is no separate sign field or allocation.
/// For a positive limb count, every bit pattern is valid: all-zero limbs mean
/// zero and all-`u32::MAX` limbs mean minus one.
///
/// Limb order is independent of serialized byte order. The public limbs expose
/// the exact backing, not a numerical conversion to independent unsigned values.
/// Scalar identity requires `1..=u32::MAX` limbs. Scalar `+`, `-`, `*` and unary
/// `-` wrap modulo `2^(32 * LIMBS)` in every build. `/` and `%` use [`Self::div_rem`]:
/// the quotient rounds toward zero, and a nonzero remainder has the dividend's
/// sign. `MIN / -1` wraps to `MIN`, `MIN % -1` is zero, and zero divisors panic.
/// Bitwise operations act on the complete pattern. Shifts accept `u32` or `u64`;
/// `>>` sign-extends. Counts at or above the width produce zero for `<<` and
/// sign-fill (`0` or `-1`) for `>>`, without masking or narrowing the count.
/// These operations reuse unsigned arithmetic, run in one work item without
/// allocation, and can require substantial per-work-item storage for large values.
///
/// Conversions to and from all signed/unsigned integer primitives use `as`-style
/// semantics: truncate high bits when narrowing, sign-extend signed sources when
/// widening, and zero-extend unsigned sources. Blanket `TryFrom` also truncates
/// and succeeds; it is not a range check. Conversions between different bigint
/// widths are not provided.
/// [`fmt::Display`] prints the exact decimal value; derived `Debug` retains the limbs.
///
/// ```
/// use clumsy_compute::{BigInteger, Scalar, DType};
/// use core::num::NonZeroU32;
/// const MINUS_ONE: BigInteger<2> = BigInteger::NEG_ONE;
/// assert_eq!(size_of_val(&MINUS_ONE), 8);
/// assert_eq!(BigInteger::<2>::DTYPE, DType::BigInteger { limbs: NonZeroU32::new(2).unwrap() });
/// let value = BigInteger::<2>::from(-7i8);
/// assert_eq!(i64::from(value >> 1u32), -4);
/// assert_eq!(i64::from(value / BigInteger::from(3u8)), -2);
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{BigInteger, Scalar, DType};
/// const INVALID: DType = BigInteger::<0>::DTYPE;
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BigInteger<const LIMBS: usize> {
    pub limbs: [u32; LIMBS],
}

impl<const LIMBS: usize> sealed::Scalar for BigInteger<LIMBS> {}
impl<const LIMBS: usize> Scalar for BigInteger<LIMBS> {
    const DTYPE: DType = {
        assert!(
            LIMBS > 0 && LIMBS <= u32::MAX as usize,
            "integer limb count must fit a nonzero u32"
        );
        DType::BigInteger {
            limbs: NonZeroU32::new(LIMBS as u32).unwrap(),
        }
    };
}
impl<const LIMBS: usize> OptionalDType for BigInteger<LIMBS> {
    fn dtype() -> Option<DType> {
        Some(Self::DTYPE)
    }
}
// Transparent arrays contain only initialized, padding-free U32 components.
unsafe impl<const LIMBS: usize> crate::memory::MemoryValue for BigInteger<LIMBS> {}

/// Fixed-width unsigned integer in least-significant-first U32 limbs.
///
/// The representation is exactly `[u32; LIMBS]`, with no sign field, allocation,
/// or automatic growth. Every bit pattern is valid. Scalar identity requires
/// `1..=u32::MAX` limbs. Scalar `+`, `-` and `*` wrap modulo `2^(32 * LIMBS)`,
/// discarding the final carry or borrow, independently of overflow-check settings.
/// `/` and `%` use [`Self::div_rem`] and panic on a zero divisor. Bitwise `&`, `|`,
/// `^` and `!` operate on the complete fixed-width pattern. Logical `<<` and `>>`
/// accept `u32` or `u64` counts, fill with zeros, and return zero for counts at or
/// above the bit width; shift counts are not masked or narrowed to pointer width.
/// They operate on entire values in one work item, without allocation or collectives;
/// large values may require substantial per-work-item storage.
/// [`big_integer`](crate::big_integer) provides cooperative arithmetic over
/// caller-owned storage with explicit carry/borrow reporting instead.
/// Conversion to or from `u8`, `u16`, `u32`, `u64`, `u128` or `usize` retains only
/// the destination's low bits and zero-extends narrower inputs, like an unsigned
/// `as` cast. Blanket `TryFrom` conversions also truncate; they do not range-check.
/// [`fmt::Display`] prints the exact decimal value; derived `Debug` retains the limbs.
///
/// ```
/// use clumsy_compute::{UBigInteger, Scalar, DType};
/// use core::num::NonZeroU32;
/// const VALUE: UBigInteger<2> = UBigInteger { limbs: [0, 1] };
/// assert_eq!(size_of_val(&VALUE), 8);
/// assert_eq!(UBigInteger::<2>::DTYPE, DType::UBigInteger { limbs: NonZeroU32::new(2).unwrap() });
/// assert_eq!((VALUE + VALUE).limbs, [0, 2]);
/// assert_eq!((UBigInteger::<1>::ZERO - UBigInteger::ONE).limbs, [u32::MAX]);
/// ```
///
/// ```compile_fail
/// use clumsy_compute::{UBigInteger, Scalar, DType};
/// const INVALID: DType = UBigInteger::<0>::DTYPE;
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UBigInteger<const LIMBS: usize> {
    pub limbs: [u32; LIMBS],
}

impl<const LIMBS: usize> sealed::Scalar for UBigInteger<LIMBS> {}
impl<const LIMBS: usize> Scalar for UBigInteger<LIMBS> {
    const DTYPE: DType = {
        assert!(
            LIMBS > 0 && LIMBS <= u32::MAX as usize,
            "integer limb count must fit a nonzero u32"
        );
        DType::UBigInteger {
            limbs: NonZeroU32::new(LIMBS as u32).unwrap(),
        }
    };
}
impl<const LIMBS: usize> OptionalDType for UBigInteger<LIMBS> {
    fn dtype() -> Option<DType> {
        Some(Self::DTYPE)
    }
}
// Transparent arrays contain only initialized, padding-free U32 components.
unsafe impl<const LIMBS: usize> crate::memory::MemoryValue for UBigInteger<LIMBS> {}

impl<const LIMBS: usize> Ord for UBigInteger<LIMBS> {
    fn cmp(&self, rhs: &Self) -> Ordering {
        limbs::cmp(&self.limbs, &rhs.limbs)
    }
}
impl<const LIMBS: usize> Ord for BigInteger<LIMBS> {
    fn cmp(&self, rhs: &Self) -> Ordering {
        rhs.is_negative()
            .cmp(&self.is_negative())
            .then_with(|| limbs::cmp(&self.limbs, &rhs.limbs))
    }
}
macro_rules! integer_order {
    ($($ty:ident),+) => {$(
        impl<const LIMBS: usize> PartialOrd for $ty<LIMBS> {
            fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> { Some(self.cmp(rhs)) }
        }
    )+};
}
integer_order!(BigInteger, UBigInteger);

impl<const LIMBS: usize> From<UBigInteger<LIMBS>> for u128 {
    /// Keep the low 128 bits; zero-extend values narrower than 128 bits.
    ///
    /// This intentionally truncates, unlike lossless primitive `From` conversions.
    /// The blanket `TryInto<u128>` also always succeeds with the truncated value.
    /// For a lossless conversion, check that every limb above the fourth is zero:
    ///
    /// ```
    /// use clumsy_compute::UBigInteger;
    /// let value = UBigInteger { limbs: [7, 0, 0, 0, 1, 0] };
    /// let fits = value.limbs.iter().skip(4).all(|&limb| limb == 0);
    /// assert!(!fits);
    /// let truncated: u128 = value.into();
    /// assert_eq!(truncated, 7);
    /// ```
    fn from(value: UBigInteger<LIMBS>) -> Self {
        let _ = UBigInteger::<LIMBS>::DTYPE;
        let mut result = 0;
        for (i, &limb) in value.limbs.iter().take(4).enumerate() {
            result |= (limb as u128) << (32 * i);
        }
        result
    }
}

impl<const LIMBS: usize> From<u128> for UBigInteger<LIMBS> {
    /// Keep the low `32 * LIMBS` bits; zero-fill limbs above the native value.
    ///
    /// This intentionally truncates; blanket `TryFrom` conversions do not range-check.
    ///
    /// ```
    /// use clumsy_compute::UBigInteger;
    /// assert_eq!(UBigInteger::<1>::from(0x1_0000_1234u64).limbs, [0x1234]);
    /// assert_eq!(UBigInteger::<6>::from(u128::MAX).limbs, [u32::MAX, u32::MAX, u32::MAX, u32::MAX, 0, 0]);
    /// let value: UBigInteger<2> = 42u8.into();
    /// assert_eq!(value.limbs, [42, 0]);
    /// ```
    fn from(value: u128) -> Self {
        let mut result = Self::ZERO;
        for (i, limb) in result.limbs.iter_mut().take(4).enumerate() {
            *limb = (value >> (32 * i)) as u32;
        }
        result
    }
}

macro_rules! impl_primitive_conversions {
    ($big:ident, $wide:ty; $($native:ty),+ $(,)?) => {
        $(
            impl<const LIMBS: usize> From<$big<LIMBS>> for $native {
                /// Convert with primitive-cast extension and truncation semantics.
                /// This intentionally truncates; blanket `TryInto` conversions do not range-check.
                fn from(value: $big<LIMBS>) -> Self {
                    u128::from(value) as $native
                }
            }
            impl<const LIMBS: usize> From<$native> for $big<LIMBS> {
                /// Convert with primitive-cast extension and truncation semantics.
                /// This intentionally truncates; blanket `TryFrom` conversions do not range-check.
                fn from(value: $native) -> Self {
                    Self::from(value as $wide)
                }
            }
        )+
    };
}
impl_primitive_conversions!(UBigInteger, u128; u8, u16, u32, u64, usize);

impl<const LIMBS: usize> Add for UBigInteger<LIMBS> {
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self {
        let _ = Self::DTYPE;
        limbs::add(&mut self.limbs, &rhs.limbs);
        self
    }
}
impl<const LIMBS: usize> Sub for UBigInteger<LIMBS> {
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self {
        let _ = Self::DTYPE;
        limbs::sub(&mut self.limbs, &rhs.limbs);
        self
    }
}

impl<const LIMBS: usize> Mul for UBigInteger<LIMBS> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut output = Self::ZERO;
        limbs::mul(&self.limbs, &rhs.limbs, &mut output.limbs);
        output
    }
}

impl<const LIMBS: usize> UBigInteger<LIMBS> {
    /// Zero. Constants require the same nonzero limb count as scalar operations.
    ///
    /// ```compile_fail
    /// use clumsy_compute::UBigInteger;
    /// const INVALID: UBigInteger<0> = UBigInteger::ZERO;
    /// ```
    pub const ZERO: Self = {
        let _ = Self::DTYPE;
        Self { limbs: [0; LIMBS] }
    };
    /// One.
    pub const ONE: Self = {
        let mut value = Self::ZERO;
        value.limbs[0] = 1;
        value
    };
    /// Two.
    pub const TWO: Self = {
        let mut value = Self::ZERO;
        value.limbs[0] = 2;
        value
    };
    /// Ten.
    pub const TEN: Self = {
        let mut value = Self::ZERO;
        value.limbs[0] = 10;
        value
    };
    /// The minimum value, zero.
    pub const MIN: Self = Self::ZERO;
    /// The maximum value, `2^(32 * LIMBS) - 1`.
    pub const MAX: Self = {
        let _ = Self::DTYPE;
        Self {
            limbs: [u32::MAX; LIMBS],
        }
    };

    /// Significant binary digits, or zero for zero. The count does not narrow
    /// the complete width to U32, even when the limb count itself fits U32.
    pub fn bits(&self) -> u64 {
        let _ = Self::DTYPE;
        let count = limbs::significant(&self.limbs);
        if count == 0 {
            0
        } else {
            32 * (count as u64 - 1) + u64::from(32 - self.limbs[count - 1].leading_zeros())
        }
    }

    /// Exact floor of the nonnegative square root, like primitive integer
    /// `isqrt`. Newton iteration starts above the root and decreases until the
    /// integer fixed point or its adjacent two-cycle is reached.
    ///
    /// The result satisfies `root² <= self < (root+1)²` in mathematical
    /// integers. Neither iteration addition nor division can overflow: both
    /// terms have at most half the input width plus one bit.
    pub fn isqrt(self) -> Self {
        let bits = self.bits();
        if bits == 0 {
            return self;
        }
        let mut root = Self::ONE << bits.div_ceil(2);
        loop {
            let next = (root + self / root) >> 1u32;
            if next >= root {
                return root;
            }
            root = next;
        }
    }

    /// Exact floor of the nonnegative cube root. Integer Newton iteration
    /// descends from a power-of-two upper bound without crossing the floor root.
    /// Dividing twice avoids forming a potentially wide square in the quotient.
    /// The result satisfies root³ <= self < (root+1)³ in mathematical integers.
    pub fn icbrt(self) -> Self {
        let bits = self.bits();
        if bits == 0 {
            return self;
        }
        let mut root = Self::ONE << bits.div_ceil(3);
        let three = Self::from(3u32);
        loop {
            let next = (root + root + self / root / root) / three;
            if next >= root {
                return root;
            }
            root = next;
        }
    }

    fn decimal_fmt(mut self, nonnegative: bool, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let _ = Self::DTYPE;
        // 2^32 < 10^10, so ten decimal bytes per limb cover the full magnitude.
        let mut storage = [[0u8; 10]; LIMBS];
        let text = limbs::decimal(&mut self.limbs, storage.as_flattened_mut());
        f.pad_integral(nonnegative, "", text)
    }

    /// Return the unsigned quotient and remainder together.
    ///
    /// The exact values satisfy `self = quotient * divisor + remainder` and
    /// `remainder < divisor`. Uses normalized limb long division, with a direct
    /// single-limb divisor case; no allocation or constant-time guarantee.
    ///
    /// # Panics
    /// Panics if the divisor is zero, independently of debug assertions.
    ///
    /// ```
    /// use clumsy_compute::UBigInteger;
    /// let value = UBigInteger { limbs: [100, 0] };
    /// let divisor = UBigInteger { limbs: [7, 0] };
    /// let (quotient, remainder) = value.div_rem(divisor);
    /// assert_eq!(quotient.limbs, [14, 0]);
    /// assert_eq!(remainder.limbs, [2, 0]);
    /// ```
    pub fn div_rem(mut self, mut divisor: Self) -> (Self, Self) {
        let mut quotient = Self::ZERO;
        limbs::div_rem(&mut self.limbs, &mut divisor.limbs, &mut quotient.limbs);
        (quotient, self)
    }

    /// Quotient rounded toward positive infinity. Panics on a zero divisor.
    /// A nonzero remainder implies the quotient is below `MAX`, so the
    /// increment cannot overflow.
    pub fn div_ceil(self, divisor: Self) -> Self {
        let (quotient, remainder) = self.div_rem(divisor);
        if remainder != Self::ZERO {
            quotient + Self::ONE
        } else {
            quotient
        }
    }

    /// Quotient rounded toward negative infinity, identical to unsigned `/`.
    /// Panics on a zero divisor.
    pub fn div_floor(self, divisor: Self) -> Self {
        self.div_rem(divisor).0
    }
}

impl<const LIMBS: usize> Div for UBigInteger<LIMBS> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.div_rem(rhs).0
    }
}
impl<const LIMBS: usize> Rem for UBigInteger<LIMBS> {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        self.div_rem(rhs).1
    }
}

macro_rules! bitwise {
    ($($name:ident::$method:ident => $op:tt),+ $(,)?) => {
        $(
            impl<const LIMBS: usize> $name for UBigInteger<LIMBS> {
                type Output = Self;
                fn $method(mut self, rhs: Self) -> Self {
                    let _ = Self::DTYPE;
                    for i in 0..LIMBS { self.limbs[i] $op rhs.limbs[i]; }
                    self
                }
            }
        )+
    };
}
bitwise!(BitAnd::bitand => &=, BitOr::bitor => |=, BitXor::bitxor => ^=);

impl<const LIMBS: usize> Not for UBigInteger<LIMBS> {
    type Output = Self;
    fn not(mut self) -> Self {
        let _ = Self::DTYPE;
        for limb in &mut self.limbs {
            *limb = !*limb;
        }
        self
    }
}

impl<const LIMBS: usize> Shl<u64> for UBigInteger<LIMBS> {
    type Output = Self;
    fn shl(mut self, rhs: u64) -> Self {
        let _ = Self::DTYPE;
        let words = rhs / 32;
        if words >= LIMBS as u64 {
            return Self::ZERO;
        }
        let words = words as usize;
        let bits = (rhs % 32) as u32;
        for i in (words..LIMBS).rev() {
            let source = i - words;
            let mut value = self.limbs[source] << bits;
            if bits != 0 && source != 0 {
                value |= self.limbs[source - 1] >> (32 - bits);
            }
            self.limbs[i] = value;
        }
        self.limbs[..words].fill(0);
        self
    }
}
impl<const LIMBS: usize> Shr<u64> for UBigInteger<LIMBS> {
    type Output = Self;
    fn shr(mut self, rhs: u64) -> Self {
        let _ = Self::DTYPE;
        let words = rhs / 32;
        if words >= LIMBS as u64 {
            return Self::ZERO;
        }
        let words = words as usize;
        let bits = (rhs % 32) as u32;
        for i in 0..LIMBS - words {
            let source = i + words;
            let mut value = self.limbs[source] >> bits;
            if bits != 0 && source + 1 < LIMBS {
                value |= self.limbs[source + 1] << (32 - bits);
            }
            self.limbs[i] = value;
        }
        self.limbs[LIMBS - words..].fill(0);
        self
    }
}
impl<const LIMBS: usize> Shl<u32> for UBigInteger<LIMBS> {
    type Output = Self;
    fn shl(self, rhs: u32) -> Self {
        self << u64::from(rhs)
    }
}
impl<const LIMBS: usize> Shr<u32> for UBigInteger<LIMBS> {
    type Output = Self;
    fn shr(self, rhs: u32) -> Self {
        self >> u64::from(rhs)
    }
}

impl<const LIMBS: usize> BigInteger<LIMBS> {
    /// Zero. Constants require the same nonzero limb count as scalar operations.
    ///
    /// ```compile_fail
    /// use clumsy_compute::BigInteger;
    /// const INVALID: BigInteger<0> = BigInteger::ZERO;
    /// ```
    pub const ZERO: Self = Self {
        limbs: UBigInteger::<LIMBS>::ZERO.limbs,
    };
    /// One.
    pub const ONE: Self = Self {
        limbs: UBigInteger::<LIMBS>::ONE.limbs,
    };
    /// Two.
    pub const TWO: Self = Self {
        limbs: UBigInteger::<LIMBS>::TWO.limbs,
    };
    /// Ten.
    pub const TEN: Self = Self {
        limbs: UBigInteger::<LIMBS>::TEN.limbs,
    };
    /// Minus one, with every bit set.
    pub const NEG_ONE: Self = Self {
        limbs: UBigInteger::<LIMBS>::MAX.limbs,
    };
    /// The minimum value, `-2^(32 * LIMBS - 1)`.
    pub const MIN: Self = {
        let mut value = Self::ZERO;
        value.limbs[LIMBS - 1] = 1 << 31;
        value
    };
    /// The maximum value, `2^(32 * LIMBS - 1) - 1`.
    pub const MAX: Self = {
        let mut value = Self::NEG_ONE;
        value.limbs[LIMBS - 1] = i32::MAX as u32;
        value
    };

    fn is_negative(&self) -> bool {
        let _ = Self::DTYPE;
        self.limbs[LIMBS - 1] >> 31 != 0
    }

    /// Return the signed quotient and remainder together, using unsigned magnitudes.
    ///
    /// The quotient rounds toward zero; a nonzero remainder has the dividend's
    /// sign and magnitude smaller than the divisor's. Overflow wraps: `MIN / -1`
    /// is `MIN`, with remainder zero, independently of overflow-check settings.
    /// No allocation or constant-time guarantee.
    ///
    /// # Panics
    /// Panics if the divisor is zero, independently of debug assertions.
    ///
    /// ```
    /// use clumsy_compute::BigInteger;
    /// let (quotient, remainder) = BigInteger::<3>::from(-7i8).div_rem(BigInteger::from(3u8));
    /// assert_eq!((i128::from(quotient), i128::from(remainder)), (-2, -1));
    /// let min = BigInteger::<4>::MIN;
    /// assert_eq!(i128::from(min / BigInteger::NEG_ONE), i128::MIN);
    /// ```
    pub fn div_rem(self, divisor: Self) -> (Self, Self) {
        let negative = self.is_negative();
        let divisor_negative = divisor.is_negative();
        // Wrapping negation preserves MIN's magnitude as an unsigned bit pattern.
        let lhs = if negative { -self } else { self };
        let rhs = if divisor_negative { -divisor } else { divisor };
        let (quotient, remainder) = UBigInteger { limbs: lhs.limbs }.div_rem(UBigInteger { limbs: rhs.limbs });
        let quotient = Self { limbs: quotient.limbs };
        let remainder = Self { limbs: remainder.limbs };
        (
            if negative != divisor_negative {
                -quotient
            } else {
                quotient
            },
            if negative { -remainder } else { remainder },
        )
    }

    /// Quotient rounded toward positive infinity, for either divisor sign.
    /// Like [`Self::div_rem`], `MIN / -1` wraps to `MIN` and zero divisors panic.
    /// Rounding a non-exact quotient cannot overflow.
    pub fn div_ceil(self, divisor: Self) -> Self {
        let (quotient, remainder) = self.div_rem(divisor);
        if remainder != Self::ZERO && remainder.is_negative() == divisor.is_negative() {
            quotient + Self::ONE
        } else {
            quotient
        }
    }

    /// Quotient rounded toward negative infinity, for either divisor sign.
    /// Like [`Self::div_rem`], `MIN / -1` wraps to `MIN` and zero divisors panic.
    /// Rounding a non-exact quotient cannot overflow.
    pub fn div_floor(self, divisor: Self) -> Self {
        let (quotient, remainder) = self.div_rem(divisor);
        if remainder != Self::ZERO && remainder.is_negative() != divisor.is_negative() {
            quotient - Self::ONE
        } else {
            quotient
        }
    }
}

macro_rules! signed_binary {
    ($($name:ident::$method:ident),+ $(,)?) => {
        $(
            impl<const LIMBS: usize> $name for BigInteger<LIMBS> {
                type Output = Self;
                fn $method(self, rhs: Self) -> Self {
                    let value = UBigInteger { limbs: self.limbs }.$method(UBigInteger { limbs: rhs.limbs });
                    Self { limbs: value.limbs }
                }
            }
        )+
    };
}
signed_binary!(
    Add::add,
    Sub::sub,
    Mul::mul,
    BitAnd::bitand,
    BitOr::bitor,
    BitXor::bitxor
);

impl<const LIMBS: usize> Neg for BigInteger<LIMBS> {
    type Output = Self;
    fn neg(self) -> Self {
        let value = UBigInteger::ZERO - UBigInteger { limbs: self.limbs };
        Self { limbs: value.limbs }
    }
}
impl<const LIMBS: usize> Not for BigInteger<LIMBS> {
    type Output = Self;
    fn not(self) -> Self {
        Self {
            limbs: (!UBigInteger { limbs: self.limbs }).limbs,
        }
    }
}
impl<const LIMBS: usize> Div for BigInteger<LIMBS> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.div_rem(rhs).0
    }
}
impl<const LIMBS: usize> Rem for BigInteger<LIMBS> {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        self.div_rem(rhs).1
    }
}
impl<const LIMBS: usize> Shl<u64> for BigInteger<LIMBS> {
    type Output = Self;
    fn shl(self, rhs: u64) -> Self {
        Self {
            limbs: (UBigInteger { limbs: self.limbs } << rhs).limbs,
        }
    }
}
impl<const LIMBS: usize> Shr<u64> for BigInteger<LIMBS> {
    type Output = Self;
    fn shr(self, rhs: u64) -> Self {
        let bits = UBigInteger { limbs: self.limbs };
        // Complementing around a logical shift supplies sign-fill, even for oversized counts.
        let value = if self.is_negative() {
            !(!bits >> rhs)
        } else {
            bits >> rhs
        };
        Self { limbs: value.limbs }
    }
}
impl<const LIMBS: usize> Shl<u32> for BigInteger<LIMBS> {
    type Output = Self;
    fn shl(self, rhs: u32) -> Self {
        self << u64::from(rhs)
    }
}
impl<const LIMBS: usize> Shr<u32> for BigInteger<LIMBS> {
    type Output = Self;
    fn shr(self, rhs: u32) -> Self {
        self >> u64::from(rhs)
    }
}

impl<const LIMBS: usize> From<u128> for BigInteger<LIMBS> {
    /// Zero-extend or truncate the unsigned input to the destination width.
    /// Blanket `TryFrom` also truncates and succeeds; it is not a range check.
    fn from(value: u128) -> Self {
        Self {
            limbs: UBigInteger::<LIMBS>::from(value).limbs,
        }
    }
}
impl<const LIMBS: usize> From<i128> for BigInteger<LIMBS> {
    /// Sign-extend or truncate the signed input to the destination width.
    /// Blanket `TryFrom` also truncates and succeeds; it is not a range check.
    fn from(value: i128) -> Self {
        let mut result = Self::from(value as u128);
        if LIMBS > 4 && value < 0 {
            result.limbs[4..].fill(u32::MAX);
        }
        result
    }
}
impl<const LIMBS: usize> From<BigInteger<LIMBS>> for u128 {
    /// Sign-extend narrower inputs, or retain the low 128 bits of wider inputs.
    /// Negative inputs become unsigned bit patterns, like a primitive `as` cast.
    /// Blanket `TryInto` also truncates and succeeds; it is not a range check.
    fn from(value: BigInteger<LIMBS>) -> Self {
        let mut result = u128::from(UBigInteger { limbs: value.limbs });
        if LIMBS < 4 && value.is_negative() {
            result |= u128::MAX << (32 * LIMBS);
        }
        result
    }
}
impl<const LIMBS: usize> From<BigInteger<LIMBS>> for i128 {
    /// Sign-extend narrower inputs, or retain the low 128 bits of wider inputs.
    /// Blanket `TryInto` also truncates and succeeds; it is not a range check.
    fn from(value: BigInteger<LIMBS>) -> Self {
        u128::from(value) as i128
    }
}
impl_primitive_conversions!(BigInteger, i128; i8, i16, i32, i64, isize);
impl_primitive_conversions!(BigInteger, u128; u8, u16, u32, u64, usize);

/// Exact decimal notation over all limbs, with primitive integer sign/padding flags.
/// Precision is ignored. Formatting uses stack scratch proportional to `LIMBS`
/// without allocation; the output writer may allocate independently.
///
/// ```
/// use clumsy_compute::UBigInteger;
/// let value = UBigInteger { limbs: [0, 0, 0, 0, 1] };
/// assert_eq!(format!("{}", value), "340282366920938463463374607431768211456");
/// assert_eq!(format!("{:+08}", UBigInteger::<2>::from(123u8)), "+0000123");
/// ```
impl<const LIMBS: usize> fmt::Display for UBigInteger<LIMBS> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.decimal_fmt(true, f)
    }
}

/// Exact signed decimal notation, including the minimum signed value.
/// Uses the unsigned magnitude formatter with the same flags and stack scratch.
///
/// ```
/// use clumsy_compute::BigInteger;
/// assert_eq!(format!("{:08}", BigInteger::<2>::from(-123i16)), "-0000123");
/// assert_eq!(format!("{}", BigInteger::<4>::from(i128::MIN)), i128::MIN.to_string());
/// ```
impl<const LIMBS: usize> fmt::Display for BigInteger<LIMBS> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let negative = self.is_negative();
        let magnitude = if negative { -*self } else { *self };
        UBigInteger { limbs: magnitude.limbs }.decimal_fmt(!negative, f)
    }
}
