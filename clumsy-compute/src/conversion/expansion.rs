//! Exact finite limb sums followed by integer round-to-nearest, ties-to-even.
//! Only x2/x4 F32/F64 pairs are exported. No floating intermediate, FTZ setting,
//! normalization assumption, or component order affects numerical conversion.
//!
//! An exactly zero input converts to `+0`, or to `-0` when its leading
//! component is `-0`: a scalar `-0` and its embedding convert into each other,
//! and exact cancellation gives `+0`. A nonzero value or remainder that rounds
//! to zero keeps its sign; an exactly zero remainder is `+0`.
use super::{
    CastImpl,
    TryCastImpl,
};
use crate::{
    ExpansionBase,
    FloatExpansion,
};

/// A checked expansion conversion cannot represent this input under its finite
/// leading-component contract. Ordinary precision loss is not an error.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpansionCastError {
    NonFinite = 1,
    Overflow = 2,
}
impl core::fmt::Display for ExpansionCastError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NonFinite => "expansion conversion requires finite input components",
            Self::Overflow => "expansion conversion overflows the destination's leading component",
        })
    }
}
impl core::error::Error for ExpansionCastError {}

// In units of 2^-1074, an F64's top occupied bit is at most 2097. Summing
// at most four finite limbs needs bits 0..=2099; 66 u32 words provide 2112.
// Keep every public pair explicit: this bound does NOT authorize arbitrary N.
const WORDS: usize = 66;
type Magnitude = [u32; WORDS];
trait Component: ExpansionBase {
    const FRACTION: u32;
    const EXPONENT: u32;
    const BIAS: i32;
    const MIN_SHIFT: u32;
    fn bits(self) -> u64;
    fn from_bits(bits: u64) -> Self;
}
impl Component for f32 {
    const FRACTION: u32 = 23;
    const EXPONENT: u32 = 8;
    const BIAS: i32 = 127;
    const MIN_SHIFT: u32 = 925;
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
    fn from_bits(bits: u64) -> Self {
        f32::from_bits(bits as u32)
    }
}
impl Component for f64 {
    const FRACTION: u32 = 52;
    const EXPONENT: u32 = 11;
    const BIAS: i32 = 1023;
    const MIN_SHIFT: u32 = 0;
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn from_bits(bits: u64) -> Self {
        f64::from_bits(bits)
    }
}
fn decoded<T: Component>(value: T) -> (bool, u64, u32, u8) {
    let bits = value.bits();
    let negative = bits >> (T::FRACTION + T::EXPONENT) != 0;
    let exponent = (bits >> T::FRACTION) & ((1 << T::EXPONENT) - 1);
    let fraction = bits & ((1 << T::FRACTION) - 1);
    if exponent == (1 << T::EXPONENT) - 1 {
        return (
            negative,
            0,
            0,
            if fraction != 0 {
                3
            } else if negative {
                2
            } else {
                1
            },
        );
    }
    let significand = fraction | if exponent == 0 { 0 } else { 1 << T::FRACTION };
    (
        negative,
        significand,
        T::MIN_SHIFT + exponent.saturating_sub(1) as u32,
        0,
    )
}
fn add_word(value: &mut Magnitude, mut at: usize, mut word: u32) {
    while word != 0 {
        let (sum, carry) = value[at].overflowing_add(word);
        value[at] = sum;
        word = carry as u32;
        at += 1;
    }
}
fn add_component(value: &mut Magnitude, significand: u64, shift: u32) {
    let at = (shift / 32) as usize;
    let lane = shift % 32;
    let low = (significand as u32 as u64) << lane;
    let high = ((significand >> 32) << lane) | (low >> 32);
    add_word(value, at, low as u32);
    add_word(value, at + 1, high as u32);
    add_word(value, at + 2, (high >> 32) as u32);
}
fn compare(a: &Magnitude, b: &Magnitude) -> core::cmp::Ordering {
    for i in (0..WORDS).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    core::cmp::Ordering::Equal
}
// a >= b, established before each call.
fn subtract(a: &mut Magnitude, b: &Magnitude) {
    let mut borrow = false;
    for i in 0..WORDS {
        let (difference, first) = a[i].overflowing_sub(b[i]);
        let (difference, second) = difference.overflowing_sub(borrow as u32);
        a[i] = difference;
        borrow = first | second;
    }
}
struct Exact {
    magnitude: Magnitude,
    /// The sign of the magnitude, or of the zero an empty magnitude rounds to.
    negative: bool,
    special: u8,
}
impl Exact {
    fn sum<T: Component>(values: &[T]) -> Self {
        let mut positive = [0; WORDS];
        let mut negative = [0; WORDS];
        let mut special = 0;
        for &value in values {
            let (sign, significand, shift, class) = decoded(value);
            special |= class;
            add_component(if sign { &mut negative } else { &mut positive }, significand, shift);
        }
        match compare(&positive, &negative) {
            core::cmp::Ordering::Less => {
                subtract(&mut negative, &positive);
                Self {
                    magnitude: negative,
                    negative: true,
                    special,
                }
            }
            core::cmp::Ordering::Greater => {
                subtract(&mut positive, &negative);
                Self {
                    magnitude: positive,
                    negative: false,
                    special,
                }
            }
            core::cmp::Ordering::Equal => Self {
                magnitude: [0; WORDS],
                negative: values
                    .first()
                    .is_some_and(|leading| leading.bits() == 1 << (T::FRACTION + T::EXPONENT)),
                special,
            },
        }
    }
    fn highest(&self) -> Option<u32> {
        for i in (0..WORDS).rev() {
            if self.magnitude[i] != 0 {
                return Some(i as u32 * 32 + 31 - self.magnitude[i].leading_zeros());
            }
        }
        None
    }
    fn bit(&self, at: u32) -> bool {
        self.magnitude[(at / 32) as usize] & (1 << (at % 32)) != 0
    }
    fn any_below(&self, limit: u32) -> bool {
        let words = (limit / 32) as usize;
        for &word in &self.magnitude[..words] {
            if word != 0 {
                return true;
            }
        }
        !limit.is_multiple_of(32) && self.magnitude[words] & ((1 << (limit % 32)) - 1) != 0
    }
    fn round<T: Component>(&self) -> T {
        let sign = (self.negative as u64) << (T::FRACTION + T::EXPONENT);
        let infinity = ((1u64 << T::EXPONENT) - 1) << T::FRACTION;
        if self.special != 0 {
            return <T as Component>::from_bits(match self.special {
                1 => infinity,
                2 => infinity | (1 << (T::FRACTION + T::EXPONENT)),
                _ => infinity | (1 << (T::FRACTION - 1)),
            });
        }
        let Some(highest) = self.highest() else {
            return <T as Component>::from_bits(sign);
        };
        let mut shift = highest.saturating_sub(T::FRACTION).max(T::MIN_SHIFT);
        let mut significand = 0u64;
        for i in 0..=T::FRACTION {
            if self.bit(shift + i) {
                significand |= 1 << i;
            }
        }
        if shift != 0 && self.bit(shift - 1) && (significand & 1 != 0 || self.any_below(shift - 1)) {
            significand += 1;
        }
        if significand == 1 << (T::FRACTION + 1) {
            significand >>= 1;
            shift += 1;
        }
        if significand < 1 << T::FRACTION {
            return <T as Component>::from_bits(sign | significand);
        }
        let exponent = shift as i32 + T::FRACTION as i32 - 1074 + T::BIAS;
        if exponent >= (1 << T::EXPONENT) - 1 {
            return <T as Component>::from_bits(sign | infinity);
        }
        <T as Component>::from_bits(sign | ((exponent as u64) << T::FRACTION) | (significand - (1 << T::FRACTION)))
    }
    fn remove<T: Component>(&mut self, value: T) {
        let (_, significand, shift, _) = decoded(value);
        let mut rounded = [0; WORDS];
        add_component(&mut rounded, significand, shift);
        if compare(&self.magnitude, &rounded).is_lt() {
            subtract(&mut rounded, &self.magnitude);
            self.magnitude = rounded;
            self.negative = !self.negative;
        } else {
            subtract(&mut self.magnitude, &rounded);
            // An exactly zero remainder is `+0`.
            if self.highest().is_none() {
                self.negative = false;
            }
        }
    }
    fn expansion<T: Component, const N: usize>(mut self) -> Result<FloatExpansion<T, N>, ExpansionCastError> {
        if self.special != 0 {
            return Err(ExpansionCastError::NonFinite);
        }
        let mut limbs = [<T as Component>::from_bits(0); N];
        for limb in &mut limbs {
            let value = self.round::<T>();
            let (_, significand, _, special) = decoded(value);
            if special != 0 {
                return Err(ExpansionCastError::Overflow);
            }
            *limb = value;
            if significand == 0 {
                break;
            }
            self.remove(value);
        }
        Ok(FloatExpansion { limbs })
    }
}

macro_rules! scalar {
    ($base:ty, $n:literal) => {
        impl CastImpl<f32> for FloatExpansion<$base, $n> {
            fn cast_into(self) -> f32 {
                Exact::sum(&self.limbs).round()
            }
        }
        impl CastImpl<f64> for FloatExpansion<$base, $n> {
            fn cast_into(self) -> f64 {
                Exact::sum(&self.limbs).round()
            }
        }
    };
}
scalar!(f32, 2);
scalar!(f32, 4);
scalar!(f64, 2);
scalar!(f64, 4);
macro_rules! checked {
    ($source:ty, $base:ty, $n:literal, $values:expr) => {
        impl TryCastImpl<FloatExpansion<$base, $n>> for $source {
            type Error = ExpansionCastError;
            fn try_cast_into(self) -> Result<FloatExpansion<$base, $n>, Self::Error> {
                Exact::sum(&($values)(self)).expansion()
            }
        }
    };
}
// A same-base finite scalar is exact: preserve its bits and leave zero residuals.
macro_rules! embedded {
    ($base:ty; $($n:literal),+) => {$(
        impl TryCastImpl<FloatExpansion<$base, $n>> for $base {
            type Error = ExpansionCastError;
            fn try_cast_into(self) -> Result<FloatExpansion<$base, $n>, Self::Error> {
                if self.is_finite() {
                    Ok(FloatExpansion::from(self))
                } else {
                    Err(ExpansionCastError::NonFinite)
                }
            }
        }
    )+};
}
embedded!(f32; 2, 4);
embedded!(f64; 2, 4);
checked!(f32, f64, 2, |v| [v]);
checked!(f32, f64, 4, |v| [v]);
checked!(f64, f32, 2, |v| [v]);
checked!(f64, f32, 4, |v| [v]);
macro_rules! from_expansion {
    ($base:ty, $n:literal; $(($dest:ty, $m:literal)),+) => {
        $(checked!(FloatExpansion<$base, $n>, $dest, $m, |v: FloatExpansion<$base, $n>| v.limbs);)+
    };
}
from_expansion!(f32, 2; (f32, 4), (f64, 2), (f64, 4));
from_expansion!(f32, 4; (f32, 2), (f64, 2), (f64, 4));
from_expansion!(f64, 2; (f32, 2), (f32, 4), (f64, 4));
from_expansion!(f64, 4; (f32, 2), (f32, 4), (f64, 2));

impl From<ExpansionCastError> for u8 {
    fn from(error: ExpansionCastError) -> Self {
        error as u8
    }
}
