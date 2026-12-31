//! Rounding direction is independent of arithmetic accuracy policy. Native LLVM
//! intrinsics implement each requested mode for binary floats.
//! <https://doc.rust-lang.org/core/f32/math/fn.round.html>
use super::{
    Operation,
    UnaryOp,
};
use crate::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};

/// Nearest-even is the default. All modes preserve signed zero and
/// infinities; NaN class, not payload, is preserved. Integer inputs are identity.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum RoundMode {
    #[default]
    NearestEven = 0,
    NearestAway = 1,
    TowardZero = 2,
    Up = 3,
    Down = 4,
}
/// Round to an integer in the requested direction. Binary floats use native
/// compiler operations without changing the requested tie rule.
/// FP8 uses half working precision only with native half support; otherwise it
/// rounds the F32 result directly to FP8.
/// Decimal rounding discards fractional places directly, without first rounding
/// the coefficient to the arithmetic context's significant-digit precision.
///
/// ```
/// use clumsy_compute::ops::{Round,RoundMode,Recip,Policy,UnaryOp};
/// assert_eq!(Round::default().scalar(2.5f32),2.0);
/// assert_eq!(Round(RoundMode::NearestAway).scalar(2.5f32),3.0);
/// assert_eq!(Round(RoundMode::TowardZero).scalar(-2.75f32),-2.0);
/// assert_eq!(Recip::default().scalar(4.0f32),0.25);
/// assert_eq!(Recip(Policy::Approx).scalar(4.0f32),0.25);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, crate::ShaderArg)]
pub struct Round(pub RoundMode);
crate::shader_arg::variant_shader_arg!(RoundMode: NearestEven, NearestAway, TowardZero, Up, Down);
impl Operation for Round {
    const KEY: &'static str = "clumsy.math.round";
    const INPUTS: &'static [&'static str] = &["input"];
}
/// A missing mode means nearest-even.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundConfig {
    #[serde(default)]
    pub mode: RoundMode,
}
#[cfg(feature = "serde")]
impl super::OperationConfig for Round {
    type Config = RoundConfig;
    type Error = core::convert::Infallible;
    fn config(&self) -> RoundConfig {
        RoundConfig { mode: self.0 }
    }
    fn from_config(config: RoundConfig) -> Result<Self, Self::Error> {
        Ok(Self(config.mode))
    }
}
macro_rules! native {
    ($this:ident,$x:ident,$module:ident) => {
        match $this.0 {
            RoundMode::NearestEven => core::$module::math::round_ties_even($x),
            RoundMode::NearestAway => core::$module::math::round($x),
            RoundMode::TowardZero => core::$module::math::trunc($x),
            RoundMode::Up => core::$module::math::ceil($x),
            RoundMode::Down => core::$module::math::floor($x),
        }
    };
}
macro_rules! real {($($ty:ident),+)=>{$(
    impl UnaryOp<$ty> for Round {
        type Output=$ty;
        super::configuration::selector_unswitch!(0, Self; RoundMode::NearestEven, RoundMode::NearestAway, RoundMode::TowardZero, RoundMode::Up, RoundMode::Down);
        #[inline(always)] fn scalar(&self,x:$ty)->$ty {native!(self,x,$ty)}
    }
)+};}
real!(f32, f64);
impl<const N: usize> UnaryOp<crate::BigDecimal<N>> for Round
where
    crate::BigDecimal<N>: crate::RegisteredDecimal,
{
    type Output = crate::BigDecimal<N>;
    #[inline(always)]
    fn scalar(&self, x: Self::Output) -> Self::Output {
        use crate::RoundingMode;
        // An integral value need not fit at scale zero. Keep its compact form.
        if x.scale() <= 0 {
            return x;
        }
        let mode = match self.0 {
            RoundMode::NearestEven => RoundingMode::HalfEven,
            RoundMode::NearestAway => RoundingMode::HalfUp,
            RoundMode::TowardZero => RoundingMode::TowardZero,
            RoundMode::Up => RoundingMode::TowardPositive,
            RoundMode::Down => RoundingMode::TowardNegative,
        };
        x.rescale(0, mode)
            .expect("discarding fractional places fits the coefficient")
    }
}
macro_rules! integers {($($ty:ty),+)=>{$(
    impl UnaryOp<$ty> for Round {
        type Output=$ty;
        #[inline(always)] fn scalar(&self,x:$ty)->$ty {x}
    }
)+};}
integers!(u8, i8, u16, i16, u32, i32, u64, i64);
impl UnaryOp<F16> for Round {
    type Output = F16;
    super::configuration::selector_unswitch!(0, Self; RoundMode::NearestEven, RoundMode::NearestAway, RoundMode::TowardZero, RoundMode::Up, RoundMode::Down);
    #[inline(always)]
    fn scalar(&self, x: F16) -> F16 {
        #[cfg(clumsy_hip)]
        if crate::FP16_NATIVE {
            let x = f16::from_bits(x.to_bits());
            let value = match self.0 {
                RoundMode::NearestEven => x.round_ties_even(),
                RoundMode::NearestAway => x.round(),
                RoundMode::TowardZero => x.trunc(),
                RoundMode::Up => x.ceil(),
                RoundMode::Down => x.floor(),
            };
            return F16::from_bits(value.to_bits());
        }
        self.scalar(x.to_f32()).conv()
    }
}
impl UnaryOp<BF16> for Round {
    type Output = BF16;
    super::configuration::selector_unswitch!(0, Self; RoundMode::NearestEven, RoundMode::NearestAway, RoundMode::TowardZero, RoundMode::Up, RoundMode::Down);
    #[inline(always)]
    fn scalar(&self, x: BF16) -> BF16 {
        self.scalar(x.to_f32()).conv()
    }
}
macro_rules! fp8 {
    ($ty:ty,$infinity:expr) => {
        impl UnaryOp<$ty> for Round {
            type Output = $ty;
            super::configuration::selector_unswitch!(0, Self; RoundMode::NearestEven, RoundMode::NearestAway, RoundMode::TowardZero, RoundMode::Up, RoundMode::Down);
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                if $infinity && x.to_bits() & 0x7f == 0x7c {
                    return x;
                }
                if crate::FP16_NATIVE {
                    self.scalar(x.conv::<F16>()).conv()
                } else {
                    self.scalar(x.to_f32()).conv()
                }
            }
        }
    };
}
fp8!(F8E4M3FN, false);
fp8!(F8E5M2, true);
