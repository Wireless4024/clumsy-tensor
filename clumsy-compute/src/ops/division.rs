//! Div independently selects accuracy policy and integer quotient rounding.
//! Explicit floating hooks never go through the default '/';
//! div_full/div_approx remain on the Division interface.
use super::{
    BinaryOp,
    Div,
    Policy,
};
use crate::{
    BF16,
    BF16x2,
    Division,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    Simd128,
};

macro_rules! division {
    ($split_policy:expr; $ty:ty $(, $pack:ty)?) => {
        impl BinaryOp<$ty> for Div {
            #[inline(always)]
            fn unswitch<Out>(&self, run: impl FnOnce(&Self) -> Out) -> Out {
                if $split_policy {
                    match self.0 {
                        Policy::Full => run(&Self(Policy::Full, self.1)),
                        Policy::Approx => run(&Self(Policy::Approx, self.1)),
                    }
                } else { run(self) }
            }
            #[inline(always)]
            fn scalar(&self, lhs: $ty, rhs: $ty) -> Self::Output {
                match self.0 { Policy::Full => lhs.div_full(rhs), Policy::Approx => lhs.div_approx(rhs) }
            }
            $(
            #[cfg(all(clumsy_cuda, clumsy_nvvm_sm89))]
            #[inline(always)]
            unsafe fn vector128_with_scratch<M:crate::memory::Memory<Self::Scratch,Access=crate::memory::ReadWrite>>(
                &self,lhs:Simd128<$ty>,rhs:Simd128<$ty>,_:M)-><$ty as crate::VectorElement<16>>::Mapped<Self::Output> {
                self.vector128(lhs,rhs)
            }
            // The packet path keeps the FP8 pair conversion and selects the
            // same leaf as the scalar path.
            #[cfg(all(clumsy_cuda, clumsy_nvvm_sm89))]
            #[inline(always)]
            fn vector128(&self, lhs: Simd128<$ty>, rhs: Simd128<$ty>)
                -> <$ty as crate::VectorElement<16>>::Mapped<Self::Output> {
                let lhs = lhs.reinterpret::<$pack>(); let rhs = rhs.reinterpret::<$pack>();
                match self.0 {
                    Policy::Full => lhs.map2(rhs, Division::div_full),
                    Policy::Approx => lhs.map2(rhs, Division::div_approx),
                }.reinterpret::<$ty>().into_buffer()
            }
            )?
        }
    };
}
macro_rules! values {
    ($split_policy:expr; $($ty:ty $(=> $pack:ty)?),+ $(,)?) => {$(
        division!($split_policy; $ty $(, $pack)?);
        // A SIMD value may itself be passed to a scalar operation hook. Use
        // the same dtype-aware dispatch there too, with the same leaves.
        division!($split_policy; Simd128<$ty>);
        cfg_if::cfg_if! {
            if #[cfg(clumsy_wide_packets)] {
                division!($split_policy; crate::Simd256<$ty>);
                division!($split_policy; crate::Simd512<$ty>);
            }
        }
    )+};
}
// F64's approximate leaf is its full leaf; keep the observable configuration.
values!(false; f64);
values!(true; f32, F16, BF16, F16x2, BF16x2,
    F8E4M3FN => F8E4M3FNx2, F8E5M2 => F8E5M2x2,
    F8E4M3FNx2, F8E5M2x2, F8E4M3FNx4, F8E5M2x4);

/// Integer quotient rounding, independent of division accuracy policy.
/// Only effective for integer dtypes; ignored for floating and custom types.
/// This is not directed IEEE floating-point division or `ceil(lhs / rhs)` on floats.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum Rounding {
    /// Preserve the dtype's division: toward zero for integers, the selected
    /// floating leaf for floats, or core::ops::Div for custom types.
    #[default]
    Default = 0,
    /// Integer quotient toward positive infinity.
    Ceil = 1,
    /// Integer quotient toward negative infinity.
    Floor = 2,
}
crate::shader_arg::variant_shader_arg!(Rounding: Default, Ceil, Floor);
#[cfg(feature = "serde")]
impl Rounding {
    fn is_default(&self) -> bool {
        *self == Self::Default
    }
}
/// A missing `rounding` means `Rounding::Default`; a missing `policy` means the default policy.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DivConfig {
    #[serde(default)]
    pub policy: Policy,
    #[serde(default, skip_serializing_if = "Rounding::is_default")]
    pub rounding: Rounding,
}
#[cfg(feature = "serde")]
impl super::OperationConfig for Div {
    type Config = DivConfig;
    type Error = core::convert::Infallible;
    fn config(&self) -> DivConfig {
        DivConfig {
            policy: self.0,
            rounding: self.1,
        }
    }
    fn from_config(config: DivConfig) -> Result<Self, Self::Error> {
        Ok(Self(config.policy, config.rounding))
    }
}
macro_rules! rounded_integer {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty> for Div {
            #[inline(always)]
            fn scalar(&self, lhs: $ty, rhs: $ty) -> Self::Output {
                match self.1 { Rounding::Default => lhs / rhs,
                    Rounding::Ceil => lhs.div_ceil(rhs), Rounding::Floor => lhs.div_floor(rhs) }
            }
        }
    )+};
}
rounded_integer!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);
macro_rules! rounded_big_integer {
    ($($ty:ident),+) => {$(
        impl<const N: usize> BinaryOp<crate::$ty<N>> for Div {
            #[inline(always)]
            fn scalar(&self, lhs: crate::$ty<N>, rhs: crate::$ty<N>) -> Self::Output {
                match self.1 { Rounding::Default => lhs / rhs,
                    Rounding::Ceil => lhs.div_ceil(rhs), Rounding::Floor => lhs.div_floor(rhs) }
            }
        }
    )+};
}
rounded_big_integer!(BigInteger, UBigInteger);
