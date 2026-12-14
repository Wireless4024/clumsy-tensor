//! Elementwise extremes and comparisons. Floating Maximum and Minimum propagate
//! either NaN operand. Comparisons forward core's PartialEq/PartialOrd and write
//! 1 or 0 as u8; floating NaN comparisons are 0 except NotEqual. Narrow floats
//! compare and select through their exact F32 values.
use super::{
    Binary,
    BinaryOp,
};
use crate::{
    BF16,
    F16,
};

macro_rules! unit {
    ($($name:ident, $key:literal);+ $(;)?) => {$(
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        super::configuration::unit_op!($name, $key, ["lhs", "rhs"]);
    )+};
}
unit!(Maximum, "clumsy.math.maximum"; Minimum, "clumsy.math.minimum"; Equal, "clumsy.math.eq"; NotEqual, "clumsy.math.ne";
    Less, "clumsy.math.lt"; LessEqual, "clumsy.math.le"; Greater, "clumsy.math.gt"; GreaterEqual, "clumsy.math.ge");

macro_rules! comparisons {
    ($($name:ident, $bound:ident, $op:tt);+ $(;)?) => {$(
        impl<T: Copy + core::cmp::$bound> BinaryOp<T> for $name {
            type Output = u8;
            const OP:Option<Binary>=Some(Binary::$name);
            #[inline(always)] fn scalar(&self, lhs: T, rhs: T) -> u8 { u8::from(lhs $op rhs) }
        }
    )+};
}
comparisons!(Equal, PartialEq, ==; NotEqual, PartialEq, !=;
    Less, PartialOrd, <; LessEqual, PartialOrd, <=; Greater, PartialOrd, >; GreaterEqual, PartialOrd, >=);
macro_rules! integer_extremes {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty> for Maximum { type Output = $ty; const OP:Option<Binary>=Some(Binary::Maximum); #[inline(always)] fn scalar(&self, lhs: $ty, rhs: $ty) -> $ty { Ord::max(lhs, rhs) } }
        impl BinaryOp<$ty> for Minimum { type Output = $ty; const OP:Option<Binary>=Some(Binary::Minimum); #[inline(always)] fn scalar(&self, lhs: $ty, rhs: $ty) -> $ty { Ord::min(lhs, rhs) } }
    )+};
}
integer_extremes!(u8, i8, u16, i16, u32, i32, u64, i64);
macro_rules! float_extremes {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty> for Maximum { type Output = $ty; const OP:Option<Binary>=Some(Binary::Maximum); #[inline(always)] fn scalar(&self, lhs: $ty, rhs: $ty) -> $ty { if lhs.is_nan() {lhs} else if rhs.is_nan() {rhs} else {lhs.max(rhs)} } }
        impl BinaryOp<$ty> for Minimum { type Output = $ty; const OP:Option<Binary>=Some(Binary::Minimum); #[inline(always)] fn scalar(&self, lhs: $ty, rhs: $ty) -> $ty { if lhs.is_nan() {lhs} else if rhs.is_nan() {rhs} else {lhs.min(rhs)} } }
    )+};
}
float_extremes!(f32, f64);
// Select stored NaNs without converting their payloads.
macro_rules! narrow_extremes {
    ($($ty:ty),+) => {$(
        impl BinaryOp<$ty> for Maximum { type Output = $ty; const OP:Option<Binary>=Some(Binary::Maximum); #[inline(always)] fn scalar(&self, lhs: $ty, rhs: $ty) -> $ty { if lhs.is_nan() {lhs} else if rhs.is_nan() {rhs} else {<$ty>::from_f32(lhs.to_f32().max(rhs.to_f32()))} } }
        impl BinaryOp<$ty> for Minimum { type Output = $ty; const OP:Option<Binary>=Some(Binary::Minimum); #[inline(always)] fn scalar(&self, lhs: $ty, rhs: $ty) -> $ty { if lhs.is_nan() {lhs} else if rhs.is_nan() {rhs} else {<$ty>::from_f32(lhs.to_f32().min(rhs.to_f32()))} } }
    )+};
}
narrow_extremes!(F16, BF16);

impl<const N: usize, S: crate::DecimalScale> BinaryOp<crate::BigDecimal<N, S>> for Maximum {
    type Output = crate::BigDecimal<N, S>;
    const OP: Option<Binary> = Some(Binary::Maximum);
    #[inline(always)]
    fn scalar(&self, lhs: Self::Output, rhs: Self::Output) -> Self::Output {
        Ord::max(lhs, rhs)
    }
}
impl<const N: usize, S: crate::DecimalScale> BinaryOp<crate::BigDecimal<N, S>> for Minimum {
    type Output = crate::BigDecimal<N, S>;
    const OP: Option<Binary> = Some(Binary::Minimum);
    #[inline(always)]
    fn scalar(&self, lhs: Self::Output, rhs: Self::Output) -> Self::Output {
        Ord::min(lhs, rhs)
    }
}
