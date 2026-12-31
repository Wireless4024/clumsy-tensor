//! Unary bindings of an existing binary operation's constant RIGHT operand.
//! Values remain typed configuration, not tensor storage or trainable operands.
//! Homogeneous packets delegate to the binary packet method with a splatted RHS;
//! mixed-type powers retain their scalar lane defaults and actual exponent type.
//! CPU/CUDA/HIP F64 UDiv follows NumericalPolicy: Pytorch/Fast multiply by the rounded
//! reciprocal of the scalar, while Accuracy retains division. Other dtypes,
//! binary Div and the full-division backward rule are unchanged.
use super::{
    Add,
    BinaryOp,
    BindRhs,
    Div,
    Mul,
    Operation,
    Powf,
    Powi,
    Sub,
    UnaryOp,
};
use crate::{
    Simd128,
    VectorElement,
    memory::{
        Memory,
        ReadWrite,
    },
};
#[cfg(clumsy_wide_packets)]
use crate::{
    Simd256,
    Simd512,
};

mod backward;
#[cfg(feature = "serde")]
mod configuration;

macro_rules! arithmetic {
    ($($name:ident => $op:ident::$method:ident),+ $(,)?) => {$(
        #[doc = concat!("Bind the right operand of [`", stringify!($op), "`]. No operand swapping or conversion.")]
        /// Default behavior, output types, packet arithmetic and the numerical
        /// contract are inherited from the binary operation.
        /// CPU/CUDA/HIP F64 UDiv is the exception: [super::NumericalPolicy] selects
        /// reciprocal multiplication for Pytorch/Fast and division for Accuracy.
        /// This value is not a graph parent.
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name<T: Copy>(pub T) where $op: BinaryOp<T>;
        impl<T: Copy + 'static> Operation for $name<T> where $op: BinaryOp<T> {
            const KEY: &'static str = concat!("clumsy.math.u", stringify!($method));
            const INPUTS: &'static [&'static str] = &["lhs"];
        }
        impl<T: Copy + 'static> BindRhs<T> for $op where $op: BinaryOp<T> {
            type Bound = $name<T>;
            fn bind_rhs(value: T) -> Self::Bound { $name(value) }
        }
        #[cfg(feature = "serde")]
        impl<T: crate::LiteralValue> super::OperationConfig for $name<T> where $op: BinaryOp<T> {
            type Config = super::ScalarConfig;
            type Error = crate::LiteralError;
            fn config(&self) -> Self::Config { super::ScalarConfig { value: self.0.literal() } }
            fn from_config(config: Self::Config) -> Result<Self, crate::LiteralError> { Ok(Self(config.value.get()?)) }
        }
        impl<T: Copy> UnaryOp<T> for $name<T> where $op: BinaryOp<T> {
            type Output=<$op as BinaryOp<T>>::Output;
            type Scratch=<$op as BinaryOp<T>>::Scratch;
            const COMPLEX:bool=<$op as BinaryOp<T>>::COMPLEX;
            #[inline(always)] default fn scalar(&self,x:T)->Self::Output {<$op>::default().scalar(x,self.0)}
            #[inline(always)]
            unsafe fn scalar_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(&self,x:T,scratch:M)->Self::Output {
                // Preserve scalar-only overrides such as F64 UDiv.
                if size_of::<Self::Scratch>()==0 {self.scalar(x)}
                else {unsafe {<$op>::default().scalar_with_scratch(x,self.0,scratch)}}
            }
            #[inline(always)]
            unsafe fn vector128_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
                &self,x:Simd128<T>,scratch:M)-><T as VectorElement<16>>::Mapped<Self::Output>
            where T:VectorElement<16> {
                if size_of::<Self::Scratch>()==0 {self.vector128(x)}
                else {unsafe {<$op>::default().vector128_with_scratch(x,Simd128::splat(self.0),scratch)}}
            }



            #[inline(always)]
            default fn vector128(&self,x:Simd128<T>)-><T as VectorElement<16>>::Mapped<Self::Output>
            where T:VectorElement<16> {
                <$op as BinaryOp<T>>::vector128(&<$op>::default(),x,Simd128::splat(self.0))
            }
            #[cfg(clumsy_wide_packets)]
            #[inline(always)]
            default fn vector256(&self,x:Simd256<T>)-><T as VectorElement<32>>::Mapped<Self::Output>
            where T:VectorElement<32>+VectorElement<16> {
                <$op as BinaryOp<T>>::vector256(&<$op>::default(),x,Simd256::splat(self.0))
            }
            #[cfg(clumsy_wide_packets)]
            #[inline(always)]
            default fn vector512(&self,x:Simd512<T>)-><T as VectorElement<64>>::Mapped<Self::Output>
            where T:VectorElement<64>+VectorElement<32>+VectorElement<16> {
                <$op as BinaryOp<T>>::vector512(&<$op>::default(),x,Simd512::splat(self.0))
            }
        }
    )+};
}
arithmetic!(UAdd=>Add::add,USub=>Sub::sub,UMul=>Mul::mul,UDiv=>Div::div);

impl UnaryOp<f64> for UDiv<f64> {
    #[inline(always)]
    fn scalar(&self, x: f64) -> f64 {
        if super::NumericalPolicy::default().prefer_torch() {
            x * (1.0 / self.0)
        } else {
            Div::default().scalar(x, self.0)
        }
    }
    #[inline(always)]
    fn vector128(&self, x: Simd128<f64>) -> <f64 as VectorElement<16>>::Mapped<f64> {
        x.map(
            #[inline(always)]
            |value| self.scalar(value),
        )
        .into_buffer()
    }
    #[cfg(clumsy_wide_packets)]
    #[inline(always)]
    fn vector256(&self, x: Simd256<f64>) -> <f64 as VectorElement<32>>::Mapped<f64> {
        x.map(
            #[inline(always)]
            |value| self.scalar(value),
        )
        .into_buffer()
    }
    #[cfg(clumsy_wide_packets)]
    #[inline(always)]
    fn vector512(&self, x: Simd512<f64>) -> <f64 as VectorElement<64>>::Mapped<f64> {
        x.map(
            #[inline(always)]
            |value| self.scalar(value),
        )
        .into_buffer()
    }
}

/// Bind Powf's exponent, never its base. Narrow/F32 inputs require an F32
/// exponent; F64 and registered decimals require a same-width exponent.
/// Binary floats default to libm; `Powf::approx` is an explicit F32 choice.
///
/// ```
/// use clumsy_compute::{F16, ops::{UnaryOp, UPowf, USub}};
/// assert_eq!(UPowf(0.5f32).scalar(F16::from_f32(4.0)).to_f32(), 2.0);
/// assert_eq!(UPowf(3.0f64).scalar(-2.0f64), -8.0);
/// assert_eq!(USub(3.0f32).scalar(2.0), -1.0);
/// ```
/// ```compile_fail
/// use clumsy_compute::{F16, ops::UPowf};
/// let _ = UPowf(F16::from_f32(0.5));
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::UPowf;
/// let _ = UPowf(2u32);
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::UPowf;
/// let _ = UPowf(true);
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::UPowf;
/// let _ = UPowf("bad exponent");
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::UPowf;
/// let _ = UPowf::<u32>::default();
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct UPowf<R: Copy>(pub R)
where
    Powf: BinaryOp<R>;
impl<R: Copy + 'static> Operation for UPowf<R>
where
    Powf: BinaryOp<R>,
{
    const KEY: &'static str = "clumsy.math.upowf";
    const INPUTS: &'static [&'static str] = &["base"];
}
impl<L: Copy, R: Copy + 'static> BindRhs<L, R> for Powf
where
    Powf: BinaryOp<R> + BinaryOp<L, R>,
{
    type Bound = UPowf<R>;
    fn bind_rhs(value: R) -> Self::Bound {
        UPowf(value)
    }
}
#[cfg(feature = "serde")]
impl<R: crate::LiteralValue> super::OperationConfig for UPowf<R>
where
    Powf: BinaryOp<R>,
{
    type Config = super::ScalarConfig;
    type Error = crate::LiteralError;
    fn config(&self) -> Self::Config {
        super::ScalarConfig {
            value: self.0.literal(),
        }
    }
    fn from_config(config: Self::Config) -> Result<Self, crate::LiteralError> {
        Ok(Self(config.value.get()?))
    }
}
impl<T: Copy, R: Copy> UnaryOp<T> for UPowf<R>
where
    Powf: BinaryOp<R> + BinaryOp<T, R>,
{
    type Output = <Powf as BinaryOp<T, R>>::Output;
    const COMPLEX: bool = <Powf as BinaryOp<T, R>>::COMPLEX;
    #[inline(always)]
    fn scalar(&self, x: T) -> Self::Output {
        <Powf as BinaryOp<T, R>>::scalar(&Powf, x, self.0)
    }
}

/// Bind an exact nonnegative U32 exponent. No signed reinterpretation or
/// exponent-to-float conversion; the operation retains Powi's algorithm.
///
/// ```
/// use clumsy_compute::ops::{UnaryOp, UPowi};
/// assert_eq!(UPowi(u32::MAX).scalar(-1.0f32), -1.0);
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::UPowi;
/// let _ = UPowi(-1i32);
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct UPowi(pub u32);
impl Operation for UPowi {
    const KEY: &'static str = "clumsy.math.upowi";
    const INPUTS: &'static [&'static str] = &["base"];
}
#[cfg(feature = "serde")]
impl super::OperationConfig for UPowi {
    type Config = super::PowiConfig;
    type Error = crate::LiteralError;
    fn config(&self) -> Self::Config {
        super::PowiConfig { exponent: self.0 }
    }
    fn from_config(config: Self::Config) -> Result<Self, crate::LiteralError> {
        Ok(Self(config.exponent))
    }
}
impl<T: Copy> UnaryOp<T> for UPowi
where
    Powi: BinaryOp<T, u32>,
{
    type Output = <Powi as BinaryOp<T, u32>>::Output;
    const COMPLEX: bool = <Powi as BinaryOp<T, u32>>::COMPLEX;
    #[inline(always)]
    fn scalar(&self, x: T) -> Self::Output {
        Powi.scalar(x, self.0)
    }
}
