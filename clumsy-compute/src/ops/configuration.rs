//! Operation identity and optional configuration, independent of Tensor/backends.
/// A stable identity for the mathematical operation, not a guarantee that a
/// runtime exports every dtype/backend combination. Generic parameters are config.
/// Identity does not copy the operation or its owned invocation state. Numerical
/// adapters that copy a value state that bound separately.
pub trait Operation: 'static {
    const KEY: &'static str;
    const VERSION: u32 = 1;
    const INPUTS: &'static [&'static str];
    const OUTPUTS: &'static [&'static str] = &["output"];
}
/// Bind a supported binary input pair without creating a scalar Tensor.
/// The bound operation accepts the same left type and preserves the binary output.
/// Select both types explicitly when the left type cannot be inferred.
///
/// ```
/// use clumsy_compute::{BF16, ops::{BindRhs, Powf, UnaryOp}};
/// let op = <Powf as BindRhs<BF16, f32>>::bind_rhs(0.5f32);
/// assert_eq!(op.scalar(BF16::from_f32(4.0)).to_f32(), 2.0);
/// ```
/// ```compile_fail
/// use clumsy_compute::ops::{BindRhs, Powf};
/// let _ = <Powf as BindRhs<f32, f64>>::bind_rhs(0.5f64);
/// ```
/// ```compile_fail
/// use clumsy_compute::{F16, ops::{BindRhs, Powf}};
/// let _ = <Powf as BindRhs<F16>>::bind_rhs(F16::from_f32(0.5));
/// ```
pub trait BindRhs<L: Copy, R: Copy + 'static = L>: Operation + super::BinaryOp<L, R> {
    type Bound: Operation + super::UnaryOp<L, Output = <Self as super::BinaryOp<L, R>>::Output>;
    fn bind_rhs(value: R) -> Self::Bound;
}

#[cfg(feature = "serde")]
use crate::Literal;
#[cfg(feature = "serde")]
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};

/// The operation owns its configuration format and reconstruction. Runtime
/// adapters only connect this to their tensor traversal and module registry.
#[cfg(feature = "serde")]
pub trait OperationConfig: Operation {
    type Config: Serialize + DeserializeOwned;
    type Error: core::error::Error + Send + Sync + 'static;
    fn config(&self) -> Self::Config;
    fn from_config(config: Self::Config) -> Result<Self, Self::Error>
    where
        Self: Sized;
}
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmptyConfig {}
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalarConfig {
    pub value: Literal,
}
/// Receive a reconstructed copyable scalar operation for reusable numerical
/// bindings. General owned configurations do not use this scalar-family visitor.
#[cfg(feature = "serde")]
pub trait OperationConfigVisitor: Sized {
    type Output;
    fn visit<Op: OperationConfig<Config = ScalarConfig> + Copy>(self, op: Op) -> Self::Output;
}
/// Reconstruct a scalar configuration before the eventual input dtype is known.
/// Every reconstructed operation shares this family's key, version, ports and
/// configuration schema. Invalid literals return before invoking the visitor;
/// successful reconstruction invokes it exactly once. Input compatibility is
/// still determined by the concrete operation's typed execution traits.
#[cfg(feature = "serde")]
pub trait ScalarConfigFamily: Operation {
    fn from_scalar_config<V: OperationConfigVisitor>(
        config: ScalarConfig,
        visitor: V,
    ) -> Result<V::Output, crate::LiteralError>;
}
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowiConfig {
    pub exponent: u32,
}

macro_rules! unit_op {
    ($ty:ty, $key:expr, [$($input:literal),*]) => {
        impl $crate::ops::Operation for $ty {
            const KEY: &'static str = $key;
            const INPUTS: &'static [&'static str] = &[$($input),*];
        }
        impl $crate::shader_arg::ShaderArg for $ty {
            const BINDINGS: u32 = 0;
            #[inline(always)]
            unsafe fn decode<S: $crate::shader_arg::ShaderArgSource>(_: &S, _: u32, _: u32) -> Option<Self> {
                const { assert!(size_of::<$ty>() == 0, "a unit operation carries no bytes") };
                Some(<$ty as Default>::default())
            }
            #[inline(always)]
            fn encode<K: $crate::shader_arg::ShaderArgSink + ?Sized>(&self, _: &mut K, _: u32) {}
        }
        #[cfg(feature = "serde")]
        impl $crate::ops::OperationConfig for $ty {
            type Config = $crate::ops::EmptyConfig;
            type Error = core::convert::Infallible;
            fn config(&self) -> Self::Config { $crate::ops::EmptyConfig {} }
            fn from_config(_: Self::Config) -> Result<Self, Self::Error> { Ok(Self::default()) }
        }
    };
}
pub(super) use unit_op;

// Keep a literal configuration in each callback arm so the traversal can
// specialize its loop. Construction and variant order belong to the operation.
macro_rules! selector_unswitch {
    ($field:tt, $constructor:path; $($variant:path),+ $(,)?) => {
        #[inline(always)]
        fn unswitch<R>(&self, run: impl FnOnce(&Self) -> R) -> R {
            match self.$field {
                $($variant => run(&$constructor($variant)),)+
            }
        }
    };
}
pub(super) use selector_unswitch;
