//! Scalar bounds travel in the unary packet rather than as Tensor operands.
use super::{
    Operation,
    UnaryOp,
};
use crate::shader_arg::{
    ShaderArg,
    ShaderArgSink,
    ShaderArgSource,
};

/// Invalid clamp configuration. Bounds must have the input's dtype and form an
/// ordered, inclusive interval; NaN endpoints and reversed intervals are errors.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ClampError {
    #[error("clamp bounds must be ordered and must not be NaN")]
    Bounds,
    #[cfg(feature = "serde")]
    #[error(transparent)]
    Literal(#[from] crate::LiteralError),
}

/// Clamp to an inclusive interval in one traversal, preserving input NaNs.
///
/// Bounds are fixed scalar parameters, not differentiable inputs. Infinite and
/// equal endpoints are allowed. Values already inside the interval retain their
/// bits, including signed zero. The chosen derivative is one inside and at both
/// endpoints, and zero outside or at an input NaN. At a degenerate interval this
/// still chooses derivative one exactly at that point.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Clamp<T: Copy> {
    min: T,
    max: T,
}

/// The packet bytes are the two bounds. Decoding goes through [`Clamp::new`], so
/// bytes holding a reversed interval or a NaN bound encode no clamp.
impl<T: Copy + PartialOrd + ShaderArg> ShaderArg for Clamp<T> {
    const BINDINGS: u32 = T::BINDINGS + T::BINDINGS;
    #[inline(always)]
    unsafe fn decode<S: ShaderArgSource>(source: &S, byte: u32, binding: u32) -> Option<Self> {
        let min = unsafe { T::decode(source, byte + core::mem::offset_of!(Self, min) as u32, binding) }?;
        let max = unsafe {
            T::decode(
                source,
                byte + core::mem::offset_of!(Self, max) as u32,
                binding + T::BINDINGS,
            )
        }?;
        Self::new(min, max).ok()
    }
    #[inline(always)]
    fn encode<K: ShaderArgSink + ?Sized>(&self, sink: &mut K, byte: u32) {
        self.min.encode(sink, byte + core::mem::offset_of!(Self, min) as u32);
        self.max.encode(sink, byte + core::mem::offset_of!(Self, max) as u32);
    }
}

impl<T: Copy + PartialOrd> Clamp<T> {
    pub fn new(min: T, max: T) -> Result<Self, ClampError> {
        if min <= max {
            Ok(Self { min, max })
        } else {
            Err(ClampError::Bounds)
        }
    }
}
impl<T: Copy> Clamp<T> {
    pub fn min(&self) -> T {
        self.min
    }
    pub fn max(&self) -> T {
        self.max
    }
}
impl<T: Copy + 'static> Operation for Clamp<T> {
    const KEY: &'static str = "clumsy.math.clamp";
    const INPUTS: &'static [&'static str] = &["input"];
}

#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClampConfig {
    pub min: crate::Literal,
    pub max: crate::Literal,
}
#[cfg(feature = "serde")]
impl<T: crate::LiteralValue + PartialOrd> super::OperationConfig for Clamp<T> {
    type Config = ClampConfig;
    type Error = ClampError;
    fn config(&self) -> Self::Config {
        ClampConfig {
            min: self.min.literal(),
            max: self.max.literal(),
        }
    }
    fn from_config(config: Self::Config) -> Result<Self, Self::Error> {
        Self::new(config.min.get()?, config.max.get()?)
    }
}

macro_rules! clamps {
    ($($ty:ty),+) => {$(
        impl UnaryOp<$ty> for Clamp<$ty> {
            type Output = $ty;
            #[inline(always)]
            fn scalar(&self, x: $ty) -> $ty {
                if x < self.min {
                    self.min
                } else if x > self.max {
                    self.max
                } else {
                    x
                }
            }
        }
    )+};
}
clamps!(
    f32,
    f64,
    crate::F16,
    crate::BF16,
    crate::BigDecimal<3>,
    crate::BigDecimal<15>
);
