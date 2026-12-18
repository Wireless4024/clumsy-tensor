//! Runtime scalar registration and default dense training precision.
use crate::spec::{
    GradientServices,
    services,
};
use crate::{
    DType,
    Tensor,
    TensorElement,
};
use clumsy_kernels::optim::OptimizerScalar;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerStateFormat {
    Dense,
    Bnb8,
}

// The unary/binary dispatch and training capability query consume this same
// registration. Adding a decimal width does not add optimizer-specific cases.
macro_rules! runtime_scalars { ($dispatch:ident) => { $dispatch!(
    clumsy_compute::DType::U8=>u8,clumsy_compute::DType::I8=>i8,
    clumsy_compute::DType::U16=>u16,clumsy_compute::DType::I16=>i16,
    clumsy_compute::DType::U32=>u32,clumsy_compute::DType::I32=>i32,
    clumsy_compute::DType::U64=>u64,clumsy_compute::DType::I64=>i64,
    clumsy_compute::DType::F32=>f32,clumsy_compute::DType::F64=>f64,
    clumsy_compute::DType::F16=>$crate::F16,clumsy_compute::DType::BF16=>$crate::BF16,
    clumsy_compute::DType::F8E4M3FN=>$crate::F8E4M3FN,clumsy_compute::DType::F8E5M2=>$crate::F8E5M2,
    clumsy_compute::DType::F8E8M0FNU=>$crate::F8E8M0FNU,clumsy_compute::DType::F4E2M1FN=>$crate::F4E2M1FN,
    clumsy_compute::DType::DECIMAL128=>clumsy_compute::BigDecimal<3>,
    clumsy_compute::DType::DECIMAL512=>clumsy_compute::BigDecimal<15>
) }; }
pub(crate) use runtime_scalars;

trait Working: TensorElement {
    fn services() -> Option<&'static GradientServices>;
}
impl<T: TensorElement> Working for T {
    default fn services() -> Option<&'static GradientServices> {
        None
    }
}
impl Working for f32 {
    fn services() -> Option<&'static GradientServices> {
        Some(services::<Self>())
    }
}
impl Working for f64 {
    fn services() -> Option<&'static GradientServices> {
        Some(services::<Self>())
    }
}
impl<const N: usize> Working for clumsy_compute::BigDecimal<N> {
    fn services() -> Option<&'static GradientServices> {
        Some(services::<Self>())
    }
}
trait OptimizerWorking {
    fn supported() -> bool;
}
impl<T> OptimizerWorking for T {
    default fn supported() -> bool {
        false
    }
}
impl<T: OptimizerScalar> OptimizerWorking for T {
    fn supported() -> bool {
        true
    }
}
trait Bnb8Parameter {
    fn supported() -> bool;
}
impl<T> Bnb8Parameter for T {
    default fn supported() -> bool {
        false
    }
}
impl<T> Bnb8Parameter for T
where
    clumsy_kernels::optim::bnb8::Bnb8Args<T>: clumsy_compute::Entry,
    f32: clumsy_compute::CastImpl<T>,
{
    fn supported() -> bool {
        true
    }
}
fn bnb8_parameter(dtype: DType) -> bool {
    macro_rules! dispatch {($($dtype:pat=>$ty:ty),+ $(,)?)=>{match dtype {$($dtype=><$ty as Bnb8Parameter>::supported(),)+ _=>false}};}
    runtime_scalars!(dispatch)
}
fn optimizer_working(dtype: DType) -> bool {
    macro_rules! dispatch {($($dtype:pat=>$ty:ty),+ $(,)?)=>{match dtype {$($dtype=><$ty as OptimizerWorking>::supported(),)+ _=>false}};}
    runtime_scalars!(dispatch)
}
pub(crate) fn working_services(dtype: DType) -> Option<&'static GradientServices> {
    macro_rules! dispatch { ($($dtype:pat=>$ty:ty),+ $(,)?) => {match dtype {
        $($dtype=><$ty as Working>::services(),)+ _=>None,
    }}; }
    runtime_scalars!(dispatch)
}
pub(crate) fn default_services(dtype: DType) -> Option<&'static GradientServices> {
    match dtype {
        DType::F16 | DType::BF16 | DType::F8E4M3FN | DType::F8E5M2 => Some(services::<f32>()),
        dtype => working_services(dtype),
    }
}
// Explicit leaf cotangents include BF16. Keep this separate from the working
// services used to admit arithmetic signatures in execution::family.
pub(crate) fn cotangent_services(dtype: DType) -> Option<&'static GradientServices> {
    if dtype == DType::BF16 {
        Some(services::<crate::BF16>())
    } else {
        working_services(dtype)
    }
}
/// Tensor-layer capabilities for a dense dtype. These describe default
/// precision, not support for every derivative, operation, or device image.
/// Encoded/quantized storage and explicit cotangent overrides are separate.
pub trait DTypeCapabilities {
    /// Default dense-leaf cotangent dtype, or None for an unsupported domain.
    fn default_gradient_dtype(self) -> Option<DType>;
    /// Whether a dense leaf may declare this cotangent dtype. Individual
    /// operations and devices still validate their execution capabilities.
    fn supports_gradient_dtype(self, gradient: DType) -> bool;
    /// Working dtype for built-in SGD/AdamW state and coefficients. Writable
    /// parameters retain their original storage dtype and Tensor identity.
    fn default_optimizer_dtype(self) -> Option<DType>;
    /// Explicit binary working precision can be F32 or F64. Decimal work
    /// preserves its registered width; it is never implicitly cast to binary.
    fn supports_optimizer_dtype(self, working: DType) -> bool;
    /// Physical-state admission is independent of cotangent and working dtype.
    /// BNB8 follows registered native parameter kernels and F32 arithmetic.
    fn supports_optimizer_state(self, working: DType, state: OptimizerStateFormat) -> bool;
}
impl DTypeCapabilities for DType {
    fn default_gradient_dtype(self) -> Option<DType> {
        default_services(self).map(|s| s.dtype)
    }
    fn supports_gradient_dtype(self, gradient: DType) -> bool {
        if default_services(self).is_none() {
            return false;
        }
        if matches!(self, DType::BigDecimal { .. }) {
            return gradient == self;
        }
        !matches!(gradient, DType::BigDecimal { .. }) && cotangent_services(gradient).is_some()
    }
    fn default_optimizer_dtype(self) -> Option<DType> {
        if optimizer_working(self) {
            Some(self)
        } else {
            match self {
                DType::F16 | DType::BF16 | DType::F8E4M3FN | DType::F8E5M2 => Some(DType::F32),
                _ => None,
            }
        }
    }
    fn supports_optimizer_dtype(self, working: DType) -> bool {
        if self.default_optimizer_dtype().is_none() || !optimizer_working(working) {
            return false;
        }
        if matches!(self, DType::BigDecimal { .. }) {
            working == self
        } else {
            !matches!(working, DType::BigDecimal { .. })
        }
    }
    fn supports_optimizer_state(self, working: DType, state: OptimizerStateFormat) -> bool {
        self.supports_optimizer_dtype(working)
            && match state {
                OptimizerStateFormat::Dense => true,
                OptimizerStateFormat::Bnb8 => working == DType::F32 && bnb8_parameter(self),
            }
    }
}
impl Tensor {
    pub fn supports_optimizer_state(&self, working: DType, state: OptimizerStateFormat) -> bool {
        self.quantization().is_none() && self.dtype().supports_optimizer_state(working, state)
    }
    /// Default logical gradient precision, accounting for encoded storage.
    pub fn default_gradient_dtype(&self) -> Option<DType> {
        if self.quantization().is_some() {
            Some(DType::BF16)
        } else {
            self.dtype().default_gradient_dtype()
        }
    }
    /// Supported logical leaf precision. This does not imply a writable encoded
    /// parameter or support for every operation on every execution backend.
    pub fn supports_gradient_dtype(&self, gradient: DType) -> bool {
        if self.quantization().is_some() {
            matches!(gradient, DType::BF16 | DType::F32)
        } else {
            self.dtype().supports_gradient_dtype(gradient)
        }
    }
}
