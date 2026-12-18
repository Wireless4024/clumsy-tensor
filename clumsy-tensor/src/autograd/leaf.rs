use crate::spec::GradientServices;
use crate::{
    DType,
    DTypeCapabilities,
    Result,
    Tensor,
    TensorError,
};

pub(crate) fn convention(value: &Tensor) -> Result<&'static GradientServices> {
    // Encoded leaves differentiate effective decoded values, never packed fields.
    if value.quantization().is_none() {
        value.storage().require_dense("gradient leaf logical domain")?;
    }
    value
        .format()
        .default_gradient_dtype()
        .and_then(crate::capabilities::cotangent_services)
        .ok_or_else(|| {
            TensorError::UnsupportedOperation {
                operation: "gradient leaf convention",
                dtype: value.dtype(),
            }
            .into()
        })
}
pub(crate) fn select(value: &Tensor, dtype: DType) -> Result<&'static GradientServices> {
    // An override selects gradient precision, not a surrogate for integer codes.
    let default = convention(value)?;
    if !value.format().supports_gradient_dtype(dtype) {
        return Err(TensorError::UnsupportedGradient {
            operation: "gradient leaf",
            expected: default.dtype,
            actual: dtype,
        }
        .into());
    }
    Ok(crate::capabilities::cotangent_services(dtype).expect("validated cotangent capability"))
}
pub(crate) fn validate(value: &Tensor, gradient: &GradientServices) -> Result<()> {
    crate::spec::extent(value.layout(), gradient.dtype)?;
    Ok(())
}
