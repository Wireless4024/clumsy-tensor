//! Explicit application placement. Construct one owner and clone it for constants.
use super::*;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::{
    Device,
    TensorElement,
};
pub(super) type Decimal = BigDecimal<15>;
pub(super) struct Execution {
    pub device: Device,
}
impl Execution {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            device: Device::from_env()?,
        })
    }
    pub fn from_tensor(value: &Tensor) -> Self {
        Self {
            device: value.device().to_owned(),
        }
    }
    pub fn backend(&self) -> String {
        experiment::backend(&self.device)
    }
    pub async fn tensor<T: TensorElement>(&self, values: &[T], shape: &[usize]) -> Result<Tensor> {
        Tensor::from_slice_on(values, shape, &self.device).await
    }
    pub async fn scalar<T: TensorElement>(&self, value: T) -> Result<Tensor> {
        self.tensor(&[value], &[]).await
    }
    pub async fn scalars<T: TensorElement>(&self, values: &[T]) -> Result<Vec<Tensor>> {
        let mut result = Vec::new();
        for &value in values {
            result.push(self.scalar(value).await?);
        }
        Ok(result)
    }
}
pub(super) fn integer(value: usize) -> Decimal {
    Decimal::from(BigInteger::from(value as u128))
}
pub(super) async fn decimal_values(value: &Tensor) -> Result<Vec<Decimal>> {
    experiment::decimal_codec::read_values(value).await
}
pub(super) async fn decimal_number(value: &Tensor) -> Result<Decimal> {
    ensure!(value.numel() == 1, "expected decimal scalar");
    Ok(decimal_values(value).await?[0])
}
pub(super) async fn mul_integer(value: &Tensor, factor: usize) -> Result<Tensor> {
    match value.dtype() {
        clumsy_tensor::DType::F64 => value.mul_scalar(factor as f64).await,
        clumsy_tensor::DType::DECIMAL512 => value.mul_scalar(integer(factor)).await,
        _ => anyhow::bail!("scientific integer scaling requires F64 or DECIMAL512"),
    }
}
pub(super) async fn div_integer(value: &Tensor, degree: usize) -> Result<Tensor> {
    ensure!(degree > 0, "coefficient degree must be positive");
    match value.dtype() {
        // Keep the established F64 reciprocal multiplication and its rounding.
        clumsy_tensor::DType::F64 => value.mul_scalar(1. / degree as f64).await,
        clumsy_tensor::DType::DECIMAL512 => value.div_scalar(integer(degree)).await,
        _ => anyhow::bail!("scientific degree division requires F64 or DECIMAL512"),
    }
}
