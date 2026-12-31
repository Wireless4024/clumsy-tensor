//! Matrix projection with an optional column bias and pointwise output operation.
use crate::{
    DType,
    Fp8Scale,
    Result,
    Tensor,
};
use clumsy_compute::ops::UnaryOp;

/// The right-hand side of `activation(input @ weight + bias)`. The weight is
/// already in matmul order `[..., K, N]`; the optional bias has shape `[N]`.
/// An explicit FP8 scale selects [`crate::operation::linalg::scaled_mm`] instead of ordinary
/// [`Tensor::matmul`]. BF16 autocast adds dense bias before output conversion.
pub struct Projection<'a> {
    pub weight: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub fp8_scale: Option<Fp8Scale>,
    /// For dense BF16, add the bias in F32 before rounding the product, with
    /// the same device, backward and capture restrictions as [`Tensor::matmul`].
    /// Autocast always uses this order; encoded products never do.
    pub bf16_bias_before_rounding: bool,
}

impl Projection<'_> {
    /// Apply the optional unary operation after the ordinary matrix and bias paths.
    pub async fn apply<Op>(&self, input: &Tensor, activation: Option<Op>) -> Result<Tensor>
    where
        Op: UnaryOp<f32, Output = f32> + UnaryOp<f64, Output = f64> + 'static,
    {
        if let Some(bias) = self.bias {
            anyhow::ensure!(
                bias.layout().dims().eq([self.weight.dim(-1)?]),
                "projection requires bias shape [N]"
            );
        }
        let dense = self.fp8_scale.is_none() && self.weight.quantization().is_none() && input.quantization().is_none();
        let autocast = dense
            && crate::amp::casts_dense_projection(input.dtype(), self.weight.dtype(), self.bias.map(Tensor::dtype));
        let accumulate_bias = autocast || (dense && self.bf16_bias_before_rounding && input.dtype() == DType::BF16);
        let output = if accumulate_bias && let Some(bias) = self.bias {
            input.matmul(self.weight, Some(bias)).await?
        } else {
            let product = match self.fp8_scale {
                Some(scale) => crate::operation::linalg::scaled_mm(input, self.weight, scale).await?,
                None => input.matmul(self.weight, None).await?,
            };
            match self.bias {
                Some(bias) => product.add(bias).await?,
                None => product,
            }
        };
        match activation {
            Some(op) => output.apply(op).await,
            None => Ok(output),
        }
    }
}
