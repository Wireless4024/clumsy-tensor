//! Matrix projection with an optional column bias and pointwise output operation.
use crate::{
    DType,
    DeviceRef,
    Fp8Scale,
    Result,
    Storage,
    Tensor,
    TensorElement,
    storage::{
        Allocation,
        CpuAllocation,
    },
};
use anyhow::Context;
use clumsy_compute::{
    FloatConstants,
    FusedMulAdd,
    nn::gemm::reference,
    ops::UnaryOp,
};
use core::ops::{
    Add,
    Mul,
};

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
    /// Use the same unary operation as [`Tensor::apply`]. Untracked dense CPU
    /// F32/F64 products can evaluate it before storing each output. Other
    /// products, including tracked and captured ones, use the ordinary graph.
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
        if !autocast && (activation.is_some() || self.bias.is_some()) && self.can_finish_on_cpu(input) {
            input.device().cooperate().await;
            let output = match input.dtype() {
                DType::F32 => self.cpu::<f32, _>(input, activation),
                DType::F64 => self.cpu::<f64, _>(input, activation),
                _ => unreachable!(),
            }?;
            crate::tuning::unenrolled(crate::tuning::ProfileFamily::Matmul);
            return Ok(output);
        }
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

    fn can_finish_on_cpu(&self, input: &Tensor) -> bool {
        let eligible = |x: &Tensor| {
            matches!(x.device(), DeviceRef::Cpu)
                && x.quantization().is_none()
                && x.dtype() == input.dtype()
                && !(crate::autograd::recording() && x.requires_grad())
        };
        self.fp8_scale.is_none()
            && matches!(input.dtype(), DType::F32 | DType::F64)
            && !crate::capture::is_recording_session()
            && eligible(input)
            && eligible(self.weight)
            && self.bias.is_none_or(eligible)
    }

    fn cpu<T, Op>(&self, input: &Tensor, activation: Option<Op>) -> Result<Tensor>
    where
        T: TensorElement + FloatConstants + FusedMulAdd + Add<Output = T> + Mul<Output = T>,
        Op: UnaryOp<T, Output = T>,
    {
        let prepared = super::prepare(input, self.weight)?;
        if let Some(op) = &activation {
            op.validate_config()
                .map_err(anyhow::Error::msg)
                .context(core::any::type_name::<Op>())?;
        }
        let layout = prepared.output_layout();
        let bias = self
            .bias
            .map(|bias| bias.read_values::<T>().map(|values| (values, bias.layout().stride(0))))
            .transpose()?;
        let left = input.read_values::<T>()?;
        let right = self.weight.read_values::<T>()?;
        let bytes = crate::execution::family::output_bytes(layout.numel(), size_of::<T>())?;
        let mut output = CpuAllocation::new(bytes, 64)?;
        let args = prepared.bind(left.as_ptr(), right.as_ptr(), output.as_mut_ptr().cast());
        // SAFETY: the typed guards start at each view's logical origin and
        // cover its span. The packet uses those same layouts. Every output
        // in the fresh allocation is written once, including when K is zero.
        unsafe {
            reference::map_with_epilogue(&args, |column, product| {
                let value = match &bias {
                    Some((values, stride)) => product + values[column * stride],
                    None => product,
                };
                activation.as_ref().map_or(value, |op| op.scalar(value))
            });
            let storage = Storage::initialized(input.dtype(), Allocation::Cpu(output));
            Tensor::from_storage(storage, prepared.into_output_layout(), 0)
        }
    }
}
