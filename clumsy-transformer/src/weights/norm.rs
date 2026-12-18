//! BF16 normalization with mixed stored affine dtypes.
use anyhow::ensure;
use clumsy_nn::{
    DType,
    Module,
    Result,
    RmsNorm,
    Tensor,
    VarBuilder,
    normalization,
    rms_norm,
};
/// The epsilon of a checkpoint's RMS normalization. BF16 rows are normalized
/// in F32 working values, where an epsilon that is not finite and positive
/// turns an all-zero row into NaN, or every row into zeros when it is infinite.
pub(crate) fn rms_epsilon(epsilon: f64) -> Result<f64> {
    ensure!(
        (epsilon as f32).is_finite() && epsilon as f32 > 0.,
        "RMS norm epsilon {epsilon} must be finite and positive in F32"
    );
    Ok(epsilon)
}

pub(crate) struct Bf16RmsNorm {
    norm: RmsNorm,
    epsilon: f64,
}
impl Bf16RmsNorm {
    pub(crate) async fn load(width: usize, epsilon: f64, variables: VarBuilder) -> Result<Self> {
        let epsilon = rms_epsilon(epsilon)?;
        ensure!(
            matches!(variables.dtype(), DType::BF16 | DType::F32),
            "unsupported stored BF16 norm dtype"
        );
        Ok(Self {
            norm: rms_norm(width, epsilon, variables).await?,
            epsilon,
        })
    }
    pub(crate) async fn forward_single(&self, input: &Tensor) -> Result<Tensor> {
        if self.norm.weight().dtype() == DType::BF16 {
            return self.norm.forward_single(input).await;
        }
        ensure!(
            input.quantization().is_none() && input.dtype() == DType::BF16,
            "norm requires dense BF16 input"
        );
        let weight = self.norm.weight().acquire().await?;
        let result = async {
            // Keep normalization's intermediate BF16 rounding and ordinary scale
            // multiplication. F32 storage does not select F32 model execution.
            let affine = weight.to_dtype(DType::BF16).await?;
            normalization::rms_norm(input, &affine, self.epsilon).await
        }
        .await;
        weight.finish().await?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::{
        Device,
        VarStore,
    };

    #[clumsy_compute_macros::test]
    async fn the_norm_refuses_an_epsilon_f32_cannot_add() -> Result<()> {
        assert_eq!(rms_epsilon(1e-6)?, 1e-6);
        // The last one is positive in F64 and zero in F32.
        for epsilon in [0., -1e-6, f64::NAN, f64::INFINITY, 1e-50] {
            let variables = VarBuilder::from_store(VarStore::new(), DType::BF16, Device::Cpu);
            let error = Bf16RmsNorm::load(4, epsilon, variables).await.err();
            let error = error.map(|error| error.to_string()).unwrap_or_default();
            assert!(error.contains("RMS norm epsilon"), "{epsilon}: {error}");
        }
        Ok(())
    }
}
