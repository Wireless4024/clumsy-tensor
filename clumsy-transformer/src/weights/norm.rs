//! BF16 normalization with mixed stored affine dtypes.
// Adapted from the Gemma4 and Qwen3.5 implementations in THIRD_PARTY_NOTICES.md, Apache-2.0.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The HuggingFace Team. All rights reserved.
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.
// Changes: share weight loading and explicit per-family rounding in Rust.
use crate::text_config::RmsConfig;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Module,
    ProjectionInput,
    Result,
    RmsNorm,
    Tensor,
    VarBuilder,
    Weight,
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
    scale: Scale,
    epsilon: f64,
}
// The checkpoint's storage dtype does not decide where activations round.
enum Scale {
    Intermediate(RmsNorm), // Round before ordinary BF16 multiplication.
    Final(Weight),         // Apply the affine in F32, then round once.
    UnitOffset(Weight),    // As above, with 1 + weight.
}
impl Bf16RmsNorm {
    pub(crate) async fn load(width: usize, epsilon: f64, variables: VarBuilder) -> Result<Self> {
        let epsilon = rms_epsilon(epsilon)?;
        ensure!(
            matches!(variables.dtype(), DType::BF16 | DType::F32),
            "unsupported stored BF16 norm dtype"
        );
        Ok(Self {
            scale: Scale::Intermediate(rms_norm(width, epsilon, variables).await?),
            epsilon,
        })
    }
    pub(crate) fn load_final(config: RmsConfig<f32>, variables: VarBuilder) -> impl Future<Output = Result<Self>> {
        Self::load_affine(config, variables, Scale::Final)
    }
    pub(crate) fn load_offset(config: RmsConfig<f32>, variables: VarBuilder) -> impl Future<Output = Result<Self>> {
        Self::load_affine(config, variables, Scale::UnitOffset)
    }
    fn load_affine(
        config: RmsConfig<f32>,
        variables: VarBuilder,
        scale: fn(Weight) -> Scale,
    ) -> impl Future<Output = Result<Self>> {
        variables.with_group("rms_norm", async move |v| {
            Ok(Self {
                scale: scale(
                    v.get_weight(&[config.hidden_size], "weight", Default::default())
                        .await?,
                ),
                epsilon: rms_epsilon(f64::from(config.rms_norm_eps))?,
            })
        })
    }
    pub(crate) fn weight(&self) -> &Weight {
        match &self.scale {
            Scale::Intermediate(norm) => norm.weight(),
            Scale::Final(weight) | Scale::UnitOffset(weight) => weight,
        }
    }
    pub(crate) async fn forward_single(&self, input: &Tensor) -> Result<Tensor> {
        if let Scale::Intermediate(norm) = &self.scale {
            if norm.weight().dtype() == DType::BF16 {
                return norm.forward_single(input).await;
            }
            ensure!(
                input.quantization().is_none() && input.dtype() == DType::BF16,
                "norm requires dense BF16 input"
            );
        }
        let weight = self.weight().acquire().await?;
        let result = match self.scale {
            Scale::Intermediate(_) => {
                async {
                    let affine = weight.to_dtype(DType::BF16).await?;
                    normalization::rms_norm(input, &affine, self.epsilon).await
                }
                .await
            }
            Scale::Final(_) => Self::final_affine(input, &weight, self.epsilon).await,
            Scale::UnitOffset(_) => normalization::rms_norm_unit_offset(input, &weight, self.epsilon).await,
        };
        weight.finish().await?;
        result
    }
    async fn final_affine(input: &Tensor, weight: &Tensor, epsilon: f64) -> Result<Tensor> {
        let affine = weight.to_dtype(DType::F32).await?;
        normalization::rms_norm(&input.to_dtype(DType::F32).await?, &affine, epsilon)
            .await?
            .to_dtype(input.dtype())
            .await
    }
    pub(crate) async fn unscaled(input: &Tensor, epsilon: f32) -> Result<Tensor> {
        let width = input.layout().dims().last().context("RMSNorm requires a dimension")?;
        let ones = clumsy_nn::TensorMut::full(1f32, &[width], &input.device().to_owned())
            .await?
            .into_tensor();
        Self::final_affine(input, &ones, f64::from(epsilon)).await
    }
    /// Only a final scale (not a unit offset) can feed the packed GGML projection directly.
    pub(crate) async fn projection(&self, input: &Tensor, cached_decode: bool) -> Result<ProjectionInput> {
        #[cfg(feature = "ggml")]
        if cached_decode && let Scale::Final(weight) = &self.scale {
            let weight = weight.acquire().await?;
            let normalized = ProjectionInput::rms_norm(input, &weight, self.epsilon as f32).await;
            weight.finish().await?;
            return normalized;
        }
        #[cfg(not(feature = "ggml"))]
        let _ = cached_decode;
        Ok(self.forward_single(input).await?.into())
    }
    pub(crate) async fn gated(&self, input: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let weight = self.weight().acquire().await?;
        let output = crate::gated_delta::gated_norm(input, &weight, gate, self.epsilon as f32).await;
        weight.finish().await?;
        output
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
