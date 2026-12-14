use crate::{
    ModuleImpl,
    Result,
    Tensor,
};
use clumsy_tensor::{
    Gelu,
    GeluVariant,
    Silu,
    SiluVariant,
};
use serde::{
    Deserialize,
    Serialize,
};

/// A checkpoint's element-wise activation, usable as a single-input [`crate::Module`].
/// GELU names select explicit formulas, independently of the build's default GELU variant.
/// Gating (for example, multiplying a SiLU result by an up projection) belongs to the layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    /// The erf-based GELU used by Hugging Face's `gelu`.
    Gelu,
    /// The cubic tanh approximation.
    #[serde(rename = "gelu_pytorch_tanh")]
    GeluTanh,
    /// The sigmoid-based `x * sigmoid(1.702 * x)` approximation.
    QuickGelu,
    #[serde(alias = "swish")]
    Silu,
    /// Clumsy recipe spelling for an explicitly native SiLU operator, not the build default.
    #[serde(rename = "clumsy.silu.native")]
    SiluNative,
    Relu,
    Sigmoid,
    Tanh,
    /// Identity.
    Linear,
}

impl ModuleImpl for Activation {
    type Parameters = [Tensor; 1];
    type Output = Tensor;

    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [x]: &Self::Parameters, _: bool) -> Result<Tensor> {
        match self {
            Self::Gelu => x.gelu_erf().await,
            Self::GeluTanh => x.apply(Gelu::new(GeluVariant::Tanh)).await,
            Self::QuickGelu => x.apply(Gelu::new(GeluVariant::Quick)).await,
            Self::Silu => x.silu().await,
            Self::SiluNative => x.apply(Silu::new(SiluVariant::Native)).await,
            Self::Relu => x.relu().await,
            Self::Sigmoid => x.sigmoid().await,
            Self::Tanh => x.tanh().await,
            Self::Linear => Ok(x.clone()),
        }
    }
}
