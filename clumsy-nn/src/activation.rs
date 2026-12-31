use crate::{
    ModuleImpl,
    Result,
    Tensor,
};
use clumsy_compute::ops::{
    Gelu,
    GeluVariant,
    Identity,
    Relu,
    Sigmoid,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
};
use clumsy_tensor::operation::Projection;
use serde::{
    Deserialize,
    Serialize,
};

/// A checkpoint's element-wise activation, usable as a single-input [`crate::Module`].
/// GELU names select explicit formulas, independently of the build's default GELU variant.
/// Gating (for example, multiplying a SiLU result by an up projection) belongs to the layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Accurate tanh independently of the build's default variant.
    #[serde(rename = "clumsy.tanh.accurate")]
    TanhAccurate,
    /// Identity.
    #[default]
    Linear,
}

impl Activation {
    /// Resolve the recipe once, whether applied alone or on a projection.
    pub(crate) async fn apply(self, input: &Tensor, projection: Option<Projection<'_>>) -> Result<Tensor> {
        macro_rules! apply {
            ($op:expr) => {
                match projection {
                    Some(projection) => projection.apply(input, Some($op)).await,
                    None => input.apply($op).await,
                }
            };
        }
        match self {
            Self::Gelu => apply!(Gelu::new(GeluVariant::Full)),
            Self::GeluTanh => apply!(Gelu::new(GeluVariant::Tanh)),
            Self::QuickGelu => apply!(Gelu::new(GeluVariant::Quick)),
            Self::Silu => apply!(Silu::default()),
            Self::SiluNative => apply!(Silu::new(SiluVariant::Native)),
            Self::Relu => apply!(Relu),
            Self::Sigmoid => apply!(Sigmoid::default()),
            Self::Tanh => apply!(Tanh::default()),
            Self::TanhAccurate => apply!(Tanh::new(TanhVariant::Accurate)),
            Self::Linear => match projection {
                Some(projection) => projection.apply(input, None::<Identity>).await,
                None => Ok(input.clone()),
            },
        }
    }
}

impl ModuleImpl for Activation {
    type Parameters = [Tensor; 1];
    type Output = Tensor;

    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn forward_impl_t(&self, [x]: &Self::Parameters, _: bool) -> impl Future<Output = Result<Tensor>> {
        self.apply(x, None)
    }
}
