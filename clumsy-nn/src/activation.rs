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
    UnaryOp,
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
    /// Identity.
    #[default]
    Linear,
}

impl Activation {
    /// Resolve the recipe once, whether applied alone or on a projection.
    pub(crate) async fn apply(self, input: &Tensor, projection: Option<Projection<'_>>) -> Result<Tensor> {
        async fn run<Op>(input: &Tensor, projection: Option<Projection<'_>>, op: Option<Op>) -> Result<Tensor>
        where
            Op: UnaryOp<f32, Output = f32> + UnaryOp<f64, Output = f64> + 'static,
        {
            match (projection, op) {
                (Some(projection), op) => projection.apply(input, op).await,
                (None, Some(op)) => input.apply(op).await,
                (None, None) => Ok(input.clone()),
            }
        }
        match self {
            Self::Gelu => run(input, projection, Some(Gelu::new(GeluVariant::Full))).await,
            Self::GeluTanh => run(input, projection, Some(Gelu::new(GeluVariant::Tanh))).await,
            Self::QuickGelu => run(input, projection, Some(Gelu::new(GeluVariant::Quick))).await,
            Self::Silu => run(input, projection, Some(Silu::default())).await,
            Self::SiluNative => run(input, projection, Some(Silu::new(SiluVariant::Native))).await,
            Self::Relu => run(input, projection, Some(Relu)).await,
            Self::Sigmoid => run(input, projection, Some(Sigmoid::default())).await,
            Self::Tanh => run(input, projection, Some(Tanh::default())).await,
            Self::Linear => run(input, projection, None::<Identity>).await,
        }
    }
}

impl ModuleImpl for Activation {
    type Parameters = [Tensor; 1];
    type Output = Tensor;

    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [x]: &Self::Parameters, _: bool) -> Result<Tensor> {
        self.apply(x, None).await
    }
}
