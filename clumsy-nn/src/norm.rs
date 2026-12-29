//! Parameter-owning normalization modules over the extensible TensorOperation API.
//! Factories own checkpoint names and initialization; the shared operation owns
//! numerical dispatch, capture, and derivatives. Epsilon is passed through unchanged.
use crate::{
    DType,
    ExecutionGroup,
    Init,
    ModuleImpl,
    ModuleRegistry,
    Result,
    SerializableModule,
    Tensor,
    VarBuilder,
    Weight,
};
use anyhow::ensure;
use clumsy_tensor::operation::normalization;
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormConfig {
    pub hidden_size: usize,
    #[serde(with = "normalization::epsilon")]
    pub eps: f64,
}

/// Last-dimension RMS normalization with a learned one-dimensional scale.
/// Fresh weights are ones. Checkpoint-backed builders reject missing weights.
#[derive(Clone, Debug)]
pub struct RmsNorm {
    weight: Weight,
    config: NormConfig,
    group: Option<ExecutionGroup>,
}
impl RmsNorm {
    pub fn weight(&self) -> &Weight {
        &self.weight
    }
}

pub async fn rms_norm(hidden_size: usize, eps: f64, variables: VarBuilder) -> Result<RmsNorm> {
    variables
        .with_group("rms_norm", async |variables| {
            ensure!(
                matches!(variables.dtype(), DType::BF16 | DType::F32 | DType::F64),
                "RMSNorm requires BF16, F32 or F64 weights"
            );
            let weight = norm_weight(hidden_size, &variables).await?;
            Ok(RmsNorm {
                weight,
                config: NormConfig { hidden_size, eps },
                group: variables.execution_group()?,
            })
        })
        .await
}
impl ModuleImpl for RmsNorm {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    fn validate_placement_inputs(&self, [input]: &Self::Parameters) -> Result<()> {
        validate(input, &self.weight, self.config.hidden_size)
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        let weight = self.weight.prepared()?;
        normalization::rms_norm(input, &weight, self.config.eps).await
    }
}
impl SerializableModule for RmsNorm {
    type Config = NormConfig;
    const KEY: &'static str = "clumsy.nn.rms_norm";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        rms_norm(config.hidden_size, config.eps, variables).await
    }
}

/// Last-dimension layer normalization with learned scale and bias.
/// Fresh scale is one and bias is zero; both retain the builder's shared identity.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    weight: Weight,
    bias: Weight,
    config: NormConfig,
    group: Option<ExecutionGroup>,
}
impl LayerNorm {
    pub fn weight(&self) -> &Weight {
        &self.weight
    }
    pub fn bias(&self) -> &Weight {
        &self.bias
    }
}
pub async fn layer_norm(hidden_size: usize, eps: f64, variables: VarBuilder) -> Result<LayerNorm> {
    variables
        .with_group("layer_norm", async |variables| {
            ensure!(
                matches!(variables.dtype(), DType::BF16 | DType::F32 | DType::F64),
                "LayerNorm requires BF16, F32 or F64 weights"
            );
            let weight = norm_weight(hidden_size, &variables).await?;
            let bias = variables
                .get_weight(
                    &[hidden_size],
                    "bias",
                    crate::WeightOptions::Parameter {
                        init: Init::Zeros,
                        policy: Some(crate::ParameterPolicy {
                            decay: crate::ParameterDecay::Disabled,
                            ..Default::default()
                        }),
                    },
                )
                .await?;
            ensure!(bias.quantization().is_none(), "LayerNorm bias must remain dense");
            Ok(LayerNorm {
                weight,
                bias,
                config: NormConfig { hidden_size, eps },
                group: variables.execution_group()?,
            })
        })
        .await
}
impl ModuleImpl for LayerNorm {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    fn validate_placement_inputs(&self, [input]: &Self::Parameters) -> Result<()> {
        validate(input, &self.weight, self.config.hidden_size)
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        let weight = self.weight.prepared()?;
        let bias = self.bias.prepared()?;
        normalization::layer_norm(input, &weight, &bias, self.config.eps).await
    }
}
impl SerializableModule for LayerNorm {
    type Config = NormConfig;
    const KEY: &'static str = "clumsy.nn.layer_norm";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        layer_norm(config.hidden_size, config.eps, variables).await
    }
}
async fn norm_weight(hidden_size: usize, variables: &VarBuilder) -> Result<Weight> {
    let one = match variables.dtype() {
        DType::BF16 => crate::BF16::ONE.into(),
        DType::F32 => 1f32.into(),
        DType::F64 => 1f64.into(),
        _ => anyhow::bail!("normalization initialization requires BF16, F32 or F64 weights"),
    };
    let weight = variables
        .get_weight(&[hidden_size], "weight", Init::Const(one).into())
        .await?;
    ensure!(
        weight.quantization().is_none(),
        "normalization weights must remain dense"
    );
    Ok(weight)
}
fn validate(input: &Tensor, weight: &Weight, hidden_size: usize) -> Result<()> {
    let rank = input.layout().rank();
    ensure!(
        rank > 0 && input.layout().dim(rank - 1) == hidden_size,
        "normalization input feature dimension mismatch"
    );
    ensure!(
        input.quantization().is_none() && input.dtype() == weight.dtype(),
        "normalization input dtype/representation mismatch"
    );
    Ok(())
}
