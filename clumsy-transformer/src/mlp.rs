use clumsy_nn::{
    Activation,
    Linear,
    Module,
    Result,
    Tensor,
    VarBuilder,
    linear_b,
};

/// Geometry of the three projections at their effective layer width.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GatedMlpConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub hidden_act: Activation,
}

/// A bias-free decoder MLP. The caller supplies the layer's actual width and
/// its `mlp` scope so the same projection names reach weight and adapter lookup.
pub(crate) struct GatedMlp {
    gate: Linear,
    up: Linear,
    down: Linear,
    activation: Activation,
}

impl GatedMlp {
    pub(crate) const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

    pub(crate) async fn load(v: VarBuilder, config: &GatedMlpConfig) -> Result<Self> {
        let GatedMlpConfig {
            hidden_size: hidden,
            intermediate_size: intermediate,
            hidden_act: activation,
        } = *config;
        let [gate, up, down] = Self::PROJECTIONS.map(|name| v.pp(name));
        Ok(Self {
            gate: linear_b(hidden, intermediate, false, gate).await?,
            up: linear_b(hidden, intermediate, false, up).await?,
            down: linear_b(intermediate, hidden, false, down).await?,
            activation,
        })
    }

    pub(crate) async fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let gate = self
            .activation
            .forward_single(&self.gate.forward_single(input).await?)
            .await?;
        let product = gate.mul(&self.up.forward_single(input).await?).await?;
        self.down.forward_single(&product).await
    }
}
