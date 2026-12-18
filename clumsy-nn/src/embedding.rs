//! Named embedding tables; integer lookup is owned by Tensor's indexing operation.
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
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingConfig {
    pub num_embeddings: usize,
    pub embedding_dim: usize,
}

/// Integer input shape `[...]` becomes `[..., embedding_dim]`.
/// Fresh tables use standard-normal initialization; explicit builder overrides win.
/// Dense F32/F64/F16/BF16 tables use index_select, including its maximum-integer
/// zero sentinel and duplicate-read gradients. Indices are nondifferentiable;
/// indexing capture remains unsupported. Checkpoint builders reject missing weights.
#[derive(Clone, Debug)]
pub struct Embedding {
    weight: Weight,
    config: EmbeddingConfig,
    group: Option<ExecutionGroup>,
}
impl Embedding {
    pub fn weight(&self) -> &Weight {
        &self.weight
    }
}

pub async fn embedding(num_embeddings: usize, embedding_dim: usize, variables: VarBuilder) -> Result<Embedding> {
    variables
        .with_group("embedding", async |variables| {
            ensure!(
                matches!(variables.dtype(), DType::F32 | DType::F64 | DType::F16 | DType::BF16),
                "unsupported Embedding value dtype"
            );
            let weight = variables
                .get_weight_with_hints(
                    &[num_embeddings, embedding_dim],
                    "weight",
                    Init::Normal { mean: 0., std: 1. },
                )
                .await?;
            ensure!(weight.quantization().is_none(), "Embedding weights must remain dense");
            Ok(Embedding {
                weight,
                config: EmbeddingConfig {
                    num_embeddings,
                    embedding_dim,
                },
                group: variables.execution_group()?,
            })
        })
        .await
}
impl ModuleImpl for Embedding {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["indices"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    fn validate_placement_inputs(&self, [indices]: &Self::Parameters) -> Result<()> {
        ensure!(
            indices.quantization().is_none()
                && matches!(
                    indices.dtype(),
                    DType::U8 | DType::U16 | DType::U24 | DType::U32 | DType::I64
                ),
            "Embedding indices require U8, U16, U24, U32 or I64"
        );
        Ok(())
    }
    async fn forward_impl_t(&self, [indices]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        let shape = indices
            .layout()
            .dims()
            .chain([self.config.embedding_dim])
            .collect::<Vec<_>>();
        let indices = indices.contiguous().await?.reshape(&[indices.numel()])?;
        self.weight.prepared()?.index_select(&indices, 0).await?.reshape(&shape)
    }
}
impl SerializableModule for Embedding {
    type Config = EmbeddingConfig;
    const KEY: &'static str = "clumsy.nn.embedding";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        embedding(config.num_embeddings, config.embedding_dim, variables).await
    }
}
