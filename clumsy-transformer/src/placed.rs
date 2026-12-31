//! Residency and activation checkpointing for transformer layers.
use anyhow::{
    Context,
    Result,
};
use clumsy_nn::{
    ExecutionGroup,
    Tensor,
    VarBuilder,
    activation_checkpoint,
};

/// Keep the unscoped builder: the group declaration expires after construction.
/// `policy` is the model-specific import information needed to rebuild the layer.
pub(crate) struct PlacedLayer<B, P> {
    pub(crate) group: ExecutionGroup,
    pub(crate) body: B,
    pub(crate) policy: P,
    variables: VarBuilder,
}

impl<B, P> PlacedLayer<B, P> {
    pub(crate) async fn new(
        variables: VarBuilder,
        kind: &str,
        policy: P,
        build: impl AsyncFnOnce(VarBuilder, &P) -> Result<B>,
    ) -> Result<Self> {
        let (group, body) = variables
            .clone()
            .with_group(kind, async |v| {
                let group = v.execution_group()?.context("missing layer group")?;
                Ok((group, build(v, &policy).await?))
            })
            .await?;
        Ok(Self {
            group,
            body,
            policy,
            variables,
        })
    }

    /// The model supplies activation ports only. Rebind all weights and adapter
    /// factors to replay-local tensors, never to the original resident values.
    pub(crate) async fn region<const O: usize>(
        &self,
        mut ports: Vec<Tensor>,
        replay: impl AsyncFn(VarBuilder, &[Tensor]) -> Result<[Tensor; O]> + 'static,
    ) -> Result<[Tensor; O]> {
        let (weights, bind) = self.group.lora_replay_inputs(&self.variables)?;
        let boundary = ports.len();
        ports.extend(weights);
        activation_checkpoint::inferred_region(&ports, async move |all| {
            let (inputs, weights) = all.split_at(boundary);
            replay(bind(weights)?, inputs).await
        })
        .await
    }
}
