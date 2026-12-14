//! Bias-free, full-width grouped-query attention projections. The model
//! supplies positional transforms and the attention backend between QKV and output.
use anyhow::ensure;
use clumsy_nn::{
    Linear,
    Module,
    Result,
    Tensor,
    VarBuilder,
    linear_b,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::num::NonZeroUsize;

/// Checkpoint settings. Reading them does not require a supported projection layout.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct AttentionConfig {
    pub hidden_size: NonZeroUsize,
    pub num_attention_heads: NonZeroUsize,
    pub num_key_value_heads: NonZeroUsize,
    /// Optional width declared by the checkpoint, preserved on export.
    #[serde(default)]
    pub head_dim: Option<NonZeroUsize>,
    #[serde(default)]
    pub attention_bias: bool,
}

impl AttentionConfig {
    /// Feature admission can run before downloading the projection weights.
    pub(crate) fn supports(self) -> Result<()> {
        ensure!(!self.attention_bias, "biased attention projections are not supported");
        Ok(())
    }

    /// Width implied by a full-width projection. [`Self::load`] checks the division is exact.
    pub fn head_dim(self) -> usize {
        self.hidden_size.get() / self.num_attention_heads
    }

    /// Load from the attention weight scope, not the model or layer root.
    pub async fn load(self, variables: VarBuilder) -> Result<Attention> {
        self.supports()?;
        let h = self.hidden_size.get();
        let heads = self.num_attention_heads.get();
        let kv_heads = self.num_key_value_heads.get();
        ensure!(
            h.is_multiple_of(heads) && heads.is_multiple_of(kv_heads),
            "invalid grouped-query head geometry"
        );
        let dim = self.head_dim();
        ensure!(
            dim.is_multiple_of(2) && self.head_dim.is_none_or(|d| d.get() == dim),
            "expected an even hidden_size/num_attention_heads head dimension"
        );
        let kv = kv_heads * dim;
        Ok(Attention {
            config: self,
            scale: 1. / (dim as f32).sqrt(),
            query: linear_b(h, h, false, variables.pp("q_proj")).await?,
            key: linear_b(h, kv, false, variables.pp("k_proj")).await?,
            value: linear_b(h, kv, false, variables.pp("v_proj")).await?,
            output: linear_b(h, h, false, variables.pp("o_proj")).await?,
        })
    }
}

pub struct Attention {
    config: AttentionConfig,
    scale: f32,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

impl Attention {
    pub(crate) fn device(&self) -> Result<clumsy_nn::Device> {
        self.query.weight().device()
    }
    /// Project normalized `[tokens, hidden_size]` rows into Q, K and V in
    /// `[tokens, heads, head_dim]` order before positional transforms.
    pub async fn project_qkv(&self, input: &Tensor) -> Result<[Tensor; 3]> {
        let count = input.dim(0)?;
        let dim = self.config.head_dim();
        let kv = [count, self.config.num_key_value_heads.get(), dim];
        Ok([
            self.query
                .forward_single(input)
                .await?
                .reshape(&[count, self.config.num_attention_heads.get(), dim])?,
            self.key.forward_single(input).await?.reshape(&kv)?,
            self.value.forward_single(input).await?.reshape(&kv)?,
        ])
    }
    /// Logit scale for dot-product attention on the projected heads.
    pub fn scale(&self) -> f32 {
        self.scale
    }
    /// Merge attended heads and project back to the residual width.
    pub async fn project_output(&self, attended: &Tensor) -> Result<Tensor> {
        let rows = attended.reshape(&[attended.dim(0)?, self.config.hidden_size.get()])?;
        self.output.forward_single(&rows).await
    }
    pub(crate) fn projections(&self) -> [&Linear; 4] {
        [&self.query, &self.key, &self.value, &self.output]
    }
}
