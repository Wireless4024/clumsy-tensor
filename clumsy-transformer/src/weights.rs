//! Weight storage adapters for BF16 execution. Packed tables stay placement-owned;
//! only requested embedding rows are decoded. F32 projections round at use.
use clumsy_tensor::operation::shape;
mod norm;
use anyhow::ensure;
use clumsy_nn::{
    BF16,
    DType,
    Device,
    Embedding,
    Linear,
    Module,
    ModuleImpl,
    Result,
    Tensor,
    U24,
    VarBuilder,
    Weight,
    embedding,
    linear_b,
};
pub(crate) use norm::{
    Bf16RmsNorm,
    rms_epsilon,
};

pub(crate) enum TokenTable {
    Dense(Embedding),
    Packed(Weight),
}
impl TokenTable {
    pub(crate) async fn load(vocab: usize, width: usize, packed: bool, v: VarBuilder) -> Result<Self> {
        Ok(if packed {
            Self::Packed(v.get_weight(&[vocab, width], "weight").await?)
        } else {
            Self::Dense(embedding(vocab, width, v).await?)
        })
    }
    pub(crate) async fn lookup(&self, tokens: &[U24], device: &Device) -> Result<Tensor> {
        match self {
            Self::Dense(table) => {
                table
                    .forward_single(&Tensor::from_slice_on(tokens, &[tokens.len()], device).await?)
                    .await
            }
            Self::Packed(table) => Self::rows(table, tokens).await,
        }
    }
    /// A padding lookup reads the stored row but contributes no gradient to it.
    /// Other uses of the same table (including a tied logits projection) remain tracked.
    pub(crate) async fn lookup_ids(&self, tokens: &[U24], ids: &Tensor, padding: Option<u32>) -> Result<Tensor> {
        let rows = match self {
            Self::Dense(table) => table.forward_single(ids).await,
            Self::Packed(table) => Self::rows(table, tokens).await,
        }?;
        let Some(pad) = padding.filter(|pad| rows.requires_grad() && tokens.iter().any(|t| t.get() == *pad)) else {
            return Ok(rows);
        };
        let mask = tokens.iter().map(|t| u8::from(t.get() == pad)).collect::<Vec<_>>();
        let mask = Tensor::from_slice_on(&mask, &[tokens.len(), 1], &rows.device().to_owned()).await?;
        mask.where_cond(&rows.detach(), &rows).await
    }
    async fn rows(table: &Weight, tokens: &[U24]) -> Result<Tensor> {
        let table = table.acquire().await?;
        let result = async {
            let mut rows = Vec::with_capacity(tokens.len());
            for id in tokens {
                rows.push(clumsy_tensor::quantized::dequantize::<BF16>(&table.narrow(0, id.get() as usize, 1)?).await?);
            }
            shape::cat(&rows.iter().collect::<Vec<_>>(), 0).await
        }
        .await;
        table.finish().await?;
        result
    }
}

/// A dense F32 projection uses a temporary BF16 weight, not a second resident model.
pub(crate) struct Bf16Linear(Linear);
impl Bf16Linear {
    pub(crate) async fn load(input: usize, output: usize, variables: VarBuilder) -> Result<Self> {
        ensure!(
            matches!(variables.dtype(), DType::BF16 | DType::F32),
            "unsupported stored BF16 projection dtype"
        );
        Ok(Self(linear_b(input, output, false, variables).await?))
    }
    pub(crate) async fn forward_single(&self, input: &Tensor) -> Result<Tensor> {
        if self.0.weight().dtype() == DType::BF16 || self.0.weight().quantization().is_some() {
            return self.0.forward_single(input).await;
        }
        ensure!(
            input.quantization().is_none() && input.dtype() == DType::BF16 && input.layout().rank() == 2,
            "projection requires a dense BF16 matrix"
        );
        let forward = async {
            let weight = self.0.weight().acquire().await?;
            let result = async {
                let weight = weight.to_dtype(DType::BF16).await?;
                input.matmul(&weight.permute(&[1, 0])?, None).await
            }
            .await;
            weight.finish().await?;
            self.0.apply_adapter(input, result?).await
        };
        match self.0.tuning_context() {
            Some(context) => context.scope(|| forward).await,
            None => forward.await,
        }
    }
}
