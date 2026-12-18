//! Full-sequence scoring uses the same layers and paged attention as decoding.
use super::*;
use crate::decoder::LaneStep;
use crate::{
    Logits,
    TransformerModel,
};

impl<M: Module> TransformerModel for Model<M> {
    fn vocab_size(&self) -> usize {
        self.config.embedding.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.config.decoder.max_position_embeddings
    }
    async fn forward(&self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        ensure!(!tokens.is_empty(), "SmolLM3 forward needs at least one token");
        ensure!(
            tokens.len() <= self.config.decoder.max_position_embeddings,
            "SmolLM3 context limit exceeded"
        );
        ensure!(
            tokens
                .iter()
                .all(|id| (id.get() as usize) < self.config.embedding.vocab_size),
            "token outside SmolLM3 vocabulary"
        );
        let count = u32::try_from(tokens.len())?;
        let lanes = [LaneStep {
            lane: 0,
            position: 0,
            tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }];
        let step = DecoderStep {
            block_size: count,
            max_seq_len: count,
            lanes: &lanes,
        };
        let input = HostInput::new(self, &step, None)?;
        let mut cache = self
            .allocate_state(
                DecoderConfig {
                    lane_count: 1,
                    max_seq_len: count,
                    block_size: count,
                    ..Default::default()
                }
                .cache_layout()?,
                self.kv_format,
            )
            .await?;
        let hidden = self.lookup_rows(&input).await?;
        self.forward_eager(&mut cache, &input, hidden, logits, None).await
    }
}
impl<M: Module> Model<M> {
    /// BF16 logits `[tokens.len(), vocab_size]` for one complete causal sequence.
    /// Each invocation owns a fresh paged cache; saved backward values outlive it.
    /// Training parameters must come from a training VarBuilder/VarStore. This
    /// does not change leaf tracking or detach parameters supplied by the caller.
    pub fn forward_sequence(&self, tokens: &[U24]) -> impl Future<Output = Result<Tensor>> {
        TransformerModel::forward(self, tokens, Logits::All)
    }
    /// Next-token SFT loss. Labels align with input tokens before shifting:
    /// logits at position i predict labels[i+1]; the final logit is masked.
    /// `U24::MAX` masks prompt/padding labels, never attention context. Other
    /// invalid labels fail. F32 cross-entropy averages only supervised targets;
    /// an all-masked sequence has an undefined (NaN) mean and zero gradients,
    /// matching the Tensor loss contract. Skip such examples in optimizer loops.
    pub async fn sft_loss(&self, tokens: &[U24], labels: &[U24]) -> Result<Tensor> {
        ensure!(tokens.len() == labels.len(), "SmolLM3 labels must align with tokens");
        ensure!(
            labels
                .iter()
                .all(|id| id.get() == U24::MAX || (id.get() as usize) < self.config.embedding.vocab_size),
            "label outside SmolLM3 vocabulary"
        );
        let logits = self.forward_sequence(tokens).await?;
        crate::causal_lm_loss(&logits, labels).await
    }
}
