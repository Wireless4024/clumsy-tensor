//! Full-sequence scoring uses the same layers and paged attention as decoding.
use super::*;
use crate::decoder::LaneStep;
use crate::{
    Logits,
    TransformerModel,
};

impl<M: Module> TransformerModel for Model<M> {
    async fn forward(&self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        let lanes = [LaneStep::fresh(tokens, None, &[0])];
        let input = HostInput::text(self, &lanes, None, None)?;
        let count = input.rows.max_len;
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
