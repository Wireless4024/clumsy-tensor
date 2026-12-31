use super::{
    CacheState,
    DecoderConfig,
    LaneInput,
    ReplayStats,
    TokenDecoder,
    TokenModel,
};
use crate::Logits;
use anyhow::ensure;
use clumsy_nn::{
    Result,
    Tensor,
    U24,
};

/// Batch-one convenience over the shared manager, with the cached-session
/// contract of [`crate::AutoSession`]: `forward` returns final-token logits and
/// `reset` keeps reusable prefixes. Direct model sessions allocate their slab on
/// first use and retain it across appends and resets; Auto instead allocates all
/// configured lanes during loading.
pub struct ModelSession<'a, M: TokenModel> {
    model: &'a M,
    context_limit: usize,
    decoder: Option<TokenDecoder<'a, M>>,
}
impl<'a, M: TokenModel> ModelSession<'a, M> {
    pub(crate) fn new(model: &'a M, context_limit: usize) -> Result<Self> {
        ensure!(
            context_limit > 0 && context_limit <= model.max_seq_len() && context_limit <= u32::MAX as usize,
            "context limit is outside the checkpoint position range"
        );
        Ok(Self {
            model,
            context_limit,
            decoder: None,
        })
    }
    pub fn len(&self) -> usize {
        self.decoder
            .as_ref()
            .map_or(0, |decoder| decoder.info(0).expect("session lane").seq_len as usize)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Actual native graph captures and replays of this session's cache.
    pub fn replay_stats(&self) -> ReplayStats {
        self.decoder.as_ref().map_or(ReplayStats::default(), |decoder| {
            CacheState::replay_stats(decoder.cache())
        })
    }
    /// Discard the active request. The slab and completed reusable prefixes remain.
    pub fn reset(&mut self) {
        if let Some(decoder) = &mut self.decoder {
            decoder.reset(0).expect("session lane");
        }
    }
    /// Forget reusable prefixes as well as the active request after parameter updates.
    pub fn clear(&mut self) {
        if let Some(decoder) = &mut self.decoder {
            decoder.clear();
        }
    }
    async fn decoder(&mut self) -> Result<&mut TokenDecoder<'a, M>> {
        if self.decoder.is_none() {
            self.decoder = Some(
                TokenDecoder::new(
                    self.model,
                    DecoderConfig {
                        max_seq_len: self.context_limit as u32,
                        ..Default::default()
                    },
                )
                .await?,
            );
        }
        Ok(self.decoder.as_mut().unwrap())
    }
    /// Append tokens and return the final-token BF16 logits row `[1, vocabulary]`,
    /// the `forward_with(tokens, Logits::Last)` result.
    /// Empty, out-of-vocabulary or over-context input fails before execution; a
    /// backend failure leaves provisional slots uncommitted without advancing.
    pub fn forward(&mut self, tokens: &[U24]) -> impl Future<Output = Result<Tensor>> {
        self.forward_with(tokens, Logits::Last)
    }
    /// Append tokens and return the selected rows: `[tokens, vocabulary]` for
    /// `Logits::All`, `[1, vocabulary]` for `Logits::Last`.
    pub async fn forward_with(&mut self, tokens: &[U24], logits: Logits) -> Result<Tensor> {
        self.decoder()
            .await?
            .append_with(&[LaneInput { lane: 0, tokens }], logits)
            .await
    }
    /// `forward` with synchronous, read-only observations of the same execution.
    /// Clone a tensor in the callback to retain it for later asynchronous
    /// readback. Observations are provisional until the whole forward succeeds.
    pub fn forward_observed(
        &mut self,
        tokens: &[U24],
        observe: impl FnMut(M::Observation, &Tensor),
    ) -> impl Future<Output = Result<Tensor>> {
        self.forward_with_observed(tokens, Logits::Last, observe)
    }
    /// `forward_with` with the observations of [`Self::forward_observed`].
    pub async fn forward_with_observed(
        &mut self,
        tokens: &[U24],
        logits: Logits,
        observe: impl FnMut(M::Observation, &Tensor),
    ) -> Result<Tensor> {
        self.decoder()
            .await?
            .append_with_observed(&[LaneInput { lane: 0, tokens }], logits, observe)
            .await
    }
    /// Append a prepared chunk and return the final token's logits.
    pub fn append_prepared(&mut self, input: crate::PreparedInput<'_>) -> impl Future<Output = Result<Tensor>> {
        self.append_prepared_with(input, Logits::Last)
    }
    /// Append a prepared chunk with the same row selection as [`Self::forward_with`].
    pub async fn append_prepared_with(&mut self, input: crate::PreparedInput<'_>, logits: Logits) -> Result<Tensor> {
        self.model.validate_prompt(input.prompt)?;
        ensure!(
            input.prompt.tokens().len() <= self.context_limit && input.range.start == self.len(),
            "prepared prompt exceeds the session or starts at a different position"
        );
        self.decoder()
            .await?
            .append_prepared(&[crate::PreparedLaneInput { lane: 0, input }], logits)
            .await
    }
}
