//! Token validation and projected-image prompts shared by model families and request lanes.
//!
//! Features have already passed through the matching vision encoder/projector.
//! This boundary does not decode pixels or identify the originating checkpoint.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
    U24,
};
use clumsy_tensor::operation::shape;
use std::{
    any::Any,
    ops::Range,
    rc::Rc,
};

pub(crate) fn token_in_vocab(token: U24, vocab: usize) -> bool {
    (token.get() as usize) < vocab
}

pub(crate) fn tokens_in_vocab<'a>(tokens: impl IntoIterator<Item = &'a U24>, vocab: usize) -> bool {
    tokens.into_iter().all(|&token| token_in_vocab(token, vocab))
}

pub(crate) fn validate_labels(labels: &[U24], vocab: usize) -> Result<()> {
    ensure!(
        labels
            .iter()
            .all(|&id| id.get() == U24::MAX || token_in_vocab(id, vocab)),
        "label outside model vocabulary"
    );
    Ok(())
}

/// One contiguous image span, in logical prompt-token coordinates. Features are
/// BF16 `[visual_rows, language_hidden_width]`, with their original scale.
/// Construction snapshots the values; clones share that independent storage.
#[derive(Clone, Debug)]
pub struct ImageFeatures {
    start: usize,
    end: usize,
    features: Tensor,
}
impl ImageFeatures {
    /// Copy validated features on their current device so a projector may reuse
    /// its writable output without changing queued or partially consumed prompts.
    pub async fn new(start: usize, features: Tensor) -> Result<Self> {
        ensure!(
            features.rank() == 2 && features.dtype() == DType::BF16,
            "image features must be a rank-two BF16 tensor"
        );
        let rows = features.layout().dim(0);
        ensure!(rows > 0 && features.layout().dim(1) > 0, "empty image features");
        Ok(Self {
            start,
            end: start.checked_add(rows).context("image span overflow")?,
            features: features.copy().await?,
        })
    }
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }
    pub fn features(&self) -> &Tensor {
        &self.features
    }
    /// Reuse the immutable feature snapshot at a different logical token span.
    /// No numerical copy or vision execution is required for conversation replay.
    pub fn rebase(&self, start: usize) -> Result<Self> {
        Ok(Self {
            start,
            end: start
                .checked_add(self.end - self.start)
                .context("image span overflow")?,
            features: self.features.clone(),
        })
    }
}

struct PromptData {
    tokens: Vec<U24>,
    images: Vec<ImageFeatures>,
    image_token: u32,
    context: Rc<dyn Any>,
    identity: Rc<()>,
}

/// Immutable, family-prepared logical tokens, projected features and positions.
/// Obtain this from the concrete model configuration's `prepare_prompt` method.
/// Clones share ownership; a lane keeps its prompt until reset/cancellation.
/// Cache offload moves numerical cache state, not these feature tensors.
#[derive(Clone)]
pub struct PreparedPrompt(Rc<PromptData>);
impl std::fmt::Debug for PreparedPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedPrompt")
            .field("tokens", &self.0.tokens.len())
            .field("images", &self.0.images.len())
            .finish_non_exhaustive()
    }
}
impl PreparedPrompt {
    pub(crate) fn new(
        tokens: Vec<U24>,
        images: Vec<ImageFeatures>,
        image_token: u32,
        vocab: usize,
        width: usize,
        context: impl Any,
    ) -> Result<Self> {
        ensure!(
            !tokens.is_empty() && !images.is_empty(),
            "prepared prompt needs tokens and image features"
        );
        let text_token = |&token: &U24| token.get() != image_token && token_in_vocab(token, vocab);
        let mut previous = 0;
        for image in &images {
            ensure!(
                image.start >= previous && image.end <= tokens.len(),
                "unordered, overlapping or out-of-range image span"
            );
            ensure!(
                image.features.layout().dim(1) == width,
                "image feature hidden width mismatch"
            );
            ensure!(
                tokens[previous..image.start].iter().all(text_token),
                "unbound image placeholder or token outside vocabulary"
            );
            ensure!(
                tokens[image.range()].iter().all(|t| t.get() == image_token),
                "image span must cover only image placeholders"
            );
            previous = image.end;
        }
        ensure!(
            tokens[previous..].iter().all(text_token),
            "unbound image placeholder or token outside vocabulary"
        );
        Ok(Self(Rc::new(PromptData {
            tokens,
            images,
            image_token,
            context: Rc::new(context),
            identity: Rc::new(()),
        })))
    }
    pub fn tokens(&self) -> &[U24] {
        &self.0.tokens
    }
    /// Select the next contiguous prefill chunk. Binding a different prepared
    /// prompt to a nonempty lane is rejected, even if its token IDs are identical.
    pub fn chunk(&self, range: Range<usize>) -> Result<PreparedInput<'_>> {
        ensure!(
            range.start < range.end && range.end <= self.tokens().len(),
            "empty or out-of-range prepared chunk"
        );
        Ok(PreparedInput { prompt: self, range })
    }
    pub fn full(&self) -> PreparedInput<'_> {
        PreparedInput {
            prompt: self,
            range: 0..self.tokens().len(),
        }
    }
    pub(crate) fn context<T: Any>(&self) -> Result<&T> {
        self.0
            .context
            .downcast_ref()
            .context("prepared prompt belongs to a different model family")
    }
    pub(crate) fn same_prompt(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0.identity, &other.0.identity)
    }
    pub(crate) fn checkpoint_bytes(&self) -> Result<u64> {
        self.0.images.iter().try_fold(0u64, |sum, image| {
            let bytes = (image.features.numel() as u64)
                .checked_mul(image.features.dtype().size_in_bytes() as u64)
                .context("prepared feature extent overflow")?;
            sum.checked_add(bytes).context("prepared feature extent overflow")
        })
    }
    pub(crate) fn backing_identity(&self) -> &Rc<()> {
        &self.0.identity
    }
    pub(crate) fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.0.images.iter().map(|image| &image.features)
    }
    pub(crate) async fn restore_on(&self, device: &Device, queue: &clumsy_nn::TransferQueue) -> Result<Self> {
        let mut images = Vec::with_capacity(self.0.images.len());
        for image in &self.0.images {
            images.push(ImageFeatures {
                start: image.start,
                end: image.end,
                features: queue.upload_value(&image.features, device).await?,
            });
        }
        Ok(Self(Rc::new(PromptData {
            tokens: self.0.tokens.clone(),
            images,
            image_token: self.0.image_token,
            context: self.0.context.clone(),
            identity: self.0.identity.clone(),
        })))
    }
    /// Immutable projected inputs use the same bounded range transfer owner as
    /// numerical KV. No intermediate device clone is needed for preservation.
    pub(crate) async fn copy_to_host(&self, queue: &clumsy_nn::TransferQueue) -> Result<Self> {
        let mut images = Vec::with_capacity(self.0.images.len());
        for image in &self.0.images {
            let bytes = image.features.numel() * image.features.dtype().size_in_bytes();
            let lease = image.features.lease_read_bytes(core::slice::from_ref(&(0..bytes)))?;
            images.push(ImageFeatures {
                start: image.start,
                end: image.end,
                features: queue.download_value(&lease).await?,
            });
        }
        Ok(Self(Rc::new(PromptData {
            tokens: self.0.tokens.clone(),
            images,
            image_token: self.0.image_token,
            context: self.0.context.clone(),
            identity: self.0.identity.clone(),
        })))
    }
    pub(crate) fn validate_device(&self, device: &Device) -> Result<()> {
        ensure!(
            self.0
                .images
                .iter()
                .all(|image| image.features.device().same_device(&device.as_ref())),
            "image features must be on the model execution device"
        );
        Ok(())
    }
    /// Only the image-complete prefix is immutable after a template rewind.
    /// Beyond it, committed history and generated feedback are vocabulary text.
    /// Return that tail so callers admitting new input can check its placeholders.
    pub(crate) fn validate_append<'a>(
        &self,
        position: usize,
        tokens: &'a [U24],
        vocab: usize,
        retained_prefix: Option<usize>,
    ) -> Result<&'a [U24]> {
        let prefix = retained_prefix.unwrap_or(self.tokens().len());
        if retained_prefix.is_some() {
            ensure!(prefix <= self.tokens().len(), "retained prompt prefix is out of range");
            self.validate_checkpoint_prefix(prefix)?;
        }
        let prepared = prefix.saturating_sub(position).min(tokens.len());
        ensure!(
            prepared == 0 || tokens[..prepared] == self.tokens()[position..position + prepared],
            "append does not match the remaining prepared prompt"
        );
        ensure!(
            tokens_in_vocab(&tokens[prepared..], vocab),
            "token outside model vocabulary"
        );
        Ok(&tokens[prepared..])
    }
    pub(crate) fn validate_supplied_tail(&self, tail: &[U24]) -> Result<()> {
        ensure!(
            tail.iter().all(|token| token.get() != self.0.image_token),
            "unbound image placeholder"
        );
        Ok(())
    }
    pub(crate) fn validate_checkpoint_prefix(&self, prefix: usize) -> Result<()> {
        ensure!(
            self.0.images.iter().all(|image| image.end <= prefix),
            "retained checkpoint must contain every image span"
        );
        Ok(())
    }
    pub(crate) fn fill_image_ids(&self, position: usize, ids: &mut [U24], image_lookup: U24) {
        for image in &self.0.images {
            let start = image.start.max(position);
            let end = image.end.min(position + ids.len());
            if start < end {
                ids[start - position..end - position].fill(image_lookup);
            }
        }
    }
}

/// A checked range within an immutable prepared prompt.
#[derive(Clone, Debug)]
pub struct PreparedInput<'a> {
    pub(crate) prompt: &'a PreparedPrompt,
    pub(crate) range: Range<usize>,
}
impl PreparedInput<'_> {
    pub fn tokens(&self) -> &[U24] {
        &self.prompt.tokens()[self.range.clone()]
    }
}
/// One prepared prefill chunk for a lane, parallel to `decoder::LaneInput`.
#[derive(Clone, Debug)]
pub struct PreparedLaneInput<'a> {
    pub lane: u32,
    pub input: PreparedInput<'a>,
}

/// Compose packed embedding rows without mutating their backing or the features.
pub(crate) async fn merge_embeddings(hidden: Tensor, lanes: &[crate::decoder::LaneStep<'_>]) -> Result<Tensor> {
    if lanes.iter().all(|lane| lane.prepared.is_none()) {
        return Ok(hidden);
    }
    let mut pieces = Vec::new();
    let mut base = 0;
    let mut cursor = 0;
    for lane in lanes {
        if let Some(prompt) = lane.prepared {
            let position = lane.position as usize;
            for image in &prompt.0.images {
                let start = image.start.max(position);
                let end = image.end.min(position + lane.tokens.len());
                if start >= end {
                    continue;
                }
                let row = base + start - position;
                if cursor < row {
                    pieces.push(hidden.narrow(0, cursor, row - cursor)?);
                }
                pieces.push(image.features.narrow(0, start - image.start, end - start)?);
                cursor = base + end - position;
            }
        }
        base += lane.tokens.len();
    }
    if cursor == 0 {
        return Ok(hidden);
    }
    if cursor < base {
        pieces.push(hidden.narrow(0, cursor, base - cursor)?);
    }
    shape::cat(&pieces, 0).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Logits,
        decoder::{
            CacheLayout,
            DecoderConfig,
            DecoderStep,
            LaneInput,
            LaneStorage,
            StateSpec,
            TokenDecoder,
            TokenModel,
        },
    };
    use std::cell::Cell;

    #[clumsy_compute_macros::test]
    async fn image_features_snapshot_projector_output() -> Result<()> {
        let original = [0.5, 1.0, 1.5, 2.0].map(clumsy_nn::BF16::from_f32);
        let mut projector = clumsy_nn::TensorMut::from_slice(&original, &[2, 2])?;
        let image = ImageFeatures::new(1, projector.to_tensor()).await?;
        projector.set_slice(&[clumsy_nn::BF16::from_f32(9.0); 4]).await?;
        assert_eq!(&*image.features().as_slice::<clumsy_nn::BF16>()?, &original);
        Ok(())
    }

    struct FailingModel(Cell<u8>, Cell<u32>);
    impl TokenModel for FailingModel {
        type Cache = LaneStorage;
        type Observation = ();
        fn vocab_size(&self) -> usize {
            4
        }
        fn max_seq_len(&self) -> usize {
            8
        }
        fn eos_token(&self) -> Option<U24> {
            None
        }
        fn validate_prompt(&self, prompt: &PreparedPrompt) -> Result<()> {
            prompt.context::<u32>()?;
            Ok(())
        }
        async fn allocate_cache(&self, layout: CacheLayout) -> Result<LaneStorage> {
            self.1.set(self.1.get() + 1);
            LaneStorage::new(layout, StateSpec::default()).await
        }
        async fn forward_batch(
            &self,
            _: &mut LaneStorage,
            step: &DecoderStep<'_>,
            logits: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> Result<Tensor> {
            match self.0.get() {
                1 => anyhow::bail!("injected forward failure"),
                2 => std::future::pending::<()>().await,
                3 => return Tensor::from_vec(vec![0f32], &[1, 1]),
                _ => {}
            }
            let rows = if logits == Logits::Last {
                step.lanes.len()
            } else {
                step.lanes.iter().map(|lane| lane.tokens.len()).sum()
            };
            Tensor::from_vec(vec![0f32; rows * 4], &[rows, 4])
        }
    }
    async fn prompt() -> Result<PreparedPrompt> {
        PreparedPrompt::new(
            vec![U24::new(9), U24::new(1)],
            vec![ImageFeatures::new(0, Tensor::from_vec(vec![clumsy_nn::BF16::from_f32(0.5); 2], &[1, 2])?).await?],
            9,
            4,
            2,
            7u32,
        )
    }
    #[clumsy_compute_macros::test]
    async fn prepared_ownership_commits_only_after_success() -> Result<()> {
        let model = FailingModel(Cell::new(0), Cell::new(0));
        let mut decoder = TokenDecoder::new(
            &model,
            DecoderConfig {
                max_seq_len: 8,
                ..Default::default()
            },
        )
        .await?;
        let prompt = prompt().await?;
        let foreign = PreparedPrompt::new(prompt.tokens().to_vec(), prompt.0.images.clone(), 9, 4, 2, ())?;
        let allocated = model.1.get();
        let mut session = crate::decoder::ModelSession::new(&model, 8)?;
        assert!(session.append_prepared(foreign.full()).await.is_err());
        assert_eq!(
            model.1.get(),
            allocated,
            "invalid preparation must precede lazy cache allocation"
        );
        let before = decoder.info(0)?;
        for mode in [1, 3] {
            model.0.set(mode);
            assert!(
                decoder
                    .append_prepared(
                        &[PreparedLaneInput {
                            lane: 0,
                            input: prompt.full()
                        }],
                        Logits::Last
                    )
                    .await
                    .is_err()
            );
            assert_eq!(decoder.info(0)?, before);
            assert_eq!(Rc::strong_count(&prompt.0), 1);
        }
        model.0.set(2);
        {
            let inputs = [PreparedLaneInput {
                lane: 0,
                input: prompt.full(),
            }];
            let mut future = std::pin::pin!(decoder.append_prepared(&inputs, Logits::Last));
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(std::future::Future::poll(future.as_mut(), &mut context).is_pending());
        }
        assert_eq!(decoder.info(0)?, before);
        assert_eq!(Rc::strong_count(&prompt.0), 1);
        model.0.set(0);
        decoder
            .append_prepared(
                &[PreparedLaneInput {
                    lane: 0,
                    input: prompt.chunk(0..1)?,
                }],
                Logits::Last,
            )
            .await?;
        assert_eq!(Rc::strong_count(&prompt.0), 2);
        assert!(
            decoder
                .append(&[LaneInput {
                    lane: 0,
                    tokens: &[U24::new(2)]
                }])
                .await
                .is_err()
        );
        assert_eq!(decoder.info(0)?.seq_len, 1);
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(1)],
            }])
            .await?;
        decoder.reset(0)?;
        assert_eq!(Rc::strong_count(&prompt.0), 1);
        let prepared = PreparedPrompt::new([3, 1].map(U24::new).to_vec(), prompt.0.images.clone(), 3, 4, 2, 7u32)?;
        let logits = session.append_prepared(prepared.full()).await?;
        assert_eq!(logits.shape(), [1, 4]);
        let error = session.forward(&[U24::new(3)]).await.unwrap_err();
        assert!(error.to_string().contains("unbound image placeholder"), "{error:#}");
        Ok(())
    }
}
