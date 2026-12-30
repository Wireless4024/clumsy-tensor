//! Batch-one text and prefix-image supervision. Host preparation never encodes
//! pixels with learned weights; image features belong to the current forward.
use super::{
    CausalLmPreparer,
    PreparedSequence,
    Truncation,
};
use crate::TransformerModel;
use crate::{
    AutoTransformerModel,
    Logits,
    U24,
    causal_lm_loss,
    image::{
        ImageRequestLimits,
        RgbImage,
    },
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_data_loader::{
    Dataset,
    record::TrainingRecord,
};
use clumsy_nn::Tensor;

/// A text training record, or one still image followed by a prompt and completion.
/// `prefix` is the checkpoint's rendered prefix containing the image marker
/// (and BOS/wrappers if applicable). It is context, never a loss target.
pub enum TrainingExample {
    Record(TrainingRecord),
    ImageAnswer {
        image: RgbImage,
        prefix: Vec<U24>,
        prompt: String,
        answer: String,
    },
}

/// A host-owned sample ready for one uncached causal-LM forward.
pub struct TrainingSample {
    sequence: PreparedSequence,
    image: Option<PrefixImage>,
}

struct PrefixImage {
    pixels: RgbImage,
    prefix: Vec<U24>,
    max_length: usize,
}

impl CausalLmPreparer {
    /// Prepare text windows and single-image answers in order using bounded
    /// Rayon work and local prefetch. Image completion offsets are determined
    /// *before* the visual prefix expands; truncating an image prompt is not supported.
    pub fn samples(&self, examples: Dataset<TrainingExample>, capacity: usize) -> Result<Dataset<TrainingSample>> {
        ensure!(capacity > 0, "sample prefetch capacity must be nonzero");
        let preparer = self.clone();
        examples
            .map_rayon(
                2,
                move |example| -> Result<Box<dyn Iterator<Item = Result<TrainingSample>> + Send>> {
                    match example {
                        TrainingExample::Record(record) => Ok(Box::new(preparer.prepare(record)?.map(|s| {
                            Ok(TrainingSample {
                                sequence: s?,
                                image: None,
                            })
                        }))),
                        TrainingExample::ImageAnswer {
                            image,
                            prefix,
                            prompt,
                            answer,
                        } => {
                            ensure!(
                                preparer.config().truncation == Truncation::Error,
                                "image answers require explicit context admission, not text truncation"
                            );
                            ensure!(!answer.is_empty(), "empty image answer");
                            let sequence = preparer.prompt_completion(&prompt, &answer)?;
                            ensure!(
                                sequence.labels[0].get() == U24::MAX,
                                "image answer needs an unscored text prompt"
                            );
                            Ok(Box::new(std::iter::once(Ok(TrainingSample {
                                sequence,
                                image: Some(PrefixImage {
                                    pixels: image,
                                    prefix,
                                    max_length: preparer.config().max_length,
                                }),
                            }))))
                        }
                    }
                },
            )?
            .flat_map(Ok)
            .prefetch(capacity)
    }
}

impl TrainingSample {
    pub fn supervised_tokens(&self) -> usize {
        self.sequence.supervised_tokens()
    }
    /// Run on the model's owning thread. Image plans and features are rebuilt
    /// from pixels, including when this sample is reused after an optimizer step.
    pub async fn loss(&self, model: &AutoTransformerModel, limits: ImageRequestLimits) -> Result<Tensor> {
        let sequence = &self.sequence;
        let Some(image) = &self.image else {
            let logits = model.forward(&sequence.input_ids, Logits::All).await?;
            return causal_lm_loss(&logits, &sequence.labels).await;
        };
        let owner = model
            .image_input()
            .context("image answer requires a model loaded with images")?;
        let rendered = image.prefix.iter().chain(&sequence.input_ids).copied().collect();
        let limits = ImageRequestLimits {
            max_context_tokens: limits.max_context_tokens.min(image.max_length),
            ..limits
        };
        let plan = owner.plan(rendered, &[image.pixels.size()], limits)?;
        ensure!(
            plan.tokens().ends_with(&sequence.input_ids),
            "image expansion changed the text suffix"
        );
        let mut labels = vec![U24::new(U24::MAX); plan.tokens().len() - sequence.input_ids.len()];
        labels.extend_from_slice(&sequence.labels);
        let features = owner.encode(&plan, std::slice::from_ref(&image.pixels)).await?;
        let prompt = owner.prepare(plan, &features)?;
        let logits = model.forward_prepared(&prompt, Logits::All).await?;
        causal_lm_loss(&logits, &labels).await
    }
}
