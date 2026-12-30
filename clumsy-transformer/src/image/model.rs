//! A loaded model's still-image processor, visual weights and immutable outputs.
use super::{
    ImageGeometry,
    ImagePlan,
    RgbImage,
};
use crate::{
    ImageFeatures,
    PreparedPrompt,
    U24,
    chat::ChatTokenizer,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Result,
    SourceArchive,
    Tensor,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    future::Future,
    ops::Range,
    pin::Pin,
    rc::Rc,
};

pub(crate) const IMAGE_METADATA_KEY: &str = "clumsy.image.v1";

/// Both renderers validate the placeholder count and admit the expanded
/// length before allocating. Only bare templates need extra delimiters.
pub(crate) fn expand_placeholders(
    rendered: &[U24],
    image: u32,
    mut rows: impl ExactSizeIterator<Item = usize>,
    length: usize,
    insert: Option<[U24; 2]>,
) -> (Vec<U24>, Vec<Range<usize>>) {
    let mut tokens = Vec::with_capacity(length);
    let mut spans = Vec::with_capacity(rows.len());
    for &token in rendered {
        if token.get() != image {
            tokens.push(token);
            continue;
        }
        if let Some([start, _]) = insert {
            tokens.push(start);
        }
        let start = tokens.len();
        tokens.resize(start + rows.next().expect("validated image placeholder count"), token);
        spans.push(start..tokens.len());
        if let Some([_, end]) = insert {
            tokens.push(end);
        }
    }
    debug_assert_eq!(tokens.len(), length);
    (tokens, spans)
}

/// Exact processor configuration, retained independently of runtime limits.
/// A Gemma asset includes its complete outer processor document.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImageAssets {
    format_version: u32,
    processor_json: Box<str>,
}
impl ImageAssets {
    pub fn new(processor_json: impl Into<Box<str>>) -> Result<Self> {
        let assets = Self {
            format_version: 1,
            processor_json: processor_json.into(),
        };
        assets.validate()?;
        Ok(assets)
    }
    pub fn processor_json(&self) -> &str {
        &self.processor_json
    }
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.format_version == 1,
            "unsupported image assets version {}",
            self.format_version
        );
        ensure!(
            serde_json::from_str::<serde_json::Value>(&self.processor_json)?.is_object(),
            "image processor asset must be an object"
        );
        Ok(())
    }
    pub(crate) fn from_archive(source: &SourceArchive<'_>) -> Result<Option<Self>> {
        if !source.has_schema(clumsy_nn::STATE_METADATA_KEY) {
            return Ok(None);
        }
        source
            .saved_state()?
            .metadata
            .get(IMAGE_METADATA_KEY)
            .map(|json| {
                let assets: Self = serde_json::from_str(json).context("parse embedded image assets")?;
                assets.validate()?;
                Ok(assets)
            })
            .transpose()
    }
}

/// Explicitly load the visual component alongside the decoder. Ordinary text
/// loading leaves this option absent and does not acquire processor assets.
#[derive(Clone, Debug, Default)]
pub struct ImageLoadOptions {
    /// Local/Hub loaders resolve this when absent. Embedded native assets are
    /// authoritative even when a caller also supplies an asset.
    pub assets: Option<ImageAssets>,
}

/// Aggregate request bounds, checked before allocating device pixel tensors.
/// Processor outputs exclude transient visual activations and persistent weights.
#[derive(Clone, Copy, Debug)]
pub struct ImageRequestLimits {
    pub max_images: usize,
    pub max_patch_rows: usize,
    pub max_output_bytes: usize,
    pub max_context_tokens: usize,
}

/// Expanded image tokens exceed the request or model context bound. Callers may
/// retry a shorter prompt without suppressing unrelated image-planning errors.
#[derive(Clone, Copy, Debug)]
pub struct ImageContextLimit {
    pub required_tokens: usize,
    pub limit: usize,
}
impl std::fmt::Display for ImageContextLimit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "expanded image prompt needs {} tokens, context limit is {}",
            self.required_tokens, self.limit
        )
    }
}
impl std::error::Error for ImageContextLimit {}

/// Expanded logical tokens and image geometry bound to one loaded image owner.
#[derive(Clone, Debug)]
pub struct ImagePromptPlan {
    tokens: Vec<U24>,
    spans: Vec<Range<usize>>,
    geometry: ImagePlan,
    owner: Rc<()>,
}
impl ImagePromptPlan {
    pub fn tokens(&self) -> &[U24] {
        &self.tokens
    }
    pub fn patch_rows(&self) -> usize {
        self.geometry.images.iter().map(|image| image.patch_rows).sum()
    }
    pub fn visual_rows(&self) -> usize {
        self.geometry.images.iter().map(|image| image.visual_rows).sum()
    }
    pub fn output_bytes(&self) -> usize {
        self.geometry.output_bytes
    }
}

/// Immutable projected rows from this loaded checkpoint. Clones share their
/// snapshot; prompts can rebase it without rerunning the visual encoder.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    features: ImageFeatures,
    geometry: ImageGeometry,
    owner: Rc<()>,
}
impl EncodedImage {
    pub fn size(&self) -> [usize; 2] {
        self.geometry.source_size
    }
    pub fn visual_rows(&self) -> usize {
        self.geometry.visual_rows
    }
}

pub type ImageInputFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

/// Local type erasure of family-owned image processing, without checkpoint-name
/// dispatch in callers. Planning, encoding and prompt assembly are separate so
/// an encoded image can serve later text turns without another tower execution.
pub trait ImageInput {
    /// The unexpanded token sequence for one still image in a hand-built prompt.
    /// Includes wrappers only when the loaded model expects them before planning.
    fn placeholder_tokens(&self) -> Vec<U24>;
    /// Check the selected chat tokenizer, including caller-supplied chat assets,
    /// before rendering requests for this loaded visual component.
    fn validate_tokenizer(&self, tokenizer: &ChatTokenizer) -> Result<()>;
    fn plan(
        &self,
        rendered_tokens: Vec<U24>,
        sizes: &[[usize; 2]],
        limits: ImageRequestLimits,
    ) -> Result<ImagePromptPlan>;
    fn encode<'a>(
        &'a self,
        plan: &'a ImagePromptPlan,
        images: &'a [RgbImage],
    ) -> ImageInputFuture<'a, Vec<EncodedImage>>;
    fn prepare(&self, plan: ImagePromptPlan, images: &[EncodedImage]) -> Result<PreparedPrompt>;
    fn assets(&self) -> &ImageAssets;
}

pub(crate) struct ImageTokens {
    pub vocab_size: usize,
    pub image: u32,
    pub start: u32,
    pub end: u32,
    pub image_text: &'static str,
    pub start_text: &'static str,
    pub end_text: &'static str,
    pub template_has_wrappers: bool,
}
impl ImageTokens {
    fn expand(
        &self,
        rendered: &[U24],
        rows: impl ExactSizeIterator<Item = usize> + Clone,
        limit: usize,
    ) -> Result<(Vec<U24>, Vec<Range<usize>>)> {
        let (mut placeholders, mut starts, mut ends) = (0, 0, 0);
        let mut missing_wrapper = false;
        for (index, token) in rendered.iter().enumerate() {
            let id = token.get();
            if id == self.image {
                placeholders += 1;
                if self.template_has_wrappers {
                    missing_wrapper |= index == 0
                        || rendered[index - 1].get() != self.start
                        || rendered.get(index + 1).is_none_or(|next| next.get() != self.end);
                }
            } else {
                ensure!(
                    (id as usize) < self.vocab_size,
                    "non-image token is outside the decoder vocabulary"
                );
                starts += usize::from(id == self.start);
                ends += usize::from(id == self.end);
            }
        }
        ensure!(
            placeholders == rows.len(),
            "rendered image placeholder count must equal supplied images"
        );
        let wrappers = if self.template_has_wrappers { placeholders } else { 0 };
        ensure!(
            starts == wrappers && ends == wrappers,
            "rendered image wrappers do not match checkpoint template"
        );
        let mut length = rendered.len() - placeholders;
        for count in rows.clone() {
            length = length.checked_add(count).context("expanded image prompt overflow")?;
            if !self.template_has_wrappers {
                length = length.checked_add(2).context("expanded image prompt overflow")?;
            }
        }
        if length == 0 || length > limit {
            return Err(ImageContextLimit {
                required_tokens: length,
                limit,
            }
            .into());
        }
        let insert = if self.template_has_wrappers {
            ensure!(!missing_wrapper, "image placeholder is missing checkpoint wrappers");
            None
        } else {
            Some([U24::new(self.start), U24::new(self.end)])
        };
        Ok(expand_placeholders(rendered, self.image, rows, length, insert))
    }
}

#[test]
fn expanded_image_spans_exclude_supplied_and_inserted_delimiters() {
    let [text, start, image, end] = [1, 2, 5, 4].map(U24::new);
    let bare = [text, image, text, image];
    let wrapped = [text, start, image, end, text, start, image, end];
    let ids = ImageTokens {
        vocab_size: 5,
        image: image.get(),
        start: start.get(),
        end: end.get(),
        image_text: "<image>",
        start_text: "<start>",
        end_text: "<end>",
        template_has_wrappers: true,
    };
    let bare_ids = ImageTokens {
        template_has_wrappers: false,
        ..ids
    };
    for (rendered, ids) in [(&bare[..], &bare_ids), (&wrapped[..], &ids)] {
        let (tokens, spans) = ids.expand(rendered, [2, 1].into_iter(), 9).unwrap();
        assert_eq!(tokens, [text, start, image, image, end, text, start, image, end]);
        assert_eq!(spans, [2..4, 7..8]);
    }
    let misplaced = [start, text, image, end, text, start, image, end];
    let error = ids.expand(&misplaced, [2, 1].into_iter(), 9).unwrap_err();
    assert_eq!(error.to_string(), "image placeholder is missing checkpoint wrappers");
    let error = ids.expand(&wrapped, [2, 1].into_iter(), 8).unwrap_err();
    let limit = error.downcast_ref::<ImageContextLimit>().unwrap();
    assert_eq!((limit.required_tokens, limit.limit), (9, 8));
}

pub(crate) trait ImageBackend {
    fn max_context_tokens(&self) -> usize;
    fn plan(&self, sizes: &[[usize; 2]]) -> Result<ImagePlan>;
    async fn encode(&self, images: &[RgbImage], max_output_bytes: usize) -> Result<Vec<Tensor>>;
    fn prepare(
        &self,
        tokens: Vec<U24>,
        features: Vec<ImageFeatures>,
        geometry: &[ImageGeometry],
    ) -> Result<PreparedPrompt>;
}

pub(crate) struct ImageModel<B> {
    backend: B,
    tokens: ImageTokens,
    assets: ImageAssets,
    owner: Rc<()>,
}
impl<B: ImageBackend + 'static> ImageModel<B> {
    pub(crate) fn bind(backend: B, tokens: ImageTokens, assets: ImageAssets) -> Result<Rc<dyn ImageInput>> {
        for id in [tokens.image, tokens.start, tokens.end] {
            U24::checked(id).context("image special token exceeds U24 capacity")?;
        }
        ensure!(
            tokens.image != tokens.start && tokens.image != tokens.end && tokens.start != tokens.end,
            "image special tokens must be distinct"
        );
        ensure!(
            (tokens.start as usize) < tokens.vocab_size && (tokens.end as usize) < tokens.vocab_size,
            "image wrappers are outside the decoder vocabulary"
        );
        assets.validate()?;
        Ok(Rc::new(Self {
            backend,
            tokens,
            assets,
            owner: Rc::new(()),
        }))
    }
    fn validate_plan(&self, plan: &ImagePromptPlan) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&self.owner, &plan.owner),
            "image plan belongs to a different loaded model"
        );
        Ok(())
    }
}
impl<B: ImageBackend + 'static> ImageInput for ImageModel<B> {
    fn placeholder_tokens(&self) -> Vec<U24> {
        let ids = &self.tokens;
        if ids.template_has_wrappers {
            vec![U24::new(ids.start), U24::new(ids.image), U24::new(ids.end)]
        } else {
            vec![U24::new(ids.image)]
        }
    }
    fn validate_tokenizer(&self, tokenizer: &ChatTokenizer) -> Result<()> {
        for (text, id) in [
            (self.tokens.image_text, self.tokens.image),
            (self.tokens.start_text, self.tokens.start),
            (self.tokens.end_text, self.tokens.end),
        ] {
            ensure!(
                tokenizer.raw_tokenizer().token_to_id(text) == Some(id)
                    && tokenizer.encode(text)? == [U24::checked(id).context("invalid image special token ID")?],
                "image special token {text} does not match checkpoint ID {id}"
            );
        }
        Ok(())
    }
    fn plan(
        &self,
        rendered_tokens: Vec<U24>,
        sizes: &[[usize; 2]],
        limits: ImageRequestLimits,
    ) -> Result<ImagePromptPlan> {
        ensure!(
            !sizes.is_empty() && sizes.len() <= limits.max_images,
            "image count exceeds request limit {}",
            limits.max_images
        );
        let geometry = self.backend.plan(sizes)?;
        let patch_rows = geometry
            .images
            .iter()
            .try_fold(0usize, |n, image| n.checked_add(image.patch_rows))
            .context("image patch count overflow")?;
        ensure!(
            patch_rows <= limits.max_patch_rows,
            "image plan needs {patch_rows} patch rows, limit is {}",
            limits.max_patch_rows
        );
        geometry.admit(limits.max_output_bytes)?;
        let limit = limits.max_context_tokens.min(self.backend.max_context_tokens());
        let rows = geometry.images.iter().map(|image| image.visual_rows);
        let (tokens, spans) = self.tokens.expand(&rendered_tokens, rows, limit)?;
        Ok(ImagePromptPlan {
            tokens,
            spans,
            geometry,
            owner: self.owner.clone(),
        })
    }
    fn encode<'a>(
        &'a self,
        plan: &'a ImagePromptPlan,
        images: &'a [RgbImage],
    ) -> ImageInputFuture<'a, Vec<EncodedImage>> {
        Box::pin(async move {
            self.validate_plan(plan)?;
            ensure!(
                images.len() == plan.geometry.images.len()
                    && images
                        .iter()
                        .zip(&plan.geometry.images)
                        .all(|(image, geometry)| image.size() == geometry.source_size),
                "image sizes differ from admitted plan"
            );
            let features = self.backend.encode(images, plan.geometry.output_bytes).await?;
            ensure!(features.len() == images.len(), "visual encoder output count mismatch");
            let mut encoded = Vec::with_capacity(features.len());
            for (features, geometry) in features.into_iter().zip(&plan.geometry.images) {
                ensure!(
                    features.rank() == 2 && features.layout().dim(0) == geometry.visual_rows,
                    "visual encoder row count mismatch"
                );
                encoded.push(EncodedImage {
                    features: ImageFeatures::new(0, features).await?,
                    geometry: geometry.clone(),
                    owner: self.owner.clone(),
                });
            }
            Ok(encoded)
        })
    }
    fn prepare(&self, plan: ImagePromptPlan, images: &[EncodedImage]) -> Result<PreparedPrompt> {
        self.validate_plan(&plan)?;
        ensure!(
            images.len() == plan.spans.len(),
            "encoded image count differs from prompt plan"
        );
        let features = images
            .iter()
            .zip(&plan.geometry.images)
            .zip(&plan.spans)
            .map(|((image, geometry), span)| {
                ensure!(
                    Rc::ptr_eq(&self.owner, &image.owner),
                    "encoded image belongs to a different loaded model"
                );
                ensure!(
                    &image.geometry == geometry,
                    "encoded image geometry differs from prompt plan"
                );
                image.features.rebase(span.start)
            })
            .collect::<Result<Vec<_>>>()?;
        self.backend.prepare(plan.tokens, features, &plan.geometry.images)
    }
    fn assets(&self) -> &ImageAssets {
        &self.assets
    }
}
