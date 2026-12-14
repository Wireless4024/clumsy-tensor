//! Ordered transport content and bounded, shared still-image ownership.
use super::*;
use clumsy_transformer::{
    chat::{
        ContentPartRef,
        ContentRef,
        StructuredMessageRef,
    },
    decoder::GenerationContextId,
    image::{
        EncodedImage,
        ImagePromptPlan,
        ImageRequestLimits,
        RgbImage,
    },
};
use std::borrow::Cow;

pub(super) const IMAGE_BODY_LIMIT: usize = 8 * 1024 * 1024;
pub(super) const MAX_ENCODED_BYTES: usize = 4 * 1024 * 1024;
pub(super) const MAX_CHECKPOINT_BYTES: u64 = 256 * 1024 * 1024;
#[cfg(feature = "image-io")]
pub(super) const MAX_DECODED_BYTES: usize = 16 * 1024 * 1024;
#[cfg(feature = "image-io")]
const MAX_RETAINED_BYTES: usize = 128 * 1024 * 1024;

pub(super) fn validate_image_url(url: &str) -> Result<(), ApiError> {
    let (header, encoded) = url
        .split_once(',')
        .ok_or_else(|| ApiError::invalid("input", "image_url must be a base64 data URL"))?;
    if !matches!(
        header,
        "data:image/png;base64" | "data:image/jpeg;base64" | "data:image/webp;base64"
    ) {
        return Err(ApiError::invalid(
            "input",
            "image_url accepts only base64 PNG, JPEG or WebP data URLs",
        ));
    }
    if encoded.is_empty() || encoded.len() > MAX_ENCODED_BYTES.div_ceil(3) * 4 {
        return Err(ApiError::invalid(
            "input",
            "image payload is empty or exceeds the 4 MiB limit",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub(super) enum Content {
    Text(String),
    Parts(Vec<Part>),
}
impl Default for Content {
    fn default() -> Self {
        Self::Text(String::new())
    }
}
impl From<String> for Content {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}
impl From<&str> for Content {
    fn from(text: &str) -> Self {
        Self::Text(text.into())
    }
}
impl From<&String> for Content {
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}
impl From<&Content> for Content {
    fn from(content: &Content) -> Self {
        content.clone()
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub(super) enum Part {
    #[serde(rename = "input_text", alias = "output_text")]
    Text { text: String },
    #[serde(rename = "input_image")]
    Image { image_url: Rc<str> },
}
/// Require a JSON string, not Serde's alternative object form for unit variants.
pub(super) fn message_role<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Role, D::Error> {
    let name = Box::<str>::deserialize(deserializer)?;
    Role::deserialize(serde::de::value::StrDeserializer::new(&name))
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Message {
    pub role: Role,
    pub content: Content,
}
impl Message {
    pub fn as_ref(&self) -> StructuredMessageRef<'_> {
        StructuredMessageRef {
            role: self.role,
            content: self.content.as_ref(),
        }
    }
}
impl Content {
    pub fn as_ref(&self) -> ContentRef<'_> {
        match self {
            Self::Text(text) => ContentRef::Text(text),
            Self::Parts(parts) => ContentRef::Parts(
                parts
                    .iter()
                    .map(|part| match part {
                        Part::Text { text } => ContentPartRef::Text { text },
                        Part::Image { .. } => ContentPartRef::Image,
                    })
                    .collect(),
            ),
        }
    }
    pub fn text(&self) -> Cow<'_, str> {
        match self {
            Self::Text(text) => Cow::Borrowed(text),
            Self::Parts(parts) => Cow::Owned(
                parts
                    .iter()
                    .filter_map(|part| match part {
                        Part::Text { text } => Some(text.as_str()),
                        Part::Image { .. } => None,
                    })
                    .collect(),
            ),
        }
    }
    pub fn text_bytes(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::Parts(parts) => parts
                .iter()
                .map(|part| match part {
                    Part::Text { text } => text.len(),
                    Part::Image { .. } => 0,
                })
                .sum(),
        }
    }
    pub fn images(&self) -> Vec<&Rc<str>> {
        match self {
            Self::Text(_) => Vec::new(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    Part::Image { image_url } => Some(image_url),
                    Part::Text { .. } => None,
                })
                .collect(),
        }
    }
    pub fn validate(&self) -> Result<(), ApiError> {
        if matches!(self, Self::Parts(parts) if parts.is_empty()) {
            return Err(ApiError::invalid("input", "content parts must not be empty"));
        }
        if self.text_bytes() > BODY_LIMIT {
            return Err(ApiError::invalid("input", "user text is too large"));
        }
        if self.images().len() > 1 {
            return Err(ApiError::invalid(
                "input",
                "only one image is supported per conversation",
            ));
        }
        Ok(())
    }
}

/// Counts both pending and committed data URLs/RGB buffers. Clones share the
/// reservation; the final owner releases it, including failed uncommitted turns.
#[derive(Default)]
pub(super) struct MediaBudget {
    used: Cell<usize>,
}
#[cfg(any(feature = "image-io", test))]
impl MediaBudget {
    pub fn managed_bytes(&self) -> u64 {
        self.used.get() as u64
    }
}
pub(super) struct Media {
    pub image: RgbImage,
    budget: Rc<MediaBudget>,
    bytes: usize,
}
impl Drop for Media {
    fn drop(&mut self) {
        self.budget.used.set(self.budget.used.get() - self.bytes);
    }
}

#[derive(Clone)]
pub(super) struct ImageState {
    pub encoded: Vec<EncodedImage>,
    pub context: GenerationContextId,
}
pub(super) struct ImageRequest {
    pub plan: ImagePromptPlan,
    pub stable_prefix_tokens: Option<usize>,
    pub media: Rc<Media>,
    pub previous: Option<ImageState>,
    pub retain: bool,
}

impl Service {
    pub fn generation_body_limit(&self) -> usize {
        if cfg!(feature = "image-io")
            && (self.accepts_images || self.ready.borrow().as_ref().is_some_and(|ready| ready.images.is_some()))
        {
            IMAGE_BODY_LIMIT
        } else {
            BODY_LIMIT
        }
    }
    pub fn require_images(&self) -> Result<(), ApiError> {
        if !cfg!(feature = "image-io") {
            return Err(ApiError::invalid("input", "this build does not enable image-io"));
        }
        if self.ready()?.images.is_none() {
            return Err(ApiError::invalid(
                "input",
                "image input requires a model loaded with images enabled",
            ));
        }
        Ok(())
    }
    pub fn decode_image(&self, url: &str) -> Result<Rc<Media>, ApiError> {
        self.require_images()?;
        validate_image_url(url)?;
        #[cfg(not(feature = "image-io"))]
        {
            let _ = url;
            Err(ApiError::invalid("input", "this build does not enable image-io"))
        }
        #[cfg(feature = "image-io")]
        {
            use base64::{
                Engine,
                engine::general_purpose::STANDARD,
            };
            use clumsy_transformer::image::DecodeOptions;
            let (header, encoded) = url
                .split_once(',')
                .ok_or_else(|| ApiError::invalid("input", "image_url must be a base64 data URL"))?;
            let signature: &[u8] = match header {
                "data:image/png;base64" => b"\x89PNG\r\n\x1a\n",
                "data:image/jpeg;base64" => b"\xff\xd8\xff",
                "data:image/webp;base64" => b"RIFF",
                _ => {
                    return Err(ApiError::invalid(
                        "input",
                        "image_url accepts only base64 PNG, JPEG or WebP data URLs",
                    ));
                }
            };
            if encoded.len() > MAX_ENCODED_BYTES.div_ceil(3) * 4 {
                return Err(ApiError::invalid("input", "encoded image exceeds the 4 MiB limit"));
            }
            let bytes = STANDARD
                .decode(encoded)
                .map_err(|_| ApiError::invalid("input", "invalid image base64"))?;
            if bytes.len() > MAX_ENCODED_BYTES
                || !bytes.starts_with(signature)
                || (header == "data:image/webp;base64" && bytes.get(8..12) != Some(b"WEBP"))
            {
                return Err(ApiError::invalid(
                    "input",
                    "image bytes do not match their supported media type or exceed the limit",
                ));
            }
            let available = MAX_RETAINED_BYTES
                .saturating_sub(self.media_budget.used.get())
                .saturating_sub(url.len());
            if available == 0 {
                return Err(ApiError::invalid(
                    "input",
                    "retained image budget is full; delete an image conversation",
                ));
            }
            let image = RgbImage::decode(
                &bytes,
                DecodeOptions {
                    max_encoded_bytes: MAX_ENCODED_BYTES,
                    max_decoded_bytes: MAX_DECODED_BYTES.min(available),
                    max_dimension: 8192,
                },
            )
            .map_err(|error| ApiError::invalid("input", format!("decode image: {error:#}")))?;
            let retained = url.len() + image.pixels().len();
            self.media_budget.used.set(self.media_budget.used.get() + retained);
            Ok(Rc::new(Media {
                image,
                budget: self.media_budget.clone(),
                bytes: retained,
            }))
        }
    }
    pub fn image_prompt(
        &self,
        rendered: &str,
        stable_rendered: Option<&str>,
        media: Rc<Media>,
        previous: Option<ImageState>,
        retain: bool,
    ) -> Result<(Vec<U24>, ImageRequest), ApiError> {
        self.require_images()?;
        let ready = self.ready()?;
        let tokens = ready.tokenizer.encode(rendered).map_err(ApiError::internal)?;
        let owner = ready.images.as_ref().unwrap();
        let limits = ImageRequestLimits {
            max_images: 1,
            max_patch_rows: 4096,
            max_output_bytes: 64 * 1024 * 1024,
            max_context_tokens: self.max_seq_len.get() - 1,
        };
        let plan = owner.plan(tokens, &[media.image.size()], limits).map_err(|error| {
            if error
                .downcast_ref::<clumsy_transformer::image::ImageContextLimit>()
                .is_some()
            {
                ApiError::new(StatusCode::BAD_REQUEST, "context_length_exceeded", error.to_string())
            } else {
                ApiError::invalid("input", format!("prepare image prompt: {error:#}"))
            }
        })?;
        // Some templates rewrite old assistant prefixes (for example by omitting
        // prior reasoning delimiters). Keep a checkpoint only when their actual
        // no-generation rendering expands to a complete, exact image prefix.
        // Unsupported optional prefix rendering never changes a valid request.
        let stable_prefix_tokens = stable_rendered.and_then(|text| {
            let tokens = ready.tokenizer.encode(text).ok()?;
            let prefix = owner.plan(tokens, &[media.image.size()], limits).ok()?;
            plan.tokens()
                .starts_with(prefix.tokens())
                .then_some(prefix.tokens().len())
        });
        Ok((
            plan.tokens().to_vec(),
            ImageRequest {
                plan,
                stable_prefix_tokens,
                media,
                previous,
                retain,
            },
        ))
    }
}

#[cfg(test)]
mod tests;
