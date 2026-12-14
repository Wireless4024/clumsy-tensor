//! Qwen-Image 2.1 conditioning from local processor/text-encoder assets.
//!
//! One text or ordered-reference prompt produces an unpadded sequence of
//! pre-final-norm vectors. All returned rows are valid; each image retains its
//! explicit span. Pixel/vision encoding, denoising, scheduling and image decoding
//! are separately owned components.
//! See [`dit`] for velocity prediction, [`scheduler`] for a denoising session,
//! [`vae`] for full single-image RGBA decoding, and [`pipeline`] for serial
//! component residency with direct BF16 handoffs.
// Prompt layout and trimming adapted from Hugging Face Diffusers,
// revision d9586a3dc62cce5091bdb7cff981d725f4a6dfe5; see THIRD_PARTY_NOTICES.md.
// Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: single unpadded prompt and ordered reference-image spans, checked
// token/context bounds and owned conditioning; explicit pre-norm encoder output
// instead of runtime forward-hook modification.
pub mod dit;
pub mod pipeline;
pub mod scheduler;
mod source;
pub mod vae;

pub(crate) const DISCOVERY: crate::catalog::TaskFamily = crate::catalog::TaskFamily {
    description: crate::catalog::Description {
        id: "qwen-image-2-1",
        label: "Qwen Image 2.1",
        tasks: &["image"],
        roles: &[],
        requirements: &[
            "An image pipeline needs processor, text encoder, denoiser, VAE and scheduler assets.",
            "Image edits also require the paired visual encoder. A download recipe selects a compatible component set.",
        ],
        examples: &["Qwen/Qwen-Image-2.1"],
    },
    architectures: &[],
    model_type: None,
};

use super::qwen3_vl::{
    LoadOptions,
    TextEncoder,
    vision::VisualFeatures,
};
use crate::chat::ChatTokenizer;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
    Tensor,
    U24,
};
use std::ops::Range;
use std::path::Path;

const SYSTEM: &str = "Comprehend and analyze the provided prompt.";
fn system_prompt() -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n")
}

/// Exact token IDs, including the system context consumed by the encoder.
pub struct Prompt {
    tokens: Vec<U24>,
    system_tokens: usize,
    image_ranges: Vec<Range<usize>>,
}
impl Prompt {
    pub fn tokens(&self) -> &[U24] {
        &self.tokens
    }
    /// System context is removed only after the decoder has consumed it.
    pub fn system_tokens(&self) -> usize {
        self.system_tokens
    }
    pub fn conditioning_tokens(&self) -> &[U24] {
        &self.tokens[self.system_tokens..]
    }
    /// Image placeholders in reference order, including system rows.
    pub fn image_ranges(&self) -> &[Range<usize>] {
        &self.image_ranges
    }
}

/// Checkpoint tokenizer/template assets; loading does not acquire model weights.
pub struct PromptProcessor {
    tokenizer: ChatTokenizer,
    system: Vec<U24>,
    media_tokens: Vec<u32>,
}
impl PromptProcessor {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let tokenizer = ChatTokenizer::load(directory)?;
        let system = tokenizer.encode_system_prefix(SYSTEM)?;
        ensure!(
            !system.is_empty() && system == tokenizer.encode(&system_prompt())?,
            "Qwen-Image 2.1 processor has an incompatible system template"
        );
        let media_tokens = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
            .into_iter()
            .map(|token| {
                tokenizer
                    .raw_tokenizer()
                    .token_to_id(token)
                    .with_context(|| format!("Qwen-Image 2.1 tokenizer lacks {token}"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            tokenizer,
            system,
            media_tokens,
        })
    }
    /// Preserve the pipeline's raw template and whitespace. Empty prompts become
    /// one space. The limit rejects oversized input; tokens are never truncated.
    pub fn prepare(&self, prompt: &str, max_tokens: usize) -> Result<Prompt> {
        ensure!(max_tokens > 0, "conditioning context limit must be positive");
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let text = format!(
            "{}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
            system_prompt()
        );
        let tokens = self.tokenizer.encode(&text)?;
        ensure!(
            tokens.len() <= max_tokens,
            "conditioning prompt exceeds the context limit"
        );
        ensure!(
            tokens.starts_with(&self.system) && tokens.len() > self.system.len(),
            "conditioning prompt changed the system token prefix"
        );
        ensure!(
            !tokens.iter().any(|id| self.media_tokens.contains(&id.get())),
            "Qwen-Image text conditioning does not accept image/video tokens"
        );
        Ok(Prompt {
            tokens,
            system_tokens: self.system.len(),
            image_ranges: Vec::new(),
        })
    }
    /// Expand ordered reference placeholders in the checkpoint's raw template
    /// using each image's merged vision-grid area. Image labels and the spaces
    /// between blocks follow the checkpoint template; each returned range
    /// describes only that image's placeholders. The full expanded sequence must
    /// fit the limit; neither prompt nor image rows are truncated.
    pub fn prepare_images(&self, prompt: &str, max_tokens: usize, visual_rows: &[usize]) -> Result<Prompt> {
        ensure!(
            max_tokens > 0 && !visual_rows.is_empty() && visual_rows.iter().all(|&rows| rows > 0),
            "reference image and conditioning context limits must be positive and fit"
        );
        let total_rows = visual_rows
            .iter()
            .try_fold(0usize, |count, &rows| count.checked_add(rows))
            .context("reference prompt token count overflow")?;
        ensure!(
            total_rows <= max_tokens,
            "reference image rows exceed the context limit"
        );
        let prompt = if prompt.is_empty() { " " } else { prompt };
        ensure!(
            !self
                .tokenizer
                .encode(prompt)?
                .iter()
                .any(|id| self.media_tokens.contains(&id.get())),
            "Qwen-Image reference prompts must not contain image/video tokens"
        );
        let images = (1..=visual_rows.len())
            .map(|index| format!("<image{index}><|vision_start|><|image_pad|><|vision_end|>"))
            .collect::<Vec<_>>()
            .join(" ");
        let text = format!(
            "{}<|im_start|>user\n{images}{prompt}<|im_end|>\n<|im_start|>assistant\n",
            system_prompt()
        );
        let tokens = self.tokenizer.encode(&text)?;
        ensure!(
            tokens.starts_with(&self.system) && tokens.len() > self.system.len(),
            "conditioning prompt changed the system token prefix"
        );
        let image_id = self.media_tokens[0];
        ensure!(
            tokens.iter().filter(|token| token.get() == image_id).count() == visual_rows.len(),
            "reference template must contain one placeholder per image"
        );
        let expanded = tokens
            .len()
            .checked_add(total_rows - visual_rows.len())
            .context("reference prompt token count overflow")?;
        ensure!(expanded <= max_tokens, "conditioning prompt exceeds the context limit");
        let mut expanded_tokens = Vec::with_capacity(expanded);
        let mut image_ranges = Vec::with_capacity(visual_rows.len());
        for token in tokens {
            if token.get() == image_id {
                let start = expanded_tokens.len();
                expanded_tokens.extend(std::iter::repeat_n(token, visual_rows[image_ranges.len()]));
                image_ranges.push(start..expanded_tokens.len());
            } else {
                expanded_tokens.push(token);
            }
        }
        Ok(Prompt {
            tokens: expanded_tokens,
            system_tokens: self.system.len(),
            image_ranges,
        })
    }
}

/// Independently owned retained vectors and the tokens each row describes.
/// User-role delimiters and the assistant prefix remain in the sequence.
pub struct TextConditioning {
    hidden_states: Tensor,
    tokens: Vec<U24>,
    image_ranges: Vec<Range<usize>>,
}
impl TextConditioning {
    pub fn hidden_states(&self) -> &Tensor {
        &self.hidden_states
    }
    pub fn tokens(&self) -> &[U24] {
        &self.tokens
    }
    /// Ordered image ranges after system-prefix removal.
    pub fn image_ranges(&self) -> &[Range<usize>] {
        &self.image_ranges
    }
}

/// Local Image 2.1 text-conditioning component. Loading a pipeline directory
/// reads processor/ and text_encoder/; it does not load DiT, VAE or vision.
pub struct TextConditioner {
    encoder: TextEncoder,
    processor: PromptProcessor,
}
impl TextConditioner {
    pub fn new(encoder: TextEncoder, processor: PromptProcessor) -> Self {
        Self { encoder, processor }
    }
    pub async fn load(directory: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        if let Some(progress) = &options.progress {
            progress.clear_memory();
        }
        let directory = directory.as_ref();
        let processor = PromptProcessor::load(directory.join("processor"))?;
        let encoder = TextEncoder::load_with_options(directory.join("text_encoder"), device, options).await?;
        Ok(Self::new(encoder, processor))
    }
    pub fn encoder(&self) -> &TextEncoder {
        &self.encoder
    }
    pub fn processor(&self) -> &PromptProcessor {
        &self.processor
    }
    /// Encode one prompt and remove only the system rows. The independent copy
    /// lets the full encoder output and component weights be released while the
    /// returned conditioning remains live for the denoising component.
    pub async fn encode(&self, prompt: &str, max_tokens: usize) -> Result<TextConditioning> {
        let prepared = self.processor.prepare(
            prompt,
            max_tokens.min(self.encoder.config().decoder.max_position_embeddings),
        )?;
        encode_prompt(&self.encoder, prepared).await
    }
    /// Encode a prompt with independently projected features in reference
    /// order. Each image keeps its own geometry and DeepStack projections. The
    /// caller may release vision weights before loading this conditioner.
    pub async fn encode_images(
        &self,
        prompt: &str,
        max_tokens: usize,
        features: &[VisualFeatures],
    ) -> Result<TextConditioning> {
        let prepared = self.processor.prepare_images(
            prompt,
            max_tokens.min(self.encoder.config().decoder.max_position_embeddings),
            &features
                .iter()
                .map(|image| image.hidden_states().layout().dim(0))
                .collect::<Vec<_>>(),
        )?;
        encode_images_prompt(&self.encoder, features, prepared).await
    }
}

async fn encode_prompt(encoder: &TextEncoder, prepared: Prompt) -> Result<TextConditioning> {
    ensure!(
        prepared.image_ranges.is_empty(),
        "text encoding does not accept a reference-image prompt"
    );
    let hidden = encoder.encode(prepared.tokens()).await?;
    retain_conditioning(hidden, prepared).await
}

pub(super) async fn encode_images_prompt(
    encoder: &TextEncoder,
    features: &[VisualFeatures],
    prepared: Prompt,
) -> Result<TextConditioning> {
    let hidden = encoder
        .encode_visuals(prepared.tokens(), prepared.image_ranges(), features)
        .await?;
    retain_conditioning(hidden, prepared).await
}

async fn retain_conditioning(hidden: Tensor, prepared: Prompt) -> Result<TextConditioning> {
    let tokens = prepared.conditioning_tokens().to_vec();
    let hidden_states = hidden.narrow(0, prepared.system_tokens(), tokens.len())?.copy().await?;
    let image_ranges = prepared
        .image_ranges
        .into_iter()
        .map(|range| range.start - prepared.system_tokens..range.end - prepared.system_tokens)
        .collect();
    Ok(TextConditioning {
        hidden_states,
        tokens,
        image_ranges,
    })
}
