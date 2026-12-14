//! Request-local immutable prefix ownership for repeated velocity prediction.
// Cache extraction/reuse adapted from Hugging Face Diffusers
// d9586a3dc62cce5091bdb7cff981d725f4a6dfe5, transformer_qwenimage21.py.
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
// Changes: model-bound immutable ownership, bounded independent prefix copies,
// fixed target geometry/reference positions, and publication after execution.
use super::{
    DType,
    PrefixLayout,
    ReferenceImage,
    ReferenceShape,
    Result,
    Tensor,
    Transformer,
    extent,
};
use anyhow::{
    Context,
    ensure,
};

#[cfg(test)]
mod tests;

pub(super) struct PrefixKv {
    pub(super) key: Tensor,
    pub(super) value: Tensor,
}
pub(super) enum PrefixInput<'a> {
    Full {
        conditioning: &'a Tensor,
        references: &'a [ReferenceImage<'a>],
        layout: &'a PrefixLayout,
        retain: bool,
    },
    Cached {
        layout: &'a PrefixLayout,
        layers: &'a [PrefixKv],
    },
}

/// Complete BF16 prefix K/V from one successful joint velocity call. It borrows
/// the exact model and owns only the retained prefix tensors, not conditioning
/// or input allocations. Later calls accept no replacement model/conditioning.
///
/// The prefix is a snapshot at successful prefill, even if a TensorMut alias
/// later changes source conditioning or reference latents. Target geometry and
/// rotary frame offset are fixed for this request.
pub struct PrefixCache<'model> {
    pub(super) transformer: &'model Transformer,
    pub(super) layers: Vec<PrefixKv>,
    pub(super) layout: PrefixLayout,
    pub(super) geometry: [usize; 2],
    retained_bytes: usize,
}
impl PrefixCache<'_> {
    /// Non-image conditioning rows; VLM image-pad slots are excluded.
    pub fn text_rows(&self) -> usize {
        self.layout.text_rows
    }
    /// Text plus expanded reference latent rows retained in every layer.
    pub fn prefix_rows(&self) -> usize {
        self.layout.prefix_rows
    }
    pub fn geometry(&self) -> [usize; 2] {
        self.geometry
    }
    /// Actual retained K/V tensor payload. Host descriptors, caller observations
    /// and ordinary forward temporaries, including concatenated K/V, are separate.
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }
    pub async fn velocity(&self, latents: &Tensor, timestep: f32) -> Result<Tensor> {
        self.velocity_observed(latents, timestep, |_, _| {}).await
    }
    /// Observe target-only block intermediates. Retaining observations extends
    /// their allocations independently of the prefix payload limit.
    pub async fn velocity_observed(
        &self,
        latents: &Tensor,
        timestep: f32,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let model = self.transformer;
        model.validate_latents(latents, timestep, false)?;
        ensure!(
            latents.shape()[1..] == self.geometry,
            "cached Image 2.1 velocity requires the original target height and width"
        );
        let execution = model.placement.prepare_execution(&model.device).await?;
        let result = model
            .forward_inner(
                latents,
                PrefixInput::Cached {
                    layout: &self.layout,
                    layers: &self.layers,
                },
                timestep,
                false,
                &mut observe,
            )
            .await;
        execution.finish().await?;
        result.map(|(velocity, _)| velocity)
    }
}
impl super::Config {
    /// Required retained BF16 K/V payload for a text prefix, independent of the
    /// target area and weight encoding. This excludes forward working memory.
    pub fn prefix_cache_bytes(&self, text_rows: usize) -> Result<usize> {
        let layout = PrefixLayout::text(text_rows)?;
        self.prefix_payload_bytes(&layout)
    }
    /// Required BF16 K/V payload for ordered references after each VLM reference
    /// slot expands to four raster-order latent rows. Empty references admit the
    /// text-only prefix. This shape-only check acquires no image tensors or model
    /// weights and excludes conditioning, reference latents and forward working
    /// memory.
    pub fn references_prefix_cache_bytes(
        &self,
        conditioning_rows: usize,
        references: &[ReferenceShape],
    ) -> Result<usize> {
        let layout = PrefixLayout::references(conditioning_rows, references)?;
        self.prefix_payload_bytes(&layout)
    }
    fn prefix_payload_bytes(&self, layout: &PrefixLayout) -> Result<usize> {
        extent(&[self.num_layers, layout.prefix_rows, self.hidden_size()?, 4])
    }
}
impl Transformer {
    /// Required retained BF16 K/V payload, excluding forward working memory.
    pub fn prefix_cache_bytes(&self, text_rows: usize) -> Result<usize> {
        self.config.prefix_cache_bytes(text_rows)
    }
    /// Shape-only retained-prefix admission for an ordered reference list.
    pub fn references_prefix_cache_bytes(
        &self,
        conditioning_rows: usize,
        references: &[ReferenceShape],
    ) -> Result<usize> {
        self.config.references_prefix_cache_bytes(conditioning_rows, references)
    }
    /// Predict the first velocity through the ordinary full joint path and
    /// retain a complete prefix for later target-only calls. The explicit limit
    /// covers K/V payload; admission occurs before weight acquisition.
    pub async fn prefill<'model>(
        &'model self,
        latents: &Tensor,
        conditioning: &Tensor,
        timestep: f32,
        max_cache_bytes: usize,
    ) -> Result<(Tensor, PrefixCache<'model>)> {
        self.prefill_observed(latents, conditioning, timestep, max_cache_bytes, |_, _| {})
            .await
    }
    /// Observe the full joint pass used to populate the prefix. Both returned
    /// values are published only after execution and all prefix copies finish.
    pub async fn prefill_observed<'model>(
        &'model self,
        latents: &Tensor,
        conditioning: &Tensor,
        timestep: f32,
        max_cache_bytes: usize,
        observe: impl FnMut(&str, &Tensor),
    ) -> Result<(Tensor, PrefixCache<'model>)> {
        self.prefill_with_references_observed(latents, conditioning, &[], timestep, max_cache_bytes, observe)
            .await
    }
    /// Prefill one immutable prefix containing every ordered reference block,
    /// retaining every text and reference row at t=0 for later target-only
    /// calls. An empty list is equivalent to the text-only prefill entry point.
    pub async fn prefill_with_references<'model>(
        &'model self,
        latents: &Tensor,
        conditioning: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
        max_cache_bytes: usize,
    ) -> Result<(Tensor, PrefixCache<'model>)> {
        self.prefill_with_references_observed(latents, conditioning, references, timestep, max_cache_bytes, |_, _| {})
            .await
    }
    /// Observe a full ordered-reference prefill. Publication occurs only after
    /// execution and all independent prefix copies complete successfully.
    pub async fn prefill_with_references_observed<'model>(
        &'model self,
        latents: &Tensor,
        conditioning: &Tensor,
        references: &[ReferenceImage<'_>],
        timestep: f32,
        max_cache_bytes: usize,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<(Tensor, PrefixCache<'model>)> {
        ensure!(
            self.training.is_none(),
            "denoiser weight training requires an uncached velocity call"
        );
        let layout = self.validated_layout(latents, conditioning, references, timestep, false)?;
        let required = self.config.prefix_payload_bytes(&layout)?;
        ensure!(
            required <= max_cache_bytes,
            "Image 2.1 prefix needs {required} bytes, limit is {max_cache_bytes}"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self
            .forward_inner(
                latents,
                PrefixInput::Full {
                    conditioning,
                    references,
                    layout: &layout,
                    retain: true,
                },
                timestep,
                false,
                &mut observe,
            )
            .await;
        execution.finish().await?;
        let (velocity, layers) = result?;
        ensure!(layers.len() == self.config.num_layers, "incomplete Image 2.1 prefix");
        let retained_bytes = layers.iter().try_fold(0usize, |total, layer| {
            ensure!(
                layer.key.dtype() == DType::BF16 && layer.value.dtype() == DType::BF16,
                "Image 2.1 prefix must remain BF16"
            );
            total
                .checked_add(layer.key.storage().num_bytes())
                .and_then(|bytes| bytes.checked_add(layer.value.storage().num_bytes()))
                .context("Image 2.1 prefix byte count overflow")
        })?;
        ensure!(
            retained_bytes == required,
            "Image 2.1 prefix retained unexpected backing"
        );
        Ok((
            velocity,
            PrefixCache {
                transformer: self,
                layers,
                layout,
                geometry: [latents.layout().dim(1), latents.layout().dim(2)],
                retained_bytes,
            },
        ))
    }
}
