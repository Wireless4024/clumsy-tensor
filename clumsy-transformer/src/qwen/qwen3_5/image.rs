//! Qwen3.5 still-image pixels, merge-block patch packing and temporal repetition.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: checked Rust geometry, shared native RGB8 resize and tensor views;
// still images only, explicit output-byte admission and no Python dependency.
use crate::image::{
    ImagePlan,
    Normalize,
    RgbImage,
    geometry,
    multiple,
    product,
    validate_asset,
    validate_size,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
    Tensor,
};
use clumsy_tensor::operation::shape;
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

/// The HF names describe pixel *areas*, not minimum/maximum side lengths.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PixelBudget {
    pub shortest_edge: usize,
    pub longest_edge: usize,
}

/// Native Qwen2VL processor contract used by Qwen3.5 checkpoints.
///
/// Defaults match the upstream processor class. Use [`Self::load`] to retain
/// checkpoint-specific patch geometry and normalization (Qwen3.5 differs from
/// the generic class). Resize uses canonical CPU-style RGB8 rounding on every
/// device; output patch values are F32 even with both transforms disabled.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ImageProcessor {
    pub size: PixelBudget,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub do_resize: bool,
    pub resample: u32,
    pub do_rescale: bool,
    pub rescale_factor: f64,
    pub do_normalize: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}
impl Default for ImageProcessor {
    fn default() -> Self {
        Self {
            size: PixelBudget {
                shortest_edge: 56 * 56,
                longest_edge: 28 * 28 * 1280,
            },
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            do_resize: true,
            resample: 3,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: true,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954f64, 0.26130258, 0.27577711].map(|value| value as f32),
        }
    }
}

#[derive(Debug)]
pub struct PreparedImages {
    /// `[total_patch_rows, 3 * temporal_patch_size * patch_size²]`.
    pub pixel_values: Tensor,
    pub(crate) plan: ImagePlan,
}
impl PreparedImages {
    pub fn plan(&self) -> &ImagePlan {
        &self.plan
    }
}
impl ImageProcessor {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        Self::from_json(serde_json::from_slice(&std::fs::read(
            directory.as_ref().join("preprocessor_config.json"),
        )?)?)
    }
    pub fn from_json(mut json: serde_json::Value) -> Result<Self> {
        validate_asset(&json, &["Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast"])?;
        // HF constructor gives the legacy aliases precedence over `size`.
        let defaults = Self::default();
        for (alias, key) in [("min_pixels", "shortest_edge"), ("max_pixels", "longest_edge")] {
            if let Some(value) = json.get(alias).filter(|v| !v.is_null()).cloned() {
                let object = json.as_object_mut().context("image processor must be an object")?;
                let size = object.entry("size").or_insert_with(|| serde_json::json!({"shortest_edge": defaults.size.shortest_edge, "longest_edge": defaults.size.longest_edge}));
                size.as_object_mut()
                    .context("Qwen image size must be an object")?
                    .insert(key.to_owned(), value);
            }
        }
        let processor: Self = serde_json::from_value(json)?;
        processor.validate()?;
        Ok(processor)
    }
    fn normalization(&self) -> Normalize {
        Normalize {
            rescale: self.do_rescale,
            scale: self.rescale_factor,
            normalize: self.do_normalize,
            mean: self.image_mean,
            std: self.image_std,
        }
    }
    pub(in crate::qwen) fn validate(&self) -> Result<()> {
        ensure!(
            self.patch_size > 0 && self.temporal_patch_size > 0 && self.merge_size > 0,
            "zero Qwen patch/temporal/merge size"
        );
        crate::image::validate_interpolation(self.do_resize, self.resample)?;
        ensure!(
            self.size.shortest_edge > 0
                && self.size.shortest_edge <= self.size.longest_edge
                && (self.size.longest_edge as u128) <= (1u128 << 53),
            "invalid Qwen pixel-area budget"
        );
        product(&[self.patch_size, self.merge_size])?;
        product(&[3, self.temporal_patch_size, self.patch_size, self.patch_size, 4])?;
        self.normalization().validate()
    }
    fn resized(&self, [height, width]: [usize; 2]) -> Result<[usize; 2]> {
        if !self.do_resize {
            return Ok([height, width]);
        }
        ensure!(
            height.max(width) as f64 / height.min(width) as f64 <= 200.0,
            "Qwen image aspect ratio exceeds 200"
        );
        let factor = product(&[self.patch_size, self.merge_size])?;
        let f = factor as f64;
        let h = height as f64;
        let w = width as f64;
        let mut output = [
            multiple((h / f).round_ties_even(), factor)?,
            multiple((w / f).round_ties_even(), factor)?,
        ];
        let area = product(&output)?;
        if area > self.size.longest_edge {
            let beta = (product(&[height, width])? as f64 / self.size.longest_edge as f64).sqrt();
            output = [
                multiple((h / beta / f).floor().max(1.0), factor)?,
                multiple((w / beta / f).floor().max(1.0), factor)?,
            ];
        } else if area < self.size.shortest_edge {
            let beta = (self.size.shortest_edge as f64 / product(&[height, width])? as f64).sqrt();
            output = [
                multiple((h * beta / f).ceil(), factor)?,
                multiple((w * beta / f).ceil(), factor)?,
            ];
        }
        Ok(output)
    }
    /// Plan a nonempty batch in input order, without allocating any pixel tensors.
    /// Rounded dimensions can slightly exceed a configured area target; admission
    /// uses actual output bytes rather than treating that target as a hard bound.
    pub fn plan(&self, sizes: &[[usize; 2]]) -> Result<ImagePlan> {
        self.validate()?;
        ensure!(!sizes.is_empty(), "empty image batch");
        let images = sizes
            .iter()
            .map(|&size| {
                validate_size(size)?;
                geometry(size, self.resized(size)?, self.patch_size, self.merge_size)
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = images
            .iter()
            .try_fold(0usize, |n, image| n.checked_add(image.patch_rows))
            .context("Qwen patch row overflow")?;
        let width = product(&[3, self.temporal_patch_size, self.patch_size, self.patch_size])?;
        ImagePlan::new(images, Box::new([rows, width]))
    }
    /// Validate the whole batch and its output limit before uploading pixels.
    pub async fn prepare(
        &self,
        images: &[RgbImage],
        device: &Device,
        max_output_bytes: usize,
    ) -> Result<PreparedImages> {
        let plan = self.plan(&images.iter().map(RgbImage::size).collect::<Vec<_>>())?;
        plan.admit(max_output_bytes)?;
        let mut patches = Vec::with_capacity(images.len());
        let p = self.patch_size;
        let m = self.merge_size;
        for (image, geometry) in images.iter().zip(&plan.images) {
            let [h, w] = geometry.patch_grid;
            let pixels = self
                .normalization()
                .prepare(image, geometry.resized_size, device)
                .await?
                .contiguous()
                .await?;
            let packed = pixels
                .reshape(&[3, h / m, m, p, w / m, m, p])?
                .permute(&[1, 4, 2, 5, 0, 3, 6])?
                .contiguous()
                .await?;
            let packed = packed
                .reshape(&[geometry.patch_rows, 3, 1, p, p])?
                .broadcast_as(&[geometry.patch_rows, 3, self.temporal_patch_size, p, p])?
                .contiguous()
                .await?
                .reshape(&[geometry.patch_rows, plan.pixel_shape[1]])?;
            patches.push(packed);
        }
        let pixel_values = shape::cat(&patches.iter().collect::<Vec<_>>(), 0).await?;
        Ok(PreparedImages { pixel_values, plan })
    }
}
