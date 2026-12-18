//! Gemma4 image pixels, padded raster patches and soft-token budgeting.
// Adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
// explicit output-byte admission, read-only patch grids and no Python dependency.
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
use clumsy_tensor::operation::{
    creation,
    shape,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

/// Gemma4 processor configuration, nested under `image_processor` in the
/// checkpoint's `processor_config.json`. Defaults match the upstream class.
/// Resize uses canonical CPU-style RGB8 rounding on every device; patches are
/// always F32, including when both rescale and normalization are disabled.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ImageProcessor {
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub max_soft_tokens: usize,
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
            patch_size: 16,
            pooling_kernel_size: 3,
            max_soft_tokens: 280,
            do_resize: true,
            resample: 3,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: false,
            image_mean: [0.0; 3],
            image_std: [1.0; 3],
        }
    }
}
#[derive(Debug)]
pub struct PreparedImages {
    /// F32 `[images, max_soft_tokens * pooling_kernel_size², 3 * patch_size²]`.
    pub pixel_values: Tensor,
    pub(crate) plan: ImagePlan,
}
impl PreparedImages {
    pub fn plan(&self) -> &ImagePlan {
        &self.plan
    }
    pub fn num_soft_tokens_per_image(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.plan.images.iter().map(|image| image.visual_rows)
    }
}
impl ImageProcessor {
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.as_ref().join("processor_config.json"))?)?;
        Self::from_json(
            json.get("image_processor")
                .context("processor_config.json has no image_processor")?
                .clone(),
        )
    }
    /// Accept a standalone image configuration or the nested processor asset.
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        let json = json.get("image_processor").unwrap_or(&json);
        validate_asset(json, &["Gemma4ImageProcessor", "Gemma4ImageProcessorFast"])?;
        let processor: Self = serde_json::from_value(json.clone())?;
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
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.patch_size > 0 && self.pooling_kernel_size > 0,
            "zero Gemma patch/pooling size"
        );
        ensure!(
            [70, 140, 280, 560, 1120].contains(&self.max_soft_tokens),
            "unsupported Gemma soft-token budget"
        );
        crate::image::validate_interpolation(self.do_resize, self.resample)?;
        product(&[self.patch_size, self.pooling_kernel_size])?;
        product(&[
            self.max_soft_tokens,
            self.pooling_kernel_size,
            self.pooling_kernel_size,
            self.patch_size,
            self.patch_size,
            3,
            4,
        ])?;
        self.normalization().validate()
    }
    fn max_patches(&self) -> Result<usize> {
        product(&[self.max_soft_tokens, self.pooling_kernel_size, self.pooling_kernel_size])
    }
    fn resized(&self, [height, width]: [usize; 2]) -> Result<[usize; 2]> {
        if !self.do_resize {
            return Ok([height, width]);
        }
        let target_pixels = product(&[self.max_patches()?, self.patch_size, self.patch_size])?;
        let factor = (target_pixels as f64 / product(&[height, width])? as f64).sqrt();
        let side = product(&[self.pooling_kernel_size, self.patch_size])?;
        let mut h = multiple((factor * height as f64 / side as f64).floor(), side)?;
        let mut w = multiple((factor * width as f64 / side as f64).floor(), side)?;
        ensure!(h > 0 || w > 0, "Gemma image rounds to zero in both dimensions");
        let max_side = product(&[self.max_soft_tokens, side])?;
        if h == 0 {
            h = side;
            w = multiple((width as f64 / height as f64).floor(), side)?.min(max_side);
        } else if w == 0 {
            w = side;
            h = multiple((height as f64 / width as f64).floor(), side)?.min(max_side);
        }
        ensure!(
            product(&[h, w])? <= target_pixels,
            "Gemma resized image exceeds patch budget"
        );
        Ok([h, w])
    }
    /// Plan all image geometry, including real rows separately from padded rows.
    pub fn plan(&self, sizes: &[[usize; 2]]) -> Result<ImagePlan> {
        self.validate()?;
        ensure!(!sizes.is_empty(), "empty image batch");
        let max_patches = self.max_patches()?;
        let images = sizes
            .iter()
            .map(|&size| {
                validate_size(size)?;
                let geometry = geometry(size, self.resized(size)?, self.patch_size, self.pooling_kernel_size)?;
                ensure!(geometry.patch_rows <= max_patches, "Gemma image exceeds patch budget");
                Ok(geometry)
            })
            .collect::<Result<Vec<_>>>()?;
        let width = product(&[3, self.patch_size, self.patch_size])?;
        ImagePlan::new(images, Box::new([sizes.len(), max_patches, width]))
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
        let max_patches = plan.pixel_shape[1];
        for (image, geometry) in images.iter().zip(&plan.images) {
            let [h, w] = geometry.patch_grid;
            let pixels = self
                .normalization()
                .prepare(image, geometry.resized_size, device)
                .await?
                .contiguous()
                .await?;
            let packed = pixels
                .reshape(&[3, h, p, w, p])?
                .permute(&[1, 3, 2, 4, 0])?
                .contiguous()
                .await?
                .reshape(&[geometry.patch_rows, plan.pixel_shape[2]])?;
            let padding = max_patches - geometry.patch_rows;
            let packed = if padding > 0 {
                let zero = creation::full(0f32, &[padding, plan.pixel_shape[2]], device).await?;
                shape::cat(&[&packed, &zero], 0).await?
            } else {
                packed
            };
            patches.push(packed);
        }
        let pixel_values = shape::stack(&patches.iter().collect::<Vec<_>>(), 0).await?;
        Ok(PreparedImages { pixel_values, plan })
    }
}
