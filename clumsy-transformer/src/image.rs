//! Shared RGB8 ownership and allocation-free image output planning.
//!
//! Family processors keep their own geometry and patch order. Pixels use the
//! CPU-style fixed-point contract of [`clumsy_tensor::operation::spatial::resize_bicubic2d_aa`] on every
//! execution device. This is not torchvision's CUDA U8 conversion path.
// Normalization adapted from Hugging Face Transformers 5.20.1; see THIRD_PARTY_NOTICES.md.
// Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Copyright 2025 The HuggingFace Inc. team. All rights reserved.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: native F32 tensor arithmetic with checked RGB8 ownership and plans.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
};
use clumsy_tensor::operation::spatial;
use serde::{
    Deserialize,
    Serialize,
};
use std::sync::Arc;

mod model;
pub use model::{
    EncodedImage,
    ImageAssets,
    ImageContextLimit,
    ImageInput,
    ImageInputFuture,
    ImageLoadOptions,
    ImagePromptPlan,
    ImageRequestLimits,
};
pub(crate) use model::{
    IMAGE_METADATA_KEY,
    ImageBackend,
    ImageModel,
    ImageTokens,
    expand_placeholders,
};

#[cfg(feature = "image-io")]
mod io;
#[cfg(feature = "image-io")]
pub use io::{
    DecodeError,
    DecodeOptions,
};

/// Immutable, interleaved RGB8 pixels. [`Self::new`] accepts already oriented
/// pixels; the optional `image-io` feature adds encoded-byte and file decoding.
#[derive(Clone, Debug)]
pub struct RgbImage {
    size: [usize; 2],
    pixels: Arc<[u8]>,
}
impl RgbImage {
    /// `size` is `[height, width]`; each pixel stores red, green, then blue.
    pub fn new(size: [usize; 2], pixels: Vec<u8>) -> Result<Self> {
        validate_size(size)?;
        ensure!(
            pixels.len() == product(&[size[0], size[1], 3])?,
            "RGB8 byte count mismatch"
        );
        Ok(Self {
            size,
            pixels: pixels.into(),
        })
    }
    pub fn size(&self) -> [usize; 2] {
        self.size
    }
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

/// Geometry for one image, before padding and in input-list order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageGeometry {
    pub source_size: [usize; 2],
    pub resized_size: [usize; 2],
    pub patch_grid: [usize; 2],
    pub patch_rows: usize,
    pub visual_rows: usize,
}

/// Dense processor output sizes, available before allocating pixel tensors.
///
/// [`Self::output_bytes`] counts the F32 patch pixels on the chosen device.
/// It excludes resize/normalization intermediates, host metadata, vision
/// activations, weights and KV caches; it is not a peak-memory or GPU admission
/// estimate. `prepare` checks the caller's output-byte limit against this plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub(crate) images: Box<[ImageGeometry]>,
    pub(crate) pixel_shape: Box<[usize]>,
    pub(crate) output_bytes: usize,
}
impl ImagePlan {
    pub(crate) fn new(images: Vec<ImageGeometry>, pixel_shape: Box<[usize]>) -> Result<Self> {
        let output_bytes = product(&[product(&pixel_shape)?, 4])?;
        Ok(Self {
            images: images.into_boxed_slice(),
            pixel_shape,
            output_bytes,
        })
    }
    pub fn images(&self) -> &[ImageGeometry] {
        &self.images
    }
    pub fn pixel_shape(&self) -> &[usize] {
        &self.pixel_shape
    }
    pub fn output_bytes(&self) -> usize {
        self.output_bytes
    }
    pub(crate) fn admit(&self, limit: usize) -> Result<()> {
        ensure!(
            self.output_bytes <= limit,
            "image outputs need {} bytes, limit is {limit}",
            self.output_bytes
        );
        Ok(())
    }
}

pub(crate) fn product(values: &[usize]) -> Result<usize> {
    let value = values
        .iter()
        .try_fold(1usize, |n, &v| n.checked_mul(v))
        .context("image size overflow")?;
    ensure!(value <= isize::MAX as usize, "image allocation is too large");
    Ok(value)
}
pub(crate) fn validate_size(size: [usize; 2]) -> Result<()> {
    ensure!(
        size.iter().all(|&v| v > 0 && (v as u128) <= (1u128 << 53)),
        "image dimensions must be positive and exactly representable in F64"
    );
    product(&[size[0], size[1], 3])?;
    Ok(())
}
pub(crate) fn multiple(count: f64, factor: usize) -> Result<usize> {
    ensure!(
        count.is_finite() && count >= 0.0 && count <= (1u64 << 53) as f64,
        "resized dimension overflow"
    );
    product(&[count as usize, factor])
}
pub(crate) fn geometry(
    source_size: [usize; 2],
    resized_size: [usize; 2],
    patch: usize,
    merge: usize,
) -> Result<ImageGeometry> {
    validate_size(resized_size)?;
    let factor = product(&[patch, merge])?;
    ensure!(
        factor > 0 && resized_size.iter().all(|d| d % factor == 0),
        "image sides must be divisible by patch size times spatial merge/pooling"
    );
    let patch_grid = [resized_size[0] / patch, resized_size[1] / patch];
    let patch_rows = product(&patch_grid)?;
    let visual_rows = patch_rows / product(&[merge, merge])?;
    Ok(ImageGeometry {
        source_size,
        resized_size,
        patch_grid,
        patch_rows,
        visual_rows,
    })
}

pub(crate) fn validate_asset(json: &serde_json::Value, processor_types: &[&str]) -> Result<()> {
    ensure!(json.is_object(), "image processor configuration must be an object");
    if let Some(value) = json.get("image_processor_type").filter(|v| !v.is_null()) {
        ensure!(
            value.as_str().is_some_and(|name| processor_types.contains(&name)),
            "unsupported image processor type: {value}"
        );
    }
    if let Some(value) = json.get("backend").filter(|v| !v.is_null()) {
        ensure!(
            value.as_str() == Some("torchvision"),
            "unsupported image processor backend: {value}"
        );
    }
    for flag in ["do_center_crop", "do_pad", "do_thumbnail", "do_align_long_axis"] {
        if let Some(value) = json.get(flag).filter(|v| !v.is_null()) {
            ensure!(
                value.as_bool() == Some(false),
                "unsupported image processor option {flag}"
            );
        }
    }
    Ok(())
}

/// RGB8 resize and channel arithmetic shared by the still-image processors.
/// `CLIP_DEFAULTS` selects only the defaults for missing checkpoint fields;
/// the effective transform always comes from the public fields below.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default = "Transform::<CLIP_DEFAULTS>::default")]
pub struct Transform<const CLIP_DEFAULTS: bool> {
    pub do_resize: bool,
    pub resample: u32,
    pub do_rescale: bool,
    pub rescale_factor: f64,
    pub do_normalize: bool,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}
impl<const CLIP_DEFAULTS: bool> Default for Transform<CLIP_DEFAULTS> {
    fn default() -> Self {
        let (image_mean, image_std) = if CLIP_DEFAULTS {
            (
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954f64, 0.26130258, 0.27577711].map(|value| value as f32),
            )
        } else {
            ([0.; 3], [1.; 3])
        };
        Self {
            do_resize: true,
            resample: 3,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: CLIP_DEFAULTS,
            image_mean,
            image_std,
        }
    }
}
impl<const CLIP_DEFAULTS: bool> Transform<CLIP_DEFAULTS> {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            !self.do_resize || self.resample == 3,
            "image resize supports bicubic resample=3"
        );
        let scale = self.rescale_factor as f32;
        ensure!(
            !self.do_rescale || (scale.is_finite() && scale > 0.0),
            "invalid image rescale factor"
        );
        if self.do_normalize {
            let (mean, std) = self.coefficients();
            ensure!(
                mean.iter().all(|v| v.is_finite()) && std.iter().all(|v| v.is_finite() && *v > 0.0),
                "invalid image normalization coefficients"
            );
        }
        Ok(())
    }
    fn coefficients(&self) -> ([f32; 3], [f32; 3]) {
        let factor = if self.do_rescale {
            (1.0 / self.rescale_factor) as f32
        } else {
            1.0
        };
        (self.image_mean.map(|v| v * factor), self.image_std.map(|v| v * factor))
    }
    pub(crate) async fn prepare(&self, image: &RgbImage, size: [usize; 2], device: &Device) -> Result<Tensor> {
        let [h, w] = image.size;
        let pixels = Tensor::from_slice_on(image.pixels(), &[h, w, 3], device)
            .await?
            .permute(&[2, 0, 1])?
            .unsqueeze(0)?;
        let pixels = if image.size == size {
            pixels
        } else {
            spatial::resize_bicubic2d_aa(&pixels, size).await?
        };
        let pixels = pixels.to_dtype(DType::F32).await?;
        let pixels = if self.do_normalize {
            // The backend scales F32 mean/std by a Python-F64 reciprocal cast to
            // F32, then subtracts/divides. Rescale-then-normalize rounds differently.
            let (mean, std) = self.coefficients();
            let mean = Tensor::from_slice_on(&mean, &[1, 3, 1, 1], device)
                .await?
                .broadcast_as(&pixels.shape())?;
            let std = Tensor::from_slice_on(&std, &[1, 3, 1, 1], device)
                .await?
                .broadcast_as(&pixels.shape())?;
            pixels.sub(&mean).await?.div(&std).await?
        } else if self.do_rescale {
            pixels.mul_scalar(self.rescale_factor as f32).await?
        } else {
            pixels
        };
        pixels.contiguous().await
    }
}
