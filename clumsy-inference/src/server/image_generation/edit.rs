// Reference geometry adapted from Diffusers pipeline_qwenimage21.py at
// d9586a3dc62cce5091bdb7cff981d725f4a6dfe5.
// Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Modifications: bounded multipart upload, host decoding and explicit limits.
//! Ordered ephemeral uploads. Filenames are never opened or retained.
use super::*;
use anyhow::ensure;
use clumsy_transformer::{
    image::{
        DecodeError,
        DecodeOptions,
    },
    qwen::image2_1::pipeline::{
        MAX_REFERENCE_SIDE,
        ReferencePixels,
    },
};
use image::ImageFormat;

mod resize;
#[cfg(test)]
mod tests;

// Native-resolution RGBA outputs can exceed 16 MiB before PNG encoding. Keep
// edit transport limits separate from chat-image uploads. These cap individual
// allocations, not decoder scratch or short-lived conversion/resize intermediates.
const MAX_ENCODED_BYTES: usize = 32 * 1024 * 1024;
const MAX_DECODED_BYTES: usize = 32 * 1024 * 1024;
const IMAGE_BODY_LIMIT: usize = 128 * 1024 * 1024;
// Before FIFO ownership, parsing can retain both the whole multipart body and
// detached upload vectors. Decoding/resizing happens only after the turn starts.
pub(super) const INGRESS_BYTES: usize = 2 * IMAGE_BODY_LIMIT + 65_536;
const MAX_SOURCE_SIDE: u32 = 8192;
// Together with the whole-body and per-image bounds, this caps total decoding
// work and retained resized inputs before numerical phase admission.
const MAX_REFERENCES: usize = 4;

pub(super) type Upload = multipart::Upload<Option<ImageFormat>>;

const FORM: multipart::Spec = multipart::Spec {
    body_limit: IMAGE_BODY_LIMIT,
    file_limit: MAX_ENCODED_BYTES,
    file_error_param: "body",
    scalar_limit: 32_000,
    files: &["image", "image[]"],
    scalars: &[
        "model",
        "prompt",
        "n",
        "size",
        "response_format",
        "output_format",
        "stream",
        "seed",
        "steps",
    ],
};

pub(super) async fn parse(request: Request<Incoming>) -> Result<(enabled::Generate, Vec<Upload>), ApiError> {
    parse_form(FORM.read(request).await?).await
}

#[cfg(test)]
async fn parse_bytes(bytes: Bytes, boundary: &str) -> Result<(enabled::Generate, Vec<Upload>), ApiError> {
    parse_form(FORM.parse(bytes, boundary)?).await
}

async fn parse_form(form: multipart::Form) -> Result<(enabled::Generate, Vec<Upload>), ApiError> {
    let mut fields = serde_json::Map::new();
    let mut image_field = None;
    let uploads = form
        .uploads(
            |index, name, mime| {
                if image_field.as_deref().is_some_and(|previous| previous != name) {
                    return Err(ApiError::invalid(
                        "image",
                        "use image or image[] consistently for all references, not both",
                    ));
                }
                image_field = Some(name.to_owned());
                if index == MAX_REFERENCES {
                    return Err(ApiError::invalid("image", "upload at most four reference images"));
                }
                Ok(match mime {
                    Some("image/png") => Some(ImageFormat::Png),
                    Some("image/jpeg") => Some(ImageFormat::Jpeg),
                    Some("image/webp") => Some(ImageFormat::WebP),
                    None | Some("application/octet-stream") => None,
                    _ => return Err(ApiError::invalid("image", "image parts must contain PNG, JPEG or WebP")),
                })
            },
            |name, text| {
                let value = match name {
                    "n" | "steps" | "seed" => {
                        let number = text
                            .parse::<u64>()
                            .map_err(|_| ApiError::invalid("body", format!("{name} must be an unsigned integer")))?;
                        Value::from(number)
                    }
                    "stream" => Value::from(
                        text.parse::<bool>()
                            .map_err(|_| ApiError::invalid("body", "stream must be true or false"))?,
                    ),
                    _ => Value::String(text.to_owned()),
                };
                fields.insert(name.to_owned(), value);
                Ok(())
            },
        )
        .await?;
    let request =
        serde_json::from_value(Value::Object(fields)).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    if uploads.is_empty() {
        return Err(ApiError::invalid("image", "at least one uploaded image is required"));
    }
    Ok((request, uploads))
}

pub(super) fn prepare(upload: Upload, target_area: usize, max_pixels: usize) -> Result<ReferencePixels, ApiError> {
    let prepared = (|| {
        let (source, rgba) = decode(&upload)?;
        drop(upload);
        let target = dimensions(source, target_area, max_pixels)?;
        let resized = resize::resize_rgba(&rgba, source, target)?;
        ReferencePixels::new(target, resized)
    })();
    prepared.map_err(|error: anyhow::Error| ApiError::invalid("image", format!("{error:#}")))
}

fn dimensions(source: [usize; 2], target_area: usize, max_pixels: usize) -> Result<[usize; 2]> {
    ensure!(
        source.iter().all(|side| *side > 0 && *side <= MAX_SOURCE_SIDE as usize)
            && target_area > 0
            && target_area <= MAX_REFERENCE_SIDE * MAX_REFERENCE_SIDE,
        "image dimensions exceed the source or output limit"
    );
    let ratio = source[1] as f64 / source[0] as f64;
    let width = (target_area as f64 * ratio).sqrt();
    let height = width / ratio;
    // Python round() uses ties-to-even. Round each side independently, as the
    // pinned pipeline does; never silently change geometry to fit a limit.
    let target = [
        (height / 32.).round_ties_even() as usize * 32,
        (width / 32.).round_ties_even() as usize * 32,
    ];
    ensure!(
        target.iter().all(|side| *side > 0 && *side <= MAX_REFERENCE_SIDE),
        "reference aspect ratio produces sides outside 32–{MAX_REFERENCE_SIDE} at the requested output area"
    );
    ensure!(
        target[0].checked_mul(target[1]).is_some_and(|area| area <= max_pixels),
        "rounded reference dimensions exceed the configured pixel limit; reduce output size or increase max_pixels"
    );
    Ok(target)
}

fn decode(upload: &Upload) -> Result<([usize; 2], Vec<u8>)> {
    let options = DecodeOptions {
        max_encoded_bytes: MAX_ENCODED_BYTES,
        max_decoded_bytes: MAX_DECODED_BYTES,
        max_dimension: MAX_SOURCE_SIDE,
    };
    let rgba = options
        .decode_rgba8(&upload.bytes, upload.declared_format)
        .map_err(|error| match error.downcast_ref::<DecodeError>() {
            Some(DecodeError::UnsupportedFormat) => anyhow::anyhow!("image edits support PNG, JPEG and WebP"),
            Some(DecodeError::FormatMismatch) => anyhow::anyhow!("image bytes do not match the part Content-Type"),
            Some(DecodeError::UnsupportedPrecision) => anyhow::anyhow!("image edits require 8-bit pixels"),
            Some(DecodeError::OutputLimit(_)) => anyhow::anyhow!("RGBA8 image exceeds 32 MiB limit"),
            None => error,
        })?;
    Ok(([rgba.height() as usize, rgba.width() as usize], rgba.into_raw()))
}
