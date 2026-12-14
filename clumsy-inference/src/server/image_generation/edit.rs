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
use anyhow::{
    Context,
    ensure,
};
use clumsy_transformer::qwen::image2_1::pipeline::{
    MAX_REFERENCE_SIDE,
    ReferencePixels,
};
use image::{
    ColorType,
    DynamicImage,
    ImageDecoder,
    ImageFormat,
    ImageReader,
    Limits,
    metadata::Orientation,
};
use multer::{
    Constraints,
    Multipart,
    SizeLimit,
};
use std::io::Cursor;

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

pub(super) struct Upload {
    bytes: Vec<u8>,
    declared_format: Option<ImageFormat>,
}

pub(super) async fn parse(request: Request<Incoming>) -> Result<(enabled::Generate, Vec<Upload>), ApiError> {
    let content_type = request
        .headers()
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| ApiError::invalid("body", "multipart Content-Type is required"))?;
    let boundary =
        multer::parse_boundary(content_type).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let bytes = body_limit(request, IMAGE_BODY_LIMIT).await?;
    parse_bytes(bytes, &boundary).await
}

async fn parse_bytes(bytes: Bytes, boundary: &str) -> Result<(enabled::Generate, Vec<Upload>), ApiError> {
    if bytes.len() > IMAGE_BODY_LIMIT {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_body",
            "image edit body exceeds 128 MiB",
        ));
    }
    let stream = futures_util::stream::once(async move { Ok::<_, std::convert::Infallible>(bytes) });
    let constraints = Constraints::new()
        .allowed_fields(vec![
            "image",
            "image[]",
            "model",
            "prompt",
            "n",
            "size",
            "response_format",
            "output_format",
            "stream",
            "seed",
            "steps",
        ])
        .size_limit(
            SizeLimit::new()
                .whole_stream(IMAGE_BODY_LIMIT as u64)
                .per_field(32_000)
                .for_field("image", MAX_ENCODED_BYTES as u64)
                .for_field("image[]", MAX_ENCODED_BYTES as u64),
        );
    let mut multipart = Multipart::with_constraints(stream, boundary, constraints);
    let mut fields = serde_json::Map::new();
    let mut uploads = Vec::new();
    let mut image_field = None;
    while let Some(field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field
            .name()
            .ok_or_else(|| ApiError::invalid("body", "every multipart field needs a name"))?
            .to_owned();
        if matches!(name.as_str(), "image" | "image[]") {
            if image_field.as_ref().is_some_and(|previous| previous != &name) {
                return Err(ApiError::invalid(
                    "image",
                    "use image or image[] consistently for all references, not both",
                ));
            }
            image_field = Some(name);
            if uploads.len() == MAX_REFERENCES {
                return Err(ApiError::invalid("image", "upload at most four reference images"));
            }
            let declared_format = match field.content_type().map(|mime| mime.essence_str()) {
                Some("image/png") => Some(ImageFormat::Png),
                Some("image/jpeg") => Some(ImageFormat::Jpeg),
                Some("image/webp") => Some(ImageFormat::WebP),
                None | Some("application/octet-stream") => None,
                _ => return Err(ApiError::invalid("image", "image parts must contain PNG, JPEG or WebP")),
            };
            let bytes = field.bytes().await.map_err(multipart_error)?;
            if bytes.is_empty() || bytes.len() > MAX_ENCODED_BYTES {
                return Err(ApiError::invalid(
                    "image",
                    "encoded image must contain 1–33554432 bytes",
                ));
            }
            // Detach from Multer's bounded whole-body backing before queuing.
            uploads.push(Upload {
                bytes: bytes.to_vec(),
                declared_format,
            });
        } else {
            if field.file_name().is_some() || fields.contains_key(&name) {
                return Err(ApiError::invalid("body", format!("{name} must be one scalar field")));
            }
            let bytes = field.bytes().await.map_err(multipart_error)?;
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| ApiError::invalid("body", format!("{name} must be valid UTF-8")))?;
            let value = match name.as_str() {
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
            fields.insert(name, value);
        }
    }
    let request =
        serde_json::from_value(Value::Object(fields)).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    if uploads.is_empty() {
        return Err(ApiError::invalid("image", "at least one uploaded image is required"));
    }
    Ok((request, uploads))
}

fn multipart_error(error: multer::Error) -> ApiError {
    ApiError::invalid("body", error.to_string())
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
    ensure!(
        upload.bytes.len() <= MAX_ENCODED_BYTES,
        "encoded image exceeds byte limit"
    );
    let format = image::guess_format(&upload.bytes).context("unrecognized image format")?;
    ensure!(
        matches!(format, ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP),
        "image edits support PNG, JPEG and WebP"
    );
    ensure!(
        upload.declared_format.is_none_or(|declared| declared == format),
        "image bytes do not match the part Content-Type"
    );
    let (bytes, webp_orientation) = if format == ImageFormat::WebP {
        let (bytes, orientation) = webp_input(&upload.bytes)?;
        (bytes, Some(orientation))
    } else {
        (upload.bytes.as_slice(), None)
    };
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_SIDE);
    limits.max_image_height = Some(MAX_SOURCE_SIDE);
    limits.max_alloc = Some(MAX_DECODED_BYTES as u64);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().context("invalid image header")?;
    let (width, height) = decoder.dimensions();
    ensure!(
        width > 0 && height > 0 && width <= MAX_SOURCE_SIDE && height <= MAX_SOURCE_SIDE,
        "image dimensions exceed limit"
    );
    ensure!(
        matches!(
            decoder.color_type(),
            ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8
        ),
        "image edits require 8-bit pixels"
    );
    ensure!(
        decoder.total_bytes() <= MAX_DECODED_BYTES as u64,
        "decoded image exceeds byte limit"
    );
    ensure!(
        (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .is_some_and(|bytes| bytes <= MAX_DECODED_BYTES),
        "RGBA8 image exceeds 32 MiB limit"
    );
    let orientation = match webp_orientation {
        Some(orientation) => orientation,
        None => decoder.orientation().context("invalid image orientation metadata")?,
    };
    let mut decoded = DynamicImage::from_decoder(decoder).context("image decoding failed")?;
    decoded.apply_orientation(orientation);
    let rgba = decoded.into_rgba8();
    Ok(([rgba.height() as usize, rgba.width() as usize], rgba.into_raw()))
}

// Keep the existing image/io.rs WebP boundary: image-webp 0.2.4 can record
// unchecked metadata ranges, including mistaken ANMF payload headers. Read
// only checked, borrowed top-level EXIF instead of its allocating metadata API.
fn webp_input(bytes: &[u8]) -> Result<(&[u8], Orientation)> {
    ensure!(bytes.len() >= 12, "truncated WebP RIFF header");
    let size = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let end = size.checked_add(8).context("WebP RIFF extent overflow")?;
    ensure!(end >= 12 && end <= bytes.len(), "invalid WebP RIFF extent");
    let mut offset = 12usize;
    let mut exif = None;
    while offset < end {
        let payload = offset.checked_add(8).context("WebP chunk header overflow")?;
        ensure!(payload <= end, "truncated WebP chunk header");
        let kind = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..payload].try_into()?) as usize;
        let payload_end = payload.checked_add(size).context("WebP chunk extent overflow")?;
        offset = payload_end
            .checked_add(size & 1)
            .context("WebP chunk padding overflow")?;
        ensure!(offset <= end, "WebP chunk exceeds RIFF extent");
        if exif.is_none() && kind == b"EXIF" {
            exif = Some(&bytes[payload..payload_end]);
        }
    }
    let orientation = exif
        .and_then(Orientation::from_exif_chunk)
        .unwrap_or(Orientation::NoTransforms);
    Ok((&bytes[..end], orientation))
}
