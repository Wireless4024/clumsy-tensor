//! Pillow 13 RGBA8 LANCZOS resizing for the editing reference image.
// Adapted from Pillow 13.0.0, commit 293218ad059d994baf1777d882911bed6a49704a:
// src/libImaging/{Resample.c,Convert.c,ImagingUtils.h} and src/PIL/Image.py.
// Changes: bounded Rust slices, fallible allocation, RGBA8/full-image scope,
// and shared axis traversal. Coefficients, alpha rounding and pass order retain
// the donor's arithmetic; no reducing_gap or cropped source box is applied.
//
// Copyright (c) 1997-2011 by Secret Labs AB
// Copyright (c) 1995-2011 by Fredrik Lundh and contributors
// Copyright (c) 2010 by Jeffrey 'Alex' Clark and contributors
// Convert.c additionally retains:
// Copyright (c) 1997-2005 by Secret Labs AB.
// Copyright (c) 1995-1997 by Fredrik Lundh.
//
// MIT-CMU License:
// By obtaining, using, and/or copying this software and/or its associated
// documentation, you agree that you have read, understood, and will comply
// with the following terms and conditions:
// Permission to use, copy, modify and distribute this software and its
// documentation for any purpose and without fee is hereby granted,
// provided that the above copyright notice appears in all copies, and that
// both that copyright notice and this permission notice appear in supporting
// documentation, and that the name of Secret Labs AB or the author not be
// used in advertising or publicity pertaining to distribution of the software
// without specific, written prior permission.
// SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
// SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
// IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
// INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
// LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
// OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
// PERFORMANCE OF THIS SOFTWARE.
use anyhow::{
    Context,
    Result,
    ensure,
};

const PRECISION_BITS: u32 = 22;
const COEFFICIENT_SCALE: f64 = (1u32 << PRECISION_BITS) as f64;

struct Filter {
    start: usize,
    coefficients: Vec<i32>,
}

fn rgba_bytes([height, width]: [usize; 2]) -> Result<usize> {
    ensure!(
        [height, width]
            .iter()
            .all(|&side| side > 0 && side <= i32::MAX as usize),
        "RGBA resize dimensions must be positive and fit Pillow's signed dimension range"
    );
    height
        .checked_mul(width)
        .and_then(|area| area.checked_mul(4))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .context("RGBA resize byte extent overflow")
}

fn copy_pixels(input: &[u8]) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(input.len())
        .context("allocating RGBA resize input")?;
    output.extend_from_slice(input);
    Ok(output)
}

fn sinc(value: f64) -> f64 {
    if value == 0. {
        1.
    } else {
        let angle = value * std::f64::consts::PI;
        angle.sin() / angle
    }
}

fn lanczos(value: f64) -> f64 {
    if (-3. ..3.).contains(&value) {
        sinc(value) * sinc(value / 3.)
    } else {
        0.
    }
}

fn filters(input: usize, output: usize) -> Result<Vec<Filter>> {
    // Pillow passes the full-image source box through float32 before its
    // float64 filter construction. Preserve that boundary as well as the
    // half-pixel center and C truncation of the support endpoints.
    let scale = f64::from(input as f32) / output as f64;
    let filter_scale = scale.max(1.);
    let inverse_scale = 1. / filter_scale;
    let support = 3. * filter_scale;
    let mut filters = Vec::new();
    filters
        .try_reserve_exact(output)
        .context("allocating RGBA resize filters")?;
    for index in 0..output {
        let center = (index as f64 + 0.5) * scale;
        let start = ((center - support + 0.5) as i64).max(0) as usize;
        let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
        ensure!(start < end && end <= input, "RGBA resize filter has no source support");
        let count = end - start;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(count)
            .context("allocating RGBA resize weights")?;
        let mut total = 0.;
        for source in start..end {
            let weight = lanczos((source as f64 - center + 0.5) * inverse_scale);
            weights.push(weight);
            total += weight;
        }
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(count)
            .context("allocating RGBA integer filters")?;
        for weight in weights {
            let normalized = if total != 0. { weight / total } else { weight };
            let rounded = normalized * COEFFICIENT_SCALE + if normalized < 0. { -0.5 } else { 0.5 };
            coefficients.push(rounded as i32);
        }
        filters.push(Filter { start, coefficients });
    }
    Ok(filters)
}

fn resample_axis(input: &[u8], source: [usize; 2], side: usize, axis: usize) -> Result<Vec<u8>> {
    let mut target = source;
    target[axis] = side;
    let coefficients = filters(source[axis], side)?;
    let mut output = Vec::new();
    let bytes = rgba_bytes(target)?;
    output
        .try_reserve_exact(bytes)
        .context("allocating RGBA resize output")?;
    output.resize(bytes, 0);
    let stride = if axis == 0 { source[1] * 4 } else { 4 };
    for y in 0..target[0] {
        for x in 0..target[1] {
            let filter = &coefficients[if axis == 0 { y } else { x }];
            let source_pixel = if axis == 0 {
                filter.start * source[1] + x
            } else {
                y * source[1] + filter.start
            };
            let start = source_pixel * 4;
            let mut sums = [1i64 << (PRECISION_BITS - 1); 4];
            for (offset, &coefficient) in filter.coefficients.iter().enumerate() {
                let pixel = start + offset * stride;
                for channel in 0..4 {
                    sums[channel] += i64::from(input[pixel + channel]) * i64::from(coefficient);
                }
            }
            let pixel = (y * target[1] + x) * 4;
            for channel in 0..4 {
                // Both axes round and clip to uint8 before the next pass.
                output[pixel + channel] = (sums[channel] >> PRECISION_BITS).clamp(0, 255) as u8;
            }
        }
    }
    Ok(output)
}

/// Resize interleaved RGBA8 pixels with Pillow 13's default full-image LANCZOS
/// path. Dimensions are `[height, width]`; unchanged geometry preserves every
/// input byte, including RGB underneath zero alpha.
pub(super) fn resize_rgba(input: &[u8], source: [usize; 2], target: [usize; 2]) -> Result<Vec<u8>> {
    ensure!(
        input.len() == rgba_bytes(source)?,
        "RGBA resize input length does not match its geometry"
    );
    rgba_bytes(target)?;
    let mut pixels = copy_pixels(input)?;
    if source == target {
        return Ok(pixels);
    }
    for pixel in pixels.as_chunks_mut::<4>().0 {
        let alpha = u32::from(pixel[3]);
        for channel in &mut pixel[..3] {
            let value = u32::from(*channel) * alpha + 128;
            *channel = ((value + (value >> 8)) >> 8) as u8;
        }
    }
    // Pillow 13 prefers vertical first when that shrink is more than twice the
    // horizontal shrink. Intermediate uint8 clipping makes this observable.
    let height_delta = source[0] as i64 - target[0] as i64;
    let width_delta = source[1] as i64 - target[1] as i64;
    let order = if height_delta > 0 && height_delta > 2 * width_delta {
        [0, 1]
    } else {
        [1, 0]
    };
    let mut geometry = source;
    for axis in order {
        if geometry[axis] != target[axis] {
            pixels = resample_axis(&pixels, geometry, target[axis], axis)?;
            geometry[axis] = target[axis];
        }
    }
    for pixel in pixels.as_chunks_mut::<4>().0 {
        let alpha = u32::from(pixel[3]);
        if alpha != 0 && alpha != 255 {
            for channel in &mut pixel[..3] {
                *channel = (255 * u32::from(*channel) / alpha).min(255) as u8;
            }
        }
    }
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Fixture {
        recipe: usize,
        pillow: String,
        revision: String,
        cases: Vec<Case>,
    }
    #[derive(Deserialize)]
    struct Case {
        name: String,
        source: [usize; 2],
        target: [usize; 2],
        input: Vec<u8>,
        expected: Vec<u8>,
    }

    #[test]
    fn pillow13_rgba_goldens() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pillow13_rgba_resize.json");
        let fixture: Fixture = serde_json::from_slice(
            &std::fs::read(path)
                .context("generate Pillow 13 goldens with tests/fixture_generators/pillow13_rgba_resize.py")?,
        )?;
        assert_eq!(fixture.recipe, 1);
        assert_eq!(fixture.pillow, "13.0.0");
        assert_eq!(fixture.revision, "293218ad059d994baf1777d882911bed6a49704a");
        assert_eq!(fixture.cases.len(), 12);
        for case in fixture.cases {
            let output = resize_rgba(&case.input, case.source, case.target)?;
            assert_eq!(output.len(), case.expected.len(), "{}", case.name);
            if let Some(index) = output
                .iter()
                .zip(&case.expected)
                .position(|(actual, expected)| actual != expected)
            {
                anyhow::bail!(
                    "{}: pixel [{},{}] channel {}: {} != Pillow {}",
                    case.name,
                    index / 4 / case.target[1],
                    index / 4 % case.target[1],
                    index % 4,
                    output[index],
                    case.expected[index]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn no_op_preserves_transparent_and_low_alpha_rgb() -> Result<()> {
        let pixels = [19, 87, 213, 0, 13, 127, 249, 1, 78, 199, 3, 128];
        assert_eq!(resize_rgba(&pixels, [1, 3], [1, 3])?, pixels);
        Ok(())
    }

    #[test]
    fn invalid_pixel_extents_are_rejected() {
        assert!(resize_rgba(&[0; 3], [1, 1], [2, 2]).is_err());
        assert!(resize_rgba(&[], [0, 1], [2, 2]).is_err());
        assert!(resize_rgba(&[0; 4], [1, 1], [0, 2]).is_err());
        assert!(resize_rgba(&[0; 4], [1, 1], [usize::MAX, 1]).is_err());
        assert!(resize_rgba(&[0; 4], [usize::MAX, usize::MAX], [1, 1]).is_err());
    }
}
