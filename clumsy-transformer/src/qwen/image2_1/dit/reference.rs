//! Latent grids and ordered-reference layout shared by admission, attention and RoPE.
// Layout adapted from Hugging Face Diffusers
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
// Changes: checked ordered-reference host metadata and existing SDPA segments.
use super::{
    Config,
    Result,
    Tensor,
};
use anyhow::{
    Context,
    ensure,
};
use std::ops::Range;

impl Config {
    /// The DiT rotary table bounds both target and reference grids. The shift
    /// schedule counts the raster rows, not the downsampled image-pad slots.
    pub(in crate::qwen::image2_1) fn latent_rows([height, width]: [usize; 2]) -> Option<usize> {
        [height, width]
            .into_iter()
            .all(|n| n > 0 && n <= 2048 && n.is_multiple_of(2))
            .then(|| height * width)
    }
}

/// One normalized BF16 reference latent grid and its image-pad slots in the
/// unpadded, system-trimmed VLM conditioning. The contiguous slot range contains
/// one slot per four latent rows; the DiT replaces those slots with raster-order
/// reference latents. Other conditioning rows retain their original order.
#[derive(Clone)]
pub struct ReferenceImage<'a> {
    pub latents: &'a Tensor,
    pub slots: Range<usize>,
}

#[derive(Clone)]
pub(super) struct Segment {
    pub start: usize,
    pub end: usize,
    pub text: bool,
}

/// Shape-only reference metadata for admission before loading weights or pixels.
/// Slots address unexpanded, system-trimmed conditioning; geometry is latent H/W.
#[derive(Clone, Debug)]
pub struct ReferenceShape {
    pub slots: Range<usize>,
    pub geometry: [usize; 2],
}

pub(super) struct ReferenceLayout {
    pub slots: Range<usize>,
    pub geometry: [usize; 2],
    pub rows: Range<usize>,
    pub frame: usize,
}

pub(super) struct PrefixLayout {
    pub conditioning_rows: usize,
    pub text_rows: usize,
    pub prefix_rows: usize,
    pub target_frame: usize,
    pub references: Vec<ReferenceLayout>,
}
impl PrefixLayout {
    pub fn text(rows: usize) -> Result<Self> {
        Self::references(rows, &[])
    }
    pub fn references(conditioning_rows: usize, references: &[ReferenceShape]) -> Result<Self> {
        let mut layouts = Vec::with_capacity(references.len());
        let (mut previous_slot, mut image_slots, mut prefix_rows, mut position) = (0usize, 0usize, 0usize, 0usize);
        for reference in references {
            let ReferenceShape { slots, geometry } = reference;
            ensure!(
                previous_slot <= slots.start && slots.start < slots.end && slots.end <= conditioning_rows,
                "Image 2.1 reference slots must be ordered nonempty disjoint ranges inside conditioning"
            );
            let reference_rows = Config::latent_rows(*geometry)
                .context("Image 2.1 reference sides must be positive even values at most 2048")?;
            ensure!(
                slots.len() == reference_rows / 4,
                "Image 2.1 requires one reference slot per four latent rows"
            );
            let text = slots.start - previous_slot;
            let start = prefix_rows.checked_add(text).context("Image 2.1 prefix overflow")?;
            prefix_rows = start.checked_add(reference_rows).context("Image 2.1 prefix overflow")?;
            position = position
                .checked_add(text)
                .context("Image 2.1 rotary position overflow")?;
            layouts.push(ReferenceLayout {
                slots: slots.clone(),
                geometry: *geometry,
                rows: start..prefix_rows,
                frame: position,
            });
            position = position
                .checked_add(geometry[0].max(geometry[1]))
                .context("Image 2.1 rotary position overflow")?;
            image_slots = image_slots
                .checked_add(slots.len())
                .context("Image 2.1 slot count overflow")?;
            previous_slot = slots.end;
        }
        let text_rows = conditioning_rows - image_slots;
        ensure!(
            (1..8192).contains(&text_rows),
            "Image 2.1 non-image text must have 1..8192 rows"
        );
        let suffix = conditioning_rows - previous_slot;
        let target_frame = position
            .checked_add(suffix)
            .context("Image 2.1 rotary position overflow")?;
        ensure!(
            target_frame < 8192,
            "Image 2.1 references advance the target frame beyond 8191"
        );
        let prefix_rows = prefix_rows.checked_add(suffix).context("Image 2.1 prefix overflow")?;
        ensure!(u32::try_from(prefix_rows).is_ok(), "Image 2.1 prefix exceeds u32");
        Ok(Self {
            conditioning_rows,
            text_rows,
            prefix_rows,
            target_frame,
            references: layouts,
        })
    }
    pub fn segments(&self) -> Vec<Segment> {
        let mut segments = Vec::with_capacity(self.references.len() * 2 + 1);
        let mut cursor = 0;
        for reference in &self.references {
            if cursor < reference.rows.start {
                segments.push(Segment {
                    start: cursor,
                    end: reference.rows.start,
                    text: true,
                });
            }
            // Adjacent references remain distinct bidirectional blocks.
            segments.push(Segment {
                start: reference.rows.start,
                end: reference.rows.end,
                text: false,
            });
            cursor = reference.rows.end;
        }
        if cursor < self.prefix_rows {
            segments.push(Segment {
                start: cursor,
                end: self.prefix_rows,
                text: true,
            });
        }
        segments
    }
    pub fn coordinates(&self, index: usize) -> [f32; 3] {
        let (mut cursor, mut position) = (0, 0);
        for reference in &self.references {
            if index < reference.rows.start {
                return [(position + (index - cursor)) as f32; 3];
            }
            let [height, width] = reference.geometry;
            if index < reference.rows.end {
                let row = index - reference.rows.start;
                return [
                    reference.frame as f32,
                    (row / width) as f32 - (height / 2) as f32,
                    (row % width) as f32 - (width / 2) as f32,
                ];
            }
            cursor = reference.rows.end;
            position = reference.frame + height.max(width);
        }
        [(position + (index - cursor)) as f32; 3]
    }
}
