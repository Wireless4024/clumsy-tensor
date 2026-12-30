use anyhow::ensure;
use clumsy_nn::{
    Device,
    Result,
    Tensor,
};

/// Reference side envelope; the checkpoint's visual processor and explicit
/// pixel/token/cache budgets can impose tighter limits on a prepared reference.
pub const MAX_REFERENCE_SIDE: usize = 4096;

/// One already sized reference image in interleaved RGBA8 order.
///
/// Sides are positive multiples of 32, at most [`MAX_REFERENCE_SIDE`]. The pipeline does not
/// resample these pixels: the visual encoder and VAE receive the same geometry.
/// Alpha is retained for the VAE and composited over white for visual features.
#[derive(Clone, Debug)]
pub struct ReferencePixels {
    size: [usize; 2],
    rgba: std::sync::Arc<[u8]>,
}
impl ReferencePixels {
    pub fn new(size: [usize; 2], rgba: Vec<u8>) -> Result<Self> {
        ensure!(
            size.iter()
                .all(|&side| side > 0 && side <= MAX_REFERENCE_SIDE && side.is_multiple_of(32)),
            "Image 2.1 reference sides must be positive multiples of 32, at most {MAX_REFERENCE_SIDE}"
        );
        ensure!(
            rgba.len() == super::bytes(&[size[0], size[1], 4])? as usize,
            "Image 2.1 reference RGBA8 byte count mismatch"
        );
        Ok(Self {
            size,
            rgba: rgba.into(),
        })
    }
    /// Height, then width, in pixels.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
    pub(super) fn rgb(&self) -> Result<crate::image::RgbImage> {
        let mut pixels = Vec::with_capacity(self.rgba.len() / 4 * 3);
        for pixel in self.rgba.as_chunks::<4>().0 {
            let alpha = u32::from(pixel[3]);
            for &channel in &pixel[..3] {
                pixels.push(((u32::from(channel) * alpha + 255 * (255 - alpha) + 127) / 255) as u8);
            }
        }
        crate::image::RgbImage::new(self.size, pixels)
    }
    pub(super) async fn tensor(&self, device: &Device) -> Result<Tensor> {
        let area = self.size[0] * self.size[1];
        let mut values = vec![0.0f32; area * 4];
        for (i, pixel) in self.rgba.as_chunks::<4>().0.iter().enumerate() {
            for channel in 0..4 {
                values[channel * area + i] = f32::from(pixel[channel]) / 255.0;
            }
        }
        Tensor::from_slice_on(&values, &[4, self.size[0], self.size[1]], device).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_preflight_classifies_failures_and_preserves_ordered_visual_rows() -> Result<()> {
        use super::super::{
            PrepareError,
            PromptProcessor,
            vision,
        };
        use crate::chat::ChatTokenizer;
        use serde_json::json;

        // A word-level tokenizer is enough to exercise the real template and
        // special-token expansion without a model or a downloaded vocabulary.
        let media = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"];
        let added = media
            .iter()
            .enumerate()
            .map(|(i, token)| {
                json!({
                    "id": i+1, "content": token, "single_word": false, "special": true,
                    "normalized": false, "lstrip": false, "rstrip": false
                })
            })
            .collect::<Vec<_>>();
        let assets = serde_json::from_value(json!({
            "format_version": 1,
            "chat_template": "<|im_start|>system\n{{ messages[0].content[0].text }}<|im_end|>\n",
            "tokenizer_json": json!({
                "version": "1.0", "added_tokens": added, "pre_tokenizer": {"type":"WhitespaceSplit"},
                "model": {"type":"WordLevel", "vocab":{"[UNK]":0}, "unk_token":"[UNK]"}
            }).to_string()
        }))?;
        let processor = PromptProcessor::from_tokenizer(ChatTokenizer::from_assets(&assets)?)?;
        let vision = vision::ImageProcessor {
            patch_size: 16,
            ..Default::default()
        };
        let reference = |h, w| ReferencePixels::new([h, w], vec![0; h * w * 4]);
        let inputs = [reference(64, 64)?, reference(64, 96)?];
        let plan = processor.prepare_prompt("edit", &inputs, 256, Some(&vision))?;
        let spans = plan.prompt.image_ranges();
        assert_eq!(spans.iter().map(|span| span.len()).collect::<Vec<_>>(), [4, 6]);
        assert!(spans[0].end < spans[1].start);
        assert!(processor.prepare_prompt("draw", &[], 256, None)?.images.is_none());
        assert!(matches!(
            processor.prepare_prompt("edit", &inputs, 256, None),
            Err(PrepareError::Configuration(_))
        ));
        assert!(matches!(
            processor.prepare_prompt("edit", &[reference(32, 32)?], 256, Some(&vision)),
            Err(PrepareError::Image(_))
        ));
        assert!(matches!(
            processor.prepare_prompt("edit", &inputs, plan.prompt.tokens().len() - 1, Some(&vision)),
            Err(PrepareError::Prompt(_))
        ));
        Ok(())
    }

    #[test]
    fn reference_geometry_and_alpha_are_explicit() -> Result<()> {
        assert!(ReferencePixels::new([0, 32], vec![]).is_err());
        assert!(ReferencePixels::new([33, 32], vec![0; 33 * 32 * 4]).is_err());
        assert!(ReferencePixels::new([32, 32], vec![0; 3]).is_err());
        assert!(ReferencePixels::new([MAX_REFERENCE_SIDE + 32, 32], vec![]).is_err());
        let mut pixels = [255, 0, 0, 128].repeat(32 * 32);
        pixels[..4].copy_from_slice(&[12, 34, 56, 0]);
        pixels[4..8].copy_from_slice(&[12, 34, 56, 255]);
        let reference = ReferencePixels::new([32, 32], pixels)?;
        assert_eq!(
            &reference.rgb()?.pixels()[..9],
            &[255, 255, 255, 12, 34, 56, 255, 127, 127]
        );
        assert_eq!(&reference.rgba()[..8], &[12, 34, 56, 0, 12, 34, 56, 255]);
        clumsy_tensor::block_on(async {
            let tensor = reference.tensor(&Device::Cpu).await?;
            let values = tensor.as_slice::<f32>()?;
            assert_eq!(values[0], 12.0f32 / 255.0);
            assert_eq!(values[3 * 32 * 32], 0.0);
            assert_eq!(values[3 * 32 * 32 + 1], 1.0);
            Ok(())
        })
    }

    #[test]
    fn native_resolution_references_keep_their_geometry() -> Result<()> {
        for size in [
            [2048, 2048],
            [1792, 2400],
            [2400, 1792],
            [1696, 2528],
            [2528, 1696],
            [1536, 2752],
            [2752, 1536],
            [2080, 2080],
        ] {
            let pixels = vec![0; size[0] * size[1] * 4];
            let reference = ReferencePixels::new(size, pixels)?;
            assert_eq!(reference.size(), size);
        }
        Ok(())
    }
}
