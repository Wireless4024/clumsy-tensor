//! Checked geometry for the selected 12 Hz waveform decoder.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// configuration_qwen3_tts_tokenizer_v2.py and modeling_qwen3_tts_tokenizer_v2.py.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: typed Rust metadata, checked dimensions and explicit supported policy.
use super::super::{
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    generator::CodeFrame,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::Result;
use serde::{
    Deserialize,
    Serialize,
};

/// Outer tokenizer configuration. Encoder-only metadata is not consumed.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Config {
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub decoder_config: DecoderConfig,
    pub output_sample_rate: u32,
    pub decode_upsample_rate: usize,
}

/// Executed waveform decoder geometry.
/// The donor uses one semantic book and `codebook_size` for all sixteen books;
/// its unrelated `semantic_codebook_size` metadata does not change this graph.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DecoderConfig {
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub latent_dim: usize,
    #[serde(flatten)]
    pub transformer: TransformerConfig,
    pub num_quantizers: usize,
    pub decoder_dim: usize,
    pub upsampling_ratios: Vec<usize>,
    pub upsample_rates: Vec<usize>,
    #[serde(rename = "rope_parameters")]
    pub rope: crate::rotary::Rope,
}

/// Settings for the codec's sliding-window transformer. `head_dim` is independent
/// of hidden width; the latent input and output projections use the codec's width.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct TransformerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub hidden_act: clumsy_nn::Activation,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub attention_bias: bool,
}

impl Config {
    pub fn from_json(mut value: serde_json::Value) -> Result<Self> {
        let decoder = value
            .get_mut("decoder_config")
            .and_then(|v| v.as_object_mut())
            .context("expected decoder_config")?;
        crate::rotary::standardize(decoder, &super::super::ROPE)?;
        serde_json::from_value(value).context("parsing Qwen3-TTS codec configuration")
    }
    pub(in crate::qwen::qwen3_tts) fn supports(&self) -> Result<()> {
        ensure!(
            self.model_type == "qwen3_tts_tokenizer_12hz",
            "expected the Qwen3-TTS 12 Hz codec"
        );
        ensure!(
            self.architectures.is_empty() || self.architectures.iter().any(|name| name == "Qwen3TTSTokenizerV2Model"),
            "unsupported Qwen3-TTS codec architecture"
        );
        let c = &self.decoder_config;
        ensure!(c.num_quantizers == 16, "the 12 Hz codec requires sixteen codebooks");
        ensure!(
            c.upsampling_ratios == [2, 2] && c.upsample_rates == [8, 5, 4, 3],
            "unsupported 12 Hz codec upsampling geometry"
        );
        ensure!(
            self.output_sample_rate == SAMPLE_RATE && self.decode_upsample_rate == SAMPLES_PER_FRAME,
            "the selected codec emits native {SAMPLE_RATE} Hz audio with {SAMPLES_PER_FRAME} samples per frame"
        );
        super::super::ROPE.runs(c.rope.rope_type)
    }
}

/// Host-owned integer codes in contiguous `[batch, quantizers, frames]` order.
/// Shape is checked at construction; vocabulary and frame bounds are checked
/// against the model before execution or upload. There is no sentinel ID.
#[derive(Clone, Debug)]
pub struct Codes {
    pub(super) batch: usize,
    pub(super) quantizers: usize,
    pub(super) frames: usize,
    pub(super) values: Box<[u32]>,
}
impl Codes {
    pub fn new(batch: usize, quantizers: usize, frames: usize, values: Vec<u32>) -> Result<Self> {
        ensure!(
            batch > 0 && quantizers > 0 && frames > 0,
            "codec codes must have nonempty batch, books and frames"
        );
        ensure!(
            clumsy_nn::resource::bytes(4, &[batch, quantizers, frames])?
                == std::mem::size_of_val(values.as_slice()) as u64,
            "codec code shape does not match its values"
        );
        Ok(Self {
            batch,
            quantizers,
            frames,
            values: values.into(),
        })
    }
    /// Transpose a complete utterance or a chunk of generated frames to `[1,16,frames]`.
    pub fn from_frames(frames: &[CodeFrame]) -> Result<Self> {
        let mut values = Vec::new();
        values.try_reserve_exact(frames.len().checked_mul(16).context("TTS code extent overflow")?)?;
        for book in 0..16 {
            values.extend(frames.iter().map(|frame| frame.codes()[book]));
        }
        Self::new(1, 16, frames.len(), values)
    }
    pub fn shape(&self) -> [usize; 3] {
        [self.batch, self.quantizers, self.frames]
    }
    pub fn values(&self) -> &[u32] {
        &self.values
    }
}
