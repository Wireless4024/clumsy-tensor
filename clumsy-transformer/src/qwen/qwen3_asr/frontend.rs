//! Short-form ASR preprocessing over the shared F32 spectral frontend.
// Adapted from Transformers 5.20.1
// models/qwen3_asr/feature_extraction_qwen3_asr.py.
// Copyright 2026 The HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: bounded batch-one input, checked processor metadata and explicit
// waveform/mel padding around shared native F32 signal processing.
use crate::audio::{
    self,
    LogMelFrontend,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Result,
    Tensor,
};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct ProcessorConfig {
    pub processor_class: String,
    pub feature_extractor: FeatureConfig,
}
#[derive(Clone, Debug, Deserialize)]
pub struct FeatureConfig {
    pub feature_extractor_type: String,
    pub feature_size: usize,
    pub sampling_rate: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    pub chunk_length: usize,
    pub min_length: usize,
    pub n_window: usize,
    pub n_samples: usize,
    pub nb_max_frames: usize,
    pub padding_side: String,
    pub padding_value: f64,
    #[serde(default)]
    pub dither: f64,
    pub return_attention_mask: bool,
}
impl ProcessorConfig {
    pub fn from_json(value: serde_json::Value) -> Result<Self> {
        let c: Self = serde_json::from_value(value).context("parsing ASR processor")?;
        let f = &c.feature_extractor;
        ensure!(
            c.processor_class == "Qwen3ASRProcessor"
                && f.feature_extractor_type == "Qwen3ASRFeatureExtractor"
                && f.feature_size == 128
                && f.sampling_rate == audio::SAMPLE_RATE
                && f.hop_length == audio::HOP_LENGTH
                && f.n_fft == audio::N_FFT
                && f.chunk_length == audio::MAX_SAMPLES / audio::SAMPLE_RATE
                && f.min_length == Frontend::MIN_SAMPLES
                && f.n_window == 50
                && f.n_samples == audio::MAX_SAMPLES
                && f.nb_max_frames == audio::FEATURE_FRAMES
                && f.padding_side == "right"
                && f.padding_value == 0.
                && f.dither == 0.
                && f.return_attention_mask,
            "unsupported ASR processor geometry or padding"
        );
        Ok(c)
    }
}
pub struct Frontend {
    core: LogMelFrontend,
}
impl Frontend {
    pub(super) const MIN_SAMPLES: usize = audio::SAMPLE_RATE / 2;

    pub(super) fn valid_frames(samples: usize) -> usize {
        samples.max(Self::MIN_SAMPLES) / audio::HOP_LENGTH
    }

    pub async fn new(filters: Tensor) -> Result<Self> {
        let core = LogMelFrontend::new(filters).await?;
        ensure!(core.mel_bins() == 128, "ASR requires 128 Slaney mel filters");
        Ok(Self { core })
    }
    /// Return F32 padded features and the length of the contiguous valid prefix.
    /// Waveforms shorter than 0.5s are padded before STFT; other right padding
    /// is literal zero in mel space, after normalization.
    pub async fn log_mel(&self, waveform: &Tensor) -> Result<(Tensor, usize)> {
        ensure!(
            waveform.rank() == 1 && (1..=audio::MAX_SAMPLES).contains(&waveform.numel()),
            "ASR requires 1..=480000 mono 16-kHz samples"
        );
        let samples = waveform.numel().max(Self::MIN_SAMPLES);
        let valid = Self::valid_frames(samples);
        let features = self
            .core
            .extract_padded(waveform, samples, valid.div_ceil(100) * 100, &mut |_, _| {})
            .await?;
        Ok((features, valid))
    }
}
