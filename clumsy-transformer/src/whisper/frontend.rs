//! Bounded Whisper log-mel preprocessing over shared owner-resident transforms.
// Adapted from Hugging Face Transformers 5.20.1,
// models/whisper/feature_extraction_whisper.py.
// Copyright 2022 The HuggingFace Inc. team.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: supplied coefficient tensor, one bounded waveform, checked owner
// and F32 contracts, shared spectral operations and observable intermediates.
use crate::audio::LogMelFrontend;
pub use crate::audio::{
    FEATURE_FRAMES,
    HOP_LENGTH,
    MAX_SAMPLES,
    N_FFT,
    SAMPLE_RATE,
};
use anyhow::ensure;
use clumsy_nn::{
    DeviceRef,
    Result,
    Tensor,
};

/// Fixed-length Whisper wrapper over shared coefficient-driven F32 arithmetic.
pub struct WhisperFrontend {
    core: LogMelFrontend,
}
impl WhisperFrontend {
    pub async fn new(mel_filters: Tensor) -> Result<Self> {
        Ok(Self {
            core: LogMelFrontend::new(mel_filters).await?,
        })
    }
    pub fn mel_bins(&self) -> usize {
        self.core.mel_bins()
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.core.device()
    }
    /// One finite mono F32 waveform at 16 kHz, with 1..=480000 samples.
    /// Right zero padding precedes centered STFT; output is `[mel_bins,3000]`.
    pub async fn log_mel(&self, waveform: &Tensor) -> Result<Tensor> {
        self.log_mel_observed(waveform, |_, _| {}).await
    }
    pub async fn log_mel_observed(&self, waveform: &Tensor, mut observe: impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        ensure!(
            waveform.rank() == 1 && waveform.numel() > 0 && waveform.numel() <= MAX_SAMPLES,
            "Whisper audio must be one nonempty waveform of at most 480000 samples"
        );
        self.core
            .extract_padded(waveform, MAX_SAMPLES, FEATURE_FRAMES, &mut observe)
            .await
    }
    #[cfg(test)]
    async fn extract(&self, audio: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        self.core.extract(audio, observe).await
    }
}
#[cfg(test)]
mod tests;
