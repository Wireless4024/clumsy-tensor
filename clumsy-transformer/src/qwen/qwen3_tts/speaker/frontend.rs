//! Native F32 24 kHz magnitude/log-mel frontend for the Base speaker encoder.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py::mel_spectrogram and extract_speaker_embedding.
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
// Changes: checked single-waveform native Tensor composition, supplied coefficient
// support and observation boundaries; no Python runtime or resampling.
use crate::audio::{
    LogMelFrontend,
    Slaney,
};
use anyhow::ensure;
use clumsy_compute::ops::Clamp;
use clumsy_nn::{
    Device,
    DeviceRef,
    Result,
    Tensor,
};

pub const SAMPLE_RATE: u32 = 24_000;
pub const N_FFT: usize = 1024;
pub const HOP_LENGTH: usize = 256;
pub const MEL_BINS: usize = 128;
pub const PADDING: usize = (N_FFT - HOP_LENGTH) / 2;
pub const MAX_SAMPLES: usize = SAMPLE_RATE as usize * 24;

pub struct Frontend {
    core: LogMelFrontend,
}
impl Frontend {
    /// Standard librosa 0.11.0 Slaney coefficients used by the pinned donor.
    pub async fn standard(device: &Device) -> Result<Self> {
        let filters = Tensor::from_vec(mel_filters(), &[MEL_BINS, N_FFT / 2 + 1])?
            .to_device(device)
            .await?;
        Self::new(filters).await
    }
    /// Supplied F32 `[128,513]` coefficients permit independent frontend fixtures.
    pub async fn new(filters: Tensor) -> Result<Self> {
        ensure!(
            filters.shape() == [MEL_BINS, N_FFT / 2 + 1],
            "speaker mel coefficients must have shape [128,513]"
        );
        Ok(Self {
            // The donor constructs its Hann constant on CPU before transfer.
            core: LogMelFrontend::from_filters(filters, N_FFT, &Device::Cpu).await?,
        })
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.core.device()
    }
    /// Validate just the frontend boundary without allocations. Encoder TDNN
    /// padding imposes its additional minimum through Config::validate_samples.
    pub fn validate_samples(samples: usize, sample_rate: u32) -> Result<usize> {
        ensure!(sample_rate == SAMPLE_RATE, "speaker input must already be mono 24 kHz");
        ensure!(
            (PADDING + 1..=MAX_SAMPLES).contains(&samples),
            "speaker waveform must contain 385..=576000 samples"
        );
        Ok(samples / HOP_LENGTH)
    }
    pub fn validate_waveform(&self, waveform: &Tensor, sample_rate: u32) -> Result<usize> {
        self.core.validate_waveform(waveform)?;
        Self::validate_samples(waveform.numel(), sample_rate)
    }
    pub fn extract(&self, waveform: &Tensor, sample_rate: u32) -> impl Future<Output = Result<Tensor>> {
        self.extract_observed(waveform, sample_rate, |_, _| {})
    }
    /// Return F32 `[1,frames,128]`. No normalization, tail padding, last-frame
    /// removal or ASR dynamic-range compression is applied.
    pub async fn extract_observed(
        &self,
        waveform: &Tensor,
        sample_rate: u32,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let frames = self.validate_waveform(waveform, sample_rate)?;
        self.extract_validated(waveform, frames, &mut observe).await
    }

    pub(super) async fn extract_validated(
        &self,
        waveform: &Tensor,
        frames: usize,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let low = waveform.min(.., false).await?.to_device(&Device::Cpu).await?;
        let high = waveform.max(.., false).await?.to_device(&Device::Cpu).await?;
        ensure!(
            low.as_slice::<f32>()?[0].is_finite() && high.as_slice::<f32>()?[0].is_finite(),
            "speaker waveform contains nonfinite samples"
        );
        let audio = super::layers::reflect(&waveform.unsqueeze(0)?, 1, [PADDING, PADDING]).await?;
        observe("frontend.reflect_pad", &audio);
        observe("frontend.window", &self.core.window);
        observe("frontend.mel_filters", &self.core.mel_filters);
        let stft = self.core.stft(&audio, HOP_LENGTH, false).await?;
        let real = stft.narrow(3, 0, 1)?.squeeze(3)?;
        let imaginary = stft.narrow(3, 1, 1)?.squeeze(3)?;
        observe("frontend.stft_real", &real);
        observe("frontend.stft_imag", &imaginary);
        // The donor squares components before summing and adds epsilon before
        // sqrt. A hypot/magnitude helper would change that arithmetic boundary.
        let magnitude = real
            .sqr()
            .await?
            .add(&imaginary.sqr().await?)
            .await?
            .add_scalar(1e-9f32)
            .await?
            .sqrt()
            .await?;
        observe("frontend.magnitude", &magnitude);
        let mel = self.core.mel_filters.unsqueeze(0)?.matmul(&magnitude, None).await?;
        observe("frontend.mel", &mel);
        let log = mel.apply(Clamp::new(1e-5f32, f32::INFINITY)?).await?.log().await?;
        observe("frontend.log_mel", &log);
        let features = log.transpose(1, 2)?;
        ensure!(
            features.shape() == [1, frames, MEL_BINS],
            "speaker frontend frame geometry changed"
        );
        observe("frontend.input_features", &features);
        Ok(features)
    }
}

/// F32 row-major `[128,513]` Slaney bank. Host-only deterministic coefficients.
pub fn mel_filters() -> Vec<f32> {
    Slaney::Librosa.filters(SAMPLE_RATE as usize, N_FFT, MEL_BINS)
}
