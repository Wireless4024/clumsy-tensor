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
use anyhow::ensure;
use clumsy_compute::ops::Clamp;
use clumsy_nn::{
    DType,
    Device,
    DeviceRef,
    Result,
    Tensor,
    spectral::{
        self,
        PadMode,
        RfftPlan,
        StftConfig,
    },
};

pub const SAMPLE_RATE: u32 = 24_000;
pub const N_FFT: usize = 1024;
pub const HOP_LENGTH: usize = 256;
pub const MEL_BINS: usize = 128;
pub const PADDING: usize = (N_FFT - HOP_LENGTH) / 2;
pub const MAX_SAMPLES: usize = SAMPLE_RATE as usize * 24;

pub struct Frontend {
    filters: Tensor,
    window: Tensor,
    transform: RfftPlan,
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
            filters.shape() == [MEL_BINS, N_FFT / 2 + 1]
                && filters.dtype() == DType::F32
                && filters.quantization().is_none()
                && !filters.requires_grad(),
            "speaker mel coefficients must be forward-only dense F32 [128,513]"
        );
        let low = filters.min(.., false).await?.to_device(&Device::Cpu).await?;
        let high = filters.max(.., false).await?.to_device(&Device::Cpu).await?;
        let (low, high) = (low.as_slice::<f32>()?[0], high.as_slice::<f32>()?[0]);
        ensure!(
            low.is_finite() && high.is_finite() && low >= 0.0 && high > 0.0,
            "speaker mel coefficients must be finite, nonnegative and nonzero"
        );
        let device = filters.device().to_owned();
        Ok(Self {
            filters: filters.contiguous().await?,
            // The donor constructs its Hann constant on CPU before transfer.
            window: spectral::hann_window(N_FFT, true, &Device::Cpu)
                .await?
                .to_device(&device)
                .await?,
            transform: RfftPlan::new(N_FFT, &device).await?,
        })
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.filters.device()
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
        ensure!(
            waveform.rank() == 1
                && waveform.dtype() == DType::F32
                && waveform.quantization().is_none()
                && !waveform.requires_grad()
                && waveform.device().same_device(&self.device()),
            "speaker waveform must be a local, forward-only dense F32 sample vector"
        );
        Self::validate_samples(waveform.numel(), sample_rate)
    }
    pub async fn extract(&self, waveform: &Tensor, sample_rate: u32) -> Result<Tensor> {
        self.extract_observed(waveform, sample_rate, |_, _| {}).await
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
        let low = waveform.min(.., false).await?.to_device(&Device::Cpu).await?;
        let high = waveform.max(.., false).await?.to_device(&Device::Cpu).await?;
        ensure!(
            low.as_slice::<f32>()?[0].is_finite() && high.as_slice::<f32>()?[0].is_finite(),
            "speaker waveform contains nonfinite samples"
        );
        let audio = super::layers::reflect(&waveform.unsqueeze(0)?, 1, [PADDING, PADDING]).await?;
        observe("frontend.reflect_pad", &audio);
        observe("frontend.window", &self.window);
        observe("frontend.mel_filters", &self.filters);
        let stft = self
            .transform
            .stft(
                &audio,
                &self.window,
                StftConfig {
                    hop_length: HOP_LENGTH,
                    center: false,
                    pad_mode: PadMode::Reflect,
                },
            )
            .await?;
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
        let mel = self.filters.unsqueeze(0)?.matmul(&magnitude, None).await?;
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

// Slaney coefficient construction adapted from librosa 0.11.0,
// filters.py::mel and core/convert.py::{hz_to_mel,mel_to_hz,mel_frequencies,fft_frequencies}.
// Copyright (c) 2013--2023, librosa development team.
//
// Permission to use, copy, modify, and/or distribute this software for any
// purpose with or without fee is hereby granted, provided that the above
// copyright notice and this permission notice appear in all copies.
//
// THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
// WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
// MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
// ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
// WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
// ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
// OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
//
// Changes: fixed checked 24 kHz/1024/128 geometry, no NumPy dependency, and
// explicit F32 assignment before Slaney area normalization as in the donor.
/// F32 row-major `[128,513]` Slaney bank. Host-only deterministic coefficients.
pub fn mel_filters() -> Vec<f32> {
    let linear_step = 200.0f64 / 3.0;
    let minimum_log_mel = 1000.0 / linear_step;
    let log_step = 6.4f64.ln() / 27.0;
    let maximum = minimum_log_mel + 12.0f64.ln() / log_step;
    let step = maximum / (MEL_BINS + 1) as f64;
    let frequencies = (0..MEL_BINS + 2)
        .map(|index| {
            let mel = if index == MEL_BINS + 1 {
                maximum
            } else {
                index as f64 * step
            };
            if mel >= minimum_log_mel {
                1000.0 * (log_step * (mel - minimum_log_mel)).exp()
            } else {
                linear_step * mel
            }
        })
        .collect::<Vec<_>>();
    // np.fft.rfftfreq uses 1 / (n * d), with d = 1 / sample_rate.
    let fft_step = 1.0 / (N_FFT as f64 * (1.0 / SAMPLE_RATE as f64));
    let bins = N_FFT / 2 + 1;
    let mut filters = vec![0.0f32; MEL_BINS * bins];
    for row in 0..MEL_BINS {
        let lower = frequencies[row];
        let center = frequencies[row + 1];
        let upper = frequencies[row + 2];
        let normalization = 2.0 / (upper - lower);
        for bin in 0..bins {
            let frequency = bin as f64 * fft_step;
            let down = -(lower - frequency) / (center - lower);
            let up = (upper - frequency) / (upper - center);
            let triangle = down.min(up).max(0.0) as f32;
            filters[row * bins + bin] = (triangle as f64 * normalization) as f32;
        }
    }
    filters
}
