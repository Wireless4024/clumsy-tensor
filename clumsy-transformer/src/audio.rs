//! Coefficient-driven audio log-mel arithmetic shared by speech processors.
// Adapted from Hugging Face Transformers 5.20.1,
// models/whisper/feature_extraction_whisper.py and audio_utils.py.
// Copyright 2022 The HuggingFace Inc. team.
// Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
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
use clumsy_tensor::operation::{
    creation,
    shape,
};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub(crate) const FFT_BINS: usize = N_FFT / 2 + 1;
pub const HOP_LENGTH: usize = 160;
pub const MAX_SAMPLES: usize = 30 * SAMPLE_RATE;
pub const FEATURE_FRAMES: usize = MAX_SAMPLES / HOP_LENGTH;

/// Whisper may omit the two derived limits. Qwen3-ASR requires both on input.
pub(crate) fn validate_geometry(
    sampling_rate: usize,
    hop_length: usize,
    n_fft: usize,
    chunk_length: usize,
    n_samples: Option<usize>,
    nb_max_frames: Option<usize>,
) -> Result<()> {
    ensure!(
        sampling_rate == SAMPLE_RATE
            && hop_length == HOP_LENGTH
            && n_fft == N_FFT
            && chunk_length == MAX_SAMPLES / SAMPLE_RATE,
        "speech recognition requires 16 kHz, FFT 400, hop 160 and a 30-second chunk"
    );
    ensure!(
        n_samples.is_none_or(|n| n == MAX_SAMPLES) && nb_max_frames.is_none_or(|n| n == FEATURE_FRAMES),
        "processor frame/sample limits disagree"
    );
    Ok(())
}

/// Fixed coefficients, periodic Hann and FFT plan on the filter tensor's owner.
/// Recognition and speaker extraction apply different magnitude and log policies.
pub(crate) struct LogMelFrontend {
    pub(crate) mel_filters: Tensor,
    pub(crate) window: Tensor,
    transform: RfftPlan,
}

impl LogMelFrontend {
    pub(crate) async fn new(mel_filters: Tensor) -> Result<Self> {
        ensure!(
            mel_filters.rank() == 2
                && matches!(mel_filters.layout().dim(0), 80 | 128)
                && mel_filters.layout().dim(1) == FFT_BINS,
            "Audio mel coefficients must have shape [80|128,201]"
        );
        let device = mel_filters.device().to_owned();
        Self::from_filters(mel_filters, N_FFT, &device).await
    }

    pub(crate) async fn from_filters(mel_filters: Tensor, n_fft: usize, window_device: &Device) -> Result<Self> {
        ensure!(
            mel_filters.dtype() == DType::F32 && mel_filters.quantization().is_none(),
            "Audio mel coefficients must be dense F32"
        );
        ensure!(!mel_filters.requires_grad(), "Audio preprocessing is forward-only");
        // Value min/max propagate an isolated NaN through both shared reduction
        // paths. Two reduced scalars validate the bank without transferring
        // audio or features; the supplied bank stays on its selected owner.
        let low = mel_filters.min(.., false).await?.to_device(&Device::Cpu).await?;
        let high = mel_filters.max(.., false).await?.to_device(&Device::Cpu).await?;
        let (low, high) = (low.as_slice::<f32>()?[0], high.as_slice::<f32>()?[0]);
        ensure!(
            low.is_finite() && high.is_finite() && low >= 0.0 && high > 0.0,
            "Audio mel coefficients must be finite, nonnegative and nonzero"
        );
        let device = mel_filters.device().to_owned();
        let transform = RfftPlan::new(n_fft, &device).await?;
        let window = spectral::hann_window(n_fft, true, window_device)
            .await?
            .to_device(&device)
            .await?;
        Ok(Self {
            mel_filters: mel_filters.contiguous().await?,
            window,
            transform,
        })
    }

    pub fn mel_bins(&self) -> usize {
        self.mel_filters.layout().dim(0)
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.mel_filters.device()
    }

    /// Explicit waveform and mel extents. Minimum waveform padding counts as
    /// valid processed audio; the caller separately owns its validity mask.
    pub(crate) async fn extract_padded(
        &self,
        waveform: &Tensor,
        samples: usize,
        frames: usize,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        ensure!(
            (1..=samples).contains(&waveform.numel()) && samples <= MAX_SAMPLES,
            "speech recognition requires 1..=480000 mono 16-kHz samples"
        );
        self.validate_waveform(waveform)?;
        let audio = if waveform.numel() == samples {
            waveform.clone()
        } else {
            let zero = creation::full(0f32, &[samples - waveform.numel()], &self.device().to_owned()).await?;
            shape::cat(&[waveform, &zero], 0).await?
        };
        let features = self.extract(&audio, &mut observe).await?;
        ensure!(
            frames >= features.layout().dim(1),
            "mel padding cannot truncate features"
        );
        if frames == features.layout().dim(1) {
            return Ok(features);
        }
        let zero = creation::full(
            0f32,
            &[self.mel_bins(), frames - features.layout().dim(1)],
            &self.device().to_owned(),
        )
        .await?;
        shape::cat(&[&features, &zero], 1).await
    }

    pub(crate) fn validate_waveform(&self, waveform: &Tensor) -> Result<()> {
        ensure!(waveform.rank() == 1, "audio must be one mono waveform");
        ensure!(
            waveform.dtype() == DType::F32 && waveform.quantization().is_none(),
            "Audio must be dense F32"
        );
        ensure!(
            waveform.device().same_device(&self.device()),
            "Audio and frontend must share an owner"
        );
        ensure!(!waveform.requires_grad(), "Audio preprocessing is forward-only");
        Ok(())
    }

    /// View all interleaved F32 bins as C64, with frames on the last axis.
    pub(crate) async fn stft(&self, audio: &Tensor, hop_length: usize, center: bool) -> Result<Tensor> {
        self.transform
            .stft(
                audio,
                &self.window,
                StftConfig {
                    hop_length,
                    center,
                    pad_mode: PadMode::Reflect,
                },
            )
            .await?
            .view_as_complex()
    }

    // Padded recognition input, or an unpadded spectral fixture (possibly batched).
    pub(crate) async fn extract(&self, audio: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        observe("window", &self.window);
        observe("padded_audio", audio);
        let stft = self.stft(audio, HOP_LENGTH, true).await?;
        observe("stft_real", &stft.real()?);
        observe("stft_imag", &stft.imag()?);
        // Recognition drops the last frame and squares the rounded F32 magnitude.
        let retained = stft.narrow(-1, 0, stft.dim(-1)? - 1)?;
        let magnitude = retained.abs().await?;
        observe("magnitude", &magnitude);
        let power = magnitude.sqr().await?;
        observe("power", &power);
        observe("mel_filters", &self.mel_filters);
        let mel = self.mel_filters.matmul(&power, None).await?;
        observe("mel", &mel);
        let clamped = mel.apply(Clamp::new(1e-10f32, f32::INFINITY)?).await?;
        observe("clamped_mel", &clamped);
        let log = clamped.log10().await?;
        observe("log_mel", &log);
        let maximum = log.max([log.rank() - 2, log.rank() - 1], true).await?;
        let clipped = log.maximum(&maximum.sub_scalar(8.0f32).await?).await?;
        observe("clipped_log_mel", &clipped);
        let features = clipped.add_scalar(4.0f32).await?.div_scalar(4.0f32).await?;
        observe("input_features", &features);
        Ok(features)
    }
}

/// Slaney triangular filter bank, `[mel_bins, 201]` in row-major F32 order.
/// Coefficients are computed in F64 and narrowed only after normalization,
/// matching the selected HF WhisperFeatureExtractor construction. These are
/// host constants; waveform processing remains on the selected device.
pub fn mel_filters(mel_bins: usize) -> Result<Vec<f32>> {
    ensure!(
        matches!(mel_bins, 80 | 128),
        "Audio mel bank must have 80 or 128 filters"
    );
    Ok(Slaney::Transformers.filters(SAMPLE_RATE, N_FFT, mel_bins))
}

// Slaney coefficient construction adapted from Transformers 5.20.1 audio_utils.py
// (Apache-2.0, see above) and librosa 0.11.0 filters.py::mel and
// core/convert.py::{hz_to_mel,mel_to_hz,mel_frequencies,fft_frequencies}.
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
// Changes: one row-major host implementation, preserving each donor's operation
// order and the point at which its triangles are assigned to F32.
pub(crate) enum Slaney {
    Transformers,
    Librosa,
}

impl Slaney {
    pub(crate) fn filters(self, sample_rate: usize, n_fft: usize, mel_bins: usize) -> Vec<f32> {
        let rate = sample_rate as f64;
        let log_step = 6.4_f64.ln() / 27.0;
        let linear_step = 200.0 / 3.0;
        let log_ratio = (rate / 2000.0).ln();
        let (min_log, span, fft_step) = match self {
            Self::Transformers => (15.0, log_ratio * (27.0 / 6.4_f64.ln()), rate / n_fft as f64),
            // np.fft.rfftfreq uses 1 / (n * d), with d = 1 / sample_rate.
            Self::Librosa => (
                1000.0 / linear_step,
                log_ratio / log_step,
                1.0 / (n_fft as f64 * (1.0 / rate)),
            ),
        };
        let maximum = min_log + span;
        let step = maximum / (mel_bins + 1) as f64;
        let frequencies: Box<[_]> = (0..mel_bins + 2)
            .map(|index| {
                // np.linspace places the final endpoint exactly, after multiplying
                // intermediate integer indices by its F64 step.
                let mel = if index == mel_bins + 1 {
                    maximum
                } else {
                    index as f64 * step
                };
                if mel >= min_log {
                    1000.0 * (log_step * (mel - min_log)).exp()
                } else {
                    match self {
                        Self::Transformers => 200.0 * mel / 3.0,
                        Self::Librosa => linear_step * mel,
                    }
                }
            })
            .collect();
        let bins = n_fft / 2 + 1;
        let mut filters = Vec::with_capacity(mel_bins * bins);
        for &[lower, center, upper] in frequencies.array_windows() {
            let normalization = 2.0 / (upper - lower);
            for bin in 0..bins {
                let frequency = bin as f64 * fft_step;
                let down = -(lower - frequency) / (center - lower);
                let up = (upper - frequency) / (upper - center);
                let triangle = down.min(up).max(0.0);
                let weight = match self {
                    Self::Transformers => triangle,
                    Self::Librosa => f64::from(triangle as f32),
                };
                filters.push((weight * normalization) as f32);
            }
        }
        filters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[clumsy_compute_macros::test]
    async fn frontends_keep_distinct_magnitude_rounding_and_frame_selection() -> Result<()> {
        use crate::qwen::qwen3_tts::speaker;

        // Quarter- and half-window Hann weights are 1/2 and 1. These pairs
        // put 1 - i in bin 1 of recognition frame 1 (start -40) and
        // x - ix in bin 1 of speaker frame 3 (start 384).
        let mut samples = [0f32; 1280];
        samples[60] = 2.0;
        samples[160] = -1.0;
        let x = 3.0 / 32.0;
        samples[640] = 2.0 * x;
        samples[896] = -x;
        let audio = Tensor::from_slice(&samples, &[samples.len()])?;
        let mut trace = std::collections::BTreeMap::new();
        let mut observe = |name: &str, value: &Tensor| {
            trace.insert(Box::<str>::from(name), value.clone());
        };
        let recognition = LogMelFrontend::new(Tensor::from_vec(mel_filters(80)?, &[80, FFT_BINS])?).await?;
        let features = recognition.extract(&audio, &mut observe).await?;
        let speaker = speaker::Frontend::standard(&Device::Cpu).await?;
        let voice = speaker.extract_observed(&audio, speaker::SAMPLE_RATE, observe).await?;

        let real = &trace["stft_real"];
        let imag = &trace["stft_imag"];
        assert!(real.shares_storage(imag));
        assert_eq!(real.shape(), [FFT_BINS, 9]);
        assert_eq!((real.get::<f32>(&[1, 1])?, imag.get::<f32>(&[1, 1])?), (1.0, -1.0));
        assert_eq!(features.shape(), [80, 8]);
        assert_eq!(trace["magnitude"].get::<f32>(&[1, 1])?, 2f32.sqrt());
        assert_eq!(trace["power"].get::<f32>(&[1, 1])?, 2f32.sqrt().powi(2));

        let real = &trace["frontend.stft_real"];
        let imag = &trace["frontend.stft_imag"];
        assert!(real.shares_storage(imag));
        assert_eq!(real.shape(), [1, 513, 5]);
        let bin = &[0, 1, 3];
        assert_eq!((real.get::<f32>(bin)?, imag.get::<f32>(bin)?), (x, -x));
        assert_eq!(voice.shape(), [1, 5, 128]);
        // At x = 3/32, squaring a rounded hypot before adding epsilon costs one ULP.
        assert_eq!(
            trace["frontend.magnitude"].get::<f32>(bin)?,
            (2.0 * x * x + 1e-9).sqrt()
        );
        Ok(())
    }

    #[test]
    fn slaney_rounding_matches_each_processor() -> Result<()> {
        // Each of these coefficients shifts by one ULP if narrowed on the wrong
        // side of the area normalization.
        assert_eq!(mel_filters(80)?[3 * FFT_BINS + 4].to_bits(), 0x3c9a_bf78);
        assert_eq!(crate::qwen::qwen3_tts::speaker::mel_filters()[1].to_bits(), 0x3d09_6c2c);
        Ok(())
    }
}
