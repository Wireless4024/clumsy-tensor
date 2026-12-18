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
pub const HOP_LENGTH: usize = 160;
pub const MAX_SAMPLES: usize = 30 * SAMPLE_RATE;
pub const FEATURE_FRAMES: usize = MAX_SAMPLES / HOP_LENGTH;

/// Fixed Audio feature semantics with explicitly supplied F32 `[80|128,201]`
/// mel coefficients. Assets own coefficient provenance; this type neither
/// regenerates nor substitutes a bank. All signal processing stays on that
/// tensor's execution owner. An 80-bin checkpoint still requires 80-bin input.
pub struct LogMelFrontend {
    pub(crate) mel_filters: Tensor,
    pub(crate) window: Tensor,
    transform: RfftPlan,
}

impl LogMelFrontend {
    pub async fn new(mel_filters: Tensor) -> Result<Self> {
        ensure!(
            mel_filters.dtype() == DType::F32 && mel_filters.quantization().is_none(),
            "Audio mel coefficients must be dense F32"
        );
        ensure!(
            mel_filters.rank() == 2
                && matches!(mel_filters.layout().dim(0), 80 | 128)
                && mel_filters.layout().dim(1) == N_FFT / 2 + 1,
            "Audio mel coefficients must have shape [80|128,201]"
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
        let transform = RfftPlan::new(N_FFT, &device).await?;
        let window = spectral::hann_window(N_FFT, true, &device).await?;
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
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        ensure!(
            waveform.rank() == 1 && waveform.numel() > 0 && waveform.numel() <= samples,
            "invalid audio waveform padding extent"
        );
        self.validate_waveform(waveform)?;
        let audio = if waveform.numel() == samples {
            waveform.clone()
        } else {
            let zero = creation::full(0f32, &[samples - waveform.numel()], &self.device().to_owned()).await?;
            shape::cat(&[waveform, &zero], 0).await?
        };
        let features = self.extract(&audio, observe).await?;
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

    fn validate_waveform(&self, waveform: &Tensor) -> Result<()> {
        ensure!(
            waveform.dtype() == DType::F32 && waveform.quantization().is_none(),
            "Audio audio must be dense F32"
        );
        ensure!(
            waveform.device().same_device(&self.device()),
            "Audio audio and frontend must share an owner"
        );
        ensure!(!waveform.requires_grad(), "Audio preprocessing is forward-only");
        Ok(())
    }

    pub(crate) async fn extract(&self, audio: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        self.validate_waveform(audio)?;
        observe("window", &self.window);
        observe("padded_audio", audio);
        let stft = self
            .transform
            .stft(
                audio,
                &self.window,
                StftConfig {
                    hop_length: HOP_LENGTH,
                    center: true,
                    pad_mode: PadMode::Reflect,
                },
            )
            .await?;
        let component_axis = stft.rank() - 1;
        observe(
            "stft_real",
            &stft.narrow(component_axis, 0, 1)?.squeeze(component_axis)?,
        );
        observe(
            "stft_imag",
            &stft.narrow(component_axis, 1, 1)?.squeeze(component_axis)?,
        );
        let time_axis = stft.rank() - 2;
        let retained = stft.narrow(time_axis, 0, stft.layout().dim(time_axis) - 1)?;
        let magnitude = spectral::magnitude(&retained).await?;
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

// Slaney coefficient construction adapted from Transformers 5.20.1 audio_utils.py.
// Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
/// Slaney triangular filter bank, `[mel_bins, 201]` in row-major F32 order.
/// Coefficients are computed in F64 and narrowed only after normalization,
/// matching the selected HF WhisperFeatureExtractor construction. These are
/// host constants; waveform processing remains on the selected device.
pub fn mel_filters(mel_bins: usize) -> Result<Vec<f32>> {
    ensure!(
        matches!(mel_bins, 80 | 128),
        "Audio mel bank must have 80 or 128 filters"
    );
    let log_step = 6.4_f64.ln() / 27.0;
    let maximum = 15.0 + 8.0_f64.ln() * (27.0 / 6.4_f64.ln());
    let step = maximum / (mel_bins + 1) as f64;
    let frequencies: Vec<_> = (0..mel_bins + 2)
        .map(|index| {
            // np.linspace places the final endpoint exactly, after multiplying
            // intermediate integer indices by its F64 step.
            let mel = if index == mel_bins + 1 {
                maximum
            } else {
                index as f64 * step
            };
            if mel >= 15.0 {
                1000.0 * (log_step * (mel - 15.0)).exp()
            } else {
                200.0 * mel / 3.0
            }
        })
        .collect();
    let mut filters = vec![0.0; mel_bins * 201];
    for row in 0..mel_bins {
        let lower = frequencies[row];
        let center = frequencies[row + 1];
        let upper = frequencies[row + 2];
        let normalization = 2.0 / (upper - lower);
        for bin in 0..201 {
            let frequency = bin as f64 * 40.0;
            let down = -(lower - frequency) / (center - lower);
            let up = (upper - frequency) / (upper - center);
            filters[row * 201 + bin] = (down.min(up).max(0.0) * normalization) as f32;
        }
    }
    Ok(filters)
}
