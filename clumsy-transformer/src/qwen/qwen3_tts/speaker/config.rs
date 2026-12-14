//! Checked ECAPA-TDNN metadata for Qwen3-TTS Base speaker preparation.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// configuration_qwen3_tts.py and modeling_qwen3_tts.py.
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
// Changes: typed Rust defaults, checked tensor geometry and bounded preparation.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::Result;
use serde::{
    Deserialize,
    Serialize,
};

use super::frontend::{
    HOP_LENGTH,
    MAX_SAMPLES,
    MEL_BINS,
    N_FFT,
    PADDING,
    SAMPLE_RATE,
};

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Config {
    pub mel_dim: usize,
    pub enc_dim: usize,
    pub enc_channels: Vec<usize>,
    pub enc_kernel_sizes: Vec<usize>,
    pub enc_dilations: Vec<usize>,
    pub enc_attention_channels: usize,
    pub enc_res2net_scale: usize,
    pub enc_se_channels: usize,
    pub sample_rate: u32,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            mel_dim: MEL_BINS,
            enc_dim: 1024,
            enc_channels: vec![512, 512, 512, 512, 1536],
            enc_kernel_sizes: vec![5, 3, 3, 3, 1],
            enc_dilations: vec![1, 2, 3, 4, 1],
            enc_attention_channels: 128,
            enc_res2net_scale: 8,
            enc_se_channels: 128,
            sample_rate: SAMPLE_RATE,
        }
    }
}
impl Config {
    /// The checkpoint treats a null speaker section like an empty object.
    pub(in crate::qwen::qwen3_tts) fn deserialize_section<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        Ok(Option::<Self>::deserialize(deserializer)?.unwrap_or_default())
    }
    /// Parse the nested `speaker_encoder_config`, including the default for null.
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        let config = Self::deserialize_section(json)?;
        config.validate()?;
        Ok(config)
    }

    pub(super) fn from_checkpoint(metadata: serde_json::Value) -> Result<Self> {
        #[derive(Deserialize)]
        struct Checkpoint {
            tts_model_type: super::super::generator::ModelKind,
            #[serde(default, deserialize_with = "Config::deserialize_section")]
            speaker_encoder_config: Config,
        }
        let checkpoint: Checkpoint = serde_json::from_value(metadata)?;
        ensure!(
            checkpoint.tts_model_type == super::super::generator::ModelKind::Base,
            "speaker encoder requires a Base checkpoint"
        );
        checkpoint.speaker_encoder_config.validate()?;
        Ok(checkpoint.speaker_encoder_config)
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.mel_dim == MEL_BINS && self.sample_rate == SAMPLE_RATE,
            "speaker preparation requires 128 mel bins and mono 24 kHz audio"
        );
        let count = self.enc_channels.len();
        ensure!(
            count >= 3 && self.enc_kernel_sizes.len() == count && self.enc_dilations.len() == count,
            "speaker channel/kernel/dilation lists must have the same length, at least three"
        );
        ensure!(
            self.enc_channels
                .iter()
                .chain(&self.enc_kernel_sizes)
                .chain(&self.enc_dilations)
                .chain([
                    &self.enc_dim,
                    &self.enc_attention_channels,
                    &self.enc_res2net_scale,
                    &self.enc_se_channels
                ])
                .all(|&value| value > 0 && u32::try_from(value).is_ok()),
            "speaker dimensions must be positive and fit u32"
        );
        ensure!(
            self.enc_res2net_scale >= 2,
            "speaker Res2Net scale must be at least two"
        );
        ensure!(
            self.enc_kernel_sizes.iter().all(|kernel| kernel % 2 == 1),
            "speaker TDNN requires odd same-padding kernels"
        );
        let width = self.enc_channels[0];
        ensure!(
            self.enc_channels[..count - 1].iter().all(|&channel| channel == width)
                && width.is_multiple_of(self.enc_res2net_scale),
            "speaker residual channels must agree and divide into Res2Net groups"
        );
        let aggregate = self.enc_channels[1..count - 1]
            .iter()
            .try_fold(0usize, |sum, &channel| sum.checked_add(channel))
            .context("speaker aggregate width overflow")?;
        ensure!(
            aggregate == self.enc_channels[count - 1],
            "speaker MFA width differs from concatenated residual outputs"
        );
        let maximum_padding = self.maximum_padding()?;
        ensure!(
            maximum_padding < MAX_SAMPLES / HOP_LENGTH,
            "speaker reflection padding exceeds the bounded audio context"
        );
        for (&channels, &kernel) in self.enc_channels.iter().zip(&self.enc_kernel_sizes) {
            bytes(4, &[channels, channels.max(self.mel_dim), kernel])?;
        }
        bytes(4, &[aggregate, 3, self.enc_attention_channels])?;
        bytes(4, &[aggregate, 2, self.enc_dim])?;
        bytes(4, &[width, self.enc_se_channels])?;
        Ok(())
    }
    pub(crate) fn maximum_padding(&self) -> Result<usize> {
        self.enc_kernel_sizes
            .iter()
            .zip(&self.enc_dilations)
            .map(|(&kernel, &dilation)| {
                kernel
                    .checked_sub(1)
                    .and_then(|n| n.checked_mul(dilation))
                    .map(|n| n / 2)
                    .context("speaker reflection padding overflow")
            })
            .try_fold(0, |maximum, value| Ok(maximum.max(value?)))
    }
    /// No allocation or device work: use before accepting a preparation phase.
    pub fn validate_samples(&self, samples: usize, sample_rate: u32) -> Result<usize> {
        self.validate()?;
        super::frontend::Frontend::validate_samples(samples, sample_rate)?;
        let frames = samples / HOP_LENGTH;
        ensure!(
            frames > self.maximum_padding()?,
            "speaker reference is too short for reflect-padded TDNN layers"
        );
        Ok(frames)
    }
    pub fn minimum_samples(&self) -> Result<usize> {
        self.validate()?;
        Ok(((self.maximum_padding()? + 1) * HOP_LENGTH).max(PADDING + 1))
    }
    /// Conservative live numerical backing on the execution device, including
    /// the input, frontend constants, casts, reflection buffers and pooling work.
    /// Weights, caller-retained observations and retained host audio are separate.
    pub fn working_bytes(&self, samples: usize) -> Result<u64> {
        let frames = self.validate_samples(samples, self.sample_rate)?;
        let aggregate = *self.enc_channels.last().expect("validated channels");
        let frontend = [
            bytes(4, &[samples + 2 * PADDING, 4])?,
            bytes(4, &[N_FFT / 2 + 1, frames, 8])?,
            bytes(4, &[self.mel_dim, frames, 5])?,
            bytes(4, &[self.mel_dim, N_FFT / 2 + 1, 2])?,
            bytes(4, &[N_FFT, 4])?,
        ];
        let encoder = [
            self.widened_convolution_bytes()?,
            bytes(4, &[frames, aggregate, 30])?,
            bytes(4, &[frames, self.enc_attention_channels, 6])?,
            bytes(4, &[self.enc_dim, 4])?,
            bytes(4, &[self.maximum_padding()?, aggregate, 4])?,
        ];
        frontend.into_iter().chain(encoder).try_fold(0u64, |total, n| {
            total.checked_add(n).context("speaker workspace overflow")
        })
    }
    /// One convolution's widened parameters can overlap its input/output work.
    /// Physical BF16 weights remain charged by the ordinary placement owner.
    fn widened_convolution_bytes(&self) -> Result<u64> {
        let width = self.enc_channels[0];
        let aggregate = *self.enc_channels.last().expect("validated channels");
        let last = self.enc_channels.len() - 1;
        let mut maximum = bytes(4, &[width, self.mel_dim, self.enc_kernel_sizes[0]])?
            .checked_add(bytes(4, &[width])?)
            .context("speaker convolution workspace overflow")?;
        let mut charge = |input: usize, output: usize, kernel: usize| -> Result<()> {
            let size = bytes(4, &[output, input, kernel])?
                .checked_add(bytes(4, &[output])?)
                .context("speaker convolution workspace overflow")?;
            maximum = maximum.max(size);
            Ok(())
        };
        charge(width, width, 1)?;
        for &kernel in &self.enc_kernel_sizes[1..last] {
            charge(width / self.enc_res2net_scale, width / self.enc_res2net_scale, kernel)?;
        }
        charge(width, self.enc_se_channels, 1)?;
        charge(self.enc_se_channels, width, 1)?;
        charge(aggregate, aggregate, self.enc_kernel_sizes[last])?;
        charge(aggregate * 3, self.enc_attention_channels, 1)?;
        charge(self.enc_attention_channels, aggregate, 1)?;
        charge(aggregate * 2, self.enc_dim, 1)?;
        Ok(maximum)
    }
    /// Largest explicit coefficient/audio/index upload; owner transfer caches
    /// and retained host waveform storage are charged by the caller separately.
    pub fn upload_bytes(&self, samples: usize) -> Result<u64> {
        self.validate_samples(samples, self.sample_rate)?;
        Ok(bytes(4, &[samples])?
            .max(bytes(4, &[self.mel_dim, N_FFT / 2 + 1])?)
            .max(bytes(4, &[2 * self.maximum_padding()?.max(PADDING)])?))
    }
}
pub(crate) fn bytes(width: u64, shape: &[usize]) -> Result<u64> {
    shape.iter().try_fold(width, |value, &dimension| {
        value
            .checked_mul(dimension as u64)
            .filter(|&n| n <= isize::MAX as u64)
            .context("speaker tensor exceeds addressable storage")
    })
}

#[test]
fn base_checkpoint_defaults_the_speaker_section_but_not_the_model_kind() -> Result<()> {
    use serde_json::json;
    let mut checkpoint = json!({"tts_model_type":"base"});
    let empty = Config::from_json(json!({}))?;
    assert_eq!(Config::from_checkpoint(checkpoint.clone())?, empty);
    for section in [json!(null), json!({}), json!({"enc_dim":32})] {
        checkpoint["speaker_encoder_config"] = section.clone();
        assert_eq!(
            Config::from_checkpoint(checkpoint.clone())?,
            Config::from_json(section)?
        );
    }
    assert!(Config::from_checkpoint(json!({"tts_model_type":"custom_voice"})).is_err());
    Ok(())
}
