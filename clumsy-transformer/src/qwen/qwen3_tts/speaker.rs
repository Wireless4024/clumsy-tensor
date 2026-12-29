//! Bounded Qwen3-TTS Base speaker embedding preparation.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py::Qwen3TTSSpeakerEncoder and extract_speaker_embedding.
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
// Changes: native shared operations, typed bounded batch-one input, explicit
// physical dtype, grouped resident loading, leases and reference observations.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_tensor::operation::shape;
use std::path::Path;

mod config;
mod frontend;
mod layers;

pub use super::codec::LoadOptions;
pub use config::Config;
pub use frontend::{
    Frontend,
    HOP_LENGTH,
    MAX_SAMPLES,
    MEL_BINS,
    N_FFT,
    SAMPLE_RATE,
    mel_filters,
};

use layers::{
    Pool,
    ReflectConv,
    Residual,
    Tdnn,
};

const OUTPUT: &str = "speaker_encoder.fc";

/// This owner loads only speaker_encoder.*. It does not retain a talker,
/// speech-tokenizer encoder, decoder, cached request or normalized embedding.
pub struct Encoder {
    config: Config,
    device: Device,
    dtype: DType,
    placement: Placement,
    frontend: Frontend,
    first: Tdnn,
    residuals: Vec<Residual>,
    aggregate: Tdnn,
    pool: Pool,
    output: ReflectConv,
    training: Option<clumsy_nn::VarStore>,
}
impl Encoder {
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(path, device, LoadOptions::default()).await
    }
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        Self::load_mode(path.as_ref(), device, options, Default::default()).await
    }
    /// Encode with frozen PEFT factors on the Base speaker's pointwise convolutions.
    pub async fn load_with_adapter(
        path: impl AsRef<Path>,
        device: Device,
        adapter: &clumsy_nn::peft::AdapterFile,
    ) -> Result<Self> {
        let (lora, factors) = adapter.read().await?;
        Self::load_mode(
            path.as_ref(),
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                lora: Some(lora),
                lora_factors: Some(factors),
                ..Default::default()
            },
        )
        .await
    }
    /// Train the dense ECAPA parameters (`None`) or adapters on the encoder's 1×1 convolutions.
    pub async fn load_for_training(
        path: impl AsRef<Path>,
        device: Device,
        lora: Option<clumsy_nn::LoraConfig>,
    ) -> Result<Self> {
        Self::load_mode(
            path.as_ref(),
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                mode: LoadMode::Training,
                lora,
                ..Default::default()
            },
        )
        .await
    }
    /// Train only the BF16 output projection using `format` in each forward. Export
    /// the speaker weights with `clumsy_nn::ExportRequest::Qat` in full mode;
    /// [`Self::load`] reopens the archive beside the original `config.json`.
    #[cfg(feature = "ggml")]
    pub async fn load_for_output_qat(
        path: impl AsRef<Path>,
        device: Device,
        format: clumsy_compute::encoding::QuantizedFormat,
    ) -> Result<Self> {
        Self::load_mode(
            path.as_ref(),
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                mode: LoadMode::Training,
                weight_qat: Box::new([OUTPUT.into()]),
                weight_qat_format: Some(format),
                ..Default::default()
            },
        )
        .await
    }
    async fn load_mode(
        path: &Path,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
    ) -> Result<Self> {
        let config = Config::from_checkpoint(crate::pretrained::checkpoint_sidecar(path)?)?;
        Self::from_archive_admitted(
            config,
            SourceArchive::open(path).await?,
            device,
            options,
            policy,
            |_| Ok(()),
        )
        .await
    }
    /// Header-only preflight for the dense Base synthesis checkpoint.
    pub fn source_dtype(source: &SourceArchive<'_>) -> Result<DType> {
        Self::archive_dtype(source, false)
    }
    fn archive_dtype(source: &SourceArchive<'_>, allow_packed_output: bool) -> Result<DType> {
        ensure!(!source.is_gguf(), "speaker encoder requires native safetensors");
        let state = source
            .has_schema(clumsy_nn::STATE_METADATA_KEY)
            .then(|| source.saved_state())
            .transpose()?;
        let names = source
            .tensors()
            .keys()
            .chain(state.iter().flat_map(|s| s.aliases.keys()));
        let mut dtype = None;
        for name in names.filter(|n| n.starts_with("speaker_encoder.")) {
            let scalar = if let Some(state) = &state {
                let info = state.state_info(name)?;
                if let Some(format) = info.encoding {
                    ensure!(
                        allow_packed_output
                            && name.as_ref() == "speaker_encoder.fc.weight"
                            && clumsy_nn::QuantizedType::has_decoder(format, info.dtype)
                            && info.dtype == DType::BF16
                            && info.name == *name
                            && !state.aliases.values().any(|target| target == name),
                        "unexpected packed speaker tensor: {name}"
                    );
                }
                info.dtype
            } else {
                source.tensor(name)?.tensor_dtype()?
            };
            ensure!(
                matches!(scalar, DType::F32 | DType::BF16),
                "speaker tensor {name} requires native F32 or BF16"
            );
            ensure!(
                dtype.is_none_or(|expected| scalar == expected),
                "speaker checkpoint contains mixed dtypes"
            );
            dtype = Some(scalar);
        }
        dtype.context("checkpoint has no speaker_encoder tensors")
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        Self::from_archive_admitted(config, source, device, options, Default::default(), |_| Ok(())).await
    }
    pub(crate) async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        config.validate()?;
        options.phase_memory.validate()?;
        ensure!(
            options.retained_host_bytes <= isize::MAX as u64,
            "speaker retained host usage exceeds addressable extent"
        );
        let dtype = Self::archive_dtype(&source, policy.mode == LoadMode::Inference && policy.lora.is_none())?;
        let policy = crate::ModelLoadOptions {
            weight_block_bytes: options.weight_block_bytes,
            phase_memory: options.phase_memory,
            retained_host_bytes: options.retained_host_bytes,
            progress: options.progress,
            ..policy
        };
        if let Some(progress) = &policy.progress {
            progress.clear_memory();
        }
        let loading = crate::model::ResidentLoading::new(&source, &device, &policy);
        let placement = Placement::from_archive(
            source.into_owned(),
            vec![PlacementOwner::new(
                "qwen3_tts_speaker",
                device.clone(),
                options.weight_budget,
            )],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        #[cfg(feature = "ggml")]
        if !policy.weight_qat.is_empty() {
            placement.configure_qat_projections(&policy.weight_qat, policy.weight_qat_format)?;
        }
        let v = placement.builder(dtype)?.pp("speaker_encoder");
        let first = Tdnn::load(
            v.pp("blocks.0"),
            config.mel_dim,
            config.enc_channels[0],
            config.enc_kernel_sizes[0],
            config.enc_dilations[0],
        )
        .await?;
        let last = config.enc_channels.len() - 1;
        let mut residuals = Vec::with_capacity(last - 1);
        for index in 1..last {
            residuals.push(Residual::load(v.pp(format!("blocks.{index}")), &config, index).await?);
        }
        let width = config.enc_channels[last];
        let aggregate = Tdnn::load(
            v.pp("mfa"),
            width,
            width,
            config.enc_kernel_sizes[last],
            config.enc_dilations[last],
        )
        .await?;
        let pool = Pool::load(v.pp("asp"), width, config.enc_attention_channels).await?;
        let output = ReflectConv::load(v.pp("fc"), width * 2, config.enc_dim, 1, 1).await?;
        let training = loading
            .materialize_admitted(&placement, None, || Ok(crate::decoder::StateSpec::default()), admit)
            .await?;
        // Frontend constants are created after request admission. Config::working_bytes
        // includes their live backing and construction temporaries.
        let frontend = Frontend::standard(&device).await?;
        if let Some(progress) = &policy.progress {
            progress.stage(crate::progress::LoadStage::Ready);
        }
        Ok(Self {
            config,
            device,
            dtype,
            placement,
            frontend,
            first,
            residuals,
            aggregate,
            pool,
            output,
            training,
        })
    }
    /// Trainable speaker parameters only; synthesis loads remain frozen.
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("speaker encoder was not loaded for training")?
            .parameters())
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    pub fn working_bytes(&self, samples: usize) -> Result<u64> {
        let dense = self.config.working_bytes(samples)?;
        if self.output.layer.pointwise_format().is_some() {
            // The decoded BF16 operand can overlap the CPU's widened convolution weight.
            let channels = self.config.enc_channels.last().expect("validated channels");
            return dense
                .checked_add(config::bytes(2, &[self.config.enc_dim, 2 * channels])?)
                .context("speaker workspace overflow");
        }
        Ok(dense)
    }
    /// Pure shape/owner/extent validation. Validate host samples for finiteness
    /// before upload when an application must reject before device acquisition.
    pub fn validate_waveform(&self, waveform: &Tensor, sample_rate: u32) -> Result<usize> {
        self.frontend.validate_waveform(waveform, sample_rate)?;
        self.config.validate_samples(waveform.numel(), sample_rate)
    }
    /// Native embedding `[enc_dim]`, with no L2 normalization or speaker-token
    /// lookup. The caller binds its serialized representation to this Base model.
    pub async fn encode(&self, waveform: &Tensor, sample_rate: u32) -> Result<Tensor> {
        self.encode_observed(waveform, sample_rate, |_, _| {}).await
    }
    pub async fn encode_observed(
        &self,
        waveform: &Tensor,
        sample_rate: u32,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.validate_waveform(waveform, sample_rate)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let features = self
                .frontend
                .extract_observed(waveform, sample_rate, &mut observe)
                .await?
                .to_dtype(self.dtype)
                .await?;
            self.forward_inner(&features, &mut observe).await?.squeeze(0)
        }
        .await;
        execution.finish().await?;
        result
    }
    /// Direct `[1,frames,128]` native-dtype boundary for independent encoder
    /// fixtures. Returns `[1,enc_dim]`; this bypasses waveform feature extraction.
    pub async fn forward_features_observed(
        &self,
        features: &Tensor,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        ensure!(
            features.rank() == 3
                && features.layout().dim(0) == 1
                && features.layout().dim(2) == self.config.mel_dim
                && features.dtype() == self.dtype
                && features.quantization().is_none()
                && !features.requires_grad()
                && features.device().same_device(&self.device.as_ref()),
            "speaker features require local native-dtype [1,frames,128]"
        );
        let frames = features.layout().dim(1);
        ensure!(
            frames > self.config.maximum_padding()? && frames <= MAX_SAMPLES / HOP_LENGTH,
            "speaker feature count is outside TDNN/context bounds"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.forward_inner(features, &mut observe).await;
        execution.finish().await?;
        result
    }
    async fn forward_inner(&self, features: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        observe("input", features);
        let mut hidden = self
            .first
            .forward(&features.transpose(1, 2)?, "blocks.0", observe)
            .await?;
        let mut states = Vec::with_capacity(self.residuals.len());
        for (index, residual) in self.residuals.iter().enumerate() {
            hidden = residual
                .forward(&hidden, &format!("blocks.{}", index + 1), observe)
                .await?;
            states.push(hidden.clone());
        }
        let hidden = shape::cat(&states, 1).await?;
        let hidden = self.aggregate.forward(&hidden, "mfa", observe).await?;
        let pooled = self.pool.forward(&hidden, observe).await?;
        let output = self.output.forward(&pooled, "fc", observe).await?.squeeze(2)?;
        observe("output", &output);
        Ok(output)
    }
}
