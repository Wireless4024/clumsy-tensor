//! Fixed-code F32 waveform decoding for Qwen3-TTS Tokenizer 12 Hz.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts_tokenizer_v2.py.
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
// Changes: checked host codes, native F32 storage, normal resident placement,
// scoped weight leases, generic tensor operations and observable intermediates.
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::ops::Clamp;
use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    VarBuilder,
    Weight,
};
use std::path::Path;
mod config;
mod layers;
mod stream;
mod transformer;
use config::extent;
pub use config::{
    Codes,
    Config,
    DecoderConfig,
    TransformerConfig,
};
use layers::{
    ConvNeXt,
    Snake,
    StreamingConv,
    VocoderBlock,
};
pub use stream::DecodeStream;
use transformer::Transformer;

/// Resident file-backed loading. Phase memory covers model/loading backing;
/// execution tensors and retained observations require additional memory.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub weight_budget: u64,
    pub weight_block_bytes: Option<u64>,
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    pub retained_host_bytes: u64,
    pub progress: Option<crate::progress::LoadProgress>,
}
impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            weight_budget: u64::MAX,
            weight_block_bytes: crate::ModelLoadOptions::default().weight_block_bytes,
            phase_memory: Default::default(),
            retained_host_bytes: 0,
            progress: None,
        }
    }
}

/// Resident waveform decoder. It loads only executed `decoder.*`
/// weights from an ordinary standalone or nested `speech_tokenizer` archive.
/// `decode` is stateless; `stream` creates independent bounded causal state.
/// Neither entry point generates text-conditioned speech codes.
#[derive(Debug)]
pub struct Decoder {
    config: Config,
    device: Device,
    placement: Placement,
    quantizer: Quantizer,
    pre_conv: StreamingConv,
    transformer: Transformer,
    upsample: Vec<(StreamingConv, ConvNeXt)>,
    input: StreamingConv,
    blocks: Vec<VocoderBlock>,
    activation: Snake,
    output: StreamingConv,
    training: Option<clumsy_nn::VarStore>,
}
impl Decoder {
    pub(super) fn validate_source(source: &SourceArchive<'_>) -> Result<()> {
        ensure!(
            !source.is_gguf(),
            "the codec requires native safetensors names and dense F32 storage"
        );
        let state = source
            .has_schema(clumsy_nn::STATE_METADATA_KEY)
            .then(|| source.saved_state())
            .transpose()?;
        let mut names = source
            .tensors()
            .keys()
            .chain(state.iter().flat_map(|s| s.aliases.keys()))
            .filter(|name| name.starts_with("decoder."))
            .peekable();
        ensure!(names.peek().is_some(), "checkpoint has no decoder tensors");
        for name in names {
            let dense_f32 = if let Some(state) = &state {
                let info = state.state_info(name)?;
                info.dtype == DType::F32 && info.encoding.is_none()
            } else {
                source.tensor(name)?.tensor_dtype()? == DType::F32
            };
            ensure!(dense_f32, "codec tensor {name} must have dense F32 storage");
        }
        Ok(())
    }

    /// Load a tokenizer directory, or a safetensors file/index with adjacent
    /// config.json. For a TTS bundle, pass its `speech_tokenizer` directory.
    pub async fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        Self::load_with_options(path, device, LoadOptions::default()).await
    }
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        Self::load_mode(path.as_ref(), device, options, Default::default()).await
    }
    /// Decode with frozen PEFT factors on top of the original F32 codec checkpoint.
    /// In a TTS bundle, `path` is the `speech_tokenizer` directory, not the talker root.
    pub async fn load_with_adapter(
        path: impl AsRef<Path>,
        device: Device,
        adapter: &clumsy_nn::peft::AdapterFile,
    ) -> Result<Self> {
        let (config, factors) = adapter.read().await?;
        Self::load_mode(
            path.as_ref(),
            device,
            LoadOptions::default(),
            crate::ModelLoadOptions {
                lora: Some(config),
                lora_factors: Some(factors),
                ..Default::default()
            },
        )
        .await
    }
    /// Train the dense F32 decoder or only selected Linear and 1×1 convolution adapters on offline waveform losses.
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
    async fn load_mode(
        path: &Path,
        device: Device,
        options: LoadOptions,
        policy: crate::ModelLoadOptions,
    ) -> Result<Self> {
        let config = Config::from_json(crate::pretrained::checkpoint_sidecar(path)?)?;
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
        config.supports()?;
        options.phase_memory.validate()?;
        ensure!(
            options.retained_host_bytes <= isize::MAX as u64,
            "retained host usage exceeds addressable extent"
        );
        Self::validate_source(&source)?;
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
                "qwen3_tts_codec",
                device.clone(),
                options.weight_budget,
            )],
        )?;
        if let Some(config) = &policy.lora {
            placement.configure_lora(config)?;
        }
        let mut model = Self::declare(config, placement, device).await?;
        model.training = loading
            .materialize_admitted(
                &model.placement,
                None,
                || Ok(crate::decoder::StateSpec::default()),
                admit,
            )
            .await?;
        if let Some(progress) = &policy.progress {
            progress.stage(crate::progress::LoadStage::Ready);
        }
        Ok(model)
    }
    async fn declare(config: Config, placement: Placement, device: Device) -> Result<Self> {
        let v = placement.builder(DType::F32)?.pp("decoder");
        let c = &config.decoder_config;
        let quantizer = Quantizer::load(v.pp("quantizer"), c).await?;
        let pre_conv =
            StreamingConv::causal(v.pp("pre_conv.conv"), c.codebook_dim, c.latent_dim, 3, 1, 1, true).await?;
        let transformer = Transformer::load(v.pp("pre_transformer"), &c.transformer, &c.rope, c.latent_dim).await?;
        let mut upsample = Vec::new();
        for (i, &ratio) in c.upsampling_ratios.iter().enumerate() {
            upsample.push((
                StreamingConv::transpose(
                    v.pp(format!("upsample.{i}.0.conv")),
                    c.latent_dim,
                    c.latent_dim,
                    ratio,
                    ratio,
                )
                .await?,
                ConvNeXt::load(v.pp(format!("upsample.{i}.1")), c.latent_dim).await?,
            ));
        }
        let input = StreamingConv::causal(v.pp("decoder.0.conv"), c.latent_dim, c.decoder_dim, 7, 1, 1, true).await?;
        ensure!(
            c.decoder_dim > 0 && c.decoder_dim.is_multiple_of(16),
            "TTS vocoder width must halve evenly in four stages"
        );
        let mut blocks = Vec::new();
        for (i, &rate) in c.upsample_rates.iter().enumerate() {
            blocks.push(VocoderBlock::load(v.pp(format!("decoder.{}.block", i + 1)), c.decoder_dim >> i, rate).await?);
        }
        let width = c.decoder_dim >> c.upsample_rates.len();
        let activation = Snake::load(v.pp("decoder.5"), width).await?;
        let output = StreamingConv::causal(v.pp("decoder.6.conv"), width, 1, 7, 1, 1, true).await?;
        Ok(Self {
            config,
            device,
            placement,
            quantizer,
            pre_conv,
            transformer,
            upsample,
            input,
            blocks,
            activation,
            output,
            training: None,
        })
    }
    /// Selected A/B factors in adapter mode. Full-weight training includes codebook
    /// lookup weights, not the discrete IDs.
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("codec decoder was not loaded for training")?
            .parameters())
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    pub fn output_sample_rate(&self) -> u32 {
        self.config.output_sample_rate
    }

    /// Return F32 `[batch, 1, frames * 1920]` on the model's device, clamped to
    /// [-1,1]. No resampling, persistent KV state or audio history is retained.
    pub async fn decode(&self, codes: &Codes) -> Result<Tensor> {
        self.decode_observed(codes, |_, _| {}).await
    }
    /// Observation tensors retain their full batch axes. Keeping clones extends
    /// allocation lifetimes and can use substantially more memory than decoding.
    pub async fn decode_observed(&self, codes: &Codes, mut observe: impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        self.validate_codes(codes)?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.decode_inner(codes, &mut observe).await;
        execution.finish().await?;
        result
    }
    fn validate_codes(&self, codes: &Codes) -> Result<()> {
        let c = &self.config.decoder_config;
        ensure!(
            codes.quantizers == c.num_quantizers,
            "codec requires exactly {} codebooks",
            c.num_quantizers
        );
        ensure!(
            codes.frames <= c.transformer.max_position_embeddings,
            "codec frame count exceeds positional capacity"
        );
        ensure!(
            codes.values.iter().all(|&id| (id as usize) < c.codebook_size),
            "codec ID is outside its codebook"
        );
        extent(&[codes.batch, codes.frames, 1920, c.decoder_dim / 16])?;
        extent(&[
            codes.batch,
            c.transformer.num_attention_heads,
            codes.frames,
            codes.frames,
        ])?;
        Ok(())
    }
    async fn decode_inner(&self, codes: &Codes, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let x = self.quantizer.forward(codes, &self.device, observe).await?;
        observe("quantizer", &x);
        let x = self.pre_conv.forward(&x).await?;
        observe("pre_conv", &x);
        let mut x = self
            .transformer
            .forward(&x.transpose(1, 2)?.contiguous().await?, observe)
            .await?
            .transpose(1, 2)?
            .contiguous()
            .await?;
        for (i, (conv, next)) in self.upsample.iter().enumerate() {
            x = conv.forward(&x).await?;
            observe(&format!("upsample.{i}.0"), &x);
            x = next.forward(&x, &format!("upsample.{i}.1"), observe).await?;
        }
        x = self.input.forward(&x).await?;
        observe("decoder.0", &x);
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &format!("decoder.{}", i + 1), observe).await?;
        }
        x = self.activation.forward(&x).await?;
        observe("decoder.5", &x);
        x = self.output.forward(&x).await?;
        observe("decoder.6", &x);
        x = x.apply(Clamp::new(-1f32, 1f32)?).await?;
        observe("waveform", &x);
        Ok(x)
    }
}

async fn dense_weight(v: &VarBuilder, shape: &[usize], name: &str) -> Result<Weight> {
    let weight = v.get_weight(shape, name, Default::default()).await?;
    ensure!(
        weight.quantization().is_none() && weight.dtype() == DType::F32,
        "codec weights must be dense F32"
    );
    Ok(weight)
}

#[derive(Debug)]
struct Codebook {
    sum: Weight,
    usage: Weight,
    width: usize,
}
impl Codebook {
    async fn load(v: VarBuilder, bins: usize, width: usize) -> Result<Self> {
        v.with_group("codebook", async |v| {
            Ok(Self {
                sum: dense_weight(&v, &[bins, width], "embedding_sum").await?,
                usage: dense_weight(&v, &[bins], "cluster_usage").await?,
                width,
            })
        })
        .await
    }
    async fn forward(&self, ids: &[u32], batch: usize, frames: usize, device: &Device) -> Result<Tensor> {
        let ids = Tensor::from_slice_on(ids, &[ids.len()], device).await?;
        let sum = self.sum.acquire().await?;
        let usage = self.usage.acquire().await?;
        let result = async {
            let table = sum
                .div(&usage.apply(Clamp::new(1e-5f32, f32::INFINITY)?).await?.unsqueeze(1)?)
                .await?;
            table.index_select(&ids, 0).await?.reshape(&[batch, frames, self.width])
        }
        .await;
        sum.finish().await?;
        usage.finish().await?;
        result
    }
}
#[derive(Debug)]
struct Quantizer {
    books: Vec<Codebook>,
    first: StreamingConv,
    rest: StreamingConv,
}
impl Quantizer {
    async fn load(v: VarBuilder, c: &DecoderConfig) -> Result<Self> {
        ensure!(
            c.codebook_dim > 0 && c.codebook_dim.is_multiple_of(2),
            "TTS quantizer requires two equal channel halves"
        );
        ensure!(
            (1..u32::MAX as usize).contains(&c.codebook_size),
            "invalid TTS codebook size"
        );
        let mut books = Vec::new();
        for i in 0..c.num_quantizers {
            let name = if i == 0 {
                "rvq_first.vq.layers.0._codebook".to_owned()
            } else {
                format!("rvq_rest.vq.layers.{}._codebook", i - 1)
            };
            books.push(Codebook::load(v.pp(name), c.codebook_size, c.codebook_dim / 2).await?);
        }
        Ok(Self {
            books,
            first: StreamingConv::causal(
                v.pp("rvq_first.output_proj"),
                c.codebook_dim / 2,
                c.codebook_dim,
                1,
                1,
                1,
                false,
            )
            .await?,
            rest: StreamingConv::causal(
                v.pp("rvq_rest.output_proj"),
                c.codebook_dim / 2,
                c.codebook_dim,
                1,
                1,
                1,
                false,
            )
            .await?,
        })
    }
    async fn forward(&self, codes: &Codes, device: &Device, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let mut first = None;
        let mut rest: Option<Tensor> = None;
        for (i, book) in self.books.iter().enumerate() {
            let mut ids = Vec::with_capacity(codes.batch * codes.frames);
            for b in 0..codes.batch {
                let offset = (b * codes.quantizers + i) * codes.frames;
                ids.extend_from_slice(&codes.values[offset..offset + codes.frames]);
            }
            let x = book.forward(&ids, codes.batch, codes.frames, device).await?;
            let name = if i == 0 {
                "quantizer.rvq_first.vq.layers.0".to_owned()
            } else {
                format!("quantizer.rvq_rest.vq.layers.{}", i - 1)
            };
            observe(&name, &x);
            let x = x.transpose(1, 2)?.contiguous().await?;
            if i == 0 {
                let x = self.first.forward(&x).await?;
                observe("quantizer.rvq_first.output_proj", &x);
                first = Some(x);
            } else {
                rest = Some(if let Some(previous) = rest {
                    previous.add(&x).await?
                } else {
                    x
                });
            }
        }
        let rest = self.rest.forward(&rest.context("missing acoustic codebooks")?).await?;
        observe("quantizer.rvq_rest.output_proj", &rest);
        first.context("missing semantic codebook")?.add(&rest).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::{
        TensorMut,
        VarStore,
    };

    #[clumsy_compute_macros::test]
    async fn decoder_alias_checks_its_backing_storage() -> Result<()> {
        let input = Tensor::from_slice_on(&[1f32; 32], &[1, 32], &Device::Cpu).await?;
        let name = "decoder.pre_conv.conv.weight";
        for dtype in [DType::F32, DType::BF16] {
            let store = VarStore::new();
            store.insert_parameter("shared", TensorMut::copy(&input.to_dtype(dtype).await?).await?)?;
            store.alias(name, "shared")?;
            let bytes = store.to_safetensors().await?;
            let result = Decoder::validate_source(&SourceArchive::from_bytes(&bytes)?);
            if dtype == DType::F32 {
                result?;
            } else {
                assert!(result.unwrap_err().to_string().contains(name));
            }
        }
        #[cfg(feature = "ggml")]
        {
            let store = VarStore::new();
            store.insert_quantized_parameter(
                "shared",
                clumsy_tensor::quantized::quantize_weight_training(&input, clumsy_nn::QuantizedFormat::Q8_0).await?,
            )?;
            store.alias(name, "shared")?;
            let bytes = store.to_safetensors().await?;
            let err = Decoder::validate_source(&SourceArchive::from_bytes(&bytes)?).unwrap_err();
            assert!(err.to_string().contains(name), "{err:#}");
        }
        Ok(())
    }
}
