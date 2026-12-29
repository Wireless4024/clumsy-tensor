//! Full, untiled Qwen-Image 2.1 BF16 RGBA encoding and decoding.
//!
//! The image specialization operates on one CHW image or latent grid. The
//! original temporal flags still determine residual channel rearrangements, but no prior
//! frames or feature caches participate. Encoding and decoding have separate
//! resident owners; neither API accepts video.
// Adapted from Hugging Face Diffusers d9586a3dc62cce5091bdb7cff981d725f4a6dfe5.
// Copyright 2026 The Qwen Team and The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: Rust Tensor composition, resident decoder-only ownership, first-frame
// residual rearrangements, bounded single-head attention, and CHW RGBA output.
use super::source::ComponentSource;
use crate::image::product as extent;
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::ops::Clamp;
use clumsy_nn::{
    BF16,
    Conv2dConfig,
    ConvKernel,
    ConvOptions,
    DType,
    Device,
    LoadMode,
    Module,
    Placement,
    PlacementOwner,
    Result,
    SourceArchive,
    Tensor,
    VarBuilder,
    Weight,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::operation::spatial;
use serde::{
    Deserialize,
    Serialize,
};
use std::path::Path;

#[cfg(test)]
mod tests;

pub use encoder::Encoder;

use crate::ResidentOptions;

/// Original residual RGBA topology. Base widths may be reduced for seeded
/// qualification; the latent channels, resampling and output contract remain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Config {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    pub base_dim: usize,
    pub decoder_base_dim: Option<usize>,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub attn_scales: Vec<f64>,
    pub temperal_downsample: Vec<bool>,
    pub dropout: f64,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    pub is_residual: bool,
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_size: Option<usize>,
    pub scale_factor_temporal: usize,
    pub scale_factor_spatial: usize,
}
impl Config {
    pub fn from_json(json: serde_json::Value) -> Result<Self> {
        Ok(serde_json::from_value(json)?)
    }
    pub fn decoder_width(&self) -> usize {
        self.decoder_base_dim.unwrap_or(self.base_dim)
    }
    pub(super) fn supports(&self) -> Result<()> {
        ensure!(
            self.class_name == "AutoencoderKLQwenImage21",
            "expected AutoencoderKLQwenImage21"
        );
        ensure!(
            self.z_dim == 64
                && self.in_channels == 4
                && self.out_channels == 4
                && self.dim_mult == [1, 2, 4, 8, 8]
                && self.num_res_blocks == 2
                && self.temperal_downsample == [false, true, true, true]
                && self.is_residual
                && self.patch_size.is_none()
                && self.scale_factor_spatial == 16
                && self.scale_factor_temporal == 8
                && self.attn_scales.is_empty()
                && self.dropout == 0.,
            "VAE requires the original single-frame, residual, unpatched 16x RGBA topology"
        );
        Ok(())
    }

    /// Convert an RGBA canvas to CHW after validating the checkpoint topology.
    pub(super) fn latent_shape(&self, size: [usize; 2]) -> Result<[usize; 3]> {
        let scale = self.scale_factor_spatial;
        ensure!(
            size.iter().all(|&n| n > 0 && n.is_multiple_of(scale)),
            "VAE encoder expects one nonempty [4,H,W] RGBA image with sides divisible by sixteen"
        );
        Ok([self.z_dim, size[0] / scale, size[1] / scale])
    }
    pub(super) fn decoded_pixels(&self, tokens: usize) -> Result<usize> {
        let pixels = extent(&[tokens, self.scale_factor_spatial, self.scale_factor_spatial])?;
        extent(&[pixels, self.decoder_width(), 8, 4])?;
        Ok(pixels)
    }
    async fn statistics(&self, device: &Device) -> Result<(Tensor, Tensor)> {
        let stats = |values: &[f32]| {
            Tensor::from_slice(
                &values.iter().map(|&v| BF16::from_f32(v)).collect::<Vec<_>>(),
                &[1, self.z_dim, 1, 1],
            )
        };
        let mean = stats(&self.latents_mean)?.to_device(device).await?;
        let std = stats(&self.latents_std)?.to_device(device).await?;
        Ok((mean, std))
    }
    fn check_latent_statistics(&self) -> Result<()> {
        ensure!(
            self.latents_mean.len() == self.z_dim
                && self.latents_std.len() == self.z_dim
                && self
                    .latents_mean
                    .iter()
                    .all(|&v| v.is_finite() && BF16::from_f32(v).to_f32().is_finite())
                && self.latents_std.iter().all(|&v| v.is_finite()
                    && BF16::from_f32(v).to_f32().is_finite()
                    && BF16::from_f32(v).to_f32() > 0.),
            "VAE latent statistics must cover all channels and remain finite, with positive BF16 standard deviations"
        );
        Ok(())
    }
}

/// Bound each F32 attention score tensor by chunking query rows. Every query
/// still attends to all spatial keys in the one original head. Softmax and
/// matmul outputs can coexist, so this is not a total execution-memory budget.
#[derive(Clone, Copy, Debug)]
pub struct AttentionOptions {
    pub max_attention_score_bytes: usize,
}
impl Default for AttentionOptions {
    fn default() -> Self {
        Self {
            max_attention_score_bytes: 64 * 1024 * 1024,
        }
    }
}
impl AttentionOptions {
    pub(super) fn query_rows(self, tokens: usize) -> Result<usize> {
        let row_bytes = extent(&[tokens, size_of::<f32>()])?;
        ensure!(
            tokens > 0 && self.max_attention_score_bytes >= row_bytes,
            "VAE attention score limit must hold at least one complete key row"
        );
        Ok((self.max_attention_score_bytes / row_bytes).min(tokens))
    }
}

const CONFIG_METADATA_KEY: &str = "clumsy.qwen_image21_vae.config.v1";
const POST_QUANT: &str = "post_quant_conv";

pub(super) async fn component_source(location: ComponentSource<'_>) -> Result<(Config, SourceArchive<'static>)> {
    if location.weights.is_none() && location.config.is_file() {
        let source = SourceArchive::open(location.config).await?;
        let metadata = &source.saved_state()?.metadata;
        let config = metadata
            .get(CONFIG_METADATA_KEY)
            .context("prepared VAE artifact lacks configuration metadata")?;
        return Ok((Config::from_json(serde_json::from_str(config)?)?, source));
    }
    let config = Config::from_json(location.read_config()?)?;
    Ok((config, SourceArchive::open(location.weight_path(&[])?.as_ref()).await?))
}
fn observe_image(name: &str, x: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<()> {
    let shape = x.shape();
    observe(name, &x.reshape(&shape[1..])?);
    Ok(())
}
async fn dense_weight(v: &VarBuilder, shape: &[usize], name: &str) -> Result<Weight> {
    let weight = v.get_weight(shape, name, Default::default()).await?;
    ensure!(
        weight.quantization().is_none() && matches!(weight.dtype(), DType::BF16 | DType::F32),
        "VAE convolution, bias and normalization weights must be dense F32/BF16"
    );
    Ok(weight)
}

struct ObservedConv {
    name: Box<str>,
    layer: clumsy_nn::Conv,
}
impl ObservedConv {
    fn load(v: VarBuilder, input: usize, output: usize, kernel: usize) -> impl Future<Output = Result<Self>> {
        Self::load_with_config(
            v,
            input,
            output,
            kernel,
            Conv2dConfig {
                padding: [[kernel / 2; 2]; 2],
                ..Default::default()
            },
        )
    }
    async fn load_with_config(
        v: VarBuilder,
        input: usize,
        output: usize,
        kernel: usize,
        config: Conv2dConfig,
    ) -> Result<Self> {
        let options = ConvOptions {
            widen_cpu: true,
            pointwise_encoding: v.prefix() == POST_QUANT && kernel == 1,
            ..Default::default()
        };
        Ok(Self {
            name: v.prefix().into(),
            layer: clumsy_nn::Conv::load(input, output, ConvKernel::D2([kernel; 2], config), options, v).await?,
        })
    }
    async fn forward(&self, input: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let x = self.layer.forward_single(input).await?;
        observe_image(&self.name, &x, observe)?;
        Ok(x)
    }
}
struct ChannelNorm {
    name: String,
    gamma: Weight,
    channels: usize,
}
impl ChannelNorm {
    async fn load(v: VarBuilder, channels: usize, images: bool) -> Result<Self> {
        let shape = if images {
            vec![channels, 1, 1]
        } else {
            vec![channels, 1, 1, 1]
        };
        Ok(Self {
            name: v.prefix().to_owned(),
            gamma: dense_weight(&v, &shape, "gamma").await?,
            channels,
        })
    }
    async fn forward(&self, x: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        // Upstream F.normalize clamps the L2 norm, then casts before multiplying
        // by sqrt(C) and gamma. Its Python scalar uses F32 working arithmetic.
        let f = x.to_dtype(DType::F32).await?;
        let norm = f
            .sqr()
            .await?
            .sum(1, true)
            .await?
            .sqrt()
            .await?
            .apply(Clamp::new(1e-12f32, f32::INFINITY)?)
            .await?;
        let normalized = f.div(&norm).await?.to_dtype(DType::BF16).await?;
        let scaled = normalized
            .to_dtype(DType::F32)
            .await?
            .mul_scalar((self.channels as f64).sqrt() as f32)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let gamma = self.gamma.acquire().await?;
        let output = scaled.mul(&gamma.reshape(&[1, self.channels, 1, 1])?).await?;
        let output = output.add_scalar(BF16::ZERO).await?;
        gamma.finish().await?;
        observe_image(&self.name, &output, observe)?;
        Ok(output)
    }
}
struct Residual {
    name: String,
    norm1: ChannelNorm,
    conv1: ObservedConv,
    norm2: ChannelNorm,
    conv2: ObservedConv,
    shortcut: Option<ObservedConv>,
}
impl Residual {
    async fn load(v: VarBuilder, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            name: v.prefix().to_owned(),
            norm1: ChannelNorm::load(v.pp("norm1"), input, false).await?,
            conv1: ObservedConv::load(v.pp("conv1"), input, output, 3).await?,
            norm2: ChannelNorm::load(v.pp("norm2"), output, false).await?,
            conv2: ObservedConv::load(v.pp("conv2"), output, output, 3).await?,
            shortcut: if input == output {
                None
            } else {
                Some(ObservedConv::load(v.pp("conv_shortcut"), input, output, 1).await?)
            },
        })
    }
    async fn forward(&self, x: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let identity = match &self.shortcut {
            Some(conv) => conv.forward(x, observe).await?,
            None => x.clone(),
        };
        let x = self.norm1.forward(x, observe).await?.silu().await?;
        let x = self.conv1.forward(&x, observe).await?;
        let x = self.norm2.forward(&x, observe).await?.silu().await?;
        let x = self.conv2.forward(&x, observe).await?.add(&identity).await?;
        observe_image(&self.name, &x, observe)?;
        Ok(x)
    }
}
struct Attention {
    name: String,
    channels: usize,
    norm: ChannelNorm,
    qkv: ObservedConv,
    proj: ObservedConv,
}
impl Attention {
    async fn load(v: VarBuilder, channels: usize) -> Result<Self> {
        Ok(Self {
            name: v.prefix().to_owned(),
            channels,
            norm: ChannelNorm::load(v.pp("norm"), channels, true).await?,
            qkv: ObservedConv::load(v.pp("to_qkv"), channels, extent(&[channels, 3])?, 1).await?,
            proj: ObservedConv::load(v.pp("proj"), channels, channels, 1).await?,
        })
    }
    async fn forward(
        &self,
        x: &Tensor,
        options: AttentionOptions,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let shape = x.shape();
        let (height, width, channels) = (shape[2], shape[3], self.channels);
        let tokens = height * width;
        let rows = options.query_rows(tokens)?;
        let hidden = self.norm.forward(x, observe).await?;
        let qkv = self
            .qkv
            .forward(&hidden, observe)
            .await?
            .permute(&[0, 2, 3, 1])?
            .contiguous()
            .await?
            .reshape(&[tokens, channels * 3])?;
        // One noncausal head, including the original width 1152. Scaling each
        // F32 operand keeps the same mathematical scale without a dense mask.
        let scale = (channels as f64).powf(-0.25) as f32;
        let query = qkv
            .narrow(1, 0, channels)?
            .to_dtype(DType::F32)
            .await?
            .mul_scalar(scale)
            .await?;
        let key = qkv
            .narrow(1, channels, channels)?
            .to_dtype(DType::F32)
            .await?
            .mul_scalar(scale)
            .await?
            .transpose(0, 1)?;
        let value = qkv.narrow(1, channels * 2, channels)?.to_dtype(DType::F32).await?;
        let mut chunks = Vec::new();
        for start in (0..tokens).step_by(rows) {
            let query = query.narrow(0, start, rows.min(tokens - start))?;
            let scores = query.matmul(&key, None).await?;
            let probabilities = scores.softmax(-1).await?;
            let output = probabilities.matmul(&value, None).await?.to_dtype(DType::BF16).await?;
            // Complete this chunk before submitting another so pending native
            // work cannot retain an unbounded queue of score allocations.
            output.device().synchronize().await?;
            chunks.push(output);
        }
        let hidden = shape::cat(&chunks, 0)
            .await?
            .reshape(&[1, height, width, channels])?
            .permute(&[0, 3, 1, 2])?
            .contiguous()
            .await?;
        let output = self.proj.forward(&hidden, observe).await?.add(x).await?;
        observe_image(&self.name, &output, observe)?;
        Ok(output)
    }
}

/// Exact DupUp3D first-frame channel/pixel rearrangement, including the temporal
/// slice. Using the same reshape path for every stage preserves the channel
/// selection when the output width is halved.
async fn duplicate_upsample(x: &Tensor, output: usize, temporal: usize) -> Result<Tensor> {
    let shape = x.shape();
    let (input, height, width) = (shape[1], shape[2], shape[3]);
    let repeats = output * temporal * 4 / input;
    x.contiguous()
        .await?
        .reshape(&[input, 1, height, width])?
        .broadcast_as(&[input, repeats, height, width])?
        .contiguous()
        .await?
        .reshape(&[output, temporal, 2, 2, height, width])?
        .permute(&[0, 1, 4, 2, 5, 3])?
        .contiguous()
        .await?
        .reshape(&[output, temporal, height * 2, width * 2])?
        .narrow(1, temporal - 1, 1)?
        .contiguous()
        .await?
        .reshape(&[1, output, height * 2, width * 2])
}
struct UpBlock {
    name: String,
    resnets: Vec<Residual>,
    upsample: Option<ObservedConv>,
    channels: usize,
    temporal: usize,
}
impl UpBlock {
    async fn load(v: VarBuilder, input: usize, output: usize, upsample: bool, temporal: usize) -> Result<Self> {
        let mut resnets = Vec::new();
        for i in 0..3 {
            resnets.push(
                Residual::load(
                    v.pp(format!("resnets.{i}")),
                    if i == 0 { input } else { output },
                    output,
                )
                .await?,
            );
        }
        Ok(Self {
            name: v.prefix().to_owned(),
            resnets,
            channels: output,
            temporal,
            upsample: if upsample {
                Some(ObservedConv::load(v.pp("upsampler.resample.1"), output, output, 3).await?)
            } else {
                None
            },
        })
    }
    async fn forward(&self, input: &Tensor, observe: &mut impl FnMut(&str, &Tensor)) -> Result<Tensor> {
        let mut x = input.clone();
        for block in &self.resnets {
            x = block.forward(&x, observe).await?;
        }
        if let Some(conv) = &self.upsample {
            let shape = x.shape();
            // At exactly 2x, nearest and nearest-exact both select floor(i/2).
            x = spatial::upsample_nearest2d(&x.to_dtype(DType::F32).await?, [shape[2] * 2, shape[3] * 2])
                .await?
                .to_dtype(DType::BF16)
                .await?;
            observe_image(&format!("{}.upsampler.resample.0", self.name), &x, observe)?;
            x = conv.forward(&x, observe).await?;
            let shortcut = duplicate_upsample(input, self.channels, self.temporal).await?;
            observe_image(&format!("{}.avg_shortcut", self.name), &shortcut, observe)?;
            x = x.add(&shortcut).await?;
        }
        observe_image(&self.name, &x, observe)?;
        Ok(x)
    }
}

/// Pack four equal, normalized F32 planes into interleaved RGBA8 for encoding.
/// Non-finite channels return an error; finite values outside `[0, 1]` saturate.
pub fn rgba8_from_planar(values: &[f32]) -> Result<Vec<u8>> {
    ensure!(values.len().is_multiple_of(4), "expected four equal RGBA planes");
    let pixels = values.len() / 4;
    let mut bytes = Vec::with_capacity(values.len());
    for pixel in 0..pixels {
        for channel in 0..4 {
            let value = values[channel * pixels + pixel];
            ensure!(
                value.is_finite(),
                "non-finite RGBA value at pixel {pixel}, channel {channel}"
            );
            bytes.push((value * 255.).round() as u8);
        }
    }
    Ok(bytes)
}

// Keep the inherent file, archive and training entry points identical. Each
// direction declares its own groups and selects its own source dtype key.
macro_rules! component {
    ($name:ident, $kind:literal, $kernel:literal) => {
        impl $name {
            /// Export just this first-frame component and its configuration to a new
            /// BF16 artifact. The source weights must all be dense F32 or all BF16.
            /// No model is materialized. `buffer_bytes` bounds the read/cast buffer
            /// (minimum four bytes); metadata is separate. Reopen with [`Self::load`].
            pub async fn prepare(
                source: impl AsRef<Path>,
                destination: impl AsRef<Path>,
                buffer_bytes: usize,
            ) -> Result<clumsy_nn::ExportReport> {
                let (config, source) = component_source(ComponentSource::new(source.as_ref())).await?;
                ensure!(
                    !source.is_gguf(),
                    "VAE requires Diffusers/native safetensors names"
                );
                let dtype = match source.tensors().get($kernel) {
                    Some(tensor) => tensor.tensor_dtype()?,
                    None => source.saved_state()?.state_info($kernel)?.dtype,
                };
                ensure!(
                    matches!(dtype, DType::F32 | DType::BF16),
                    "VAE preparation requires dense F32/BF16 source weights"
                );
                let metadata = std::collections::BTreeMap::from([(
                    CONFIG_METADATA_KEY.to_owned(),
                    std::rc::Rc::from(serde_json::to_string(&config)?),
                )]);
                // Resolve validates the declared groups' logical weight footprint even
                // for deferred residency. Export never acquires/materializes them; its
                // only payload allocation is the caller-bounded read/cast buffer.
                let placement =
                    Placement::from_archive(source, vec![PlacementOwner::new("vae", Device::Cpu, u64::MAX)])?;
                let model = Self::declare(config, placement, Device::Cpu, dtype, &Default::default()).await?;
                model.placement.resolve(Some(&clumsy_nn::PlacementProfile {
                    default_residency: clumsy_nn::Residency::Deferred,
                    ..Default::default()
                }))?;
                model
                    .placement
                    .export(
                        destination,
                        clumsy_nn::ExportRequest::Bf16 {
                            buffer_bytes,
                            metadata: &metadata,
                        },
                    )
                    .await
            }
            pub fn load(directory: impl AsRef<Path>, device: Device) -> impl Future<Output = Result<Self>> {
                Self::load_with_options(directory, device, ResidentOptions::default())
            }
            /// Train the dense first-frame component or adapters on its 1×1 convolutions.
            pub async fn load_for_training(
                directory: impl AsRef<Path>,
                device: Device,
                lora: Option<clumsy_nn::LoraConfig>,
            ) -> Result<Self> {
                let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
                Self::from_archive_admitted(
                    config,
                    source,
                    device,
                    ResidentOptions::default(),
                    crate::model::ComponentWeights {
                        mode: LoadMode::Training,
                        lora,
                        ..Default::default()
                    },
                    |_| Ok(()),
                )
                .await
            }
            pub async fn load_with_options(
                directory: impl AsRef<Path>,
                device: Device,
                options: ResidentOptions,
            ) -> Result<Self> {
                options.reset();
                let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
                Self::from_archive(config, source, device, options).await
            }
            pub async fn from_archive(
                config: Config,
                source: SourceArchive<'_>,
                device: Device,
                options: ResidentOptions,
            ) -> Result<Self> {
                Self::from_archive_admitted(config, source, device, options, Default::default(), |_| Ok(())).await
            }
            pub(in crate::qwen::image2_1) async fn from_archive_admitted(
                config: Config,
                source: SourceArchive<'_>,
                device: Device,
                options: ResidentOptions,
                policy: crate::model::ComponentWeights,
                admit: impl FnOnce(&Placement) -> Result<()>,
            ) -> Result<Self> {
                let load = options.begin(policy.mode)?;
                ensure!(
                    !source.is_gguf(),
                    "VAE requires Diffusers/native safetensors names"
                );
                load.component("vae", source, &device)?
                    .load(
                        &policy,
                        admit,
                        async |placement| {
                            Self::declare(config, placement, device, DType::BF16, &policy)
                                .await
                                .context(concat!(
                                    "declaring BF16 VAE weights; use ",
                                    stringify!($name),
                                    "::prepare for an original F32 checkpoint"
                                ))
                        },
                        |model| &mut model.training,
                    )
                    .await
            }
            pub fn config(&self) -> &Config {
                &self.config
            }
            pub fn device(&self) -> &Device {
                &self.device
            }
            pub fn placement(&self) -> &Placement {
                &self.placement
            }
            /// Trainable weights or selected factors. Inference loads remain frozen.
            pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
                Ok(self
                    .training
                    .as_ref()
                    .context(concat!("VAE ", $kind, " was not loaded for training"))?
                    .parameters())
            }
        }
    };
}
component!(Decoder, "decoder", "post_quant_conv.weight");
mod encoder;

/// Resident first-frame decoder. Encoder and unused temporal-convolution weights
/// in a full upstream archive are not materialized. Only unadapted inference
/// accepts a packed post-quantization projection.
pub struct Decoder {
    config: Config,
    device: Device,
    placement: Placement,
    training: Option<clumsy_nn::VarStore>,
    post_quant: ObservedConv,
    input: ObservedConv,
    mid_before: Residual,
    attention: Attention,
    mid_after: Residual,
    up: Vec<UpBlock>,
    norm: ChannelNorm,
    output: ObservedConv,
}
impl Decoder {
    /// Decode with frozen, separately saved LoRA factors on the decoder's 1×1
    /// channel projections. A/B are matrices in the layout written by
    /// `clumsy_nn::peft::save`; the convolution weights and bias stay dense.
    pub async fn load_with_adapter(
        directory: impl AsRef<Path>,
        device: Device,
        adapter: &clumsy_nn::peft::AdapterFile,
    ) -> Result<Self> {
        let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
        let (lora, factors) = adapter.read().await?;
        Self::from_archive_admitted(
            config,
            source,
            device,
            ResidentOptions::default(),
            crate::model::ComponentWeights {
                lora: Some(lora),
                lora_factors: Some(factors),
                ..Default::default()
            },
            |_| Ok(()),
        )
        .await
    }
    /// Train only the BF16 `post_quant_conv.weight` master through encoded
    /// channel rows. Bias and all other decoder weights remain frozen.
    #[cfg(feature = "ggml")]
    pub async fn load_for_post_quant_qat(
        directory: impl AsRef<Path>,
        device: Device,
        format: clumsy_compute::encoding::QuantizedFormat,
    ) -> Result<Self> {
        let (config, source) = component_source(ComponentSource::new(directory.as_ref())).await?;
        Self::from_archive_admitted(
            config,
            source,
            device,
            ResidentOptions::default(),
            crate::model::ComponentWeights {
                mode: LoadMode::Training,
                weight_qat: Box::new([POST_QUANT.into()]),
                weight_qat_format: Some(format),
                ..Default::default()
            },
            |_| Ok(()),
        )
        .await
    }
    /// Write a self-contained decoder with its config, packed kernel and unchanged
    /// decoder weights. Reopen with [`Self::load`]; no training state is needed.
    #[cfg(feature = "ggml")]
    pub async fn save_weight_qat(&self, path: impl AsRef<Path>) -> Result<clumsy_nn::ExportReport> {
        let metadata = std::collections::BTreeMap::from([(
            CONFIG_METADATA_KEY.to_owned(),
            serde_json::to_string(&self.config)?.into(),
        )]);
        self.placement
            .export(
                path.as_ref(),
                clumsy_nn::ExportRequest::Qat {
                    mode: clumsy_nn::QatExport::Full,
                    metadata: &metadata,
                },
            )
            .await
    }
    async fn declare(
        config: Config,
        placement: Placement,
        device: Device,
        dtype: DType,
        policy: &crate::model::ComponentWeights,
    ) -> Result<Self> {
        config.supports()?;
        let v = placement.builder(dtype)?;
        let width = config.decoder_width();
        let widest = extent(&[width, 8])?;
        ensure!(width > 0, "VAE decoder needs a positive channel width");
        let (post_quant, input, norm, output) = v
            .with_group("input_output", async |v| {
                let post_quant = ObservedConv::load(v.pp(POST_QUANT), config.z_dim, config.z_dim, 1).await?;
                config.check_latent_statistics()?;
                Ok((
                    post_quant,
                    ObservedConv::load(v.pp("decoder.conv_in"), config.z_dim, widest, 3).await?,
                    ChannelNorm::load(v.pp("decoder.norm_out"), width, false).await?,
                    ObservedConv::load(v.pp("decoder.conv_out"), width, 4, 3).await?,
                ))
            })
            .await?;
        ensure!(
            post_quant.layer.weight().quantization().is_none()
                || (policy.mode == LoadMode::Inference && policy.lora.is_none()),
            "a packed VAE decoder is for unadapted inference; train from the dense BF16 source"
        );
        let (mid_before, attention, mid_after) = v
            .pp("decoder.mid_block")
            .with_group("mid", async |v| {
                Ok((
                    Residual::load(v.pp("resnets.0"), widest, widest).await?,
                    Attention::load(v.pp("attentions.0"), widest).await?,
                    Residual::load(v.pp("resnets.1"), widest, widest).await?,
                ))
            })
            .await?;
        let mut up = Vec::new();
        let widths = [8, 8, 8, 4, 2, 1];
        for i in 0..5 {
            up.push(
                v.pp(format!("decoder.up_blocks.{i}"))
                    .with_group("upsample_block", async |v| {
                        UpBlock::load(
                            v,
                            width * widths[i],
                            width * widths[i + 1],
                            i < 4,
                            if i < 3 { 2 } else { 1 },
                        )
                        .await
                    })
                    .await?,
            );
        }
        Ok(Self {
            config,
            device,
            placement,
            training: None,
            post_quant,
            input,
            mid_before,
            attention,
            mid_after,
            up,
            norm,
            output,
        })
    }
    /// Decode a normalized BF16 latent grid `[64,H,W]` into an independently owned
    /// BF16 RGBA tensor `[4,16H,16W]` in `[0,1]`, preserving alpha. No compositing,
    /// tiling, encoding, temporal cache or batch dimension is implicit.
    pub async fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        self.decode_with_options(latents, AttentionOptions::default()).await
    }
    pub async fn decode_with_options(&self, latents: &Tensor, options: AttentionOptions) -> Result<Tensor> {
        self.decode_observed(latents, options, |_, _| {}).await
    }
    /// Observe CHW intermediates, including unclamped `decoder.conv_out`,
    /// `decoded` in `[-1,1]`, and `rgba` in `[0,1]`. Retaining observations extends
    /// their allocation lifetimes and increases execution memory.
    pub async fn decode_observed(
        &self,
        latents: &Tensor,
        options: AttentionOptions,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        ensure!(
            latents.quantization().is_none() && latents.dtype() == DType::BF16,
            "VAE input must be dense BF16"
        );
        ensure!(
            latents.device().same_device(&self.device.as_ref()),
            "VAE input belongs to another device"
        );
        let shape = latents.shape();
        ensure!(
            shape.len() == 3 && shape[0] == self.config.z_dim && shape[1] > 0 && shape[2] > 0,
            "VAE expects one nonempty [64,H,W] latent grid"
        );
        let tokens = extent(&shape[1..])?;
        options.query_rows(tokens)?;
        for &side in &shape[1..] {
            ensure!(
                u32::try_from(extent(&[side, self.config.scale_factor_spatial])?).is_ok(),
                "VAE output side exceeds u32"
            );
        }
        self.config.decoded_pixels(tokens)?;
        crate::vision::execute(
            &self.placement,
            &self.device,
            self.forward_inner(latents, options, &mut observe),
        )
        .await
    }
    async fn forward_inner(
        &self,
        latents: &Tensor,
        options: AttentionOptions,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let shape = latents.shape();
        let (mean, std) = self.config.statistics(&self.device).await?;
        let mut x = latents
            .contiguous()
            .await?
            .reshape(&[1, self.config.z_dim, shape[1], shape[2]])?
            .mul(&std)
            .await?
            .add(&mean)
            .await?;
        observe_image("denormalized", &x, observe)?;
        x = self.post_quant.forward(&x, observe).await?;
        x = self.input.forward(&x, observe).await?;
        x = self.mid_before.forward(&x, observe).await?;
        x = self.attention.forward(&x, options, observe).await?;
        x = self.mid_after.forward(&x, observe).await?;
        for block in &self.up {
            x = block.forward(&x, observe).await?;
        }
        x = self.norm.forward(&x, observe).await?.silu().await?;
        x = self.output.forward(&x, observe).await?;
        x = x.apply(Clamp::new(BF16::from_f32(-1.), BF16::ONE)?).await?;
        observe_image("decoded", &x, observe)?;
        let half = BF16::from_f32(0.5);
        let rgba = x
            .mul_scalar(half)
            .await?
            .add_scalar(half)
            .await?
            .apply(Clamp::new(BF16::ZERO, BF16::ONE)?)
            .await?;
        observe_image("rgba", &rgba, observe)?;
        let scale = self.config.scale_factor_spatial;
        rgba.reshape(&[self.config.out_channels, shape[1] * scale, shape[2] * scale])
    }
}
