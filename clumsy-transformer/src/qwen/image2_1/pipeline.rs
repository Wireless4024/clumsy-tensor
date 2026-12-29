//! Serial Image 2.1 conditioning, cached denoising and RGBA decoding.
//!
//! The request owns each heavy component only for its execution phase. Weight
//! admission uses the ordinary loader plus carried tensors, planned outputs,
//! prefix K/V and caller-declared workspace. Availability is a snapshot, not a
//! reservation or a claim about undeclared activation memory or process RSS.
use super::{
    Prompt,
    PromptProcessor,
    dit,
    encode_images_prompt,
    encode_prompt,
    scheduler,
    vae,
};
use crate::ResidentOptions;
use crate::image::{
    ImagePlan,
    product,
};
use crate::qwen::qwen3_vl::{
    self,
    TextEncoder,
    vision,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Placement,
    Result,
    SourceArchive,
    Tensor,
    memory::AllocationMemory,
    resource::{
        Arena,
        Bundle,
        Report,
    },
};
use std::path::Path;

mod reference;
pub use super::source::ComponentSource;
pub use reference::{
    MAX_REFERENCE_SIDE,
    ReferencePixels,
};

/// Component configuration and captured file handles, without a model.
/// Files must remain immutable. Forks reuse the opened generation, not a later
/// pathname lookup. The pipeline rejects in-memory archives before forking.
pub struct Checkpoint<C> {
    pub config: C,
    pub weights: SourceArchive<'static>,
}

/// Metadata and captured sources retained between requests. Native Q8_0 encoder
/// and DiT archives can replace `weights`; the VAE requires dense BF16 weights.
pub struct Sources {
    pub processor: PromptProcessor,
    pub text_encoder: Checkpoint<qwen3_vl::Config>,
    text_encoder_adapter: Option<clumsy_nn::peft::AdapterFile>,
    pub transformer: Checkpoint<dit::Config>,
    pub decoder: Checkpoint<vae::Config>,
    pub scheduler: scheduler::Config,
    pub vision: Option<VisionSource>,
}

/// Independent visual weights and processor metadata for image editing.
pub struct VisionSource {
    pub checkpoint: Checkpoint<vision::VisionConfig>,
    pub processor: vision::ImageProcessor,
}
/// Which request input failed before device execution.
#[derive(Debug)]
pub enum PrepareError {
    Configuration(anyhow::Error),
    Image(anyhow::Error),
    Prompt(anyhow::Error),
}
impl From<PrepareError> for anyhow::Error {
    fn from(error: PrepareError) -> Self {
        match error {
            PrepareError::Configuration(e) | PrepareError::Image(e) | PrepareError::Prompt(e) => e,
        }
    }
}

struct PromptPlan {
    prompt: Prompt,
    images: Option<ImagePlan>,
}
enum Input<'a> {
    Raw(&'a str),
    Prepared(PromptPlan),
}

// A legal VAE canvas can still give an odd or oversized DiT grid. Both
// target noise and encoded references must fit the denoiser.
pub(super) fn latent_grid(vae: &vae::Config, size: [usize; 2]) -> Result<([usize; 3], usize)> {
    let shape @ [_, height, width] = vae.latent_shape(size)?;
    let rows = dit::Config::latent_rows([height, width]).context("invalid Image 2.1 latent grid")?;
    Ok((shape, rows))
}

/// One device-independent request. Keep the captured checkpoints, tokenizer
/// output and ordered pixels together so a plan cannot run on another model.
pub struct PreparedRequest {
    sources: Sources,
    plan: PromptPlan,
    references: Box<[ReferencePixels]>,
    options: GenerateOptions,
}
impl PreparedRequest {
    /// BF16 noise shape for a canvas in height, width order, checked against
    /// both the VAE scale and the denoiser's target grid before allocation.
    pub fn latent_shape(&self, size: [usize; 2]) -> Result<[usize; 3]> {
        Ok(latent_grid(&self.sources.decoder.config, size)?.0)
    }
    /// Execute the captured request once, without reopening or tokenizing it.
    pub async fn run_observed(
        self,
        device: Device,
        loading: ResidentOptions,
        denoiser_adapter: Option<dit::LoraAdapter>,
        latents: Tensor,
        observe: impl FnMut(Event) -> Result<()>,
    ) -> Result<Tensor> {
        let mut pipeline = Pipeline {
            sources: self.sources,
            device,
            loading,
            denoiser_adapter,
        };
        let references = (!self.references.is_empty()).then_some(&*self.references);
        pipeline
            .run_observed(Input::Prepared(self.plan), references, latents, self.options, observe)
            .await
    }
}

impl PromptProcessor {
    fn prepare_prompt(
        &self,
        prompt: &str,
        references: &[ReferencePixels],
        max_tokens: usize,
        vision: Option<&vision::ImageProcessor>,
    ) -> std::result::Result<PromptPlan, PrepareError> {
        if references.is_empty() {
            let prompt = self.prepare(prompt, max_tokens).map_err(PrepareError::Prompt)?;
            return Ok(PromptPlan { prompt, images: None });
        }
        let vision = vision
            .context("image edits require visual encoder weights")
            .map_err(PrepareError::Configuration)?;
        let sizes: Vec<_> = references.iter().map(ReferencePixels::size).collect();
        let plan = vision.plan(&sizes).map_err(PrepareError::Image)?;
        if !plan.images().iter().map(|image| image.resized_size).eq(sizes) {
            return Err(PrepareError::Image(anyhow::anyhow!(
                "reference geometry would be resized by the visual processor"
            )));
        }
        let rows: Vec<_> = plan.images().iter().map(|image| image.visual_rows).collect();
        let prompt = self
            .prepare_images(prompt, max_tokens, &rows)
            .map_err(PrepareError::Prompt)?;
        Ok(PromptPlan {
            prompt,
            images: Some(plan),
        })
    }
}

impl Sources {
    fn validate(&self) -> Result<()> {
        for (component, archive) in [
            ("text_encoder", &self.text_encoder.weights),
            ("transformer", &self.transformer.weights),
            ("decoder", &self.decoder.weights),
        ] {
            ensure!(
                archive.is_file_backed(),
                "Image 2.1 pipeline requires file-backed {component} weights"
            );
        }
        qwen3_vl::supports(&self.text_encoder.config)?;
        self.transformer.config.supports()?;
        self.decoder.config.supports()?;
        // Standalone decoder inference can materialize a packed output-channel
        // row. The serving pipeline admits only dense BF16 VAE operands.
        let archive = &self.decoder.weights;
        if archive.has_schema(clumsy_nn::STATE_METADATA_KEY) {
            let inventory = archive.saved_state()?;
            let kernel = inventory.state_info("post_quant_conv.weight")?;
            ensure!(
                kernel.dtype == DType::BF16 && kernel.encoding.is_none(),
                "Image 2.1 pipeline requires dense BF16 VAE weights"
            );
        }
        self.scheduler.supports()?;
        ensure!(
            self.text_encoder.config.embedding.hidden_size == self.transformer.config.context_in_dim,
            "Image 2.1 text and transformer feature widths differ"
        );
        ensure!(
            self.transformer.config.in_channels == self.transformer.config.out_channels
                && self.transformer.config.out_channels == self.decoder.config.z_dim,
            "Image 2.1 transformer and decoder latent channels differ"
        );
        if let Some(vision) = &self.vision {
            vision.checkpoint.config.supports()?;
            ensure!(
                vision.checkpoint.weights.is_file_backed(),
                "Image 2.1 pipeline requires file-backed vision weights"
            );
            vision.checkpoint.config.validate_processor(&vision.processor)?;
            let tower = &vision.checkpoint.config.tower;
            ensure!(
                tower.merger.out_hidden_size == self.text_encoder.config.embedding.hidden_size,
                "Image 2.1 vision and text feature widths differ"
            );
            ensure!(
                tower.deepstack_visual_indexes.len() <= self.text_encoder.config.decoder.num_hidden_layers,
                "Qwen3-VL DeepStack outputs exceed text layer count"
            );
            ensure!(
                (vision.checkpoint.config.image_token_id as usize) < self.text_encoder.config.embedding.vocab_size,
                "Qwen3-VL image token is outside the vocabulary"
            );
            ensure!(
                tower.patch_size == 16 && tower.merger.spatial_merge_size == 2,
                "Image 2.1 reference conditioning requires 16-pixel patches and 2x2 visual merging"
            );
        }
        Ok(())
    }

    /// Prepare a single generation (no references) or edit before acquiring a
    /// device. Reusable, device-bound callers can use [`Pipeline`] directly.
    pub fn prepare_request(
        self,
        prompt: &str,
        references: Vec<ReferencePixels>,
        options: GenerateOptions,
    ) -> std::result::Result<PreparedRequest, PrepareError> {
        let plan = self.prepare_prompt(prompt, &references, options.max_tokens)?;
        self.validate().map_err(PrepareError::Configuration)?;
        Ok(PreparedRequest {
            sources: self,
            plan,
            references: references.into_boxed_slice(),
            options,
        })
    }
    fn prepare_prompt(
        &self,
        prompt: &str,
        references: &[ReferencePixels],
        max_tokens: usize,
    ) -> std::result::Result<PromptPlan, PrepareError> {
        let max_tokens = max_tokens.min(self.text_encoder.config.decoder.max_position_embeddings);
        self.processor.prepare_prompt(
            prompt,
            references,
            max_tokens,
            self.vision.as_ref().map(|source| &source.processor),
        )
    }

    /// Open independent component locations. `decoder` also accepts an artifact
    /// explicitly produced by [`vae::Decoder::prepare`]. No weights are loaded.
    pub async fn open(
        processor: impl AsRef<Path>,
        text_encoder: impl AsRef<Path>,
        transformer: impl AsRef<Path>,
        decoder: impl AsRef<Path>,
        scheduler: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::open_components(
            processor,
            ComponentSource::new(text_encoder.as_ref()),
            ComponentSource::new(transformer.as_ref()),
            ComponentSource::new(decoder.as_ref()),
            scheduler,
        )
        .await
    }

    /// Resolve each component before opening its weights. An explicit weight
    /// source never opens or requires an unused original archive beside its config.
    pub async fn open_components(
        processor: impl AsRef<Path>,
        text_encoder: ComponentSource<'_>,
        transformer: ComponentSource<'_>,
        decoder: ComponentSource<'_>,
        scheduler: impl AsRef<Path>,
    ) -> Result<Self> {
        let processor = PromptProcessor::load(processor)?;
        let text_config = qwen3_vl::Config::from_json(text_encoder.read_config()?)?;
        let text_weights =
            qwen3_vl::weight_source(&text_config, text_encoder.weights.unwrap_or(text_encoder.config)).await?;
        let (dit_config, dit_weights) = dit::component_source(transformer).await?;
        let (vae_config, vae_weights) = vae::component_source(decoder).await?;
        Ok(Self {
            processor,
            text_encoder: Checkpoint {
                config: text_config,
                weights: text_weights,
            },
            text_encoder_adapter: None,
            transformer: Checkpoint {
                config: dit_config,
                weights: dit_weights,
            },
            decoder: Checkpoint {
                config: vae_config,
                weights: vae_weights,
            },
            scheduler: scheduler::Config::load(scheduler)?,
            vision: None,
        })
    }

    /// Capture frozen PEFT factors for the language backbone only. Their values
    /// load during conditioning and are released with the encoder.
    pub fn with_text_encoder_adapter(mut self, adapter: clumsy_nn::peft::AdapterFile) -> Result<Self> {
        self.text_encoder.config.validate_text_adapter(&adapter)?;
        self.text_encoder_adapter = Some(adapter);
        Ok(self)
    }

    /// Add dense BF16 Qwen3-VL visual weights without opening or loading the
    /// language weights stored beside them. The configuration is the full
    /// Qwen3-VL wrapper; the processor directory contains its pixel settings.
    pub async fn with_vision(mut self, processor: impl AsRef<Path>, source: ComponentSource<'_>) -> Result<Self> {
        let config = vision::VisionConfig::from_json(source.read_config()?)?;
        config.supports()?;
        let processor = vision::ImageProcessor::load(processor)?;
        config.validate_processor(&processor)?;
        let weights = SourceArchive::open(source.weights.unwrap_or(source.config)).await?;
        self.vision = Some(VisionSource {
            checkpoint: Checkpoint { config, weights },
            processor,
        });
        Ok(self)
    }
}

/// Extra simultaneous activation/workspace backing on the execution device.
/// These reserves exclude the separately charged handoffs, outputs and prefix
/// K/V. Zero declares no extra coverage; it does not mean execution uses none.
#[derive(Clone, Copy, Debug, Default)]
pub struct Workspace {
    pub vision: u64,
    pub text_encoder: u64,
    pub reference_encoding: u64,
    pub denoising: u64,
    pub decoding: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub steps: usize,
    pub max_prefix_cache_bytes: usize,
    pub workspace: Workspace,
    pub encode: vae::AttentionOptions,
    pub decode: vae::AttentionOptions,
}
impl GenerateOptions {
    /// Original 40-step schedule, with an explicit retained prefix payload cap.
    pub fn new(max_prefix_cache_bytes: usize) -> Self {
        Self {
            max_tokens: 8192,
            steps: 40,
            max_prefix_cache_bytes,
            workspace: Workspace::default(),
            encode: vae::AttentionOptions::default(),
            decode: vae::AttentionOptions::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Vision,
    Conditioning,
    ReferenceEncoding,
    Denoising,
    Decoding,
}
impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Self::Vision => "vision",
            Self::Conditioning => "conditioning",
            Self::ReferenceEncoding => "reference_encoding",
            Self::Denoising => "denoising",
            Self::Decoding => "decoding",
        }
    }
}
/// Owned observations contain no tensor, placement or execution owner. An
/// observer may stop the request by returning an error; cleanup still completes.
#[derive(Clone, Debug)]
pub enum Event {
    Admitted {
        phase: Phase,
        bundle: Bundle,
        report: Report,
    },
    Loaded {
        phase: Phase,
        weight_bytes: u64,
        memory: Option<AllocationMemory>,
    },
    Step {
        completed: usize,
        total: usize,
        prefix_bytes: usize,
    },
    Released {
        phase: Phase,
        memory: Option<AllocationMemory>,
    },
}

/// One same-device serial request owner. No resident component or prefix survives
/// a call. `&mut self` excludes overlapping calls through this owner; unrelated
/// users of the physical device still require caller-level coordination.
pub struct Pipeline {
    sources: Sources,
    device: Device,
    loading: ResidentOptions,
    denoiser_adapter: Option<dit::LoraAdapter>,
}
impl Pipeline {
    pub fn new(sources: Sources, device: Device, loading: ResidentOptions) -> Result<Self> {
        sources.validate()?;
        loading.phase_memory.validate()?;
        Ok(Self {
            sources,
            device,
            loading,
            denoiser_adapter: None,
        })
    }
    /// Apply the adapter only during the denoising phase. The pipeline retains
    /// the file source, not resident adapter factors, between requests.
    pub fn with_denoiser_adapter(mut self, adapter: dit::LoraAdapter) -> Self {
        self.denoiser_adapter = Some(adapter);
        self
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Distilled checkpoints prescribe the whole trajectory; base checkpoints
    /// support a request-selected number of steps.
    pub fn fixed_steps(&self) -> Option<usize> {
        self.sources.scheduler.sample_sigmas.as_ref().map(|s| s.len())
    }
    /// Consume a uniquely owned dense BF16 initial latent grid and return owned
    /// BF16 RGBA `[4,16H,16W]` in `[0,1]`. No random initialization, CFG, dtype/device
    /// round trip, extra latent normalization or output encoding is implicit.
    pub async fn generate(&mut self, prompt: &str, latents: Tensor, options: GenerateOptions) -> Result<Tensor> {
        self.generate_observed(prompt, latents, options, |_| Ok(())).await
    }
    pub async fn generate_observed(
        &mut self,
        prompt: &str,
        latents: Tensor,
        options: GenerateOptions,
        observe: impl FnMut(Event) -> Result<()>,
    ) -> Result<Tensor> {
        self.run_observed(Input::Raw(prompt), None, latents, options, observe)
            .await
    }
    /// Edit a nonempty ordered reference list using the same independent initial
    /// latent grid and schedule as generation. Each image retains its own visual
    /// geometry and reference attention segment. The supplied RGBA8 pixels are
    /// already sized; both encoders consume that geometry without another
    /// resize. Components load and release serially: vision, text, VAE encoder,
    /// DiT, VAE decoder.
    pub async fn edit_images(
        &mut self,
        prompt: &str,
        references: &[ReferencePixels],
        latents: Tensor,
        options: GenerateOptions,
    ) -> Result<Tensor> {
        self.edit_images_observed(prompt, references, latents, options, |_| Ok(()))
            .await
    }
    pub async fn edit_images_observed(
        &mut self,
        prompt: &str,
        references: &[ReferencePixels],
        latents: Tensor,
        options: GenerateOptions,
        observe: impl FnMut(Event) -> Result<()>,
    ) -> Result<Tensor> {
        self.run_observed(Input::Raw(prompt), Some(references), latents, options, observe)
            .await
    }
    async fn run_observed(
        &mut self,
        input: Input<'_>,
        references: Option<&[ReferencePixels]>,
        latents: Tensor,
        options: GenerateOptions,
        mut observe: impl FnMut(Event) -> Result<()>,
    ) -> Result<Tensor> {
        // This guard outlives the inner future and all its component owners.
        // Cancellation drains their stream-ordered frees before this borrow ends.
        let mut cleanup = Cleanup(Some(&self.device));
        // A loader may fail its own preflight before the first Admitted event.
        let mut stage = "initializing";
        let result = self
            .generate_inner(input, references, latents, options, &mut observe, &mut stage)
            .await;
        let drained = self.device.synchronize().await;
        if drained.is_ok() {
            cleanup.0 = None;
        }
        drained.and(result).map_err(|error| {
            if error.is::<clumsy_nn::resource::Denied>() || clumsy_tensor::memory::is_memory_pressure(&error) {
                error.context(format!("image {stage} on {}", self.device))
            } else {
                error
            }
        })
    }
    async fn generate_inner(
        &self,
        input: Input<'_>,
        references: Option<&[ReferencePixels]>,
        latents: Tensor,
        options: GenerateOptions,
        observe: &mut impl FnMut(Event) -> Result<()>,
        stage: &mut &'static str,
    ) -> Result<Tensor> {
        // The input has moved into this future before waiting, so it also drops
        // before the outer cleanup guard on cancellation of this first wait.
        self.device.synchronize().await?;
        if let Some(references) = references {
            ensure!(
                !references.is_empty(),
                "Image 2.1 editing requires at least one reference"
            );
        }
        let references = references.unwrap_or_default();
        ensure!(
            latents.dtype() == DType::BF16 && latents.quantization().is_none() && !latents.requires_grad(),
            "Image 2.1 initial latents must be dense BF16 inference tensors"
        );
        ensure!(
            latents.is_storage_unique(),
            "Image 2.1 initial latents must have unique storage ownership"
        );
        ensure!(
            !latents.storage().is_read_only(),
            "Image 2.1 initial latents require an independent copy of read-only storage"
        );
        ensure!(
            latents.device().same_device(&self.device.as_ref()),
            "Image 2.1 initial latents belong to another device"
        );
        let vae = &self.sources.decoder.config;
        let shape = latents.shape();
        ensure!(
            shape.len() == 3 && shape[0] == vae.z_dim,
            "Image 2.1 expects [64,H,W] initial latents"
        );
        self.sources.scheduler.schedule(shape[1], shape[2], options.steps)?;
        let area = product(&shape[1..])?;
        options.decode.query_rows(area)?;
        let pixels = vae.decoded_pixels(area)?;
        for reserve in [
            options.workspace.vision,
            options.workspace.text_encoder,
            options.workspace.reference_encoding,
            options.workspace.denoising,
            options.workspace.decoding,
        ] {
            ensure!(
                reserve <= isize::MAX as u64,
                "Image 2.1 workspace exceeds addressable byte extent"
            );
        }
        let PromptPlan {
            prompt: prepared,
            images: reference_plan,
        } = match input {
            Input::Raw(prompt) => self.sources.prepare_prompt(prompt, references, options.max_tokens)?,
            Input::Prepared(plan) => {
                self.loading.phase_memory.validate()?;
                plan
            }
        };
        let rows = prepared.conditioning_tokens().len();
        ensure!(
            prepared.image_ranges().len() == references.len(),
            "reference prompt span count mismatch"
        );
        let reference_shapes: Vec<_> = references
            .iter()
            .zip(prepared.image_ranges())
            .map(|(reference, slots)| {
                let start = slots
                    .start
                    .checked_sub(prepared.system_tokens())
                    .context("reference precedes conditioning")?;
                let end = slots
                    .end
                    .checked_sub(prepared.system_tokens())
                    .context("reference precedes conditioning")?;
                let ([_, height, width], rows) = latent_grid(vae, reference.size())?;
                options.encode.query_rows(rows)?;
                Ok(dit::ReferenceShape {
                    slots: start..end,
                    geometry: [height, width],
                })
            })
            .collect::<Result<_>>()?;
        let prefix_bytes = self
            .sources
            .transformer
            .config
            .references_prefix_cache_bytes(rows, &reference_shapes)?;
        ensure!(
            prefix_bytes <= options.max_prefix_cache_bytes,
            "Image 2.1 prefix needs {prefix_bytes} bytes, limit is {}",
            options.max_prefix_cache_bytes
        );
        let conditioning_bytes = bytes(&[rows, self.sources.transformer.config.context_in_dim, 2])?;
        let latent_bytes = bytes(&[vae.z_dim, area, 2])?;
        let rgba_bytes = bytes(&[vae.out_channels, pixels, 2])?;
        let reference_host_bytes = references.iter().try_fold(0u64, |total, reference| {
            total
                .checked_add(reference.rgba().len() as u64)
                .context("reference RGBA extent overflow")
        })?;
        let reference_upload_bytes = reference_host_bytes
            .checked_mul(4)
            .context("reference upload extent overflow")?;
        let largest_reference_upload = references
            .iter()
            .map(|reference| reference.rgba().len() as u64)
            .max()
            .unwrap_or(0)
            .checked_mul(4)
            .context("reference upload extent overflow")?;
        let reference_latent_bytes = reference_shapes.iter().try_fold(0u64, |total, reference| {
            total
                .checked_add(bytes(&[vae.z_dim, reference.geometry[0], reference.geometry[1], 2])?)
                .context("reference latent extent overflow")
        })?;
        let visual_bytes = if let (Some(plan), Some(vision)) = (&reference_plan, &self.sources.vision) {
            let visual_rows = plan.images.iter().try_fold(0usize, |total, image| {
                total
                    .checked_add(image.visual_rows)
                    .context("reference visual extent overflow")
            })?;
            bytes(&[
                visual_rows,
                vision.checkpoint.config.tower.merger.out_hidden_size,
                1 + vision.checkpoint.config.tower.deepstack_visual_indexes.len(),
                2,
            ])?
        } else {
            0
        };
        let features = if let Some(plan) = reference_plan {
            let source = self.sources.vision.as_ref().context("missing visual source")?;
            *stage = Phase::Vision.name();
            let encoder = vision::VisionEncoder::from_archive_admitted(
                source.checkpoint.config.clone(),
                source.checkpoint.weights.fork(),
                self.device.clone(),
                self.loading.clone(),
                Default::default(),
                |placement| {
                    self.admit(
                        Phase::Vision,
                        placement,
                        &[
                            ("initial_latents", latents.storage().num_bytes() as u64, true),
                            ("visual_pixels", plan.output_bytes as u64, false),
                            ("visual_features", visual_bytes, false),
                            ("workspace", options.workspace.vision, false),
                        ],
                        reference_host_bytes,
                        reference_upload_bytes,
                        observe,
                    )
                },
            )
            .await?;
            self.loaded(Phase::Vision, encoder.placement(), observe)?;
            let rgb = references
                .iter()
                .map(ReferencePixels::rgb)
                .collect::<Result<Vec<_>>>()?;
            let pixels = source.processor.prepare_planned(&rgb, &self.device, plan).await?;
            let features = encoder.encode_images(&pixels).await?;
            drop(pixels);
            drop(encoder);
            self.released(Phase::Vision, observe).await?;
            features
        } else {
            Vec::new()
        };

        *stage = Phase::Conditioning.name();
        let encoder = TextEncoder::from_archive_admitted(
            self.sources.text_encoder.config.clone(),
            self.sources.text_encoder.weights.fork(),
            self.device.clone(),
            self.loading.clone(),
            qwen3_vl::TextLoad::Inference(self.sources.text_encoder_adapter.as_ref()),
            |placement| {
                self.admit(
                    Phase::Conditioning,
                    placement,
                    &[
                        ("initial_latents", latents.storage().num_bytes() as u64, true),
                        ("visual_features", visual_bytes, true),
                        ("conditioning", conditioning_bytes, false),
                        ("workspace", options.workspace.text_encoder, false),
                    ],
                    reference_host_bytes,
                    0,
                    observe,
                )
            },
        )
        .await?;
        self.loaded(Phase::Conditioning, encoder.placement(), observe)?;
        let conditioning = if !features.is_empty() {
            encode_images_prompt(&encoder, &features, prepared).await?
        } else {
            encode_prompt(&encoder, prepared).await?
        };
        self.device.synchronize().await?;
        drop(encoder);
        drop(features);
        self.released(Phase::Conditioning, observe).await?;

        let reference_latents = if !references.is_empty() {
            *stage = Phase::ReferenceEncoding.name();
            let encoder = vae::Encoder::from_archive_admitted(
                self.sources.decoder.config.clone(),
                self.sources.decoder.weights.fork(),
                self.device.clone(),
                self.loading.clone(),
                Default::default(),
                |placement| {
                    self.admit(
                        Phase::ReferenceEncoding,
                        placement,
                        &[
                            ("initial_latents", latents.storage().num_bytes() as u64, true),
                            (
                                "conditioning",
                                conditioning.hidden_states().storage().num_bytes() as u64,
                                true,
                            ),
                            ("reference_pixels", largest_reference_upload, false),
                            ("reference_latents", reference_latent_bytes, false),
                            ("workspace", options.workspace.reference_encoding, false),
                        ],
                        reference_host_bytes,
                        largest_reference_upload,
                        observe,
                    )
                },
            )
            .await?;
            self.loaded(Phase::ReferenceEncoding, encoder.placement(), observe)?;
            let mut encoded = Vec::with_capacity(references.len());
            for reference in references {
                let pixels = reference.tensor(&self.device).await?;
                encoded.push(encoder.encode_with_options(&pixels, options.encode).await?);
                drop(pixels);
            }
            drop(encoder);
            self.released(Phase::ReferenceEncoding, observe).await?;
            encoded
        } else {
            Vec::new()
        };

        *stage = Phase::Denoising.name();
        let transformer = dit::Transformer::from_archive_admitted(
            self.sources.transformer.config.clone(),
            self.sources.transformer.weights.fork(),
            self.device.clone(),
            self.loading.clone(),
            match &self.denoiser_adapter {
                Some(adapter) => adapter.inference().await?,
                None => Default::default(),
            },
            |placement| {
                self.admit(
                    Phase::Denoising,
                    placement,
                    &[
                        (
                            "conditioning",
                            conditioning.hidden_states().storage().num_bytes() as u64,
                            true,
                        ),
                        ("latents", latents.storage().num_bytes() as u64, true),
                        ("reference_latents", reference_latent_bytes, true),
                        ("next_latents", latent_bytes, false),
                        ("prefix_kv", prefix_bytes as u64, false),
                        ("workspace", options.workspace.denoising, false),
                    ],
                    reference_host_bytes,
                    0,
                    observe,
                )
            },
        )
        .await?;
        self.loaded(Phase::Denoising, transformer.placement(), observe)?;
        ensure!(
            conditioning.image_ranges().len() == reference_latents.len(),
            "retained reference span count mismatch"
        );
        let dit_references: Vec<_> = reference_latents
            .iter()
            .zip(conditioning.image_ranges())
            .map(|(latents, slots)| dit::ReferenceImage {
                latents,
                slots: slots.clone(),
            })
            .collect();
        let session = scheduler::DenoisingSession::new_with_references(
            &transformer,
            conditioning.hidden_states(),
            &dit_references,
            latents,
            &self.sources.scheduler,
            options.steps,
        )?;
        let mut session = session.with_prefix_cache(options.max_prefix_cache_bytes)?;
        while !session.state().is_complete() {
            session.advance().await?;
            observe(Event::Step {
                completed: session.state().step_index(),
                total: options.steps,
                prefix_bytes: session.prefix_cache().map_or(0, |cache| cache.retained_bytes()),
            })?;
        }
        let latents = session.into_latents();
        drop(dit_references);
        drop(transformer);
        drop(conditioning);
        drop(reference_latents);
        self.released(Phase::Denoising, observe).await?;

        *stage = Phase::Decoding.name();
        let decoder = vae::Decoder::from_archive_admitted(
            self.sources.decoder.config.clone(),
            self.sources.decoder.weights.fork(),
            self.device.clone(),
            self.loading.clone(),
            Default::default(),
            |placement| {
                self.admit(
                    Phase::Decoding,
                    placement,
                    &[
                        ("latents", latents.storage().num_bytes() as u64, true),
                        ("rgba", rgba_bytes, false),
                        ("workspace", options.workspace.decoding, false),
                    ],
                    reference_host_bytes,
                    0,
                    observe,
                )
            },
        )
        .await?;
        self.loaded(Phase::Decoding, decoder.placement(), observe)?;
        let rgba = decoder.decode_with_options(&latents, options.decode).await?;
        drop(decoder);
        drop(latents);
        self.released(Phase::Decoding, observe).await?;
        Ok(rgba)
    }
    fn admit(
        &self,
        phase: Phase,
        placement: &Placement,
        state: &[(&str, u64, bool)],
        reference_host_bytes: u64,
        reference_upload_bytes: u64,
        observe: &mut impl FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        let mut bundle = placement.resource_bundle()?;
        let mut live = Vec::new();
        let mut backing = Vec::new();
        let staging = placement.transfer_staging_bytes(&self.device)?;
        if staging != 0 {
            backing.push(bundle.backing("request/transfer_staging", Arena::Host { pinned: true }, staging));
        }
        for &(name, bytes, resident) in state {
            let id = bundle.backing(format!("request/{name}"), Arena::on(&self.device)?, bytes);
            backing.push(id);
            if resident {
                live.push(id);
            }
        }
        let host = bundle.backing(
            "request/caller_host",
            Arena::Host { pinned: false },
            self.loading.retained_host_bytes,
        );
        backing.push(host);
        live.push(host);
        if reference_host_bytes != 0 {
            let pixels = bundle.backing(
                "request/reference_rgba8",
                Arena::Host { pinned: false },
                reference_host_bytes,
            );
            backing.push(pixels);
            live.push(pixels);
        }
        if reference_upload_bytes != 0 {
            // Vision preparation carries every image; VAE encoding retains all
            // RGBA inputs but converts only the current reference to F32.
            backing.push(bundle.backing(
                "request/reference_upload",
                Arena::Host { pinned: false },
                reference_upload_bytes,
            ));
        }
        bundle.component("request", backing)?;
        let report = bundle.evaluate(
            &[clumsy_nn::resource::Phase::new(phase.name(), bundle.all_components())],
            &live,
            self.loading.phase_memory,
            |selector| placement.resource_capacity(selector),
        )?;
        if let Some(progress) = &self.loading.progress {
            progress.memory(bundle.clone(), report.clone());
        }
        report.require()?;
        observe(Event::Admitted { phase, bundle, report })
    }
    fn loaded(&self, phase: Phase, placement: &Placement, observe: &mut impl FnMut(Event) -> Result<()>) -> Result<()> {
        observe(Event::Loaded {
            phase,
            weight_bytes: placement.stats()?.resident_weight_bytes.values().sum(),
            memory: self.device.allocation_memory()?,
        })
    }
    async fn released(&self, phase: Phase, observe: &mut impl FnMut(Event) -> Result<()>) -> Result<()> {
        self.device.synchronize().await?;
        observe(Event::Released {
            phase,
            memory: self.device.allocation_memory()?,
        })
    }
}

fn bytes(shape: &[usize]) -> Result<u64> {
    Ok(product(shape)? as u64)
}

struct Cleanup<'a>(Option<&'a Device>);
impl Drop for Cleanup<'_> {
    fn drop(&mut self) {
        let Some(device) = self.0 else {
            return;
        };
        if let Err(error) = clumsy_nn::drain_owner(device) {
            log::error!("Image 2.1 request cleanup: {error:#}");
        }
    }
}
