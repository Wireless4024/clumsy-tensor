//! Direct image transport and cleanup-owned children of admitted chat tools.
use super::*;

pub(super) const TOOL_PNG_LIMIT: usize = 2 * 1024 * 1024;
// Conversion/encoding backing for one 512-square image; component, latent and
// prefix allocations remain covered by the pipeline's separate phase checks.
pub(super) const TOOL_WORKSPACE_BYTES: u64 = 17 * 1024 * 1024;

#[cfg(feature = "image-io")]
pub(super) struct GeneratedImage {
    pub png: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub steps: usize,
    pub created: i64,
}
#[cfg(not(feature = "image-io"))]
pub(super) struct GeneratedImage;

#[cfg(feature = "image-io")]
mod edit;

#[cfg(feature = "image-io")]
pub(super) const EDIT_INGRESS_BYTES: usize = edit::INGRESS_BYTES;

#[cfg(feature = "image-io")]
pub(super) use enabled::*;

#[cfg(feature = "image-io")]
mod enabled {
    use super::*;
    use base64::{
        Engine,
        engine::general_purpose::STANDARD,
    };
    use clumsy_nn::resource::{
        Arena,
        Bundle,
        MemoryPolicy,
    };
    use clumsy_tensor::{
        DType,
        Rng,
    };
    use clumsy_transformer::ResidentOptions;
    use clumsy_transformer::qwen::image2_1::{
        dit::LoraAdapter,
        pipeline::{
            ComponentSource,
            Event,
            GenerateOptions,
            Pipeline,
            PrepareError,
            PreparedRequest,
            ReferencePixels,
            Sources,
            Workspace,
        },
        vae::{
            AttentionOptions,
            rgba8_from_planar,
        },
    };
    use image::ImageEncoder;
    use std::path::Path;

    const MAX_SIDE: usize = 2752;

    use super::image_profiles::Settings;

    // A single request runtime drains accepted reads on cancellation and
    // is reused for execution. Peer retirement stays on the server runtime.
    struct OpenedRequest {
        runtime: clumsy_runtime::Runtime,
        prepared: PreparedRequest,
        adapter: Option<LoraAdapter>,
    }
    impl OpenedRequest {
        async fn capture(
            mut runtime: clumsy_runtime::Runtime,
            cancelled: impl Future<Output = ApiError>,
            opening: impl Future<Output = Result<(PreparedRequest, Option<LoraAdapter>), ApiError>>,
        ) -> Result<Self, ApiError> {
            let (prepared, adapter) = residency::run_request_work(&mut runtime, cancelled, opening).await?;
            Ok(Self {
                runtime,
                prepared,
                adapter,
            })
        }
    }

    impl Settings {
        async fn sources(&self) -> Result<Sources, ApiError> {
            let mut sources = Sources::open_components(
                &self.processor,
                ComponentSource {
                    config: &self.text_encoder,
                    weights: self.text_encoder_weights.as_deref(),
                },
                ComponentSource {
                    config: &self.transformer,
                    weights: self.transformer_weights.as_deref(),
                },
                ComponentSource {
                    config: &self.decoder,
                    weights: self.decoder_weights.as_deref(),
                },
                &self.scheduler,
            )
            .await
            .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
            if let Some(directory) = &self.text_encoder_adapter {
                let invalid = |e| ApiError::invalid("text_encoder_adapter", format!("{e:#}"));
                let file = clumsy_nn::peft::AdapterFile::open_directory(directory)
                    .await
                    .map_err(invalid)?;
                sources = sources.with_text_encoder_adapter(file).map_err(invalid)?;
            }
            if let Some(weights) = &self.vision_encoder_weights {
                sources = sources
                    .with_vision(
                        &self.processor,
                        ComponentSource {
                            config: &self.text_encoder,
                            weights: Some(weights),
                        },
                    )
                    .await
                    .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
            }
            Ok(sources)
        }
        async fn adapter(&self) -> Result<Option<LoraAdapter>, ApiError> {
            let adapter = if let Some(setting) = &self.denoiser_adapter {
                // Absolute paths never resolve on the Hub. Keep the local filename:
                // a .safetensors symlink may point at an extensionless cache blob.
                let invalid = |e| ApiError::invalid("denoiser_adapter", format!("{e:#}"));
                let path = std::path::absolute(&setting.path).map_err(|e| invalid(e.into()))?;
                let path = path
                    .to_str()
                    .ok_or_else(|| ApiError::invalid("denoiser_adapter", "expected a UTF-8 path"))?;
                Some(
                    LoraAdapter::resolve(path, Default::default())
                        .await
                        .map_err(invalid)?
                        .with_strength(setting.strength)
                        .map_err(invalid)?,
                )
            } else {
                None
            };
            Ok(adapter)
        }
        fn loading(&self, retained_host_bytes: u64) -> ResidentOptions {
            ResidentOptions {
                phase_memory: self.phase_memory,
                retained_host_bytes,
                ..Default::default()
            }
        }
        async fn prepare_request(
            &self,
            prompt: &str,
            references: Vec<ReferencePixels>,
            parameters: &Parameters,
            cancelled: impl Future<Output = ApiError>,
        ) -> Result<OpenedRequest, ApiError> {
            let attention = AttentionOptions {
                max_attention_score_bytes: self.max_attention_score_bytes,
            };
            let options = GenerateOptions {
                max_tokens: self.max_tokens,
                steps: parameters.steps,
                workspace: Workspace {
                    vision: self.workspace_bytes,
                    text_encoder: self.workspace_bytes,
                    reference_encoding: self.workspace_bytes,
                    denoising: self.workspace_bytes,
                    decoding: self.workspace_bytes,
                },
                encode: attention,
                decode: attention,
                ..GenerateOptions::new(self.max_prefix_cache_bytes)
            };
            let opening = async {
                let prepared = self
                    .sources()
                    .await?
                    .prepare_request(prompt, references, options)
                    .map_err(|error| {
                        let (field, cause) = match error {
                            PrepareError::Configuration(e) => ("configuration", e),
                            PrepareError::Image(e) => ("image", e),
                            PrepareError::Prompt(e) => ("prompt", e),
                        };
                        ApiError::invalid(field, format!("{cause:#}"))
                    })?;
                Ok((prepared, self.adapter().await?))
            };
            let runtime = clumsy_runtime::Runtime::new().map_err(ApiError::internal)?;
            OpenedRequest::capture(runtime, cancelled, opening).await
        }
        async fn pipeline(&self, device: Device) -> Result<Pipeline, ApiError> {
            let sources = self.sources().await?;
            self.adapter().await?;
            Pipeline::new(sources, device, self.loading(0))
                .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))
        }
    }
    pub(in crate::server) struct Configured {
        settings: Settings,
        fixed_steps: Option<usize>,
        selector: DeviceSelector,
        profile: Option<Box<str>>,
        profile_directory: Option<PathBuf>,
    }
    #[derive(Clone)]
    pub(crate) struct ToolBinding {
        config: Rc<Configured>,
    }
    pub(crate) struct PreparedTool {
        config: Rc<Configured>,
        request: OpenedRequest,
        parameters: Parameters,
    }
    impl ToolBinding {
        /// Capture file-backed sources while the parent still owns text residency.
        /// This performs metadata/tokenizer work without opening an execution device.
        pub async fn prepare(
            &self,
            prompt: String,
            permit: Rc<Admission>,
            cancel: Rc<engine::Cancellation>,
        ) -> Result<PreparedTool, ApiError> {
            let request = Generate {
                model: None,
                prompt,
                size: Some(tools::image::SIZE.into()),
                n: Some(1),
                response_format: None,
                output_format: None,
                stream: None,
                seed: None,
                steps: None,
            };
            let parameters = request.validate(&self.config.settings, self.config.fixed_steps)?;
            // Cancelling the chat drops its tool loop. The opening task must
            // retain that same turn until its request runtime finishes draining.
            let config = self.config.clone();
            clumsy_runtime::spawn(async move {
                let _permit = permit;
                let request = config
                    .settings
                    .prepare_request(&request.prompt, Vec::new(), &parameters, cancel.wait())
                    .await?;
                Ok(PreparedTool {
                    config,
                    request,
                    parameters,
                })
            })
            .await
            .map_err(ApiError::internal)?
        }
    }
    use lane::{
        Progress,
        State,
    };
    pub(in crate::server) type Manager = lane::Manager<Configured>;
    impl lane::Configuration for Configured {
        type Extra = Cell<u64>;
        const PREFIX: &'static str = "image";
        const BUSY: &'static str = "image_busy";
        const NOT_FOUND: &'static str = "image_not_found";
        const NOT_CONFIGURED: (&'static str, &'static str) = (
            "image_not_configured",
            "configure image components through /api/images/configuration",
        );
        fn model(&self) -> &str {
            &self.settings.model
        }
        fn settings(&self) -> &impl Serialize {
            &self.settings
        }
        const DETAILED_STATUS: bool = false;
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            self.settings.references_storage(storage)
        }
        fn extend_status(manager: &Manager, status: &mut Value) {
            let config = manager.configured.borrow();
            status["profile"] = json!(config.as_ref().and_then(|c| c.profile.as_ref()));
            status["profile_directory"] = json!(config.as_ref().and_then(|c| c.profile_directory.as_ref()));
        }
    }
    impl Manager {
        pub fn bind_tool(&self) -> Result<ToolBinding, ApiError> {
            Ok(ToolBinding {
                config: self.configuration()?,
            })
        }
        fn bind_direct(&self, permit: &Admission) -> Result<Rc<Configured>, ApiError> {
            let config = self.configuration()?;
            permit.ticket()?.narrow(config.selector);
            Ok(config)
        }
        /// The parent has already released its text worker and still owns FIFO
        /// admission. The spawned child retains that same permit through cleanup,
        /// including when cancellation drops the parent's awaiting future.
        pub async fn run_tool(
            &self,
            prepared: PreparedTool,
            permit: Rc<Admission>,
            cancel: Rc<engine::Cancellation>,
            retained_host_bytes: u64,
            progress: Progress,
        ) -> Result<GeneratedImage, ApiError> {
            if !permit.owns_turn() {
                return Err(ApiError::internal("image tool requires active parent admission"));
            }
            let operation = self.begin_owned()?;
            let serial = self.extra.get();
            self.extra.set(
                serial
                    .checked_add(1)
                    .ok_or_else(|| ApiError::internal("image tool ID overflow"))?,
            );
            let id = format!("image_tool_{serial}");
            let PreparedTool {
                config,
                request,
                parameters,
            } = prepared;
            *operation.0.observer.borrow_mut() = Some(progress);
            let (worker, reply) = self.child(operation, permit, id, cancel);
            worker.run(parameters.status(), async move |run| {
                if run.cancel.is_cancelled() {
                    return Err(run.cancelled().await);
                }
                run.on_device(
                    request.runtime,
                    config.selector,
                    lane::DeviceWork::ImageTool,
                    async |device| {
                        let generated = execute(
                            &config.settings,
                            &device,
                            request.prepared,
                            request.adapter,
                            &parameters,
                            run.state(),
                            config.settings.loading(retained_host_bytes),
                        )
                        .await?;
                        if generated.png.capacity() > TOOL_PNG_LIMIT {
                            return Err(ApiError::new(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "image_output_limit",
                                "generated PNG exceeds the 2 MiB tool artifact limit",
                            ));
                        }
                        Ok(generated)
                    },
                )
                .await
            });
            reply.result.await.map_err(|_| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "image_cleanup_failed",
                    "image worker stopped before acknowledging cleanup",
                )
            })?
        }
    }

    pub(crate) async fn configure(
        request: Request<Incoming>,
        controller: &Controller,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let _permit = controller.admit_transport()?;
        let bytes = body(request).await?;
        let settings: Settings =
            serde_json::from_slice(&bytes).map_err(|e| ApiError::invalid("body", e.to_string()))?;
        configure_settings(settings, controller, None).await?;
        Ok(json_response(StatusCode::OK, controller.images.status()))
    }
    pub(crate) async fn configure_settings(
        mut settings: Settings,
        controller: &Controller,
        mut profile: Option<&mut image_profiles::Profile>,
    ) -> Result<(), ApiError> {
        settings.resolve_sources(controller).await?;
        let selector = compiled_device(settings.validate()?)?;
        let operation = controller.images.begin_change(controller)?;
        let (cancel, _) = operation.configuring();
        let device = selector
            .open_with_env_images()
            .map_err(|e| ApiError::invalid("device", e.to_string()))?;
        // Metadata validation only. Each request captures its own immutable source
        // generation and charges the then-current retained host backing.
        let fixed_steps = {
            let opening = settings.pipeline(device).fuse();
            futures_util::pin_mut!(opening);
            futures_util::select_biased! {
                error = cancel.wait().fuse() => return Err(error),
                result = opening => result?.fixed_steps(),
            }
        };
        if fixed_steps.is_some_and(|count| count > settings.max_steps) {
            return Err(ApiError::invalid(
                "max_steps",
                "checkpoint schedule exceeds the configured step limit",
            ));
        }
        if let Some(profile) = profile.as_mut()
            && profile.directory.is_some()
        {
            profile
                .save(false)
                .map_err(|e| ApiError::internal(format!("initialize image profile: {e:#}")))?;
        }
        let profile_directory = profile.as_ref().and_then(|p| p.directory.clone());
        let profile = profile.map(|p| p.id.clone());
        controller.images.replace_configuration(Some(Configured {
            settings,
            fixed_steps,
            selector,
            profile,
            profile_directory,
        }));
        drop(operation);
        Ok(())
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Generate {
        model: Option<String>,
        prompt: String,
        size: Option<String>,
        n: Option<usize>,
        response_format: Option<String>,
        output_format: Option<String>,
        stream: Option<bool>,
        seed: Option<u64>,
        steps: Option<usize>,
    }
    struct Parameters {
        width: usize,
        height: usize,
        seed: u64,
        steps: usize,
    }
    impl Generate {
        fn validate(&self, settings: &Settings, fixed_steps: Option<usize>) -> Result<Parameters, ApiError> {
            if self.model.as_ref().is_some_and(|model| model != &settings.model) {
                return Err(ApiError::invalid("model", "select the configured image model alias"));
            }
            if self.prompt.trim().is_empty() || self.prompt.len() > 32_000 {
                return Err(ApiError::invalid("prompt", "prompt must contain 1–32000 bytes"));
            }
            if self.n.is_some_and(|n| n != 1) {
                return Err(ApiError::invalid("n", "only n=1 is supported"));
            }
            if self.response_format.as_deref().is_some_and(|v| v != "b64_json") {
                return Err(ApiError::invalid("response_format", "only b64_json is supported"));
            }
            if self.output_format.as_deref().is_some_and(|v| v != "png") {
                return Err(ApiError::invalid("output_format", "only PNG output is supported"));
            }
            if self.stream == Some(true) {
                return Err(ApiError::invalid(
                    "stream",
                    "streaming images are not supported; inspect /api/status for progress",
                ));
            }
            let size = self.size.as_deref().unwrap_or("1024x1024");
            let dimensions = size
                .split_once('x')
                .and_then(|(w, h)| Some((w.parse::<usize>().ok()?, h.parse::<usize>().ok()?)));
            let (width, height) = dimensions.ok_or_else(|| ApiError::invalid("size", "size must be WIDTHxHEIGHT"))?;
            if width == 0
                || height == 0
                || width > MAX_SIDE
                || height > MAX_SIDE
                || width % 32 != 0
                || height % 32 != 0
                || width
                    .checked_mul(height)
                    .is_none_or(|pixels| pixels > settings.max_pixels)
            {
                return Err(ApiError::invalid(
                    "size",
                    "sides must be multiples of 32, at most 2752, within the configured pixel limit",
                ));
            }
            let steps = self.steps.or(fixed_steps).unwrap_or(40);
            if let Some(required) = fixed_steps
                && steps != required
            {
                return Err(ApiError::invalid(
                    "steps",
                    format!("checkpoint requires {required} steps"),
                ));
            }
            if !(2..=settings.max_steps).contains(&steps) {
                return Err(ApiError::invalid(
                    "steps",
                    format!("steps must be between 2 and {}", settings.max_steps),
                ));
            }
            // Keep generated seeds exactly representable in browser JSON numbers.
            let seed = self.seed.unwrap_or_else(|| {
                use std::hash::{
                    BuildHasher,
                    RandomState,
                };
                RandomState::new().hash_one(0x636c_756d_7379u64) & ((1u64 << 53) - 1)
            });
            Ok(Parameters {
                width,
                height,
                seed,
                steps,
            })
        }
    }
    impl Parameters {
        fn status(&self) -> Value {
            json!({"completed_steps":0,"total_steps":self.steps,"seed":self.seed.to_string(),"width":self.width,"height":self.height})
        }
    }
    // A peer keeps its own device budget. Its host allocations and reservations
    // spend the same RAM and pinned limits as every image phase. Pinned bytes
    // are already part of the total; only reduce the separate pinned allowance.
    fn retain_host(
        loading: &mut ResidentOptions,
        bundle: &Bundle,
        policy: MemoryPolicy,
        pinned_bytes: &mut u64,
    ) -> Result<()> {
        let shared = loading.phase_memory.combined(policy);
        loading.phase_memory.host_bytes = shared.host_bytes;
        loading.phase_memory.pinned_bytes = shared.pinned_bytes;
        for backing in &bundle.backings {
            let pinned = match backing.arena {
                Arena::Host { pinned } => pinned,
                Arena::Device {
                    device: DeviceSelector::Cpu,
                    ..
                } => false,
                _ => continue,
            };
            loading.retained_host_bytes = loading
                .retained_host_bytes
                .checked_add(backing.bytes)
                .context("retained image host backing overflow")?;
            if pinned {
                *pinned_bytes = pinned_bytes
                    .checked_add(backing.bytes)
                    .context("retained pinned backing overflow")?;
            }
        }
        Ok(())
    }

    async fn prepare_image(
        shared: &Shared,
        text: Option<&Rc<Service>>,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
        config: &Configured,
        workspace: u64,
    ) -> Result<ResidentOptions, ApiError> {
        let device = config.selector;
        if device == DeviceSelector::Cpu
            || shared
                .embeddings
                .resident_device()
                .is_none_or(|peer| peer.selector().ok() == Some(device))
        {
            shared.embeddings.evict(Some(permit.clone()), "media").await?;
        }
        if cancel.is_cancelled() {
            return Err(ApiError::cancelled());
        }
        if let Some(text) = text {
            text.prepare_for_image(permit, cancel, device).await?;
        }
        let retained = shared.retained_host(resources::HostPhase::Request(workspace))?.total;
        let mut loading = config.settings.loading(retained);
        let mut pinned = 0;
        let denied = |error: anyhow::Error| {
            ApiError::memory_admission(
                error.context(format!("image preparation on {device}")),
                None,
                config.settings.phase_memory,
            )
        };
        if let Some(text) = text {
            if text.phase.get() == ModelState::Ready {
                let bundle = text.resources.bundle.borrow();
                let bundle = bundle
                    .as_ref()
                    .ok_or_else(|| ApiError::internal("missing resident text resources"))?;
                retain_host(&mut loading, bundle, text.resources.policy, &mut pinned).map_err(denied)?;
            } else {
                loading.retained_host_bytes += text.host_cache_bytes();
            }
        }
        if let Some(peer) = shared.embeddings.retained_peer() {
            retain_host(&mut loading, &peer.resources, peer.policy, &mut pinned).map_err(denied)?;
        }
        if let Some(limit) = &mut loading.phase_memory.pinned_bytes {
            *limit = limit
                .checked_sub(pinned)
                .context("retained backing exceeds the pinned memory limit")
                .map_err(denied)?;
        }
        Ok(loading)
    }
    async fn execute(
        settings: &Settings,
        device: &Device,
        prepared: PreparedRequest,
        adapter: Option<LoraAdapter>,
        parameters: &Parameters,
        state: &State,
        loading: ResidentOptions,
    ) -> Result<GeneratedImage, ApiError> {
        let execution_error = |error| ApiError::execution(error, &state.job, None, settings.phase_memory);
        state.phase("initializing");
        let shape = prepared
            .latent_shape([parameters.height, parameters.width])
            .map_err(execution_error)?;
        let latents = Rng::new(parameters.seed)
            .normal(&shape, DType::BF16, device, 0., 1.)
            .await
            .with_context(|| format!("image initialization on {device}"))
            .map_err(execution_error)?
            .into_tensor();
        let observe = |event| {
            match event {
                Event::Admitted {
                    phase: current, report, ..
                } => {
                    if let Some(job) = state.job.borrow_mut().as_mut() {
                        job["memory_admission"] = serde_json::to_value(report)?;
                    }
                    state.phase(current.name());
                }
                Event::Loaded {
                    phase: current,
                    weight_bytes,
                    ..
                } => {
                    if let Some(job) = state.job.borrow_mut().as_mut() {
                        job["weight_bytes"] = weight_bytes.into();
                    }
                    state.phase(current.name());
                }
                Event::Step { completed, total, .. } => {
                    if let Some(job) = state.job.borrow_mut().as_mut() {
                        job["completed_steps"] = completed.into();
                    }
                    state.report(&format!("denoising {completed}/{total}"));
                }
                Event::Released { phase, .. } => {
                    state.report(&format!("released {}", phase.name()));
                }
            }
            Ok(())
        };
        let rgba = prepared
            .run_observed(device.clone(), loading, adapter, latents, observe)
            .await
            .map_err(execution_error)?;
        state.phase("encoding");
        let encoding_error =
            |error: anyhow::Error| execution_error(error.context(format!("image encoding on {device}")));
        let host = rgba.to_device(&Device::Cpu).await.map_err(encoding_error)?;
        drop(rgba);
        let floats = host
            .to_dtype(DType::F32)
            .await
            .map_err(encoding_error)?
            .contiguous()
            .await
            .map_err(encoding_error)?;
        drop(host);
        let values = floats.as_slice::<f32>().map_err(ApiError::internal)?;
        let bytes = rgba8_from_planar(&values).map_err(ApiError::internal)?;
        drop(values);
        drop(floats);
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(
                &bytes,
                parameters.width as u32,
                parameters.height as u32,
                image::ExtendedColorType::Rgba8,
            )
            .map_err(ApiError::internal)?;
        drop(bytes);
        // PNG writes can geometrically over-allocate (a ~1 MiB image can keep
        // slightly more than 2 MiB). Retain only encoded backing, so the tool's
        // output bound measures the artifact rather than spare encoder capacity.
        let png = png.into_boxed_slice().into_vec();
        Ok(GeneratedImage {
            png,
            width: parameters.width,
            height: parameters.height,
            seed: parameters.seed,
            steps: parameters.steps,
            created: time::OffsetDateTime::now_utc().unix_timestamp(),
        })
    }
    impl GeneratedImage {
        fn into_http_response(self, request_id: &str) -> Value {
            json!({"created":self.created,"data":[{"b64_json":STANDARD.encode(&self.png)}],
                "output_format":"png","size":format!("{}x{}",self.width,self.height),
                "clumsy":{"seed":self.seed.to_string(),"steps":self.steps,"request_id":request_id}})
        }
    }

    pub(crate) async fn generate(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
    ) -> Result<Response<ResponseBody>, ApiError> {
        submit(request, controller, peer, false).await
    }

    pub(crate) async fn edit_image(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
    ) -> Result<Response<ResponseBody>, ApiError> {
        submit(request, controller, peer, true).await
    }

    async fn submit(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
        editing: bool,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let queued = lane::Queued::admit(controller)?;
        let config = controller.images.bind_direct(&queued.permit)?;
        let options = extensions::read::<extensions::ImageOptions>(request.headers())?;
        let (mut request, upload) = if editing {
            let (request, upload) = edit::parse(request).await?;
            (request, Some(upload))
        } else {
            let bytes = body(request).await?;
            let request = serde_json::from_slice(&bytes).map_err(|e| ApiError::invalid("body", e.to_string()))?;
            (request, None)
        };
        if let Some(options) = options {
            extensions::merge("seed", &mut request.seed, options.seed)?;
            extensions::merge("steps", &mut request.steps, options.steps)?;
        }
        let parameters = request.validate(&config.settings, config.fixed_steps)?;
        if editing && config.settings.vision_encoder_weights.is_none() {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "image_edit_not_configured",
                "configure vision_encoder_weights and a complete BF16 VAE archive for image edits",
            ));
        }
        queued.wait(&peer).await?;
        // Keep decoding and resizing behind the same FIFO as numerical work.
        // Invalid uploads never start an image job or acquire an execution device.
        let references = upload
            .unwrap_or_default()
            .into_iter()
            .map(|upload| edit::prepare(upload, parameters.width * parameters.height, config.settings.max_pixels))
            .collect::<Result<Vec<_>, _>>()?;
        let operation = controller.images.begin(controller)?;
        // A configuration validation already in flight at enqueue can finish
        // while the upload is read. Never run it under the old device ticket.
        if !Rc::ptr_eq(&config, &controller.images.configuration()?) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "image_busy",
                "image configuration changed; retry",
            ));
        }
        // Known conversion/PNG/base64/JSON backing, separate from the pipeline's
        // own latent/prefix/RGBA charges. This is not an activation estimator.
        let workspace = (parameters.width * parameters.height) as u64 * 64 + 1024 * 1024;
        let (worker, reply) = controller.images.request(controller, operation, queued);
        let shared = controller.shared.clone();
        worker.run(parameters.status(), async move |run| {
            let request = config
                .settings
                .prepare_request(&request.prompt, references, &parameters, run.cancelled())
                .await?;
            let prepare = prepare_image(&shared, run.text.as_ref(), &run.permit, &run.cancel, &config, workspace);
            let loading = run.prepare("preparing", prepare).await?;
            let image = run
                .on_device(
                    request.runtime,
                    config.selector,
                    lane::DeviceWork::Image,
                    async |device| {
                        execute(
                            &config.settings,
                            &device,
                            request.prepared,
                            request.adapter,
                            &parameters,
                            run.state(),
                            loading,
                        )
                        .await
                    },
                )
                .await?;
            Ok(image.into_http_response(&run.id))
        });
        let response = reply.wait(peer).await?;
        Ok(json_response(StatusCode::OK, response))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn native_output_sizes_preserve_alignment_area_and_saved_limits() -> Result<()> {
            let mut settings = Settings {
                max_pixels: 4_300_800,
                ..Settings::default()
            };
            let request =
                |size: &str| serde_json::from_value::<Generate>(json!({"prompt":"A red cube.", "size":size})).unwrap();
            for (width, height) in [
                (2048, 2048),
                (2400, 1792),
                (1792, 2400),
                (2528, 1696),
                (1696, 2528),
                (2752, 1536),
                (1536, 2752),
                (64, 32),
            ] {
                let parameters = request(&format!("{width}x{height}")).validate(&settings, None)?;
                assert_eq!((parameters.width, parameters.height), (width, height));
            }
            for size in [
                "2784x32",
                "2080x2080",
                "2048x2049",
                "0x32",
                "32x0",
                "2048",
                "184467440737095516160x32",
            ] {
                let error = request(size).validate(&settings, None).err().expect("invalid size");
                assert_eq!(error.param, Some("size"), "{size}");
            }
            settings.max_pixels = 512 * 512;
            request("512x512").validate(&settings, None)?;
            assert!(request("2048x2048").validate(&settings, None).is_err());
            assert_eq!(request("512x512").validate(&settings, Some(8))?.steps, 8);
            Ok(())
        }

        #[test]
        fn image_storage_tracks_every_component_and_blocks_removal_admission() -> Result<()> {
            let root = std::env::current_dir()?.join("target/image-storage-guard");
            let storage = root.join("owned");
            let component = storage.join("component");
            let manager = Manager::default();
            assert!(!manager.references_storage(&storage)?);
            for settings in [
                Settings {
                    processor: component.clone(),
                    ..Default::default()
                },
                Settings {
                    text_encoder: component.clone(),
                    ..Default::default()
                },
                Settings {
                    transformer: component.clone(),
                    ..Default::default()
                },
                Settings {
                    decoder: component.clone(),
                    ..Default::default()
                },
                Settings {
                    scheduler: component.clone(),
                    ..Default::default()
                },
                Settings {
                    text_encoder_weights: Some(component.clone()),
                    ..Default::default()
                },
                Settings {
                    vision_encoder_weights: Some(component.clone()),
                    ..Default::default()
                },
                Settings {
                    transformer_weights: Some(component.clone()),
                    ..Default::default()
                },
                Settings {
                    denoiser_adapter: Some(image_profiles::DenoiserAdapter {
                        path: component.clone(),
                        strength: 1.0,
                    }),
                    ..Default::default()
                },
                Settings {
                    decoder_weights: Some(component.clone()),
                    ..Default::default()
                },
                Settings {
                    cache_dir: Some(component.clone()),
                    ..Default::default()
                },
            ] {
                configure(&manager, settings);
                assert!(!manager.busy());
                assert!(manager.references_storage(&storage)?);
            }
            configure(
                &manager,
                Settings {
                    decoder: root.join("external/vae"),
                    ..Default::default()
                },
            );
            assert!(!manager.references_storage(&storage)?);

            let (controller, _) = Controller::new(shared())?;
            controller.removing.set(true);
            assert_eq!(
                controller.images.begin(&controller).err().expect("removal guard").code,
                "model_removal_busy"
            );
            assert!(!controller.images.busy());
            assert!(controller.fifo.is_idle());
            controller.removing.set(false);
            let operation = controller.images.begin(&controller)?;
            assert!(controller.images.busy());
            drop(operation);
            assert!(!controller.images.busy());
            Ok(())
        }

        fn configure(manager: &Manager, settings: Settings) {
            manager.replace_configuration(Some(Configured {
                selector: settings.device.parse().unwrap(),
                settings,
                fixed_steps: None,
                profile: None,
                profile_directory: None,
            }));
        }
        fn fixture_settings() -> Settings {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../clumsy-transformer/tests/fixtures/generated");
            Settings {
                model: "image-fixture".into(),
                processor: root.join("qwen3_vl/processor"),
                text_encoder: root.join("qwen3_vl/text_encoder"),
                transformer: root.join("qwen_image21_dit/transformer"),
                decoder: root.join("qwen_image21_vae/vae"),
                scheduler: root.join("qwen_image21_scheduler/scheduler"),
                max_pixels: 512 * 512,
                max_steps: 40,
                max_tokens: 128,
                max_prefix_cache_bytes: 24_576,
                ..Settings::default()
            }
        }
        fn shared() -> Rc<Shared> {
            Shared::new(None, 2, None, oneshot::channel().0)
        }
        fn admit(shared: &Shared) -> Result<Rc<Admission>, ApiError> {
            let permit = Admission::acquire(&shared.transports, shared.capacity)?;
            permit.enqueue(shared)?;
            Ok(permit)
        }

        #[cfg(not(all(feature = "cuda", feature = "hip")))]
        #[clumsy_compute_macros::test]
        async fn uncompiled_device_is_rejected_before_image_admission() -> Result<()> {
            let (controller, _changes) = Controller::new(shared())?;
            let _queued = admit(&controller)?;
            let mut settings = fixture_settings();
            settings.device = if cfg!(feature = "cuda") { "hip(0)" } else { "cuda(0)" }.into();
            let error = configure_settings(settings, &controller, None).await.unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            assert_eq!(error.param, Some("device"));
            assert!(!controller.images.busy());
            Ok(())
        }

        #[test]
        fn loading_cancellation_retains_accepted_reads_and_fifo() -> Result<()> {
            use residency::loading_test::{
                gated_read,
                runtime,
            };
            for (opening, disconnect) in [(true, false), (true, true), (false, false), (false, true)] {
                runtime()?.block_on(async {
                    let shared = shared();
                    let first = admit(&shared)?;
                    first.wait_turn().await?;
                    let next = admit(&shared)?;
                    let operation = shared.images.begin_owned()?;
                    let state = &shared.images.state;
                    let cancel = Rc::new(engine::Cancellation::default());
                    *state.cancel.borrow_mut() = Some(cancel.clone());
                    *state.job.borrow_mut() = Some(json!({"state":"running"}));
                    let response_owner = residency::CancelOnDrop(cancel.clone());
                    let mut request_runtime = runtime()?;
                    let (work, gate) = gated_read().await?;
                    let cleanup = async {
                        let result = if opening {
                            let cancelled = cancel.wait().inspect(|_| operation.cancelling());
                            OpenedRequest::capture(request_runtime, cancelled, async {
                                work.await?;
                                unreachable!("cancelled before opening finished")
                            })
                            .await
                            .map(drop)
                        } else {
                            let result = operation.run(&mut request_runtime, &cancel, work).await;
                            crate::drain(Device::Cpu).await.map_err(ApiError::internal)?;
                            result
                        };
                        state.finish(&result, None);
                        drop(operation);
                        drop(first);
                        result
                    };
                    gate.cancel(
                        cleanup,
                        || {
                            if disconnect {
                                drop(response_owner);
                            } else {
                                cancel.cancel(ApiError::cancelled());
                            }
                        },
                        || {
                            shared.images.busy()
                                && shared.images.status()["job"]["state"] == "cancelling"
                                && next.wait_turn().now_or_never().is_none()
                        },
                    )
                    .await?;
                    assert!(!shared.images.busy());
                    assert_eq!(shared.images.status()["job"]["state"], "cancelled");
                    next.wait_turn().now_or_never().expect("next FIFO head")?;
                    Ok::<_, anyhow::Error>(())
                })?;
            }
            Ok(())
        }

        // CPU fixture: exercise the real admission/transition owners without
        // pretending that a device selector opens a GPU or produces tokens.
        #[clumsy_compute_macros::test]
        async fn gpu_fifo_keeps_text_ready_in_both_orders_and_after_image_failures() -> Result<()> {
            let (mut text, _worker) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
            let gpu = DeviceSelector::Cuda(0);
            text.ready.borrow_mut().as_mut().unwrap().resident_gpu = Some(gpu);
            let resources = &mut Rc::get_mut(&mut text).unwrap().resources;
            resources.policy = MemoryPolicy {
                host_bytes: Some(1 << 32),
                pinned_bytes: Some(32),
                device_headroom_bytes: 4096,
            };
            let bundle = resources.bundle.get_mut().as_mut().unwrap();
            bundle.reserve("staging", Arena::Host { pinned: true }, 17);
            bundle.backing("cache", Arena::Host { pinned: false }, 40);
            bundle.backing("cpu", Arena::on(&Device::Cpu)?, 7);
            bundle.backing(
                "weights",
                Arena::Device {
                    device: gpu,
                    pooled: false,
                },
                4096,
            );
            let cancel = Rc::new(engine::Cancellation::default());
            let worker = text.ready()?.queue;
            let generation = text.worker_generation.get();
            let session = text.create_session(Default::default())?;
            let turn = serde_json::from_value(json!({"input":"t1 t4"}))?;
            let start_chat = || {
                let permit = text.admit()?;
                text.enter_session(&session, &turn, &permit, &cancel)
                    .now_or_never()
                    .expect("CUDA blocked by HIP")?;
                Ok::<_, ApiError>(permit)
            };
            for image_first in [false, true] {
                for attempt in ["cancel", "deny", "retry"] {
                    let mut settings = fixture_settings();
                    settings.device = "hip(0)".into();
                    settings.phase_memory = MemoryPolicy {
                        host_bytes: None,
                        pinned_bytes: Some(if attempt == "deny" { 16 } else { 48 }),
                        device_headroom_bytes: 128,
                    };
                    configure(&text.images, settings);
                    let chat = if image_first { None } else { Some(start_chat()?) };
                    let image = admit(&text)?;
                    let config = text.images.bind_direct(&image)?;
                    image.wait_turn().now_or_never().expect("HIP blocked by CUDA")?;
                    let image_cancel = Rc::new(engine::Cancellation::default());
                    if attempt == "cancel" {
                        image_cancel.cancel(ApiError::cancelled());
                    }
                    let loading = prepare_image(&text, Some(&text), &image, &image_cancel, &config, 23).await;
                    let chat = match chat {
                        Some(chat) => chat,
                        None => start_chat()?,
                    };
                    assert!(chat.owns_turn() && image.owns_turn());
                    assert_eq!(text.fifo.status()["waiting"], 0);
                    match attempt {
                        "cancel" => assert_eq!(loading.err().unwrap().code, "request_cancelled"),
                        "deny" => {
                            let error = loading.err().unwrap();
                            assert_eq!(error.code, "memory_admission_failed");
                            assert!(error.message.contains("image preparation on hip(0)"));
                        }
                        _ => {
                            let loading = loading?;
                            assert_eq!(
                                loading.retained_host_bytes,
                                transport::retained_ingress_bytes(2)? + 64 + 23
                            );
                            assert_eq!(loading.phase_memory.host_bytes, text.resources.policy.host_bytes);
                            assert_eq!(loading.phase_memory.pinned_bytes, Some(15));
                            assert_eq!(loading.phase_memory.device_headroom_bytes, 128);
                        }
                    }
                    assert!(worker.same_channel(&text.ready()?.queue));
                    assert_eq!(text.worker_generation.get(), generation);
                }
            }
            assert!(text.fifo.is_idle());
            Ok(())
        }

        #[clumsy_compute_macros::test]
        async fn gpu_fifo_same_device_suspends_then_resumes_after_cleanup() -> Result<()> {
            let (text, _worker) = crate::server::tests::service(64, 3, "{{ messages[0].content }}")?;
            text.ready.borrow_mut().as_mut().unwrap().resident_gpu = Some(DeviceSelector::Hip(0));
            let mut settings = fixture_settings();
            settings.device = "hip(0)".into();
            configure(&text.images, settings);
            let (tx, mut changes) = mpsc::channel(1);
            *text.lifecycle.borrow_mut() = Some(tx);
            let cancel = Rc::new(engine::Cancellation::default());
            let chat = text.admit()?;
            text.enter_request(&chat, &cancel, true).await?;
            let image = admit(&text)?;
            let config = text.images.bind_direct(&image)?;
            assert!(image.wait_turn().now_or_never().is_none());
            let next = text.admit()?;
            let mut resume = Box::pin(text.enter_request(&next, &cancel, true));
            assert!(futures_util::poll!(&mut resume).is_pending());
            drop(chat);
            image.wait_turn().now_or_never().expect("image turn")?;
            let ready = text.ready()?;
            {
                let mut prepare = Box::pin(prepare_image(&text, Some(&text), &image, &cancel, &config, 0));
                assert!(futures_util::poll!(&mut prepare).is_pending());
                let lifecycle::Change::Release(residency::Transition { reply, tool: None, .. }) = changes.try_recv()?
                else {
                    panic!("expected suspend")
                };
                text.set_phase(ModelState::Released);
                reply.send(Ok(())).unwrap();
                prepare.await?;
            }
            assert!(futures_util::poll!(&mut resume).is_pending());
            assert!(changes.is_empty());
            drop(image);
            assert!(futures_util::poll!(&mut resume).is_pending());
            let lifecycle::Change::Restore(residency::Transition { reply, tool: None, .. }) = changes.try_recv()?
            else {
                panic!("expected resume")
            };
            *text.ready.borrow_mut() = Some(ready);
            text.set_phase(ModelState::Ready);
            reply.send(Ok(())).unwrap();
            resume.await?;
            Ok(())
        }

        #[clumsy_compute_macros::test]
        async fn tool_binding_rejects_bounds_before_opening_sources() -> Result<()> {
            let manager = Manager::default();
            let shared = shared();
            let parent = admit(&shared)?;
            parent.wait_turn().await?;
            assert_eq!(
                manager.bind_tool().err().expect("missing configuration").code,
                "image_not_configured"
            );
            for (settings, prompt, parameter) in [
                (Settings::default(), " ", "prompt"),
                (
                    Settings {
                        max_pixels: 512 * 512 - 1,
                        ..Settings::default()
                    },
                    "A red cube.",
                    "size",
                ),
                (
                    Settings {
                        max_steps: 39,
                        ..Settings::default()
                    },
                    "A red cube.",
                    "steps",
                ),
            ] {
                // Empty component paths would fail source opening. The request
                // bound must be rejected before that work or image ownership.
                configure(&manager, settings);
                let error = manager
                    .bind_tool()?
                    .prepare(prompt.into(), parent.clone(), Rc::default())
                    .await
                    .err()
                    .expect("invalid tool bounds");
                assert_eq!(error.param, Some(parameter));
                assert!(!manager.busy());
                assert!(manager.state.job.borrow().is_none());
                assert!(manager.worker.borrow().is_none());
            }
            Ok(())
        }

        #[clumsy_compute_macros::test]
        async fn cancelled_tool_opening_keeps_the_parent_turn_until_cleanup() -> Result<()> {
            let shared = shared();
            configure(&shared.images, fixture_settings());
            let parent = admit(&shared)?;
            parent.wait_turn().await?;
            let next = admit(&shared)?;
            let cancel = Rc::new(engine::Cancellation::default());
            let binding = shared.images.bind_tool()?;
            let mut opening = Box::pin(binding.prepare("A red cube.".into(), parent, cancel.clone()));
            assert!(futures_util::poll!(&mut opening).is_pending());
            cancel.cancel(ApiError::cancelled());
            drop(opening);
            assert!(next.wait_turn().now_or_never().is_none());
            next.wait_turn().await?;
            assert!(!shared.images.busy());
            Ok(())
        }

        #[clumsy_compute_macros::test]
        #[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
        async fn tool_child_uses_captured_sources_and_parent_fifo_for_real_png() -> Result<()> {
            let shared = shared();
            configure(&shared.images, fixture_settings());
            let binding = shared.images.bind_tool()?;
            configure(&shared.images, Settings::default());
            let parent = admit(&shared)?;
            parent.wait_turn().await?;
            let cancel = Rc::new(engine::Cancellation::default());
            let mut prepared = binding
                .prepare("A red cube.".into(), parent.clone(), cancel.clone())
                .await?;
            assert_eq!(
                (
                    prepared.parameters.width,
                    prepared.parameters.height,
                    prepared.parameters.steps
                ),
                (512, 512, 40)
            );
            assert_eq!(prepared.config.settings.model, "image-fixture");
            assert!(parent.owns_turn());
            assert_eq!(shared.transports.get(), 1);
            assert!(!shared.images.busy());

            // The public request remains 512/40. Shrink only this private
            // numerical fixture so ownership coverage stays inexpensive on CPU.
            prepared.parameters = Parameters {
                width: 32,
                height: 32,
                seed: 2026,
                steps: 2,
            };
            prepared.request = prepared
                .config
                .settings
                .prepare_request("A red cube.", Vec::new(), &prepared.parameters, cancel.wait())
                .await?;
            let mut settings = prepared.config.settings.clone();
            settings.processor = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("missing-captured-image-processor");
            prepared.config = Rc::new(Configured {
                settings,
                fixed_steps: None,
                selector: DeviceSelector::Cpu,
                profile: None,
                profile_directory: None,
            });

            let retained_parent = Rc::downgrade(&parent);
            let next = admit(&shared)?;
            let events = Rc::new(RefCell::new(Vec::<String>::new()));
            let observed = events.clone();
            let during = Rc::downgrade(&shared);
            let progress: Progress = Rc::new(move |message| {
                let shared = during.upgrade().expect("live test server");
                assert_eq!(
                    shared.transports.get(),
                    2,
                    "the child must reuse its parent's admission"
                );
                assert_eq!(
                    shared.fifo.status()["waiting"],
                    1,
                    "the child must not enqueue another ticket"
                );
                assert!(shared.images.busy());
                assert!(message.len() <= 32);
                observed.borrow_mut().push(message.into());
            });
            let generated = clumsy_runtime::time::timeout(
                Duration::from_secs(30),
                shared
                    .images
                    .run_tool(prepared, parent, cancel, TOOL_WORKSPACE_BYTES, progress),
            )
            .await??;
            assert_eq!(
                (generated.width, generated.height, generated.steps, generated.seed),
                (32, 32, 2, 2026)
            );
            assert!(generated.created > 0);
            assert!(generated.png.capacity() <= TOOL_PNG_LIMIT);
            assert_eq!(generated.png.capacity(), generated.png.len());
            let decoded = image::load_from_memory_with_format(&generated.png, image::ImageFormat::Png)?;
            assert_eq!(
                (decoded.width(), decoded.height(), decoded.color()),
                (32, 32, image::ColorType::Rgba8)
            );
            {
                let observed = events.borrow();
                for expected in [
                    "conditioning",
                    "denoising",
                    "denoising 1/2",
                    "denoising 2/2",
                    "decoding",
                    "encoding",
                    "finished",
                ] {
                    assert!(
                        observed.iter().any(|event| event == expected),
                        "missing progress: {expected}"
                    );
                }
                assert_eq!(observed.last().map(String::as_str), Some("finished"));
            }
            assert!(!shared.images.busy());
            assert!(retained_parent.upgrade().is_none());
            assert_eq!(shared.transports.get(), 1);
            assert_eq!(shared.images.status()["job"]["state"], "succeeded");
            next.wait_turn().await?;
            drop(next);
            assert!(shared.fifo.is_idle());
            shared.images.shutdown().await;
            Ok(())
        }

        #[clumsy_compute_macros::test]
        #[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
        async fn cancelled_tool_child_retains_parent_until_worker_acknowledges_cleanup() -> Result<()> {
            let shared = shared();
            configure(&shared.images, fixture_settings());
            let parent = admit(&shared)?;
            parent.wait_turn().await?;
            let retained_parent = Rc::downgrade(&parent);
            let next = admit(&shared)?;
            let cancel = Rc::new(engine::Cancellation::default());
            let prepared = shared
                .images
                .bind_tool()?
                .prepare("A red cube.".into(), parent.clone(), cancel.clone())
                .await?;
            let events = Rc::new(RefCell::new(Vec::<String>::new()));
            let observed = events.clone();
            let progress_owner = Rc::new(());
            let retained_progress = Rc::downgrade(&progress_owner);
            let progress: Progress = Rc::new(move |message| {
                let _owner = &progress_owner;
                observed.borrow_mut().push(message.into());
            });
            let mut child =
                Box::pin(
                    shared
                        .images
                        .run_tool(prepared, parent, cancel.clone(), TOOL_WORKSPACE_BYTES, progress),
                );
            assert!(futures_util::poll!(&mut child).is_pending());
            cancel.cancel(ApiError::cancelled());
            drop(child);
            // No executor yield has occurred since spawning. The awaiting
            // response is gone, but its cleanup worker still owns the FIFO head.
            assert!(shared.images.busy());
            assert!(retained_parent.upgrade().is_some());
            assert!(retained_progress.upgrade().is_some());
            assert_eq!(shared.transports.get(), 2);
            assert!(next.wait_turn().now_or_never().is_none());
            let worker = shared.images.worker.borrow_mut().take().expect("owned image worker");
            clumsy_runtime::time::timeout(Duration::from_secs(5), worker).await??;
            assert!(!shared.images.busy());
            assert!(retained_parent.upgrade().is_none());
            assert!(retained_progress.upgrade().is_none());
            assert_eq!(shared.transports.get(), 1);
            assert_eq!(shared.images.status()["job"]["state"], "cancelled");
            assert_eq!(&*events.borrow(), &["opening", "cancelling", "finished"]);
            next.wait_turn().await?;
            drop(next);
            assert!(shared.fifo.is_idle());
            assert_eq!(shared.transports.get(), 0);
            shared.images.shutdown().await;
            Ok(())
        }
    }
}

#[cfg(not(feature = "image-io"))]
pub(super) type Manager = lane::Disabled;
#[cfg(not(feature = "image-io"))]
#[derive(Clone)]
pub(super) struct ToolBinding;
#[cfg(not(feature = "image-io"))]
pub(super) struct PreparedTool;
#[cfg(not(feature = "image-io"))]
impl ToolBinding {
    pub async fn prepare(
        &self,
        _: String,
        _: Rc<Admission>,
        _: Rc<engine::Cancellation>,
    ) -> Result<PreparedTool, ApiError> {
        Err(disabled())
    }
}
#[cfg(not(feature = "image-io"))]
impl Manager {
    pub fn bind_tool(&self) -> Result<ToolBinding, ApiError> {
        Err(disabled())
    }
    pub async fn run_tool(
        &self,
        _: PreparedTool,
        _: Rc<Admission>,
        _: Rc<engine::Cancellation>,
        _: u64,
        _: Rc<dyn Fn(&str)>,
    ) -> Result<GeneratedImage, ApiError> {
        Err(disabled())
    }
}
#[cfg(not(feature = "image-io"))]
fn disabled() -> ApiError {
    lane::unavailable("image_generation_unavailable", "image-io")
}

#[cfg(not(feature = "image-io"))]
pub(super) async fn configure_settings(
    _: image_profiles::Settings,
    _: &Controller,
    _: Option<&mut image_profiles::Profile>,
) -> Result<(), ApiError> {
    Err(disabled())
}
