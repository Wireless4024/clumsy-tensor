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
        Denied,
        MemoryPolicy,
    };
    use clumsy_tensor::{
        DType,
        Rng,
    };
    use clumsy_transformer::qwen::{
        image2_1::{
            dit::LoraAdapter,
            pipeline::{
                ComponentSource,
                Event,
                GenerateOptions,
                Phase,
                Pipeline,
                ReferencePixels,
                Sources,
                Workspace,
            },
            vae::{
                DecodeOptions,
                EncodeOptions,
                rgba8_from_planar,
            },
        },
        qwen3_vl::LoadOptions,
    };
    use image::ImageEncoder;
    use std::path::Path;

    const MAX_SIDE: usize = 2752;

    use super::image_profiles::Settings;

    struct OpenedSources {
        components: Sources,
        adapter: Option<LoraAdapter>,
    }

    impl Settings {
        async fn sources(
            &self,
            prompt: Option<&str>,
            references: &[ReferencePixels],
        ) -> Result<OpenedSources, ApiError> {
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
                use clumsy_nn::peft::{
                    AdapterFile,
                    CONFIG,
                    WEIGHTS,
                };
                let invalid = |e| ApiError::invalid("text_encoder_adapter", format!("{e:#}"));
                let file = AdapterFile::open_peft_files(directory.join(CONFIG), directory.join(WEIGHTS))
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
            if let Some(prompt) = prompt {
                let max_tokens = self
                    .max_tokens
                    .min(sources.text_encoder.config.decoder.max_position_embeddings);
                let prepared = if !references.is_empty() {
                    let vision = sources.vision.as_ref().ok_or_else(|| {
                        ApiError::invalid("configuration", "image edits require visual encoder weights")
                    })?;
                    let sizes: Vec<_> = references.iter().map(ReferencePixels::size).collect();
                    let plan = vision
                        .processor
                        .plan(&sizes)
                        .map_err(|error| ApiError::invalid("image", format!("{error:#}")))?;
                    if plan.images().len() != references.len()
                        || plan
                            .images()
                            .iter()
                            .zip(references)
                            .any(|(image, reference)| image.resized_size != reference.size())
                    {
                        return Err(ApiError::invalid(
                            "image",
                            "reference geometry would be resized by the visual processor",
                        ));
                    }
                    let rows: Vec<_> = plan.images().iter().map(|image| image.visual_rows).collect();
                    sources.processor.prepare_images(prompt, max_tokens, &rows)
                } else {
                    sources.processor.prepare(prompt, max_tokens)
                };
                prepared.map_err(|error| ApiError::invalid("prompt", format!("{error:#}")))?;
            }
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
            Ok(OpenedSources {
                components: sources,
                adapter,
            })
        }
        fn loading(&self, retained_host_bytes: u64) -> LoadOptions {
            LoadOptions {
                phase_memory: self.phase_memory,
                retained_host_bytes,
                ..Default::default()
            }
        }
        fn pipeline_from_sources(
            &self,
            sources: OpenedSources,
            device: Device,
            loading: LoadOptions,
        ) -> Result<Pipeline, ApiError> {
            let pipeline = Pipeline::new(sources.components, device, loading)
                .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
            Ok(match sources.adapter {
                Some(adapter) => pipeline.with_denoiser_adapter(adapter),
                None => pipeline,
            })
        }
        async fn pipeline(
            &self,
            device: Device,
            loading: LoadOptions,
            prompt: Option<&str>,
            references: &[ReferencePixels],
        ) -> Result<Pipeline, ApiError> {
            let sources = self.sources(prompt, references).await?;
            self.pipeline_from_sources(sources, device, loading)
        }
    }
    struct Configured {
        settings: Settings,
        fixed_steps: Option<usize>,
        selector: DeviceSelector,
        profile: Option<String>,
        profile_directory: Option<PathBuf>,
    }
    impl Configured {
        fn open_execution(&self) -> Result<(clumsy_runtime::Runtime, Device), ApiError> {
            let runtime = clumsy_runtime::Runtime::new().map_err(ApiError::internal)?;
            let device = self.selector.open_with_env_images().map_err(ApiError::internal)?;
            Ok((runtime, device))
        }
    }
    #[derive(Clone)]
    pub(crate) struct ToolBinding {
        config: Rc<Configured>,
    }
    pub(crate) struct PreparedTool {
        config: Rc<Configured>,
        request: Generate,
        parameters: Parameters,
        sources: OpenedSources,
    }
    impl ToolBinding {
        /// Capture file-backed sources while the parent still owns text residency.
        /// This performs metadata/tokenizer work without opening an execution device.
        pub async fn prepare(&self, prompt: String) -> Result<PreparedTool, ApiError> {
            let request = Generate {
                model: None,
                prompt,
                size: Some("512x512".into()),
                n: Some(1),
                response_format: None,
                output_format: None,
                stream: None,
                seed: None,
                steps: None,
            };
            let parameters = request.validate(&self.config.settings, self.config.fixed_steps)?;
            let sources = self.config.settings.sources(Some(&request.prompt), &[]).await?;
            Ok(PreparedTool {
                config: self.config.clone(),
                request,
                parameters,
                sources,
            })
        }
    }
    type Progress = Rc<dyn Fn(&str)>;
    #[derive(Default)]
    struct State {
        busy: Cell<bool>,
        job: RefCell<Option<Value>>,
        cancel: RefCell<Option<Rc<engine::Cancellation>>>,
        progress: RefCell<Option<Progress>>,
        changed: Notify,
    }
    /// This guard outlives accepted file reads and the final device drain.
    struct Operation(Rc<State>);
    impl Operation {
        async fn run<T>(
            &self,
            runtime: &mut clumsy_runtime::Runtime,
            cancel: &engine::Cancellation,
            work: impl Future<Output = Result<T, ApiError>>,
        ) -> Result<T, ApiError> {
            let cancelled = cancel.wait().inspect(|_| cancelling(&self.0));
            residency::run_request_work(runtime, cancelled, work).await
        }
    }
    impl Drop for Operation {
        fn drop(&mut self) {
            self.0.cancel.borrow_mut().take();
            self.0.progress.borrow_mut().take();
            self.0.busy.set(false);
            self.0.changed.notify_waiters();
        }
    }
    /// Cancelling the HTTP future must not abandon the numerical worker.
    struct ResponseOwner(Rc<engine::Cancellation>);
    impl Drop for ResponseOwner {
        fn drop(&mut self) {
            self.0.cancel(ApiError::cancelled());
        }
    }
    #[derive(Default)]
    pub(crate) struct Manager {
        configured: RefCell<Option<Rc<Configured>>>,
        state: Rc<State>,
        worker: RefCell<Option<clumsy_runtime::JoinHandle<()>>>,
        closing: Cell<bool>,
        next_tool_id: Cell<u64>,
    }
    impl Drop for Manager {
        fn drop(&mut self) {
            if let Some(worker) = self.worker.get_mut() {
                worker.abort();
            }
        }
    }
    impl Manager {
        pub fn references_storage(&self, storage: &Path) -> Result<bool> {
            self.configured
                .borrow()
                .as_ref()
                .map_or(Ok(false), |config| config.settings.references_storage(storage))
        }

        pub fn busy(&self) -> bool {
            self.state.busy.get()
        }
        pub fn model(&self) -> Option<String> {
            self.configured.borrow().as_ref().map(|c| c.settings.model.clone())
        }
        pub fn bind_tool(&self) -> Result<ToolBinding, ApiError> {
            Ok(ToolBinding {
                config: self.configuration()?,
            })
        }
        fn configuration(&self) -> Result<Rc<Configured>, ApiError> {
            self.configured.borrow().clone().ok_or_else(|| {
                ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "image_not_configured",
                    "configure image components through /api/images/configuration",
                )
            })
        }
        fn bind_direct(&self, permit: &Admission) -> Result<Rc<Configured>, ApiError> {
            let config = self.configuration()?;
            permit.ticket()?.narrow(config.selector);
            Ok(config)
        }
        pub fn status(&self) -> Value {
            json!({"enabled":true, "busy":self.busy(),
                "configuration":self.configured.borrow().as_ref().map(|c| &c.settings),
                "profile":self.configured.borrow().as_ref().and_then(|c| c.profile.as_ref()),
                "profile_directory":self.configured.borrow().as_ref().and_then(|c| c.profile_directory.as_ref()),
                "job":*self.state.job.borrow()})
        }
        fn begin(&self, controller: &Controller) -> Result<Operation, ApiError> {
            if controller.removing.get() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "model_removal_busy",
                    "wait for owned model removal before starting image work",
                ));
            }
            if matches!(controller.state(), "stopping" | "unloading") {
                return Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_transition",
                    "wait for server shutdown or model cleanup to finish",
                ));
            }
            self.begin_owned()
        }
        fn begin_owned(&self) -> Result<Operation, ApiError> {
            if self.closing.get() {
                return Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_transition",
                    "wait for server shutdown or model cleanup to finish",
                ));
            }
            if self.state.busy.replace(true) {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "image_busy",
                    "wait for image generation and cleanup to finish",
                ));
            }
            Ok(Operation(self.state.clone()))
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
            let serial = self.next_tool_id.get();
            self.next_tool_id.set(
                serial
                    .checked_add(1)
                    .ok_or_else(|| ApiError::internal("image tool ID overflow"))?,
            );
            let id = format!("image_tool_{serial}");
            let PreparedTool {
                config,
                request,
                parameters,
                sources,
            } = prepared;
            let state = operation.0.clone();
            *state.cancel.borrow_mut() = Some(cancel.clone());
            *state.progress.borrow_mut() = Some(progress);
            *state.job.borrow_mut() = Some(json!({"id":id,"state":"running","phase":"opening","completed_steps":0,
                "total_steps":parameters.steps,"seed":parameters.seed.to_string(),"width":parameters.width,"height":parameters.height,"error":null}));
            phase(&state, "opening");
            let (done, result) = oneshot::channel();
            let worker = clumsy_runtime::spawn(async move {
                let result = if cancel.is_cancelled() {
                    cancelling(&state);
                    Err(cancel.wait().await)
                } else {
                    match config.open_execution() {
                        Ok((mut runtime, device)) => {
                            let result = operation
                                .run(&mut runtime, &cancel, async {
                                    let pipeline = config.settings.pipeline_from_sources(
                                        sources,
                                        device.clone(),
                                        config.settings.loading(retained_host_bytes),
                                    )?;
                                    let generated = execute_pipeline(
                                        pipeline,
                                        &config.settings,
                                        &device,
                                        &request,
                                        &[],
                                        &parameters,
                                        &state,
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
                                })
                                .await;
                            let cleanup = crate::drain(device).await.map_err(|error| {
                                ApiError::new(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    "image_cleanup_failed",
                                    format!("image device cleanup failed: {error:#}"),
                                )
                            });
                            cleanup.and(result)
                        }
                        Err(error) => Err(error),
                    }
                };
                finished(&state, &result);
                drop(operation);
                drop(permit);
                let _ = done.send(result);
            });
            self.worker.borrow_mut().replace(worker);
            result.await.map_err(|_| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "image_cleanup_failed",
                    "image worker stopped before acknowledging cleanup",
                )
            })?
        }
        pub async fn shutdown(&self) {
            self.closing.set(true);
            if let Some(cancel) = self.state.cancel.borrow().as_ref() {
                cancel.cancel(ApiError::cancelled());
            }
            let worker = self.worker.borrow_mut().take();
            if let Some(worker) = worker {
                let _ = worker.await;
            }
            loop {
                let changed = self.state.changed.notified();
                if !self.busy() {
                    break;
                }
                changed.await;
            }
            self.configured.borrow_mut().take();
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
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "image_busy",
                "wait for queued inference and cleanup before changing image configuration",
            ));
        }
        let operation = controller.images.begin(controller)?;
        let cancel = Rc::new(engine::Cancellation::default());
        *operation.0.job.borrow_mut() = None;
        *operation.0.cancel.borrow_mut() = Some(cancel.clone());
        let device = selector
            .open_with_env_images()
            .map_err(|e| ApiError::invalid("device", e.to_string()))?;
        // Metadata validation only. Each request captures its own immutable source
        // generation and charges the then-current retained host backing.
        let fixed_steps = {
            let opening = settings.pipeline(device, settings.loading(0), None, &[]).fuse();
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
        *controller.images.configured.borrow_mut() = Some(Rc::new(Configured {
            settings,
            fixed_steps,
            selector,
            profile,
            profile_directory,
        }));
        drop(operation);
        Ok(())
    }
    pub(crate) fn clear(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "image_busy",
                "wait for queued inference and cleanup before changing image configuration",
            ));
        }
        let operation = controller.images.begin(controller)?;
        controller.images.configured.borrow_mut().take();
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.images.status()))
    }
    pub(crate) async fn cancel(
        request: Request<Incoming>,
        controller: &Controller,
        id: &str,
    ) -> Result<Response<ResponseBody>, ApiError> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Empty {}
        let _: Empty =
            serde_json::from_slice(&body(request).await?).map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let state = &controller.images.state;
        let mut job = state.job.borrow_mut();
        let Some(job) = job.as_mut().filter(|job| job["id"].as_str() == Some(id)) else {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "image_not_found",
                "image request not found",
            ));
        };
        if state.busy.get()
            && let Some(cancel) = state.cancel.borrow().as_ref()
        {
            job["state"] = "cancelling".into();
            cancel.cancel(ApiError::cancelled());
        }
        Ok(json_response(StatusCode::OK, job.clone()))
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
    fn phase_name(phase: Phase) -> &'static str {
        match phase {
            Phase::Vision => "vision",
            Phase::Conditioning => "conditioning",
            Phase::ReferenceEncoding => "reference_encoding",
            Phase::Denoising => "denoising",
            Phase::Decoding => "decoding",
        }
    }
    fn phase(state: &State, name: &str) {
        if let Some(job) = state.job.borrow_mut().as_mut() {
            job["phase"] = name.into();
        }
        report_progress(state, name);
    }
    fn report_progress(state: &State, message: &str) {
        let progress = state.progress.borrow().clone();
        if let Some(progress) = progress {
            progress(message);
        }
    }
    fn cancelling(state: &State) {
        if let Some(job) = state.job.borrow_mut().as_mut() {
            job["state"] = "cancelling".into();
        }
        report_progress(state, "cancelling");
    }
    fn finished<T>(state: &State, result: &Result<T, ApiError>) {
        if let Some(job) = state.job.borrow_mut().as_mut() {
            job["state"] = match result {
                Ok(_) => "succeeded",
                Err(error) if error.code == "request_cancelled" => "cancelled",
                Err(_) => "failed",
            }
            .into();
            job["error"] = result.as_ref().err().map(ApiError::value).unwrap_or(Value::Null);
        }
        phase(state, "finished");
    }
    // A peer keeps its own device budget. Its host allocations and reservations
    // spend the same RAM and pinned limits as every image phase. Pinned bytes
    // are already part of the total; only reduce the separate pinned allowance.
    fn retain_host(
        loading: &mut LoadOptions,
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
    ) -> Result<LoadOptions, ApiError> {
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
        let retained = transport::retained_ingress_bytes(shared.capacity)?
            + shared.artifacts.borrow().managed_bytes()
            + shared.media_budget.managed_bytes()
            + shared.output_budget.managed_bytes()
            + workspace;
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
        config: &Configured,
        device: &Device,
        request: &Generate,
        references: &[ReferencePixels],
        parameters: &Parameters,
        state: &State,
        loading: LoadOptions,
    ) -> Result<GeneratedImage, ApiError> {
        let settings = &config.settings;
        let pipeline = settings
            .pipeline(device.clone(), loading, Some(&request.prompt), references)
            .await?;
        execute_pipeline(pipeline, settings, device, request, references, parameters, state).await
    }
    async fn execute_pipeline(
        mut pipeline: Pipeline,
        settings: &Settings,
        device: &Device,
        request: &Generate,
        references: &[ReferencePixels],
        parameters: &Parameters,
        state: &State,
    ) -> Result<GeneratedImage, ApiError> {
        let execution_error = |error: anyhow::Error| {
            if let Some(denied) = error.downcast_ref::<Denied>()
                && let Some(job) = state.job.borrow_mut().as_mut()
            {
                job["memory_admission"] = json!(denied.report);
            }
            if error.is::<Denied>() || clumsy_tensor::memory::is_memory_pressure(&error) {
                ApiError::memory_admission(error, None, settings.phase_memory)
            } else {
                ApiError::internal(format!("{error:#}"))
            }
        };
        phase(state, "initializing");
        let latents = Rng::new(parameters.seed)
            .normal(
                &[64, parameters.height / 16, parameters.width / 16],
                DType::BF16,
                device,
                0.,
                1.,
            )
            .await
            .with_context(|| format!("image initialization on {device}"))
            .map_err(execution_error)?
            .into_tensor();
        let options = GenerateOptions {
            max_tokens: settings.max_tokens,
            steps: parameters.steps,
            workspace: Workspace {
                vision: settings.workspace_bytes,
                text_encoder: settings.workspace_bytes,
                reference_encoding: settings.workspace_bytes,
                denoising: settings.workspace_bytes,
                decoding: settings.workspace_bytes,
            },
            encode: EncodeOptions {
                max_attention_score_bytes: settings.max_attention_score_bytes,
            },
            decode: DecodeOptions {
                max_attention_score_bytes: settings.max_attention_score_bytes,
            },
            ..GenerateOptions::new(settings.max_prefix_cache_bytes)
        };
        let observe = |event| {
            match event {
                Event::Admitted {
                    phase: current, report, ..
                } => {
                    if let Some(job) = state.job.borrow_mut().as_mut() {
                        job["memory_admission"] = serde_json::to_value(report)?;
                    }
                    phase(state, phase_name(current));
                }
                Event::Loaded {
                    phase: current,
                    weight_bytes,
                    ..
                } => {
                    if let Some(job) = state.job.borrow_mut().as_mut() {
                        job["weight_bytes"] = weight_bytes.into();
                    }
                    phase(state, phase_name(current));
                }
                Event::Step { completed, total, .. } => {
                    if let Some(job) = state.job.borrow_mut().as_mut() {
                        job["completed_steps"] = completed.into();
                    }
                    report_progress(state, &format!("denoising {completed}/{total}"));
                }
                Event::Released { phase, .. } => {
                    report_progress(state, &format!("released {}", phase_name(phase)));
                }
            }
            Ok(())
        };
        let rgba = if !references.is_empty() {
            pipeline
                .edit_images_observed(&request.prompt, references, latents, options, observe)
                .await
        } else {
            pipeline
                .generate_observed(&request.prompt, latents, options, observe)
                .await
        }
        .map_err(execution_error)?;
        phase(state, "encoding");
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
        let permit = controller.admit_transport()?;
        permit.enqueue(controller)?;
        // Bind the logical text generation before any await. Management rejects
        // changes while this ticket exists, including while its body is read.
        let text = controller.pending_instance().ok();
        let config = controller.images.bind_direct(&permit)?;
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
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
            ready = permit.wait_turn().fuse() => ready?,
        }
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
        let id = controller.id("image");
        let state = operation.0.clone();
        let cancel = Rc::new(engine::Cancellation::default());
        *state.cancel.borrow_mut() = Some(cancel.clone());
        *state.job.borrow_mut() = Some(json!({"id":id,"state":"running","phase":"opening","completed_steps":0,
            "total_steps":parameters.steps,"seed":parameters.seed.to_string(),"width":parameters.width,"height":parameters.height,"error":null}));
        // Known conversion/PNG/base64/JSON backing, separate from the pipeline's
        // own latent/prefix/RGBA charges. This is not an activation estimator.
        let workspace = (parameters.width * parameters.height) as u64 * 64 + 1024 * 1024;
        let owner = ResponseOwner(cancel.clone());
        let (done, result) = oneshot::channel();
        let shared = controller.shared.clone();
        let worker = clumsy_runtime::spawn(async move {
            phase(&state, "preparing");
            let prepared = futures_util::select_biased! {
                error = cancel.wait().fuse() => {
                    cancelling(&state);
                    Err(error)
                },
                result = prepare_image(&shared, text.as_ref(), &permit, &cancel, &config, workspace).fuse() => result,
            };
            let result = match prepared.and_then(|loading| {
                config
                    .open_execution()
                    .map(|(runtime, device)| (runtime, device, loading))
            }) {
                Ok((mut runtime, device, loading)) => {
                    let work = execute(&config, &device, &request, &references, &parameters, &state, loading);
                    let result = operation.run(&mut runtime, &cancel, work).await;
                    // Do not retain a separate image execution owner when a text
                    // model can next acquire the device.
                    let cleanup = crate::drain(device).await.map_err(ApiError::internal);
                    cleanup.and(result)
                }
                Err(error) => Err(error),
            };
            drop(references);
            let result = result.map(|image| image.into_http_response(&id));
            finished(&state, &result);
            drop(operation);
            drop(permit);
            let _ = done.send(result);
        });
        controller.images.worker.borrow_mut().replace(worker);
        let response = futures_util::select_biased! {
            result = result.fuse() => result.map_err(|_| ApiError::internal("image worker stopped"))??,
            read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
        };
        drop(owner);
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
            *manager.configured.borrow_mut() = Some(Rc::new(Configured {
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
            for disconnect in [false, true] {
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
                    let response_owner = ResponseOwner(cancel.clone());
                    let mut request_runtime = runtime()?;
                    let (work, gate) = gated_read().await?;
                    let cleanup = async {
                        let result = operation.run(&mut request_runtime, &cancel, work).await;
                        crate::drain(Device::Cpu).await.map_err(ApiError::internal)?;
                        finished(state, &result);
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
                let lifecycle::Change::Suspend { reply, .. } = changes.try_recv()? else {
                    panic!("expected suspend")
                };
                text.mark_released();
                reply.send(Ok(())).unwrap();
                prepare.await?;
            }
            assert!(futures_util::poll!(&mut resume).is_pending());
            assert!(changes.is_empty());
            drop(image);
            assert!(futures_util::poll!(&mut resume).is_pending());
            let lifecycle::Change::Resume { reply, .. } = changes.try_recv()? else {
                panic!("expected resume")
            };
            *text.ready.borrow_mut() = Some(ready);
            text.mark_ready();
            reply.send(Ok(())).unwrap();
            resume.await?;
            Ok(())
        }

        #[clumsy_compute_macros::test]
        async fn tool_binding_rejects_bounds_before_opening_sources() -> Result<()> {
            let manager = Manager::default();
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
                    .prepare(prompt.into())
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
        #[ignore = "generated image checkpoints: see MANUAL_TESTS.md"]
        async fn tool_child_uses_captured_sources_and_parent_fifo_for_real_png() -> Result<()> {
            let shared = shared();
            configure(&shared.images, fixture_settings());
            let binding = shared.images.bind_tool()?;
            configure(&shared.images, Settings::default());
            let mut prepared = binding.prepare("A red cube.".into()).await?;
            assert_eq!(
                (
                    prepared.parameters.width,
                    prepared.parameters.height,
                    prepared.parameters.steps
                ),
                (512, 512, 40)
            );
            assert_eq!(prepared.config.settings.model, "image-fixture");
            assert!(shared.fifo.is_idle());
            assert_eq!(shared.transports.get(), 0);
            assert!(!shared.images.busy());

            // The public request remains 512/40. Shrink only this private
            // numerical fixture so ownership coverage stays inexpensive on CPU.
            prepared.parameters = Parameters {
                width: 32,
                height: 32,
                seed: 2026,
                steps: 2,
            };
            let mut settings = prepared.config.settings.clone();
            settings.processor = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("missing-captured-image-processor");
            prepared.config = Rc::new(Configured {
                settings,
                fixed_steps: None,
                selector: DeviceSelector::Cpu,
                profile: None,
                profile_directory: None,
            });

            let parent = admit(&shared)?;
            parent.wait_turn().await?;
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
                shared.images.run_tool(
                    prepared,
                    parent,
                    Rc::new(engine::Cancellation::default()),
                    TOOL_WORKSPACE_BYTES,
                    progress,
                ),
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
            let prepared = shared.images.bind_tool()?.prepare("A red cube.".into()).await?;
            let parent = admit(&shared)?;
            parent.wait_turn().await?;
            let retained_parent = Rc::downgrade(&parent);
            let next = admit(&shared)?;
            let cancel = Rc::new(engine::Cancellation::default());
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
#[derive(Default)]
pub(super) struct Manager {}
#[cfg(not(feature = "image-io"))]
#[derive(Clone)]
pub(super) struct ToolBinding;
#[cfg(not(feature = "image-io"))]
pub(super) struct PreparedTool;
#[cfg(not(feature = "image-io"))]
impl ToolBinding {
    pub async fn prepare(&self, _: String) -> Result<PreparedTool, ApiError> {
        Err(disabled())
    }
}
#[cfg(not(feature = "image-io"))]
impl Manager {
    pub fn references_storage(&self, _: &std::path::Path) -> Result<bool> {
        Ok(false)
    }

    pub fn busy(&self) -> bool {
        false
    }
    pub fn model(&self) -> Option<String> {
        None
    }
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
    pub fn status(&self) -> Value {
        json!({"enabled":false,"busy":false,"configuration":null,"job":null})
    }
    pub async fn shutdown(&self) {}
}
#[cfg(not(feature = "image-io"))]
fn disabled() -> ApiError {
    ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "image_generation_unavailable",
        "this executable requires the image-io feature for image generation",
    )
}
#[cfg(not(feature = "image-io"))]
pub(super) async fn configure(_: Request<Incoming>, _: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "image-io"))]
pub(super) fn clear(_: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "image-io"))]
pub(super) async fn cancel(_: Request<Incoming>, _: &Controller, _: &str) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "image-io"))]
pub(super) async fn generate(
    _: Request<Incoming>,
    _: &Controller,
    _: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}

#[cfg(not(feature = "image-io"))]
pub(super) async fn edit_image(
    _: Request<Incoming>,
    _: &Controller,
    _: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}

#[cfg(not(feature = "image-io"))]
pub(super) async fn configure_settings(
    _: image_profiles::Settings,
    _: &Controller,
    _: Option<&mut image_profiles::Profile>,
) -> Result<(), ApiError> {
    Err(disabled())
}
