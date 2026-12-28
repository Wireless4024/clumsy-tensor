//! Native Qwen3-TTS synthesis through the shared FIFO and cleanup owner.
use super::*;

#[cfg(feature = "audio-io")]
mod stream;
#[cfg(feature = "audio-io")]
pub(super) use stream::StreamBody;

#[cfg(feature = "audio-io")]
struct SpeechResult {
    input_tokens: usize,
    output_tokens: usize,
    bytes: Option<Bytes>,
    frames: usize,
    samples: usize,
    finish: &'static str,
    seed: u64,
}

#[cfg(feature = "audio-io")]
pub(super) use enabled::*;
#[cfg(feature = "audio-io")]
mod enabled {
    use super::*;
    use speech_profiles::{
        Profile,
        RequestSettings,
        Settings,
    };
    use std::num::NonZeroUsize;
    use std::path::Path;
    mod voices;
    use clumsy_nn::resource::Denied;
    use clumsy_transformer::qwen::qwen3_tts::{
        PreparedSpeaker,
        StreamingOptions,
        Synthesis,
        SynthesisOptions,
        SynthesisSummary,
        Synthesizer,
        Voice,
        codec::LoadOptions,
        generator::{
            CodeSelection,
            GenerationOptions,
            ModelKind,
        },
    };
    pub(crate) use voices::{
        design,
        list_voices,
        save_voice,
    };

    const BODY_LIMIT: usize = 128 * 1024;

    impl Settings {
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            let cache = profiles::models::effective_cache_dir(&self.source, self.cache_dir.as_deref());
            let designer_cache = self
                .designer_source
                .as_deref()
                .and_then(|source| profiles::models::effective_cache_dir(source, self.cache_dir.as_deref()));
            let source = Path::new(&self.source);
            profiles::models::paths_reference_storage(
                storage,
                (source.is_absolute() || source.exists())
                    .then_some(source)
                    .into_iter()
                    .chain(
                        self.designer_source
                            .as_deref()
                            .map(Path::new)
                            .filter(|path| path.is_absolute() || path.exists()),
                    )
                    .chain(cache.as_deref())
                    .chain(designer_cache.as_deref()),
            )
        }
    }

    fn validate_settings(settings: &Settings) -> Result<DeviceSelector, ApiError> {
        settings
            .validate()
            .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
        let selector: DeviceSelector = settings
            .device
            .parse()
            .map_err(|e: anyhow::Error| ApiError::invalid("device", e.to_string()))?;
        if !selector.is_compiled() {
            return Err(ApiError::invalid(
                "device",
                "the selected backend is not compiled into this executable",
            ));
        }
        Ok(selector)
    }
    struct Configured {
        settings: Settings,
        selector: DeviceSelector,
        synthesizer: Synthesizer,
        designer: Option<Synthesizer>,
        profile: Profile,
    }
    impl Configured {
        fn capabilities(&self) -> Value {
            let config = &self.synthesizer.config().talker_config;
            let mut voices = config.spk_id.keys().cloned().collect::<Vec<_>>();
            if self.synthesizer.config().tts_model_type == ModelKind::Base
                && let Ok(saved) = self.profile.voices(Some(self.synthesizer.identity()))
            {
                voices.extend(
                    saved
                        .iter()
                        .filter(|v| v["compatible"] == true)
                        .filter_map(|v| v["id"].as_str().map(str::to_owned)),
                );
            }
            let mut languages = vec!["auto"];
            languages.extend(config.codec_language_id.keys().map(String::as_str));
            json!({"task":"audio_speech", "formats":["wav","pcm"], "sample_rate":24000,
                "channels":1, "native_dtype":"f32", "encodings":{"wav":"ieee_f32le","pcm":"pcm_s16le"}, "streaming":true,
                "streaming_format":"pcm_s16le", "stream_formats":["audio","sse"],
                "streaming_response_formats":["pcm"], "default_chunk_frames":StreamingOptions::default().chunk_frames,
                "max_chunk_frames":StreamingOptions::MAX_CHUNK_FRAMES,
                "max_frames":self.settings.max_frames, "max_duration_seconds":self.settings.max_frames as f64 * 0.08,
                "voices":voices, "languages":languages,
                "model_type":self.synthesizer.config().tts_model_type,
                "voice_design":self.designer.is_some(), "saved_voice_mode":"x_vector_only",
                "identity":self.synthesizer.identity(),
                "designer_identity":self.designer.as_ref().map(Synthesizer::identity),
                "sampling":{"temperature":0.9,"top_k":50,"top_p":1.0,"repetition_penalty":1.05,
                    "independent_predictor":true,"native_seed_replay":true}})
        }
    }
    #[derive(Default)]
    struct State {
        busy: Cell<bool>,
        job: RefCell<Option<Value>>,
        cancel: RefCell<Option<Rc<engine::Cancellation>>>,
        progress: RefCell<LoadProgress>,
        changed: Notify,
        preview: RefCell<Option<Rc<voices::Preview>>>,
    }
    struct Operation(Rc<State>);
    impl Drop for Operation {
        fn drop(&mut self) {
            self.0.cancel.borrow_mut().take();
            self.0.busy.set(false);
            self.0.changed.notify_waiters();
        }
    }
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
            let configured = self.configured.borrow();
            let Some(config) = configured.as_ref() else {
                return Ok(false);
            };
            if config.settings.references_storage(storage)? {
                return Ok(true);
            }
            for source in std::iter::once(&config.synthesizer).chain(config.designer.as_ref()) {
                let directory = source.source_directory();
                let codec = directory.join("speech_tokenizer");
                if profiles::models::paths_reference_storage(storage, [directory, codec.as_path()])? {
                    return Ok(true);
                }
            }
            Ok(false)
        }

        pub fn busy(&self) -> bool {
            self.state.busy.get()
        }
        pub fn model(&self) -> Option<String> {
            self.configured
                .borrow()
                .as_ref()
                .map(|config| config.settings.model.clone())
        }
        pub fn capabilities(&self) -> Option<Value> {
            self.configured.borrow().as_ref().map(|config| config.capabilities())
        }
        pub fn status(&self) -> Value {
            json!({"enabled":true,"busy":self.busy(),
                "configuration":self.configured.borrow().as_ref().map(|config| &config.settings),
                "profile":self.configured.borrow().as_ref().map(|config| &config.profile.id),
                "profile_directory":self.configured.borrow().as_ref().and_then(|config| config.profile.directory.as_ref()),
                "capabilities":self.capabilities(),"job":*self.state.job.borrow(),
                "load":self.state.progress.borrow().snapshot()})
        }
        fn begin(&self, controller: &Controller) -> Result<Operation, ApiError> {
            if controller.removing.get() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "model_removal_busy",
                    "wait for owned model removal before starting speech work",
                ));
            }
            if self.closing.get() || matches!(controller.state(), "stopping" | "unloading") {
                return Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "model_transition",
                    "wait for server cleanup to finish",
                ));
            }
            if self.state.busy.replace(true) {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "speech_busy",
                    "wait for speech and cleanup to finish",
                ));
            }
            Ok(Operation(self.state.clone()))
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
            self.state.preview.borrow_mut().take();
        }
    }
    pub(crate) async fn configure(
        request: Request<Incoming>,
        controller: &Controller,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let _permit = controller.admit_transport()?;
        let request: RequestSettings = serde_json::from_slice(&body_limit(request, BODY_LIMIT).await?)
            .map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let mut profile = Profile::resolve(
            controller.profiles_root.as_deref(),
            &request.profile,
            request.overrides,
            controller.discovery.default_device(),
        )
        .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
        profile.requested.settings.resolve_sources(controller).await?;
        let settings = profile.requested.settings.clone();
        let selector = validate_settings(&settings)?;
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "speech_busy",
                "wait for queued inference and cleanup before changing speech configuration",
            ));
        }
        let operation = controller.speech.begin(controller)?;
        let progress = LoadProgress::default();
        *operation.0.progress.borrow_mut() = progress.clone();
        *operation.0.job.borrow_mut() = None;
        let cancel = Rc::new(engine::Cancellation::default());
        *operation.0.cancel.borrow_mut() = Some(cancel.clone());
        let owner = ResponseOwner(cancel.clone());
        let synthesizer = {
            let opening = async {
                let source = Synthesizer::resolve(
                    &settings.source,
                    PretrainedOptions {
                        revision: settings.revision.clone(),
                        cache_dir: settings.cache_dir.clone(),
                        local_files_only: settings.offline,
                        progress: Some(progress.clone()),
                        hub_runtime: HubRuntime::CurrentTokio,
                        ..Default::default()
                    },
                )
                .await?;
                match &settings.adapter {
                    Some(path) => source.with_preset_adapter(path).await,
                    None => Ok(source),
                }
            }
            .fuse();
            futures_util::pin_mut!(opening);
            futures_util::select_biased! {
                error = cancel.wait().fuse() => return Err(error),
                result = opening => result.map_err(|e| ApiError::invalid("source", format!("{e:#}")))?,
            }
        };
        if settings.max_frames > synthesizer.max_frames() {
            return Err(ApiError::invalid(
                "max_frames",
                "frame limit exceeds the paired codec context",
            ));
        }
        if !matches!(
            synthesizer.config().tts_model_type,
            ModelKind::Base | ModelKind::CustomVoice
        ) {
            return Err(ApiError::invalid(
                "source",
                "speech source must be Base or CustomVoice; use designer_source for VoiceDesign",
            ));
        }
        let designer = if let Some(source) = &settings.designer_source {
            if synthesizer.config().tts_model_type != ModelKind::Base {
                return Err(ApiError::invalid(
                    "source",
                    "saving designed voices requires an explicit Base source",
                ));
            }
            let opening = Synthesizer::resolve(
                source,
                PretrainedOptions {
                    revision: settings.designer_revision.clone(),
                    cache_dir: settings.cache_dir.clone(),
                    local_files_only: settings.offline,
                    progress: Some(progress),
                    hub_runtime: HubRuntime::CurrentTokio,
                    ..Default::default()
                },
            )
            .fuse();
            futures_util::pin_mut!(opening);
            let designer = futures_util::select_biased! {
                error = cancel.wait().fuse() => return Err(error),
                result = opening => result.map_err(|e| ApiError::invalid("designer_source", format!("{e:#}")))?,
            };
            if designer.config().tts_model_type != ModelKind::VoiceDesign || settings.max_frames > designer.max_frames()
            {
                return Err(ApiError::invalid(
                    "designer_source",
                    "designer must be VoiceDesign with sufficient codec context",
                ));
            }
            Some(designer)
        } else {
            None
        };
        if let Some(directory) = &profile.directory {
            for source in std::iter::once(&synthesizer).chain(designer.as_ref()) {
                profiles::ensure_separate_profile(directory, source.source_directory())
                    .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
            }
            profile
                .save(false)
                .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
        }
        *controller.speech.configured.borrow_mut() = Some(Rc::new(Configured {
            settings,
            selector,
            synthesizer,
            designer,
            profile,
        }));
        controller.speech.state.preview.borrow_mut().take();
        drop(owner);
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.speech.status()))
    }
    pub(crate) fn list_profiles(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
        let profiles = speech_profiles::discover(controller.profiles_root.as_deref())
            .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
        Ok(json_response(StatusCode::OK, json!({"profiles":profiles})))
    }
    pub(crate) async fn profile(
        request: Request<Incoming>,
        controller: &Controller,
        save: bool,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let _permit = controller.admit_transport()?;
        let request: RequestSettings = serde_json::from_slice(&body_limit(request, BODY_LIMIT).await?)
            .map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let mut profile = Profile::resolve(
            controller.profiles_root.as_deref(),
            &request.profile,
            request.overrides,
            controller.discovery.default_device(),
        )
        .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
        profile.requested.settings.resolve_sources(controller).await?;
        if save {
            profile
                .save(true)
                .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
        }
        Ok(json_response(StatusCode::OK, profile.snapshot()))
    }

    pub(crate) fn clear(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "speech_busy",
                "wait for queued inference and cleanup before clearing speech configuration",
            ));
        }
        let operation = controller.speech.begin(controller)?;
        controller.speech.configured.borrow_mut().take();
        controller.speech.state.preview.borrow_mut().take();
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.speech.status()))
    }
    pub(crate) async fn cancel(
        request: Request<Incoming>,
        controller: &Controller,
        id: &str,
    ) -> Result<Response<ResponseBody>, ApiError> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Empty {}
        let _: Empty = serde_json::from_slice(&body_limit(request, BODY_LIMIT).await?)
            .map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let state = &controller.speech.state;
        let mut job = state.job.borrow_mut();
        let Some(job) = job.as_mut().filter(|job| job["id"].as_str() == Some(id)) else {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "speech_not_found",
                "speech request not found",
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
    struct SpeechRequest {
        model: String,
        input: String,
        voice: String,
        response_format: Option<String>,
        stream_format: Option<String>,
        speed: Option<f64>,
        #[serde(default, rename = "clumsy")]
        controls: Option<Controls>,
    }
    #[derive(Deserialize)]
    #[serde(default, deny_unknown_fields)]
    struct Controls {
        language: String,
        max_frames: Option<usize>,
        repetition_penalty: f32,
        do_sample: bool,
        temperature: f64,
        top_k: usize,
        top_p: f64,
        predictor_do_sample: bool,
        predictor_temperature: f64,
        predictor_top_k: usize,
        predictor_top_p: f64,
        seed: Option<u64>,
        chunk_frames: Option<usize>,
    }
    impl Default for Controls {
        fn default() -> Self {
            Self {
                language: "english".into(),
                max_frames: None,
                repetition_penalty: 1.05,
                do_sample: true,
                temperature: 0.9,
                top_k: 50,
                top_p: 1.,
                predictor_do_sample: true,
                predictor_temperature: 0.9,
                predictor_top_k: 50,
                predictor_top_p: 1.,
                seed: None,
                chunk_frames: None,
            }
        }
    }
    impl SpeechRequest {
        fn sse(&self) -> Result<bool, ApiError> {
            match self.stream_format.as_deref().unwrap_or("audio") {
                "audio" => Ok(false),
                "sse" => Ok(true),
                _ => Err(ApiError::invalid(
                    "stream_format",
                    "supported stream formats are audio and sse",
                )),
            }
        }
        fn streaming(&self, controls: &Controls) -> Result<Option<StreamingOptions>, ApiError> {
            let sse = self.sse()?;
            match self.response_format.as_deref().unwrap_or("wav") {
                "wav" if sse => Err(ApiError::invalid(
                    "stream_format",
                    "SSE speech requires response_format=pcm",
                )),
                "wav" if controls.chunk_frames.is_some() => Err(ApiError::invalid(
                    "chunk_frames",
                    "chunk_frames requires response_format=pcm",
                )),
                "wav" => Ok(None),
                "pcm" => {
                    let options = StreamingOptions {
                        chunk_frames: controls.chunk_frames.unwrap_or(4),
                    };
                    options
                        .validate()
                        .map_err(|error| ApiError::invalid("chunk_frames", error.to_string()))?;
                    Ok(Some(options))
                }
                _ => Err(ApiError::invalid(
                    "response_format",
                    "supported speech formats are wav and pcm",
                )),
            }
        }

        fn options(&self, settings: &Settings, controls: &Controls) -> Result<GenerationOptions, ApiError> {
            if self.model != settings.model {
                return Err(ApiError::invalid(
                    "model",
                    "model does not match the configured speech alias",
                ));
            }
            if self.input.trim().is_empty() || self.input.len() > settings.max_text_bytes {
                return Err(ApiError::invalid(
                    "input",
                    "text must be nonblank and fit the configured byte limit",
                ));
            }
            if self.voice.len() > 128 || controls.language.len() > 64 {
                return Err(ApiError::invalid(
                    "voice",
                    "voice or language name exceeds its byte limit",
                ));
            }
            self.streaming(controls)?;
            if self.speed.unwrap_or(1.) != 1. {
                return Err(ApiError::invalid("speed", "native speech output requires speed=1"));
            }
            let c = controls;
            let max_frames = c.max_frames.unwrap_or(settings.max_frames);
            if max_frames == 0 || max_frames > settings.max_frames {
                return Err(ApiError::invalid(
                    "max_frames",
                    "frame limit exceeds the configured speech limit",
                ));
            }
            Ok(GenerationOptions {
                max_frames,
                repetition_penalty: c.repetition_penalty,
                seed: c.seed,
                talker: if c.do_sample {
                    CodeSelection::Sample {
                        temperature: c.temperature,
                        top_k: NonZeroUsize::new(c.top_k),
                        top_p: c.top_p,
                    }
                } else {
                    CodeSelection::Greedy
                },
                predictor: if c.predictor_do_sample {
                    CodeSelection::Sample {
                        temperature: c.predictor_temperature,
                        top_k: NonZeroUsize::new(c.predictor_top_k),
                        top_p: c.predictor_top_p,
                    }
                } else {
                    CodeSelection::Greedy
                },
            })
        }
    }
    fn phase(state: &State, phase: &str) {
        if let Some(job) = state.job.borrow_mut().as_mut() {
            job["phase"] = phase.into();
        }
    }
    fn execution_error(error: anyhow::Error, state: &State) -> ApiError {
        if let Some(error) = error.downcast_ref::<ApiError>() {
            error.clone()
        } else if let Some(denied) = error.downcast_ref::<Denied>() {
            if let Some(job) = state.job.borrow_mut().as_mut() {
                job["memory_admission"] = json!(denied.report);
            }
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "memory_admission_failed",
                format!("{error:#}"),
            )
        } else {
            ApiError::internal(format!("{error:#}"))
        }
    }
    enum WorkResult {
        Wav(Synthesis),
        Stream(SynthesisSummary),
    }
    enum Reply {
        Wav(oneshot::Receiver<Result<SpeechResult, ApiError>>),
        Stream(StreamBody),
    }

    pub(crate) async fn synthesize(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let permit = controller.admit_transport()?;
        permit.enqueue(controller)?;
        let text = controller.pending_instance().ok();
        let header = extensions::read::<Controls>(request.headers())?;
        let mut request: SpeechRequest = serde_json::from_slice(&body_limit(request, BODY_LIMIT).await?)
            .map_err(|e| ApiError::invalid("body", e.to_string()))?;
        if header.is_some() && request.controls.is_some() {
            return Err(ApiError::invalid(
                "clumsy",
                "send native controls in either X-Clumsy-Options or clumsy, not both",
            ));
        }
        let controls = header.or(request.controls.take()).unwrap_or_default();
        let config = controller.speech.configured.borrow().clone().ok_or_else(|| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "speech_not_configured",
                "configure a speech profile through /api/speech/configuration",
            )
        })?;
        let generation = request.options(&config.settings, &controls)?;
        let streaming = request.streaming(&controls)?;
        let sse = request.sse()?;
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
            ready = permit.wait_turn().fuse() => ready?,
        }
        // Reject unsupported voice/text/context before releasing healthy text.
        let prepared = if config.synthesizer.config().tts_model_type == ModelKind::Base {
            let saved = config
                .profile
                .load_voice(&request.voice, config.synthesizer.identity())
                .map_err(|e| ApiError::invalid("voice", format!("{e:#}")))?;
            let speaker = PreparedSpeaker::from_safetensors(
                &saved.prompt,
                saved.metadata.base,
                config.synthesizer.config().talker_config.stack.backbone.hidden_size,
            )
            .map_err(|e| ApiError::invalid("voice", format!("{e:#}")))?;
            Some(speaker)
        } else {
            None
        };
        let voice = prepared.as_ref().map_or(Voice::Preset(&request.voice), Voice::Speaker);
        config
            .synthesizer
            .validate_request(&request.input, voice, &controls.language, &generation)
            .map_err(|e| ApiError::invalid("input", format!("{e:#}")))?;
        let output_bytes = streaming
            .as_ref()
            .map_or(56 + generation.max_frames as u64 * 1920 * 4, |options| {
                stream::reservation_bytes(options.chunk_frames)
            });
        let output = controller.output_budget.reserve(output_bytes)?;
        // Current output reservation is already included in managed_bytes.
        // Numerical PCM and codec state remain separately admitted by Synthesizer.
        let transport = transport::retained_ingress_bytes(controller.capacity)?;
        let retained = controller
            .artifacts
            .borrow()
            .managed_bytes()
            .checked_add(controller.output_budget.managed_bytes())
            .and_then(|bytes| bytes.checked_add(transport))
            .ok_or_else(|| ApiError::internal("speech retained host extent overflow"))?;
        #[cfg(any(feature = "image-io", test))]
        let retained = retained
            .checked_add(controller.media_budget.managed_bytes())
            .ok_or_else(|| ApiError::internal("speech retained media extent overflow"))?;
        let operation = controller.speech.begin(controller)?;
        let id = controller.id("speech");
        let response_id = id.clone();
        let state = operation.0.clone();
        let progress = LoadProgress::default();
        *state.progress.borrow_mut() = progress.clone();
        let cancel = Rc::new(engine::Cancellation::default());
        *state.cancel.borrow_mut() = Some(cancel.clone());
        *state.job.borrow_mut() = Some(json!({"id":id,"state":"running","phase":"opening",
            "voice":request.voice,"language":controls.language,"max_frames":generation.max_frames,
            "response_format":request.response_format.as_deref().unwrap_or("wav"),
            "stream_format":request.stream_format.as_deref().unwrap_or("audio"),
            "streamed_samples":0,"first_chunk_seconds":null,"error":null}));
        let (done, result) = oneshot::channel::<Result<SpeechResult, ApiError>>();
        let (mut stream_output, reply, output) = if let Some(options) = streaming {
            let (producer, body) = stream::channel(
                sse,
                options.chunk_frames,
                output,
                cancel.clone(),
                Some(peer.clone()),
                result,
            );
            (Some(producer), Reply::Stream(body), None)
        } else {
            (None, Reply::Wav(result), Some(output))
        };
        let response_cancel = cancel.clone();
        let shared = controller.shared.clone();
        let worker = clumsy_runtime::spawn(async move {
            let started = Instant::now();
            phase(&state, "suspending_text");
            let suspended = futures_util::select_biased! {
                error = cancel.wait().fuse() => Err(error),
                result = residency::prepare_media(&shared, text.as_ref(), &permit, &cancel).fuse() => result,
            };
            let retained = retained
                .checked_add(text.as_ref().map_or(0, |text| text.host_cache_bytes()))
                .ok_or_else(|| ApiError::internal("speech checkpoint extent overflow"));
            let result = match suspended.and(retained).and_then(|retained| {
                config
                    .selector
                    .open_with_env_images()
                    .map(|device| (retained, device))
                    .map_err(ApiError::internal)
            }) {
                Ok((retained, device)) => {
                    phase(&state, "synthesizing");
                    let result =
                        match clumsy_runtime::Runtime::new() {
                            Ok(mut runtime) => {
                                residency::run_request_work(&mut runtime, cancel.wait(), async {
                                    let options = SynthesisOptions {
                                        generation,
                                        load: LoadOptions {
                                            weight_budget: config.settings.weight_budget,
                                            phase_memory: config.settings.phase_memory,
                                            retained_host_bytes: retained,
                                            progress: Some(progress),
                                            ..Default::default()
                                        },
                                        workspace_bytes: config.settings.workspace_bytes,
                                    };
                                    let voice = prepared.as_ref().map_or(Voice::Preset(&request.voice), Voice::Speaker);
                                    let result =
                                        if let Some(producer) = &mut stream_output {
                                            let streaming = StreamingOptions {
                                                chunk_frames: producer.chunk_frames(),
                                            };
                                            config.synthesizer.synthesize_streaming(
                                        &request.input, voice, &controls.language,
                                        device.clone(), options, streaming,
                                        async |chunk: clumsy_transformer::qwen::qwen3_tts::SynthesisChunk| {
                                            let samples = chunk.sample_offset.saturating_add(chunk.samples.len());
                                            producer.send(chunk).await.map_err(anyhow::Error::new)?;
                                            if let Some(job) = state.job.borrow_mut().as_mut() {
                                                job["streamed_samples"] = samples.into();
                                                if job["first_chunk_seconds"].is_null() {
                                                    job["first_chunk_seconds"] = started.elapsed().as_secs_f64().into();
                                                }
                                            }
                                            Ok(())
                                        },
                                    ).await.map(WorkResult::Stream)
                                        } else {
                                            config
                                                .synthesizer
                                                .synthesize(
                                                    &request.input,
                                                    voice,
                                                    &controls.language,
                                                    device.clone(),
                                                    options,
                                                )
                                                .await
                                                .map(WorkResult::Wav)
                                        };
                                    result.map_err(|error| execution_error(error, &state))
                                })
                                .await
                            }
                            Err(error) => Err(ApiError::internal(error)),
                        }; // Nested work has drained accepted loading I/O.
                    phase(&state, "draining");
                    let cleanup = crate::drain(device).await.map_err(ApiError::internal);
                    cleanup.and(result)
                }
                Err(error) => Err(error),
            };
            // Encode offline PCM while admission is held. Streaming chunks have
            // already transferred only bounded Send backing to the transport.
            let result = result.and_then(|speech| {
                if cancel.is_cancelled() {
                    return Err(ApiError::cancelled());
                }
                match speech {
                    WorkResult::Wav(speech) => {
                        let bytes = crate::synthesize::encode_wav(&speech.samples, speech.sample_rate)
                            .map_err(ApiError::internal)?;
                        let (frames, samples, finish, seed) = (
                            speech.frames,
                            speech.samples.len(),
                            crate::synthesize::finish_reason(speech.finish_reason),
                            speech.seed,
                        );
                        let (input_tokens, output_tokens) = (speech.input_tokens, speech.output_tokens);
                        drop(speech);
                        Ok(SpeechResult {
                            input_tokens,
                            output_tokens,
                            bytes: Some(output.expect("offline speech output reservation").into_bytes(bytes)?),
                            frames,
                            samples,
                            finish,
                            seed,
                        })
                    }
                    WorkResult::Stream(speech) => {
                        stream_output
                            .as_ref()
                            .expect("streaming speech output producer")
                            .check_summary(&speech)?;
                        Ok(SpeechResult {
                            input_tokens: speech.input_tokens,
                            output_tokens: speech.output_tokens,
                            bytes: None,
                            frames: speech.frames,
                            samples: speech.samples,
                            finish: crate::synthesize::finish_reason(speech.finish_reason),
                            seed: speech.seed,
                        })
                    }
                }
            });
            if let Some(job) = state.job.borrow_mut().as_mut() {
                job["state"] = match &result {
                    Ok(_) => "succeeded",
                    Err(e) if e.code == "request_cancelled" => "cancelled",
                    Err(_) => "failed",
                }
                .into();
                job["phase"] = "finished".into();
                job["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
                job["error"] = result.as_ref().err().map(ApiError::value).unwrap_or(Value::Null);
                if let Ok(speech) = &result {
                    job["finish_reason"] = speech.finish.into();
                    job["frames"] = speech.frames.into();
                    job["samples"] = speech.samples.into();
                    job["sample_rate"] = 24000.into();
                    job["seed"] = speech.seed.to_string().into();
                }
            }
            // Close the delta queue before publishing the terminal result. A
            // slow terminal reader retains byte leases, never numerical work.
            drop(stream_output);
            drop(operation);
            drop(permit);
            let _ = done.send(result);
        });
        controller.speech.worker.borrow_mut().replace(worker);
        let result = match reply {
            Reply::Stream(body) => {
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(
                        "content-type",
                        if sse {
                            "text/event-stream"
                        } else {
                            "application/octet-stream"
                        },
                    )
                    .header("cache-control", "no-store")
                    .header("x-accel-buffering", "no")
                    .header("connection", "close")
                    .header("x-request-id", response_id)
                    .header("x-clumsy-sample-rate", "24000")
                    .header("x-clumsy-audio-format", "pcm_s16le")
                    .body(ResponseBody::speech(body))
                    .map_err(ApiError::internal);
            }
            Reply::Wav(result) => {
                let owner = ResponseOwner(response_cancel);
                let result = futures_util::select_biased! {
                    result = result.fuse() => result.map_err(|_| ApiError::internal("speech worker stopped"))??,
                    read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
                };
                drop(owner);
                result
            }
        };
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "audio/wav")
            .header("cache-control", "no-store")
            .header("x-request-id", response_id)
            .header("x-clumsy-finish-reason", result.finish)
            .header("x-clumsy-sample-rate", "24000")
            .header("x-clumsy-seed", result.seed.to_string())
            .body(ResponseBody::full(result.bytes.expect("offline speech WAV")))
            .map_err(ApiError::internal)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn speech_storage_tracks_base_designer_cache_and_removal_admission() -> Result<()> {
            let root = std::env::current_dir()?.join("target/speech-storage-guard");
            let storage = root.join("owned");
            let mut settings = Settings {
                source: root.join("external/base").to_string_lossy().into_owned(),
                ..Default::default()
            };
            assert!(!settings.references_storage(&storage)?);
            settings.designer_source = Some(storage.join("designer").to_string_lossy().into_owned());
            assert!(settings.references_storage(&storage)?);
            settings.designer_source = None;
            settings.cache_dir = Some(storage.join("hub"));
            assert!(settings.references_storage(&storage)?);
            settings.cache_dir = None;
            settings.source = storage.join("base").to_string_lossy().into_owned();
            assert!(settings.references_storage(&storage)?);

            let (controller, _) = Controller::new(Shared::new(None, 2, None, oneshot::channel().0))?;
            assert!(!controller.speech.references_storage(&storage)?);
            controller.removing.set(true);
            assert_eq!(
                controller.speech.begin(&controller).err().expect("removal guard").code,
                "model_removal_busy"
            );
            assert!(!controller.speech.busy());
            assert!(controller.fifo.is_idle());
            controller.removing.set(false);
            let operation = controller.speech.begin(&controller)?;
            assert!(controller.speech.busy());
            drop(operation);
            assert!(!controller.speech.busy());
            Ok(())
        }

        #[test]
        fn wire_top_k_zero_disables_only_its_own_stage_cutoff() -> Result<()> {
            let settings = Settings::default();
            let request: SpeechRequest = serde_json::from_value(json!({
                "model": settings.model, "input": "Hello", "voice": "ryan",
                "clumsy": {"top_k": 0, "predictor_top_k": 7}
            }))?;
            let options = request.options(&settings, request.controls.as_ref().unwrap())?;
            assert!(matches!(options.talker, CodeSelection::Sample { top_k: None, .. }));
            assert!(matches!(options.predictor, CodeSelection::Sample { top_k: Some(k), .. } if k.get() == 7));
            Ok(())
        }

        #[test]
        fn streaming_is_explicit_and_chunk_controls_are_bounded() -> Result<()> {
            let request = json!({"model":"qwen3-tts", "input":"Hello", "voice":"ryan"});
            let offline: SpeechRequest = serde_json::from_value(request.clone())?;
            assert!(offline.streaming(&Controls::default())?.is_none());
            let mut streaming = request.clone();
            streaming["response_format"] = "pcm".into();
            streaming["stream_format"] = "sse".into();
            let parsed: SpeechRequest = serde_json::from_value(streaming.clone())?;
            assert_eq!(
                parsed
                    .streaming(parsed.controls.as_ref().unwrap_or(&Controls::default()))?
                    .unwrap()
                    .chunk_frames,
                4
            );
            for frames in [0, StreamingOptions::MAX_CHUNK_FRAMES + 1] {
                streaming["clumsy"] = json!({"chunk_frames":frames});
                let parsed: SpeechRequest = serde_json::from_value(streaming.clone())?;
                assert_eq!(
                    parsed
                        .streaming(parsed.controls.as_ref().unwrap_or(&Controls::default()))
                        .unwrap_err()
                        .param,
                    Some("chunk_frames")
                );
            }
            for frames in [1, StreamingOptions::MAX_CHUNK_FRAMES] {
                streaming["clumsy"] = json!({"chunk_frames":frames});
                let parsed: SpeechRequest = serde_json::from_value(streaming.clone())?;
                assert_eq!(
                    parsed
                        .streaming(parsed.controls.as_ref().unwrap_or(&Controls::default()))?
                        .unwrap()
                        .chunk_frames,
                    frames
                );
            }
            let mut offline = request;
            offline["clumsy"] = json!({"chunk_frames":4});
            let parsed: SpeechRequest = serde_json::from_value(offline)?;
            assert_eq!(
                parsed
                    .streaming(parsed.controls.as_ref().unwrap_or(&Controls::default()))
                    .unwrap_err()
                    .param,
                Some("chunk_frames")
            );
            Ok(())
        }
    }
}

#[cfg(not(feature = "audio-io"))]
#[derive(Default)]
pub(super) struct Manager {}
#[cfg(not(feature = "audio-io"))]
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
    pub fn capabilities(&self) -> Option<Value> {
        None
    }
    pub fn status(&self) -> Value {
        json!({"enabled":false,"busy":false,"configuration":null,"job":null})
    }
    pub async fn shutdown(&self) {}
}
#[cfg(not(feature = "audio-io"))]
fn disabled() -> ApiError {
    ApiError::new(
        StatusCode::NOT_IMPLEMENTED,
        "audio_speech_unavailable",
        "this executable requires audio-io for speech synthesis",
    )
}
#[cfg(not(feature = "audio-io"))]
pub(super) async fn configure(_: Request<Incoming>, _: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) fn clear(_: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) async fn cancel(_: Request<Incoming>, _: &Controller, _: &str) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) async fn synthesize(
    _: Request<Incoming>,
    _: &Controller,
    _: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}

#[cfg(not(feature = "audio-io"))]
pub(super) fn list_profiles(_: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) fn list_voices(_: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) async fn profile(_: Request<Incoming>, _: &Controller, _: bool) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) async fn design(
    _: Request<Incoming>,
    _: &Controller,
    _: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
#[cfg(not(feature = "audio-io"))]
pub(super) async fn save_voice(
    _: Request<Incoming>,
    _: &Controller,
    _: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
