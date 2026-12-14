//! Bounded speech recognition with the shared FIFO and native cleanup owner.
use super::*;

#[cfg(feature = "audio-io")]
pub(super) use enabled::*;

#[cfg(feature = "audio-io")]
mod enabled {
    use super::*;
    use crate::audio_input::{
        MAX_AUDIO_BYTES,
        MAX_SAMPLES,
        decode_audio,
    };
    use crate::transcribe::backend::{
        Recognizer,
        Request as RecognitionRequest,
        Transcription,
    };
    use clumsy_nn::resource::{
        Denied,
        MemoryPolicy,
    };
    use multer::{
        Constraints,
        Multipart,
        SizeLimit,
    };
    use std::collections::BTreeSet;
    use std::path::Path;

    const AUDIO_BODY_LIMIT: usize = MAX_AUDIO_BYTES + 65_536;

    #[derive(Clone, Deserialize, Serialize)]
    #[serde(default, deny_unknown_fields)]
    pub(super) struct Settings {
        pub source: String,
        pub model: String,
        pub device: String,
        pub revision: String,
        pub cache_dir: Option<PathBuf>,
        /// Local PEFT directory for the Qwen3-ASR audio-to-text projector.
        pub projector_adapter: Option<PathBuf>,
        /// Local PEFT directory for Whisper decoder cross-attention value projections.
        pub decoder_adapter: Option<PathBuf>,
        pub offline: bool,
        pub max_new_tokens: usize,
        pub max_samples: usize,
        pub weight_budget: u64,
        pub workspace_bytes: u64,
        pub phase_memory: MemoryPolicy,
    }
    impl Default for Settings {
        fn default() -> Self {
            Self {
                source: String::new(),
                model: "whisper".into(),
                device: "cpu".into(),
                revision: "main".into(),
                cache_dir: None,
                projector_adapter: None,
                decoder_adapter: None,
                offline: false,
                max_new_tokens: 128,
                max_samples: MAX_SAMPLES,
                weight_budget: u64::MAX,
                workspace_bytes: 0,
                phase_memory: MemoryPolicy::default(),
            }
        }
    }
    impl Settings {
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            let cache = profiles::models::effective_cache_dir(&self.source, self.cache_dir.as_deref());
            let source = Path::new(&self.source);
            let adapter = self.decoder_adapter.as_deref().or(self.projector_adapter.as_deref());
            let files = adapter.map(|dir| [dir.join(clumsy_nn::peft::CONFIG), dir.join(clumsy_nn::peft::WEIGHTS)]);
            profiles::models::paths_reference_storage(
                storage,
                (source.is_absolute() || source.exists())
                    .then_some(source)
                    .into_iter()
                    .chain(cache.as_deref())
                    .chain(adapter)
                    .chain(files.iter().flatten().map(PathBuf::as_path)),
            )
        }

        fn validate(&self) -> Result<DeviceSelector, ApiError> {
            if self.source.trim().is_empty() || self.source.len() > 4096 {
                return Err(ApiError::invalid(
                    "source",
                    "source must contain a local model path or Hub ID",
                ));
            }
            if self.model.trim().is_empty() || self.model.len() > 128 {
                return Err(ApiError::invalid("model", "model alias must contain 1–128 bytes"));
            }
            if self.revision.trim().is_empty() || self.revision.len() > 256 {
                return Err(ApiError::invalid("revision", "revision must contain 1–256 bytes"));
            }
            if !(1..=512).contains(&self.max_new_tokens)
                || !(1..=MAX_SAMPLES).contains(&self.max_samples)
                || self.weight_budget == 0
                || self.workspace_bytes > isize::MAX as u64
            {
                return Err(ApiError::invalid(
                    "configuration",
                    "audio limits require 1–512 new tokens within backend capacity, 1–480000 samples and a positive weight budget",
                ));
            }
            self.phase_memory
                .validate()
                .map_err(|e| ApiError::invalid("phase_memory", e.to_string()))?;
            let selector: DeviceSelector = self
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
    }
    struct Configured {
        settings: Settings,
        selector: DeviceSelector,
        transcriber: Recognizer,
    }

    #[derive(Default)]
    struct State {
        busy: Cell<bool>,
        job: RefCell<Option<Value>>,
        cancel: RefCell<Option<Rc<engine::Cancellation>>>,
        progress: RefCell<LoadProgress>,
        changed: Notify,
    }
    // This guard and its FIFO permit outlive accepted file I/O and device work.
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
            self.configured
                .borrow()
                .as_ref()
                .map_or(Ok(false), |config| config.settings.references_storage(storage))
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
        pub fn status(&self) -> Value {
            json!({"enabled":true,"busy":self.busy(),
                "configuration":self.configured.borrow().as_ref().map(|config| &config.settings),
                "capabilities":self.capabilities(),
                "job":*self.state.job.borrow(),"load":self.state.progress.borrow().snapshot()})
        }
        pub fn capabilities(&self) -> Value {
            self.configured
                .borrow()
                .as_ref()
                .map_or(Value::Null, |config| config.transcriber.capabilities())
        }
        fn begin(&self, controller: &Controller) -> Result<Operation, ApiError> {
            if controller.removing.get() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "model_removal_busy",
                    "wait for owned model removal before starting audio work",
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
                    "audio_busy",
                    "wait for transcription and cleanup to finish",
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
        }
    }
    pub(crate) async fn configure(
        request: Request<Incoming>,
        controller: &Controller,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let _permit = controller.admit_transport()?;
        let settings: Settings =
            serde_json::from_slice(&body(request).await?).map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let selector = settings.validate()?;
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "audio_busy",
                "wait for queued inference and cleanup before changing audio configuration",
            ));
        }
        let operation = controller.audio.begin(controller)?;
        let progress = LoadProgress::default();
        *operation.0.progress.borrow_mut() = progress.clone();
        // A completed inference ID must never address this metadata operation.
        *operation.0.job.borrow_mut() = None;
        let cancel = Rc::new(engine::Cancellation::default());
        *operation.0.cancel.borrow_mut() = Some(cancel.clone());
        let owner = ResponseOwner(cancel.clone());
        let transcriber = {
            let opening = async {
                let mut transcriber = Recognizer::resolve(
                    &settings.source,
                    PretrainedOptions {
                        revision: settings.revision.clone(),
                        cache_dir: settings.cache_dir.clone(),
                        local_files_only: settings.offline,
                        progress: Some(progress),
                        hub_runtime: HubRuntime::CurrentTokio,
                        ..Default::default()
                    },
                )
                .await
                .map_err(|e| ApiError::invalid("source", format!("{e:#}")))?;
                if let Some(directory) = &settings.projector_adapter {
                    transcriber
                        .set_projector_adapter(directory)
                        .await
                        .map_err(|e| ApiError::invalid("projector_adapter", format!("{e:#}")))?;
                }
                if let Some(directory) = &settings.decoder_adapter {
                    transcriber
                        .set_decoder_adapter(directory)
                        .await
                        .map_err(|e| ApiError::invalid("decoder_adapter", format!("{e:#}")))?;
                }
                Ok::<_, ApiError>(transcriber)
            }
            .fuse();
            futures_util::pin_mut!(opening);
            futures_util::select_biased! {
                error = cancel.wait().fuse() => return Err(error),
                result = opening => result?,
            }
        };
        if settings.max_new_tokens > transcriber.max_new_tokens() {
            return Err(ApiError::invalid(
                "max_new_tokens",
                "token limit exceeds the selected recognition backend capacity",
            ));
        }
        *controller.audio.configured.borrow_mut() = Some(Rc::new(Configured {
            settings,
            selector,
            transcriber,
        }));
        drop(owner);
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.audio.status()))
    }
    pub(crate) fn clear(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
        if !controller.fifo.is_idle() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "audio_busy",
                "wait for queued inference and cleanup before clearing audio configuration",
            ));
        }
        let operation = controller.audio.begin(controller)?;
        controller.audio.configured.borrow_mut().take();
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.audio.status()))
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
        let state = &controller.audio.state;
        let mut job = state.job.borrow_mut();
        let Some(job) = job.as_mut().filter(|job| job["id"].as_str() == Some(id)) else {
            return Err(ApiError::new(
                StatusCode::NOT_FOUND,
                "audio_not_found",
                "audio request not found",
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

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Format {
        Json,
        Text,
    }
    struct Upload {
        model: String,
        language: Option<String>,
        prompt: Option<String>,
        format: Format,
        bytes: Vec<u8>,
    }
    async fn parse(request: Request<Incoming>) -> Result<Upload, ApiError> {
        let content_type = request
            .headers()
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| ApiError::invalid("body", "multipart Content-Type is required"))?;
        let boundary = multer::parse_boundary(content_type).map_err(|e| ApiError::invalid("body", e.to_string()))?;
        parse_bytes(body_limit(request, AUDIO_BODY_LIMIT).await?, &boundary).await
    }
    async fn parse_bytes(bytes: Bytes, boundary: &str) -> Result<Upload, ApiError> {
        if bytes.len() > AUDIO_BODY_LIMIT {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_body",
                "audio multipart body exceeds its bounded limit",
            ));
        }
        let stream = futures_util::stream::once(async move { Ok::<_, Infallible>(bytes) });
        let constraints = Constraints::new()
            .allowed_fields(vec![
                "file",
                "model",
                "language",
                "prompt",
                "temperature",
                "response_format",
            ])
            .size_limit(
                SizeLimit::new()
                    .whole_stream(AUDIO_BODY_LIMIT as u64)
                    .per_field(4096)
                    .for_field("file", MAX_AUDIO_BYTES as u64),
            );
        let mut multipart = Multipart::with_constraints(stream, boundary, constraints);
        let mut fields = BTreeSet::new();
        let mut model = None;
        let mut language = None;
        let mut prompt = None;
        let mut upload = None;
        let mut format = Format::Json;
        while let Some(field) = multipart
            .next_field()
            .await
            .map_err(|e| ApiError::invalid("body", e.to_string()))?
        {
            let name = field
                .name()
                .ok_or_else(|| ApiError::invalid("body", "every multipart field needs a name"))?
                .to_owned();
            if !fields.insert(name.clone()) {
                return Err(ApiError::invalid("body", format!("duplicate multipart field {name}")));
            }
            if name == "file" {
                if !matches!(
                    field.content_type().map(|mime| mime.essence_str()),
                    None | Some(
                        "audio/wav"
                            | "audio/x-wav"
                            | "audio/wave"
                            | "audio/vnd.wave"
                            | "audio/webm"
                            | "video/webm"
                            | "application/octet-stream"
                    )
                ) {
                    return Err(ApiError::invalid(
                        "file",
                        "file must contain RIFF/WAVE or WebM/Opus audio",
                    ));
                }
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError::invalid("file", e.to_string()))?;
                if bytes.is_empty() || bytes.len() > MAX_AUDIO_BYTES {
                    return Err(ApiError::invalid("file", "audio upload is empty or too large"));
                }
                // Detach the retained file from the complete multipart backing.
                upload = Some(bytes.to_vec());
                continue;
            }
            if field.file_name().is_some() {
                return Err(ApiError::invalid("body", format!("{name} must be a scalar field")));
            }
            let bytes = field
                .bytes()
                .await
                .map_err(|e| ApiError::invalid("body", e.to_string()))?;
            let value = std::str::from_utf8(&bytes)
                .map_err(|_| ApiError::invalid("body", "scalar fields must contain UTF-8"))?;
            match name.as_str() {
                "model" if !value.trim().is_empty() && value.len() <= 128 => model = Some(value.to_owned()),
                "model" => return Err(ApiError::invalid("model", "model must contain 1–128 bytes")),
                "language" if !value.is_empty() && value.len() <= 64 => language = Some(value.to_owned()),
                "language" => return Err(ApiError::invalid("language", "language must contain 1–64 bytes")),
                "prompt" => prompt = Some(value.to_owned()),
                "temperature" if value.parse::<f64>().ok() == Some(0.) => {}
                "temperature" => {
                    return Err(ApiError::invalid(
                        "temperature",
                        "only greedy temperature=0 is supported",
                    ));
                }
                "response_format" => {
                    format = match value {
                        "json" => Format::Json,
                        "text" => Format::Text,
                        _ => {
                            return Err(ApiError::invalid(
                                "response_format",
                                "supported response formats are json and text",
                            ));
                        }
                    }
                }
                _ => return Err(ApiError::invalid("body", format!("unsupported multipart field {name}"))),
            }
        }
        Ok(Upload {
            model: model.ok_or_else(|| ApiError::invalid("model", "model is required"))?,
            language,
            prompt,
            format,
            bytes: upload.ok_or_else(|| ApiError::invalid("file", "one WAV or WebM/Opus file is required"))?,
        })
    }
    fn phase(state: &State, value: &str) {
        if let Some(job) = state.job.borrow_mut().as_mut() {
            job["phase"] = value.into();
        }
    }
    fn execution_error(error: anyhow::Error, state: &State) -> ApiError {
        if let Some(denied) = error.downcast_ref::<Denied>() {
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
    pub(crate) async fn transcribe(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let permit = controller.admit_transport()?;
        permit.enqueue(controller)?;
        // Capture the current logical text generation before reading the body.
        let text = controller.pending_instance().ok();
        let upload = parse(request).await?;
        let config = controller.audio.configured.borrow().clone().ok_or_else(|| {
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "audio_not_configured",
                "configure a recognition model through /api/audio/configuration",
            )
        })?;
        if upload.model != config.settings.model {
            return Err(ApiError::invalid(
                "model",
                "model does not match the configured transcription alias",
            ));
        }
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
            ready = permit.wait_turn().fuse() => ready?,
        }
        // Unsupported media never releases text or opens a numerical owner.
        let audio = decode_audio(&upload.bytes).map_err(|e| ApiError::invalid("file", format!("{e:#}")))?;
        let samples = audio.samples;
        let duration_seconds = audio.duration_seconds;
        if samples.len() > config.settings.max_samples {
            return Err(ApiError::invalid("file", "audio exceeds the configured sample limit"));
        }
        config
            .transcriber
            .validate_request(
                samples.len(),
                config.settings.max_new_tokens,
                upload.language.as_deref(),
                upload.prompt.as_deref(),
            )
            .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
        let format = upload.format;
        let language = upload.language.clone();
        let prompt = upload.prompt.clone();
        drop(upload);
        // Other admitted transports can retain uploads while this request owns
        // the FIFO head. The shared bound includes parsing/detachment peaks;
        // decoded PCM is charged by Transcriber separately.
        let transport_bytes = transport::retained_ingress_bytes(controller.capacity)?;
        let retained = controller
            .artifacts
            .borrow()
            .managed_bytes()
            .checked_add(transport_bytes)
            .and_then(|bytes| bytes.checked_add(controller.output_budget.managed_bytes()))
            .ok_or_else(|| ApiError::invalid("configuration", "retained host extent overflow"))?;
        #[cfg(any(feature = "image-io", test))]
        let retained = retained
            .checked_add(controller.media_budget.managed_bytes())
            .ok_or_else(|| ApiError::invalid("configuration", "retained media extent overflow"))?;
        let operation = controller.audio.begin(controller)?;
        let id = controller.id("audio");
        let response_id = id.clone();
        let state = operation.0.clone();
        let progress = LoadProgress::default();
        *state.progress.borrow_mut() = progress.clone();
        let cancel = Rc::new(engine::Cancellation::default());
        *state.cancel.borrow_mut() = Some(cancel.clone());
        *state.job.borrow_mut() = Some(json!({"id":id,"state":"running","phase":"opening",
            "samples":samples.len(),"duration_seconds":duration_seconds,"error":null}));
        let owner = ResponseOwner(cancel.clone());
        let (done, result) = oneshot::channel::<Result<Transcription, ApiError>>();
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
                .ok_or_else(|| ApiError::invalid("configuration", "retained checkpoint extent overflow"));
            let result = match suspended.and(retained).and_then(|retained| {
                config
                    .selector
                    .open_with_env_images()
                    .map(|device| (retained, device))
                    .map_err(ApiError::internal)
            }) {
                Ok((retained, device)) => {
                    phase(&state, "transcribing");
                    let result = match clumsy_runtime::Runtime::new() {
                        Ok(mut runtime) => {
                            residency::run_request_work(&mut runtime, &cancel, async {
                                config
                                    .transcriber
                                    .transcribe(
                                        &samples,
                                        device.clone(),
                                        RecognitionRequest {
                                            max_new_tokens: config.settings.max_new_tokens,
                                            language,
                                            prompt,
                                            weight_budget: config.settings.weight_budget,
                                            phase_memory: config.settings.phase_memory,
                                            retained_host_bytes: retained,
                                            progress: Some(progress),
                                            workspace_bytes: config.settings.workspace_bytes,
                                        },
                                    )
                                    .await
                                    .map(|mut result| {
                                        result.duration_seconds = duration_seconds;
                                        result
                                    })
                                    .map_err(|error| execution_error(error, &state))
                            })
                            .await
                        }
                        Err(error) => Err(ApiError::internal(error)),
                    }; // Request work and accepted file I/O have drained.
                    phase(&state, "draining");
                    let cleanup = crate::drain(device).await.map_err(ApiError::internal);
                    cleanup.and(result)
                }
                Err(error) => Err(error),
            };
            drop(samples);
            if let Some(job) = state.job.borrow_mut().as_mut() {
                job["state"] = match &result {
                    Ok(_) => "succeeded",
                    Err(error) if error.code == "request_cancelled" => "cancelled",
                    Err(_) => "failed",
                }
                .into();
                job["phase"] = "finished".into();
                job["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
                job["finish_reason"] = result
                    .as_ref()
                    .ok()
                    .map(|value| json!(value.finish_reason))
                    .unwrap_or(Value::Null);
                job["error"] = result.as_ref().err().map(ApiError::value).unwrap_or(Value::Null);
            }
            drop(operation);
            drop(permit);
            let _ = done.send(result);
        });
        controller.audio.worker.borrow_mut().replace(worker);
        let result = futures_util::select_biased! {
            result = result.fuse() => result.map_err(|_| ApiError::internal("audio worker stopped"))??,
            read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
        };
        drop(owner);
        let finish = result.finish_reason.clone();
        let mut response = match format {
            Format::Json => {
                let mut value = serde_json::to_value(result).map_err(ApiError::internal)?;
                value["usage"] = json!({"type":"duration","seconds":duration_seconds});
                value["clumsy"] = json!({"request_id":&response_id});
                json_response(StatusCode::OK, value)
            }
            Format::Text => Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/plain; charset=utf-8")
                .header("cache-control", "no-store")
                .body(ResponseBody::full(Bytes::from(result.text)))
                .expect("fixed response headers"),
        };
        response
            .headers_mut()
            .insert("x-clumsy-finish-reason", finish.parse().map_err(ApiError::internal)?);
        response
            .headers_mut()
            .insert("x-request-id", response_id.parse().map_err(ApiError::internal)?);
        Ok(response)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use clumsy_runtime::{
            AsyncReadAt,
            Backend,
            IoBuf,
            IoBufMut,
            Runtime,
        };
        use std::{
            future::{
                Future,
                poll_fn,
            },
            task::Poll,
        };

        struct LoadingBuffer {
            bytes: Vec<u8>,
            _owner: Rc<()>,
        }
        // SAFETY: the Vec owns a stable, fully initialized allocation. Its bytes
        // are never aliased or resized, and the Rc owner stays on this thread.
        unsafe impl IoBuf for LoadingBuffer {
            fn read_ptr(&self) -> *const u8 {
                self.bytes.as_ptr()
            }
            fn bytes_init(&self) -> usize {
                self.bytes.len()
            }
        }
        // SAFETY: only this owned buffer can write its allocation. All exposed
        // capacity is already initialized and set_init never moves or shrinks it.
        unsafe impl IoBufMut for LoadingBuffer {
            fn write_ptr(&mut self) -> *mut u8 {
                self.bytes.as_mut_ptr()
            }
            fn bytes_total(&mut self) -> usize {
                self.bytes.len()
            }
            unsafe fn set_init(&mut self, count: usize) {
                assert!(count <= self.bytes.len());
            }
        }
        struct ReleaseWorker(Option<std::sync::mpsc::Sender<()>>);
        impl ReleaseWorker {
            fn release(&mut self) {
                if let Some(sender) = self.0.take() {
                    let _ = sender.send(());
                }
            }
        }
        impl Drop for ReleaseWorker {
            fn drop(&mut self) {
                self.release();
            }
        }
        fn loading_runtime() -> std::io::Result<Runtime> {
            Runtime::builder()
                .backend(Backend::Poll)
                .blocking_workers(1)
                .blocking_capacity(4)
                .build()
        }

        #[test]
        fn loading_cancellation_retains_accepted_reads_and_fifo() -> Result<()> {
            let mut observations = Vec::new();
            for disconnect in [false, true] {
                let mut outer = loading_runtime()?;
                let mut request_runtime = loading_runtime()?;
                let owner = Rc::new(());
                let retained = Rc::downgrade(&owner);
                let accepted = Rc::new(Cell::new(false));
                let buffer = LoadingBuffer {
                    bytes: vec![0; 32],
                    _owner: owner,
                };
                let observed = outer.block_on(async {
                    // Opening precedes the gate; the actual read must select the
                    // current driver when run_request_work first polls it.
                    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
                    let file = clumsy_runtime::fs::File::open(&path).await?;
                    let state = Rc::new(State::default());
                    state.busy.set(true);
                    let operation = Operation(state.clone());
                    let cancel = Rc::new(engine::Cancellation::default());
                    *state.cancel.borrow_mut() = Some(cancel.clone());
                    let mut response_owner = Some(ResponseOwner(cancel.clone()));
                    let queue = fifo::Queue::new(2, Rc::new(Notify::new()));
                    let first = queue.enqueue()?;
                    first.wait().await;
                    let next = queue.enqueue()?;
                    let (release, waiting) = std::sync::mpsc::channel();
                    let (started, worker_started) = oneshot::channel();
                    let read_accepted = accepted.clone();
                    let work = async move {
                        let blocker = clumsy_runtime::run_blocking(move || {
                            let _ = started.send(());
                            // Only a failure watchdog: admission and cancellation
                            // are ordered by channels, never by elapsed time.
                            waiting.recv_timeout(Duration::from_secs(10)).unwrap();
                        });
                        let read = async move {
                            worker_started.await.map_err(ApiError::internal)?;
                            let mut read = Box::pin(file.read_at(buffer, 0));
                            // There are four admission slots and no competing
                            // reads, so this poll reaches submission immediately.
                            // The occupied worker keeps its completion pending.
                            poll_fn(|cx| match read.as_mut().poll(cx) {
                                Poll::Pending => {
                                    read_accepted.set(true);
                                    Poll::Ready(Ok(()))
                                }
                                Poll::Ready((result, _buffer)) => Poll::Ready(Err(ApiError::internal(format!(
                                    "gated file read completed unexpectedly: {result:?}"
                                )))),
                            })
                            .await?;
                            let (result, buffer) = read.await;
                            drop(buffer);
                            result.map(|_| ()).map_err(ApiError::internal)
                        };
                        let (blocked, read) = futures_util::future::join(blocker, read).await;
                        blocked.map_err(ApiError::internal)?;
                        read
                    };
                    let mut cleanup = Box::pin(async {
                        let result = residency::run_request_work(&mut request_runtime, &cancel, work).await;
                        let drained = Device::Cpu.synchronize().await.map_err(ApiError::internal);
                        drop(operation);
                        drop(first);
                        drained.and(result)
                    });
                    // Declared after cleanup so unwinding releases the worker
                    // before a nested wrapper's synchronous safety drain.
                    let mut release = ReleaseWorker(Some(release));
                    poll_fn(|cx| match cleanup.as_mut().poll(cx) {
                        Poll::Pending if accepted.get() => Poll::Ready(Ok(())),
                        Poll::Pending => Poll::Pending,
                        Poll::Ready(result) => Poll::Ready(Err(anyhow::anyhow!(
                            "loading fixture completed before read admission: {result:?}"
                        ))),
                    })
                    .await?;
                    if disconnect {
                        drop(response_owner.take());
                    } else {
                        cancel.cancel(ApiError::cancelled());
                    }
                    let completion = poll_fn(|cx| Poll::Ready(cleanup.as_mut().poll(cx))).await;
                    let during = (
                        completion.is_pending(),
                        retained.upgrade().is_some(),
                        state.busy.get(),
                        !next.is_head() && queue.status()["active"].as_bool() == Some(true),
                    );
                    release.release();
                    let result = match completion {
                        Poll::Ready(result) => result,
                        Poll::Pending => cleanup.await,
                    };
                    let after = (retained.upgrade().is_none(), !state.busy.get(), next.is_head());
                    let code = result.err().map(|error| error.code);
                    drop(next);
                    Ok::<_, anyhow::Error>((during, after, code))
                })?;
                // Finish root-runtime cleanup before checking either route, so
                // a failed ownership assertion cannot strand the worker.
                assert!(retained.upgrade().is_none(), "root runtime did not retire the read");
                observations.push((disconnect, observed));
            }
            for (disconnect, (during, after, code)) in observations {
                assert_eq!(code, Some("request_cancelled"), "disconnect={disconnect}");
                assert_eq!(
                    during,
                    (true, true, true, true),
                    "disconnect={disconnect}: pending cleanup, retained buffer, busy, FIFO ownership"
                );
                assert_eq!(
                    after,
                    (true, true, true),
                    "disconnect={disconnect}: retired buffer, cleared busy, next FIFO head"
                );
            }
            Ok(())
        }

        const BOUNDARY: &str = "clumsy-whisper-unit";
        fn multipart(parts: &[(&str, &[u8])]) -> Bytes {
            let mut body = Vec::new();
            for (name, value) in parts {
                body.extend_from_slice(
                    format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
                body.extend_from_slice(value);
                body.extend_from_slice(b"\r\n");
            }
            body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
            Bytes::from(body)
        }
        #[clumsy_compute_macros::test]
        async fn multipart_accepts_only_the_bounded_greedy_contract() -> Result<()> {
            let upload = parse_bytes(
                multipart(&[
                    ("model", b"whisper"),
                    ("file", b"wav"),
                    ("language", b"en"),
                    ("temperature", b"0"),
                    ("response_format", b"text"),
                ]),
                BOUNDARY,
            )
            .await?;
            assert_eq!(upload.model, "whisper");
            assert_eq!(upload.format, Format::Text);
            assert_eq!(upload.bytes, b"wav");
            assert_eq!(upload.language.as_deref(), Some("en"));
            let multilingual = parse_bytes(
                multipart(&[
                    ("model", b"asr"),
                    ("file", b"wav"),
                    ("language", b"th"),
                    ("prompt", b"Clumsy Tensor"),
                ]),
                BOUNDARY,
            )
            .await?;
            assert_eq!(multilingual.language.as_deref(), Some("th"));
            assert_eq!(multilingual.prompt.as_deref(), Some("Clumsy Tensor"));
            for (name, value) in [
                ("language", &b""[..]),
                ("temperature", &b"0.1"[..]),
                ("temperature", &b"NaN"[..]),
                ("response_format", &b"verbose_json"[..]),
                ("unknown", &b"hint"[..]),
                ("timestamp_granularities[]", &b"word"[..]),
                ("stream", &b"true"[..]),
                ("file", &b"second"[..]),
                ("model", &b"duplicate"[..]),
            ] {
                assert!(
                    parse_bytes(
                        multipart(&[("model", b"whisper"), ("file", b"wav"), (name, value)]),
                        BOUNDARY
                    )
                    .await
                    .is_err(),
                    "{name}"
                );
            }
            assert!(
                parse_bytes(multipart(&[("model", b"whisper")]), BOUNDARY)
                    .await
                    .is_err()
            );
            assert!(parse_bytes(multipart(&[("file", b"wav")]), BOUNDARY).await.is_err());
            assert!(
                parse_bytes(Bytes::from_static(b"not multipart"), BOUNDARY)
                    .await
                    .is_err()
            );
            Ok(())
        }
        #[clumsy_compute_macros::test]
        async fn multipart_caps_files_scalars_and_complete_body() {
            let large = vec![0; MAX_AUDIO_BYTES + 1];
            assert!(
                parse_bytes(multipart(&[("model", b"whisper"), ("file", &large)]), BOUNDARY)
                    .await
                    .is_err()
            );
            let large = vec![b'x'; 4097];
            assert!(
                parse_bytes(multipart(&[("model", &large), ("file", b"wav")]), BOUNDARY)
                    .await
                    .is_err()
            );
            assert!(
                parse_bytes(Bytes::from(vec![0; AUDIO_BODY_LIMIT + 1]), BOUNDARY)
                    .await
                    .is_err()
            );
        }
        #[test]
        fn configuration_checks_explicit_limits_and_unknown_fields() -> Result<()> {
            let settings = Settings {
                source: "model".into(),
                ..Default::default()
            };
            settings.validate()?;
            for (key, value) in [
                ("max_samples", json!(0)),
                ("max_samples", json!(480001)),
                ("max_new_tokens", json!(0)),
                ("max_new_tokens", json!(513)),
                ("weight_budget", json!(0)),
                ("device", json!("nonsense")),
                ("source", json!("")),
            ] {
                let mut value_map = serde_json::to_value(&settings)?;
                value_map[key] = value;
                assert!(
                    serde_json::from_value::<Settings>(value_map)?.validate().is_err(),
                    "{key}"
                );
            }
            assert!(serde_json::from_value::<Settings>(json!({"source":"model","timestamps":true})).is_err());
            Ok(())
        }

        #[test]
        fn audio_storage_references_and_removal_admission_are_explicit() -> Result<()> {
            let root = std::env::current_dir()?.join("target/audio-storage-guard");
            let storage = root.join("owned");
            let mut settings = Settings {
                source: root.join("external/model").to_string_lossy().into_owned(),
                ..Default::default()
            };
            assert!(!settings.references_storage(&storage)?);
            settings.projector_adapter = Some(storage.join("projector"));
            assert!(settings.references_storage(&storage)?);
            settings.projector_adapter = None;
            settings.decoder_adapter = Some(storage.join("decoder"));
            assert!(settings.references_storage(&storage)?);
            settings.decoder_adapter = None;
            settings.cache_dir = Some(storage.join("hub"));
            assert!(settings.references_storage(&storage)?);
            settings.cache_dir = None;
            settings.source = storage.join("snapshot").to_string_lossy().into_owned();
            assert!(settings.references_storage(&storage)?);

            let (controller, _) = Controller::new(Shared::new(None, 2, None, oneshot::channel().0))?;
            assert!(!controller.audio.references_storage(&storage)?);
            controller.removing.set(true);
            assert_eq!(
                controller.audio.begin(&controller).err().expect("removal guard").code,
                "model_removal_busy"
            );
            assert!(!controller.audio.busy());
            assert!(controller.fifo.is_idle());
            controller.removing.set(false);
            let operation = controller.audio.begin(&controller)?;
            assert!(controller.audio.busy());
            drop(operation);
            assert!(!controller.audio.busy());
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
    pub fn capabilities(&self) -> Value {
        Value::Null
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
        "audio_transcription_unavailable",
        "this executable requires the audio-io feature for transcription",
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
pub(super) async fn transcribe(
    _: Request<Incoming>,
    _: &Controller,
    _: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    Err(disabled())
}
