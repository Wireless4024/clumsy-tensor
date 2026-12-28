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
    use clumsy_nn::resource::MemoryPolicy;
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
            if !(1..=Recognizer::MAX_NEW_TOKENS).contains(&self.max_new_tokens)
                || !(1..=MAX_SAMPLES).contains(&self.max_samples)
                || self.weight_budget == 0
                || self.workspace_bytes > isize::MAX as u64
            {
                return Err(ApiError::invalid(
                    "configuration",
                    format!(
                        "audio limits require 1–{} new tokens within backend capacity, 1–{MAX_SAMPLES} samples and a positive weight budget",
                        Recognizer::MAX_NEW_TOKENS
                    ),
                ));
            }
            self.phase_memory
                .validate()
                .map_err(|e| ApiError::invalid("phase_memory", e.to_string()))?;
            parse_device(&self.device).and_then(compiled_device)
        }
    }
    pub(in crate::server) struct Configured {
        settings: Settings,
        selector: DeviceSelector,
        transcriber: Recognizer,
    }

    pub(in crate::server) type Manager = lane::Manager<Configured>;
    impl lane::Configuration for Configured {
        type Extra = ();
        const BUSY: &'static str = "audio_busy";
        const NOT_FOUND: &'static str = "audio_not_found";
        const NOT_CONFIGURED: (&'static str, &'static str) = (
            "audio_not_configured",
            "configure a recognition model through /api/audio/configuration",
        );
        fn model(&self) -> &str {
            &self.settings.model
        }
        fn settings(&self) -> &impl Serialize {
            &self.settings
        }
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            self.settings.references_storage(storage)
        }
        fn capabilities(&self) -> Value {
            self.transcriber.capabilities()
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
        let operation = controller.audio.begin_change(controller)?;
        let (cancel, progress) = operation.configuring();
        let owner = residency::CancelOnDrop(cancel.clone());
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
        controller.audio.replace_configuration(Some(Configured {
            settings,
            selector,
            transcriber,
        }));
        drop(owner);
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.audio.status()))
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
        let config = controller.audio.configuration()?;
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
        let retained = controller.retained_host(resources::HostPhase::Request(0))?.total;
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
        let owner = residency::CancelOnDrop(cancel.clone());
        let (done, result) = oneshot::channel::<Result<Transcription, ApiError>>();
        let shared = controller.shared.clone();
        let worker = clumsy_runtime::spawn(async move {
            let started = Instant::now();
            state.phase("suspending_text");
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
                    state.phase("transcribing");
                    let result = match clumsy_runtime::Runtime::new() {
                        Ok(mut runtime) => {
                            residency::run_request_work(&mut runtime, cancel.wait(), async {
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
                                    .map_err(|error| {
                                        ApiError::execution(error, &state.job, None, config.settings.phase_memory)
                                    })
                            })
                            .await
                        }
                        Err(error) => Err(ApiError::internal(error)),
                    }; // Request work and accepted file I/O have drained.
                    state.phase("draining");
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
        #[test]
        fn loading_cancellation_retains_accepted_reads_and_fifo() -> Result<()> {
            use residency::loading_test::{
                gated_read,
                runtime,
            };
            for disconnect in [false, true] {
                runtime()?.block_on(async {
                    let mut request_runtime = runtime()?;
                    let (work, gate) = gated_read().await?;
                    let manager = Manager::default();
                    let operation = manager.begin_owned()?;
                    let state = operation.0.clone();
                    let cancel = Rc::new(engine::Cancellation::default());
                    *state.cancel.borrow_mut() = Some(cancel.clone());
                    let response_owner = residency::CancelOnDrop(cancel.clone());
                    let queue = fifo::Queue::new(2, Rc::new(Notify::new()));
                    let first = queue.enqueue()?;
                    first.wait().await;
                    let next = queue.enqueue()?;
                    let cleanup = async {
                        let result = residency::run_request_work(&mut request_runtime, cancel.wait(), work).await;
                        let drained = Device::Cpu.synchronize().await.map_err(ApiError::internal);
                        drop(operation);
                        drop(first);
                        drained.and(result)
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
                        || manager.busy() && !next.is_head() && queue.status()["active"] == true,
                    )
                    .await?;
                    assert!(!manager.busy() && next.is_head());
                    Ok::<_, anyhow::Error>(())
                })?;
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
pub(super) type Manager = lane::Disabled;
