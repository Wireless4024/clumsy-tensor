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
    use clumsy_nn::{
        peft::AdapterFile,
        resource::MemoryPolicy,
    };
    use clumsy_transformer::{
        ResidentOptions,
        transcription::{
            AdapterKind,
            Recognizer,
            TranscribeOptions,
            Transcription,
        },
    };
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
                revision: profiles::media::DEFAULT_REVISION.into(),
                cache_dir: None,
                projector_adapter: None,
                decoder_adapter: None,
                offline: false,
                max_new_tokens: TranscribeOptions::DEFAULT_MAX_NEW_TOKENS,
                max_samples: MAX_SAMPLES,
                weight_budget: u64::MAX,
                workspace_bytes: 0,
                phase_memory: MemoryPolicy::default(),
            }
        }
    }
    impl Settings {
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            let mut paths = profiles::media::Paths::default();
            paths.source(&self.source, self.cache_dir.as_deref());
            paths.adapter(self.decoder_adapter.as_deref().or(self.projector_adapter.as_deref()));
            paths.references(storage)
        }

        fn validate(&self) -> Result<DeviceSelector, ApiError> {
            if !profiles::media::source(&self.source) {
                return Err(ApiError::invalid(
                    "source",
                    "source must contain a local model path or Hub ID",
                ));
            }
            profiles::media::alias(&self.model, "model")?;
            if self.revision.trim().is_empty() || !pretrained::is_revision(&self.revision) {
                return Err(ApiError::invalid("revision", "revision must contain 1–256 bytes"));
            }
            profiles::media::limits(
                self.workspace_bytes,
                &self.phase_memory,
                (1..=Recognizer::MAX_NEW_TOKENS).contains(&self.max_new_tokens)
                    && (1..=MAX_SAMPLES).contains(&self.max_samples)
                    && self.weight_budget > 0,
                || {
                    format!(
                        "audio limits require 1–{} new tokens within backend capacity, 1–{MAX_SAMPLES} samples and a positive weight budget",
                        Recognizer::MAX_NEW_TOKENS
                    )
                },
            )?;
            profiles::media::parse_compiled_device(&self.device)
        }

        async fn adapter(&self, recognizer: &Recognizer) -> Result<Option<AdapterFile>, ApiError> {
            let mut adapter = None;
            for (field, directory, kind, required) in [
                (
                    "projector_adapter",
                    &self.projector_adapter,
                    AdapterKind::Projector,
                    "Qwen3-ASR",
                ),
                (
                    "decoder_adapter",
                    &self.decoder_adapter,
                    AdapterKind::Decoder,
                    "Whisper",
                ),
            ] {
                let Some(directory) = directory else { continue };
                if recognizer.capabilities().adapter != kind {
                    return Err(ApiError::invalid(
                        field,
                        format!("{field} requires a {required} source"),
                    ));
                }
                if !directory.is_dir() {
                    return Err(ApiError::invalid(
                        field,
                        format!("{field} must be a local PEFT directory"),
                    ));
                }
                let file = AdapterFile::open_directory(directory)
                    .await
                    .map_err(|e| ApiError::invalid(field, format!("{e:#}")))?;
                recognizer
                    .validate_adapter(&file)
                    .map_err(|e| ApiError::invalid(field, format!("{e:#}")))?;
                adapter = Some(file);
            }
            Ok(adapter)
        }
    }
    pub(in crate::server) struct Configured {
        settings: Settings,
        selector: DeviceSelector,
        transcriber: Recognizer,
        adapter: Option<AdapterFile>,
    }

    pub(in crate::server) type Manager = lane::Manager<Configured>;
    impl lane::Configuration for Configured {
        type Extra = ();
        const PREFIX: &'static str = "audio";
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
            let model = self.transcriber.capabilities();
            let languages: Vec<_> = model.languages.iter().map(|(code, _)| *code).collect();
            json!({
                "task":"audio_transcription", "architecture":model.architecture, "languages":languages,
                "language_detection":model.language_detection, "prompt":model.prompt, "timestamps":false,
                "formats":["audio/wav","audio/webm"], "sample_rate":crate::audio_input::SAMPLE_RATE,
                "input_sample_rate":{"min":8000,"max":crate::audio_input::MAX_INPUT_RATE}, "channels":1,
                "max_duration_seconds":crate::audio_input::MAX_SECONDS, "max_new_tokens":model.max_new_tokens,
                "dtype":model.dtype, "cached_decoding":model.cached_decoding
            })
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
        let (transcriber, adapter) = {
            let opening = async {
                let transcriber = Recognizer::resolve(
                    &settings.source,
                    PretrainedOptions {
                        revision: Some(settings.revision.as_str().into()),
                        cache_dir: settings.cache_dir.clone(),
                        local_files_only: settings.offline,
                        progress: Some(progress),
                        hub_runtime: HubRuntime::CurrentTokio,
                        ..Default::default()
                    },
                )
                .await
                .map_err(|e| ApiError::invalid("source", format!("{e:#}")))?;
                let adapter = settings.adapter(&transcriber).await?;
                Ok::<_, ApiError>((transcriber, adapter))
            }
            .fuse();
            futures_util::pin_mut!(opening);
            futures_util::select_biased! {
                error = cancel.wait().fuse() => return Err(error),
                result = opening => result?,
            }
        };
        if settings.max_new_tokens > transcriber.capabilities().max_new_tokens {
            return Err(ApiError::invalid(
                "max_new_tokens",
                "token limit exceeds the selected recognition backend capacity",
            ));
        }
        controller.audio.replace_configuration(Some(Configured {
            settings,
            selector,
            transcriber,
            adapter,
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
        language: Option<Box<str>>,
        prompt: Option<Box<str>>,
        format: Format,
        bytes: Vec<u8>,
    }
    const FORM: multipart::Spec = multipart::Spec {
        body_limit: AUDIO_BODY_LIMIT,
        file_limit: MAX_AUDIO_BYTES,
        file_error_param: "file",
        scalar_limit: 4096,
        files: &["file"],
        scalars: &["model", "language", "prompt", "temperature", "response_format"],
    };
    #[cfg(test)]
    async fn parse_bytes(bytes: Bytes, boundary: &str) -> Result<Upload, ApiError> {
        parse(FORM.parse(bytes, boundary)?).await
    }
    fn audio_format(index: usize, _: &str, mime: Option<&str>) -> Result<(), ApiError> {
        if index != 0 {
            return Err(ApiError::invalid("body", "duplicate multipart field file"));
        }
        if !matches!(
            mime,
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
        Ok(())
    }
    async fn parse(form: multipart::Form) -> Result<Upload, ApiError> {
        let mut model = None;
        let mut language = None;
        let mut prompt = None;
        let mut format = Format::Json;
        let mut uploads = form
            .uploads(audio_format, |name, value| {
                match name {
                    "model" if !value.trim().is_empty() && value.len() <= 128 => model = Some(value.to_owned()),
                    "model" => return Err(ApiError::invalid("model", "model must contain 1–128 bytes")),
                    "language" if !value.is_empty() && value.len() <= 64 => language = Some(value.into()),
                    "language" => return Err(ApiError::invalid("language", "language must contain 1–64 bytes")),
                    "prompt" => prompt = Some(value.into()),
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
                Ok(())
            })
            .await?;
        let model = model.ok_or_else(|| ApiError::invalid("model", "model is required"))?;
        let multipart::Upload {
            bytes,
            declared_format: (),
        } = uploads
            .pop()
            .ok_or_else(|| ApiError::invalid("file", "one WAV or WebM/Opus file is required"))?;
        Ok(Upload {
            model,
            language,
            prompt,
            format,
            bytes,
        })
    }
    pub(crate) async fn transcribe(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let queued = lane::Queued::admit(controller)?;
        let upload = parse(FORM.read(request).await?).await?;
        let config = controller.audio.configuration()?;
        if upload.model != config.settings.model {
            return Err(ApiError::invalid(
                "model",
                "model does not match the configured transcription alias",
            ));
        }
        queued.wait(&peer).await?;
        // Unsupported media never releases text or opens a numerical owner.
        let audio = decode_audio(&upload.bytes).map_err(|e| ApiError::invalid("file", format!("{e:#}")))?;
        let samples = audio.samples;
        let duration_seconds = audio.duration_seconds;
        if samples.len() > config.settings.max_samples {
            return Err(ApiError::invalid("file", "audio exceeds the configured sample limit"));
        }
        let mut prepared = config
            .transcriber
            .validate_request(
                samples.len(),
                TranscribeOptions {
                    max_new_tokens: config.settings.max_new_tokens,
                    language: upload.language,
                    prompt: upload.prompt,
                    load: ResidentOptions {
                        weight_budget: config.settings.weight_budget,
                        phase_memory: config.settings.phase_memory,
                        ..Default::default()
                    },
                    adapter: config.adapter.clone(),
                    workspace_bytes: config.settings.workspace_bytes,
                },
            )
            .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
        let format = upload.format;
        drop(upload.bytes);
        // Other admitted transports can retain uploads while this request owns
        // the FIFO head. The shared bound includes parsing/detachment peaks;
        // decoded PCM is charged by the recognizer separately.
        let retained = controller.retained_host(resources::HostPhase::Request(0))?.total;
        let operation = controller.audio.begin(controller)?;
        let (worker, reply) = controller.audio.request(controller, operation, queued);
        let response_id = reply.id.clone();
        let shared = controller.shared.clone();
        worker.run(
            json!({"samples":samples.len(),"duration_seconds":duration_seconds}),
            async move |run| {
                let state = run.state();
                let result = run
                    .audio(
                        &shared,
                        config.selector,
                        retained,
                        async |device, retained, progress| {
                            state.phase("transcribing");
                            let load = prepared.load_mut();
                            load.retained_host_bytes = retained;
                            load.progress = Some(progress);
                            prepared
                                .transcribe(&samples, device)
                                .await
                                .map(|mut result| {
                                    result.duration_seconds = duration_seconds;
                                    result
                                })
                                .map_err(|error| {
                                    ApiError::execution(error, &state.job, None, config.settings.phase_memory)
                                })
                        },
                    )
                    .await;
                drop(samples);
                if let Some(job) = state.job.borrow_mut().as_mut() {
                    job["finish_reason"] = result
                        .as_ref()
                        .ok()
                        .map(|value| json!(value.finish_reason))
                        .unwrap_or(Value::Null);
                }
                result
            },
        );
        let result: Transcription = reply.wait(peer).await?;
        let finish = result.finish_reason.as_str();
        let mut response = match format {
            Format::Json => {
                let mut value = serde_json::to_value(result).map_err(ApiError::internal)?;
                value["usage"] = json!({"type":"duration","seconds":duration_seconds});
                value["clumsy"] = json!({"request_id":response_id.as_ref()});
                json_response(StatusCode::OK, value)
            }
            Format::Text => Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/plain; charset=utf-8")
                .header("cache-control", "no-store")
                .body(ResponseBody::full(Bytes::from(result.text.into_string())))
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
                        let result = operation.run(&mut request_runtime, &cancel, work).await;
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
