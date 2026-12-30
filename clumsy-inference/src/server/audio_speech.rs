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
    use profiles::store::{
        Action,
        Payload,
    };
    use speech_profiles::{
        Profile,
        RequestSettings,
        Settings,
    };
    use std::path::Path;
    mod voices;
    use clumsy_transformer::ResidentOptions;
    use clumsy_transformer::qwen::qwen3_tts::{
        PreparedSpeaker,
        SAMPLE_RATE,
        SAMPLES_PER_FRAME,
        StreamingOptions,
        Synthesis,
        SynthesisOptions,
        SynthesisSummary,
        Synthesizer,
        Voice,
        generator::{
            CodeSelection,
            GenerationOptions,
            ModelKind,
        },
    };
    use lane::State;
    pub(crate) use voices::{
        design,
        list_voices,
        save_voice,
    };

    const BODY_LIMIT: usize = 128 * 1024;

    impl Settings {
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            self.paths().references(storage)
        }
    }

    fn validate_settings(settings: &Settings) -> Result<DeviceSelector, ApiError> {
        settings
            .validate()
            .map_err(|e| ApiError::invalid("configuration", format!("{e:#}")))?;
        profiles::media::parse_compiled_device(&settings.device)
    }
    #[derive(Default)]
    pub(in crate::server) struct Previews {
        preview: RefCell<Option<Rc<voices::Preview>>>,
    }
    pub(in crate::server) struct Configured {
        settings: Settings,
        selector: DeviceSelector,
        synthesizer: Synthesizer,
        designer: Option<Synthesizer>,
        profile: Profile,
    }
    pub(in crate::server) type Manager = lane::Manager<Configured>;
    impl lane::Configuration for Configured {
        type Extra = Rc<Previews>;
        fn reset(extra: &Self::Extra) {
            extra.preview.borrow_mut().take();
        }
        const PREFIX: &'static str = "speech";
        const BUSY: &'static str = "speech_busy";
        const NOT_FOUND: &'static str = "speech_not_found";
        const NOT_CONFIGURED: (&'static str, &'static str) = (
            "speech_not_configured",
            "configure a speech profile through /api/speech/configuration",
        );
        fn model(&self) -> &str {
            &self.settings.model
        }
        fn settings(&self) -> &impl Serialize {
            &self.settings
        }
        const CANCEL_LIMIT: usize = BODY_LIMIT;
        fn references_storage(&self, storage: &Path) -> Result<bool> {
            if self.settings.references_storage(storage)? {
                return Ok(true);
            }
            for source in std::iter::once(&self.synthesizer).chain(self.designer.as_ref()) {
                let directory = source.source_directory();
                let codec = directory.join("speech_tokenizer");
                if profiles::models::paths_reference_storage(storage, [directory, codec.as_path()])? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        fn extend_status(manager: &Manager, status: &mut Value) {
            let config = manager.configured.borrow();
            status["profile"] = json!(config.as_ref().map(|c| &c.profile.id));
            status["profile_directory"] = json!(config.as_ref().and_then(|c| c.profile.directory.as_ref()));
        }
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
            let frame_seconds = SAMPLES_PER_FRAME as f64 / f64::from(SAMPLE_RATE);
            json!({"task":"audio_speech", "formats":["wav","pcm"], "sample_rate":SAMPLE_RATE,
                "channels":1, "native_dtype":"f32", "encodings":{"wav":"ieee_f32le","pcm":"pcm_s16le"}, "streaming":true,
                "streaming_format":"pcm_s16le", "stream_formats":["audio","sse"],
                "streaming_response_formats":["pcm"], "default_chunk_frames":StreamingOptions::default().chunk_frames,
                "max_chunk_frames":StreamingOptions::MAX_CHUNK_FRAMES,
                "max_frames":self.settings.max_frames, "max_duration_seconds":self.settings.max_frames as f64 * frame_seconds,
                "voices":voices, "languages":languages,
                "model_type":self.synthesizer.config().tts_model_type,
                "voice_design":self.designer.is_some(), "saved_voice_mode":"x_vector_only",
                "identity":self.synthesizer.identity(),
                "designer_identity":self.designer.as_ref().map(Synthesizer::identity),
                "sampling":{"temperature":CodeSelection::DEFAULT_TEMPERATURE,"top_k":CodeSelection::DEFAULT_TOP_K,
                    "top_p":CodeSelection::DEFAULT_TOP_P,"repetition_penalty":GenerationOptions::DEFAULT_REPETITION_PENALTY,
                    "independent_predictor":true,"native_seed_replay":true}})
        }
    }
    pub(crate) async fn profile(
        request: Request<Incoming>,
        controller: &Controller,
        action: Action,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let _permit = controller.admit_transport()?;
        let request: RequestSettings = serde_json::from_slice(&body_limit(request, BODY_LIMIT).await?)
            .map_err(|e| ApiError::invalid("body", e.to_string()))?;
        let field = if action == Action::Load {
            "configuration"
        } else {
            "profile"
        };
        let mut profile = Profile::resolve(
            controller.profiles_root.as_deref(),
            &request.profile,
            request.overrides,
            controller.discovery.default_device(),
        )
        .map_err(|e| ApiError::invalid(field, format!("{e:#}")))?;
        profile.requested.settings.resolve_sources(controller).await?;
        match action {
            Action::Load => (),
            Action::Resolve | Action::Save => {
                if action == Action::Save {
                    profile
                        .save(true)
                        .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
                }
                return Ok(json_response(StatusCode::OK, profile.snapshot()));
            }
        }
        let settings = profile.requested.settings.clone();
        let selector = validate_settings(&settings)?;
        let operation = controller.speech.begin_change(controller)?;
        let (cancel, progress) = operation.configuring();
        let owner = residency::CancelOnDrop(cancel.clone());
        let synthesizer = {
            let opening = async {
                let source = Synthesizer::resolve(
                    &settings.source,
                    PretrainedOptions {
                        revision: Some(settings.revision.as_str().into()),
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
                    revision: Some(settings.designer_revision.as_str().into()),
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
        controller.speech.replace_configuration(Some(Configured {
            settings,
            selector,
            synthesizer,
            designer,
            profile,
        }));
        drop(owner);
        drop(operation);
        Ok(json_response(StatusCode::OK, controller.speech.status()))
    }
    pub(crate) fn list_profiles(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
        let profiles = Profile::discover(controller.profiles_root.as_deref())
            .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
        Ok(json_response(StatusCode::OK, json!({"profiles":profiles})))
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
            let defaults = GenerationOptions::default();
            Self {
                language: "english".into(),
                max_frames: None,
                repetition_penalty: defaults.repetition_penalty,
                do_sample: matches!(defaults.talker, CodeSelection::Sample { .. }),
                temperature: CodeSelection::DEFAULT_TEMPERATURE,
                top_k: CodeSelection::DEFAULT_TOP_K,
                top_p: CodeSelection::DEFAULT_TOP_P,
                predictor_do_sample: matches!(defaults.predictor, CodeSelection::Sample { .. }),
                predictor_temperature: CodeSelection::DEFAULT_TEMPERATURE,
                predictor_top_k: CodeSelection::DEFAULT_TOP_K,
                predictor_top_p: CodeSelection::DEFAULT_TOP_P,
                seed: defaults.seed,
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
                        chunk_frames: controls
                            .chunk_frames
                            .unwrap_or(StreamingOptions::default().chunk_frames),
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
                talker: CodeSelection::from_controls(c.do_sample, c.temperature, c.top_k, c.top_p),
                predictor: CodeSelection::from_controls(
                    c.predictor_do_sample,
                    c.predictor_temperature,
                    c.predictor_top_k,
                    c.predictor_top_p,
                ),
            })
        }
    }
    enum WorkResult {
        Wav(Synthesis),
        Stream(SynthesisSummary),
    }
    enum Reply {
        Wav(lane::Reply<SpeechResult>),
        Stream(StreamBody),
    }

    pub(crate) async fn synthesize(
        request: Request<Incoming>,
        controller: &Controller,
        peer: LocalSocket,
    ) -> Result<Response<ResponseBody>, ApiError> {
        let queued = lane::Queued::admit(controller)?;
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
        let config = controller.speech.configuration()?;
        let generation = request.options(&config.settings, &controls)?;
        let streaming = request.streaming(&controls)?;
        let sse = request.sse()?;
        queued.wait(&peer).await?;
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
            .map_or(crate::synthesize::wav_bytes(generation.max_frames) as u64, |options| {
                stream::reservation_bytes(options.chunk_frames)
            });
        let output = controller.output_budget.reserve(output_bytes)?;
        // Current output reservation is already included in managed_bytes.
        // Numerical PCM and codec state remain separately admitted by Synthesizer.
        let retained = controller.retained_host(resources::HostPhase::Request(0))?.total;
        let operation = controller.speech.begin(controller)?;
        let (worker, terminal) = controller.speech.request(controller, operation, queued);
        let response_id = terminal.id.clone();
        let fields = json!({"voice":request.voice,"language":controls.language,"max_frames":generation.max_frames,
            "response_format":request.response_format.as_deref().unwrap_or("wav"),
            "stream_format":request.stream_format.as_deref().unwrap_or("audio"),
            "streamed_samples":0,"first_chunk_seconds":null});
        let (mut stream_output, reply, output) = if let Some(options) = streaming {
            let (producer, body) = stream::channel(
                sse,
                options.chunk_frames,
                output,
                terminal.cancel,
                Some(peer.clone()),
                terminal.result,
            );
            (Some(producer), Reply::Stream(body), None)
        } else {
            (None, Reply::Wav(terminal), Some(output))
        };
        let shared = controller.shared.clone();
        worker.run(fields, async move |run| {
            let state = run.state();
            let result = run
                .audio(
                    &shared,
                    config.selector,
                    retained,
                    async |device, retained, progress| {
                        state.phase("synthesizing");
                        let options = SynthesisOptions {
                            generation,
                            load: ResidentOptions {
                                weight_budget: config.settings.weight_budget,
                                phase_memory: config.settings.phase_memory,
                                retained_host_bytes: retained,
                                progress: Some(progress),
                                ..Default::default()
                            },
                            workspace_bytes: config.settings.workspace_bytes,
                        };
                        let voice = prepared.as_ref().map_or(Voice::Preset(&request.voice), Voice::Speaker);
                        let result = if let Some(producer) = &mut stream_output {
                            let streaming = StreamingOptions {
                                chunk_frames: producer.chunk_frames(),
                            };
                            config
                                .synthesizer
                                .synthesize_streaming(
                                    &request.input,
                                    voice,
                                    &controls.language,
                                    device.clone(),
                                    options,
                                    streaming,
                                    async |chunk: clumsy_transformer::qwen::qwen3_tts::SynthesisChunk| {
                                        let samples = chunk.sample_offset.saturating_add(chunk.samples.len());
                                        producer.send(chunk).await.map_err(anyhow::Error::new)?;
                                        if let Some(job) = state.job.borrow_mut().as_mut() {
                                            job["streamed_samples"] = samples.into();
                                            if job["first_chunk_seconds"].is_null() {
                                                job["first_chunk_seconds"] = run.started.elapsed().as_secs_f64().into();
                                            }
                                        }
                                        Ok(())
                                    },
                                )
                                .await
                                .map(WorkResult::Stream)
                        } else {
                            config
                                .synthesizer
                                .synthesize(&request.input, voice, &controls.language, device.clone(), options)
                                .await
                                .map(WorkResult::Wav)
                        };
                        result
                            .map_err(|error| ApiError::execution(error, &state.job, None, config.settings.phase_memory))
                    },
                )
                .await;
            // Encode offline PCM while admission is held. Streaming chunks have
            // already transferred only bounded Send backing to the transport.
            let result = result.and_then(|speech| {
                if run.cancel.is_cancelled() {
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
            if let Ok(speech) = &result
                && let Some(job) = state.job.borrow_mut().as_mut()
            {
                job["finish_reason"] = speech.finish.into();
                job["frames"] = speech.frames.into();
                job["samples"] = speech.samples.into();
                job["sample_rate"] = SAMPLE_RATE.into();
                job["seed"] = speech.seed.to_string().into();
            }
            // Close the delta queue before publishing the terminal result. A
            // slow terminal reader retains byte leases, never numerical work.
            drop(stream_output);
            result
        });
        let result = match reply {
            Reply::Stream(body) => {
                let content_type = if sse {
                    "text/event-stream"
                } else {
                    "application/octet-stream"
                };
                return transport::stream_headers(content_type, "no-store")
                    .header("x-request-id", response_id.as_ref())
                    .header("x-clumsy-sample-rate", SAMPLE_RATE)
                    .header("x-clumsy-audio-format", "pcm_s16le")
                    .body(ResponseBody::speech(body))
                    .map_err(ApiError::internal);
            }
            Reply::Wav(reply) => reply.wait(peer).await?,
        };
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "audio/wav")
            .header("cache-control", "no-store")
            .header("x-request-id", response_id.as_ref())
            .header("x-clumsy-finish-reason", result.finish)
            .header("x-clumsy-sample-rate", SAMPLE_RATE)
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
            settings.adapter = Some(storage.join("adapter"));
            assert!(settings.references_storage(&storage)?);
            #[cfg(unix)]
            {
                let dir = crate::server::fixture::Directory::new()?;
                let rows = dir.0.join("rows");
                std::fs::write(&rows, b"preset")?;
                let package = dir.0.join("adapter");
                std::fs::create_dir(&package)?;
                std::os::unix::fs::symlink(&rows, package.join("extra_tensors.safetensors"))?;
                settings.adapter = Some(package);
                assert!(settings.references_storage(&rows)?);
            }
            settings.adapter = None;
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
        fn wire_defaults_respect_the_profile_and_independent_predictor() -> Result<()> {
            let mut settings = Settings::default();
            assert_eq!(settings.max_frames, 125);
            settings.max_frames = 23;
            let request: SpeechRequest = serde_json::from_value(json!({
                "model":settings.model, "input":"Hello", "voice":"ryan", "clumsy":{"do_sample":false}
            }))?;
            let options = request.options(&settings, request.controls.as_ref().unwrap())?;
            assert_eq!((options.max_frames, options.repetition_penalty), (23, 1.05));
            assert_eq!(options.talker, CodeSelection::Greedy);
            assert!(
                matches!(options.predictor, CodeSelection::Sample { temperature: 0.9, top_k: Some(k), top_p: 1.0 } if k.get() == 50)
            );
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
pub(super) type Manager = lane::Disabled;
