//! VoiceDesign preview and x-vector preparation share the speech job lifetime.
//! Only the completed WAV byte lease survives a preview; PCM is decoded for Save.
use super::*;
use clumsy_transformer::qwen::qwen3_tts::{
    ModelIdentity,
    PreparedSpeaker,
    Voice,
    generator::ModelKind,
};

pub(super) struct Preview {
    pub id: String,
    pub base: ModelIdentity,
    pub designer: ModelIdentity,
    pub description: String,
    pub input: String,
    pub language: String,
    pub seed: u64,
    pub frames: usize,
    pub samples: usize,
    pub finish: &'static str,
    pub wav: Bytes,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DesignRequest {
    input: String,
    instructions: String,
    #[serde(default = "english")]
    language: String,
    seed: Option<u64>,
}
fn english() -> String {
    "english".into()
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SaveRequest {
    preview_id: String,
    id: String,
    name: String,
}
#[derive(Clone, Copy)]
enum Action {
    Design,
    Save,
}
impl Action {
    fn name(self) -> &'static str {
        match self {
            Self::Design => "design",
            Self::Save => "save_voice",
        }
    }
}
enum Job {
    Design {
        request: DesignRequest,
        generation: GenerationOptions,
        output: output::Lease,
    },
    Save {
        request: SaveRequest,
        preview: Rc<Preview>,
        samples: Vec<f32>,
    },
}
enum Prepared {
    Design {
        request: DesignRequest,
        speech: Synthesis,
        output: output::Lease,
    },
    Save {
        request: SaveRequest,
        preview: Rc<Preview>,
        speaker: PreparedSpeaker,
    },
}
enum Completed {
    Design(Rc<Preview>),
    Save(Box<speech_profiles::VoiceMetadata>),
}
fn configured(controller: &Controller) -> Result<Rc<Configured>, ApiError> {
    controller.speech.configured.borrow().clone().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "speech_not_configured",
            "configure a speech profile through /api/speech/configuration",
        )
    })
}
fn designer(config: &Configured) -> Result<&Synthesizer, ApiError> {
    if config.synthesizer.config().tts_model_type != ModelKind::Base {
        return Err(ApiError::invalid(
            "source",
            "voice design and saved voices require an explicit Base speech source",
        ));
    }
    config
        .designer
        .as_ref()
        .ok_or_else(|| ApiError::invalid("designer_source", "configure an explicit VoiceDesign source"))
}
fn text_bound(name: &'static str, value: &str, maximum: usize) -> Result<(), ApiError> {
    if value.trim().is_empty() || value.len() > maximum || value.contains('\0') {
        return Err(ApiError::invalid(
            name,
            format!("{name} must contain 1–{maximum} UTF-8 bytes"),
        ));
    }
    Ok(())
}
fn cancelled(cancel: &engine::Cancellation) -> anyhow::Result<()> {
    if cancel.is_cancelled() {
        Err(anyhow::Error::new(ApiError::cancelled()))
    } else {
        Ok(())
    }
}
pub(crate) fn list_voices(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let config = configured(controller)?;
    let voices = config
        .profile
        .voices(Some(config.synthesizer.identity()))
        .map_err(|error| ApiError::invalid("profile", format!("{error:#}")))?;
    Ok(json_response(
        StatusCode::OK,
        json!({"profile":config.profile.id,"voices":voices}),
    ))
}
pub(crate) async fn design(
    request: Request<Incoming>,
    controller: &Controller,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    run(request, controller, peer, Action::Design).await
}
pub(crate) async fn save_voice(
    request: Request<Incoming>,
    controller: &Controller,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    run(request, controller, peer, Action::Save).await
}

fn prepare_job(action: Action, body: &[u8], config: &Configured, controller: &Controller) -> Result<Job, ApiError> {
    match action {
        Action::Design => {
            let request: DesignRequest =
                serde_json::from_slice(body).map_err(|error| ApiError::invalid("body", error.to_string()))?;
            text_bound("input", &request.input, config.settings.max_text_bytes)?;
            text_bound(
                "instructions",
                &request.instructions,
                speech_profiles::MAX_DESCRIPTION_BYTES,
            )?;
            text_bound("language", &request.language, 64)?;
            let generation = GenerationOptions {
                max_frames: config.settings.max_frames,
                seed: request.seed,
                ..Default::default()
            };
            designer(config)?
                .validate_request(
                    &request.input,
                    Voice::Design(&request.instructions),
                    &request.language,
                    &generation,
                )
                .map_err(|error| ApiError::invalid("input", format!("{error:#}")))?;
            // A new validated design replaces the one retained preview. Releasing
            // it before reservation also permits regeneration at capacity one.
            controller.speech.state.preview.borrow_mut().take();
            let bytes = 56 + generation.max_frames as u64 * 1920 * 4;
            let output = controller.output_budget.reserve(bytes)?;
            Ok(Job::Design {
                request,
                generation,
                output,
            })
        }
        Action::Save => {
            let request: SaveRequest =
                serde_json::from_slice(body).map_err(|error| ApiError::invalid("body", error.to_string()))?;
            text_bound("preview_id", &request.preview_id, 128)?;
            text_bound("name", &request.name, 128)?;
            speech_profiles::validate_id(&request.id).map_err(|error| ApiError::invalid("id", error.to_string()))?;
            let designer = designer(config)?;
            let profile = config
                .profile
                .path()
                .map_err(|error| ApiError::invalid("profile", format!("{error:#}")))?;
            let destination = profile.join("voices").join(&request.id);
            match std::fs::symlink_metadata(destination) {
                Ok(_) => {
                    return Err(ApiError::new(
                        StatusCode::CONFLICT,
                        "voice_exists",
                        "voice ID already exists; choose a new ID",
                    ));
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
                Err(error) => return Err(ApiError::internal(error)),
            }
            let preview = controller
                .speech
                .state
                .preview
                .borrow()
                .clone()
                .filter(|preview| preview.id == request.preview_id)
                .ok_or_else(|| {
                    ApiError::invalid("preview_id", "voice preview is unavailable; generate a new preview")
                })?;
            if &preview.base != config.synthesizer.identity() || &preview.designer != designer.identity() {
                return Err(ApiError::invalid(
                    "preview_id",
                    "preview sources or revisions no longer match the active speech profile",
                ));
            }
            let samples =
                decode_preview(&preview).map_err(|error| ApiError::invalid("preview_id", format!("{error:#}")))?;
            // Keep healthy text resident until the actual waveform and Base
            // reference frontend have accepted this request.
            config
                .synthesizer
                .validate_reference(&samples, 24_000)
                .map_err(|error| ApiError::invalid("preview_id", format!("{error:#}")))?;
            Ok(Job::Save {
                request,
                preview,
                samples,
            })
        }
    }
}
fn retained_host(controller: &Controller) -> Result<u64, ApiError> {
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
    Ok(retained)
}
impl Job {
    fn status(&self, id: &str, action: Action) -> Value {
        let mut job = json!({"id":id,"kind":action.name(),"state":"running","phase":"opening","error":null});
        match self {
            Self::Design {
                request, generation, ..
            } => {
                job["language"] = request.language.clone().into();
                job["max_frames"] = generation.max_frames.into();
            }
            Self::Save { request, preview, .. } => {
                job["voice"] = request.id.clone().into();
                job["preview_id"] = preview.id.clone().into();
                job["language"] = preview.language.clone().into();
            }
        }
        job
    }
    async fn execute(
        self,
        config: &Configured,
        device: Device,
        retained: u64,
        progress: LoadProgress,
        cancel: &engine::Cancellation,
        state: &State,
    ) -> Result<Prepared, ApiError> {
        let generation = match &self {
            Self::Design { generation, .. } => generation.clone(),
            Self::Save { preview, .. } => GenerationOptions {
                max_frames: config.settings.max_frames,
                seed: Some(preview.seed),
                ..Default::default()
            },
        };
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
        match self {
            Self::Design { request, output, .. } => {
                phase(state, "synthesizing");
                let speech = designer(config)?
                    .synthesize_checked(
                        &request.input,
                        Voice::Design(&request.instructions),
                        &request.language,
                        device,
                        options,
                        || cancelled(cancel),
                    )
                    .await
                    .map_err(|error| execution_error(error, state))?;
                Ok(Prepared::Design {
                    request,
                    speech,
                    output,
                })
            }
            Self::Save {
                request,
                preview,
                samples,
            } => {
                phase(state, "preparing");
                // The native preparation owner includes the decoded samples in
                // admission exactly once. The WAV is already in output_budget.
                let speaker = config
                    .synthesizer
                    .prepare_speaker_checked(&samples, 24_000, device, options, || cancelled(cancel))
                    .await
                    .map_err(|error| execution_error(error, state))?;
                Ok(Prepared::Save {
                    request,
                    preview,
                    speaker,
                })
            }
        }
    }
}
impl Prepared {
    fn publish(
        self,
        id: &str,
        config: &Configured,
        state: &State,
        cancel: &engine::Cancellation,
    ) -> Result<Completed, ApiError> {
        if cancel.is_cancelled() {
            return Err(ApiError::cancelled());
        }
        match self {
            Self::Design {
                request,
                speech,
                output,
            } => {
                phase(state, "encoding");
                if speech.sample_rate != 24_000
                    || speech.frames == 0
                    || speech.frames > config.settings.max_frames
                    || speech.frames.checked_mul(1920) != Some(speech.samples.len())
                {
                    return Err(ApiError::internal("invalid native voice preview extent"));
                }
                let wav =
                    crate::synthesize::encode_wav(&speech.samples, speech.sample_rate).map_err(ApiError::internal)?;
                let preview = Rc::new(Preview {
                    id: id.into(),
                    base: config.synthesizer.identity().clone(),
                    designer: designer(config)?.identity().clone(),
                    description: request.instructions,
                    input: request.input,
                    language: request.language,
                    seed: speech.seed,
                    frames: speech.frames,
                    samples: speech.samples.len(),
                    finish: crate::synthesize::finish_reason(speech.finish_reason),
                    wav: output.into_bytes(wav)?,
                });
                // No numerical owner or duplicate PCM is retained with the WAV.
                drop(speech);
                if cancel.is_cancelled() {
                    return Err(ApiError::cancelled());
                }
                *state.preview.borrow_mut() = Some(preview.clone());
                Ok(Completed::Design(preview))
            }
            Self::Save {
                request,
                preview,
                speaker,
            } => {
                phase(state, "saving");
                let prompt = speaker.to_safetensors().map_err(ApiError::internal)?;
                let metadata = speech_profiles::VoiceMetadata {
                    format: speech_profiles::VOICE_FORMAT.into(),
                    id: request.id,
                    name: request.name,
                    description: preview.description.clone(),
                    input: preview.input.clone(),
                    language: preview.language.clone(),
                    seed: preview.seed,
                    base: preview.base.clone(),
                    designer: preview.designer.clone(),
                    mode: speech_profiles::VoiceMode::XVectorOnly,
                    preparation_version: speech_profiles::PREPARATION_VERSION,
                    embedding_size: speaker.values().len(),
                    embedding_dtype: "F32".into(),
                    sample_rate: 24_000,
                    channels: 1,
                    samples: preview.samples,
                };
                if cancel.is_cancelled() {
                    return Err(ApiError::cancelled());
                }
                let metadata = config
                    .profile
                    .save_voice(metadata, &preview.wav, &prompt)
                    .map_err(|error| ApiError::invalid("voice", format!("{error:#}")))?;
                // Publication is the terminal action; a successful saved voice
                // no longer needs a server-retained preview byte reservation.
                state.preview.borrow_mut().take();
                Ok(Completed::Save(Box::new(metadata)))
            }
        }
    }
}
async fn run(
    request: Request<Incoming>,
    controller: &Controller,
    peer: LocalSocket,
    action: Action,
) -> Result<Response<ResponseBody>, ApiError> {
    let permit = controller.admit_transport()?;
    permit.enqueue(controller)?;
    let text = controller.pending_instance().ok();
    let body = body_limit(request, BODY_LIMIT).await?;
    let config = configured(controller)?;
    futures_util::select_biased! {
        read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
        ready = permit.wait_turn().fuse() => ready?,
    }
    // Own speech state before replacing a retained preview. A metadata
    // configuration operation can be busy even while the numerical FIFO is idle.
    let operation = controller.speech.begin(controller)?;
    let work = prepare_job(action, &body, &config, controller)?;
    drop(body);
    let retained = retained_host(controller)?;
    let id = controller.id("speech");
    let response_id = id.clone();
    let state = operation.0.clone();
    let progress = LoadProgress::default();
    *state.progress.borrow_mut() = progress.clone();
    let cancel = Rc::new(engine::Cancellation::default());
    *state.cancel.borrow_mut() = Some(cancel.clone());
    *state.job.borrow_mut() = Some(work.status(&id, action));
    let response_cancel = cancel.clone();
    let (done, result) = oneshot::channel::<Result<Completed, ApiError>>();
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
                let result = match clumsy_runtime::Runtime::new() {
                    Ok(mut runtime) => {
                        residency::run_request_work(
                            &mut runtime,
                            cancel.wait(),
                            work.execute(&config, device.clone(), retained, progress, &cancel, &state),
                        )
                        .await
                    }
                    Err(error) => Err(ApiError::internal(error)),
                };
                // Drained accepted file I/O precedes the final device fence and
                // the atomic persistence/response publication phase.
                phase(&state, "draining");
                let cleanup = crate::drain(device).await.map_err(ApiError::internal);
                cleanup.and(result)
            }
            Err(error) => Err(error),
        };
        let result = result.and_then(|prepared| prepared.publish(&id, &config, &state, &cancel));
        if let Some(job) = state.job.borrow_mut().as_mut() {
            job["state"] = match &result {
                Ok(_) => "succeeded",
                Err(error) if error.code == "request_cancelled" => "cancelled",
                Err(_) => "failed",
            }
            .into();
            job["phase"] = "finished".into();
            job["elapsed_seconds"] = started.elapsed().as_secs_f64().into();
            job["error"] = result.as_ref().err().map(ApiError::value).unwrap_or(Value::Null);
            match &result {
                Ok(Completed::Design(preview)) => {
                    job["preview_id"] = preview.id.clone().into();
                    job["finish_reason"] = preview.finish.into();
                    job["frames"] = preview.frames.into();
                    job["samples"] = preview.samples.into();
                    job["sample_rate"] = 24_000.into();
                    job["seed"] = preview.seed.to_string().into();
                }
                Ok(Completed::Save(voice)) => {
                    job["voice"] = voice.id.clone().into();
                    job["mode"] = "x_vector_only".into();
                    job["embedding_size"] = voice.embedding_size.into();
                }
                Err(_) => (),
            }
        }
        drop(operation);
        drop(permit);
        let _ = done.send(result);
    });
    controller.speech.worker.borrow_mut().replace(worker);
    let owner = residency::CancelOnDrop(response_cancel);
    let result = futures_util::select_biased! {
        result = result.fuse() => result.map_err(|_| ApiError::internal("speech worker stopped"))??,
        read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
    };
    drop(owner);
    match result {
        Completed::Design(preview) => Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "audio/wav")
            .header("cache-control", "no-store")
            .header("x-request-id", response_id)
            .header("x-clumsy-preview-id", preview.id.as_str())
            .header("x-clumsy-finish-reason", preview.finish)
            .header("x-clumsy-sample-rate", "24000")
            .header("x-clumsy-seed", preview.seed.to_string())
            .body(ResponseBody::full(preview.wav.clone()))
            .map_err(ApiError::internal),
        Completed::Save(metadata) => Ok(json_response(StatusCode::CREATED, json!(metadata))),
    }
}

/// This is the exact native WAV emitted by encode_wav, not general audio ingress.
/// Keeping this path native-rate avoids a Whisper/ASR resampling round trip.
fn decode_preview(preview: &Preview) -> anyhow::Result<Vec<f32>> {
    let bytes = &preview.wav;
    ensure!(
        preview.frames > 0
            && preview.frames <= Synthesizer::MAX_FRAMES
            && preview.frames.checked_mul(1920) == Some(preview.samples),
        "preview has an invalid frame/sample extent"
    );
    let data = preview
        .samples
        .checked_mul(4)
        .context("preview sample extent overflow")?;
    ensure!(bytes.len() == data + 56, "preview WAV length changed");
    let u16_at = |offset: usize| u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
    let u32_at = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
    ensure!(
        &bytes[..4] == b"RIFF"
            && u32_at(4) as usize == data + 48
            && &bytes[8..16] == b"WAVEfmt "
            && u32_at(16) == 16
            && u16_at(20) == 3
            && u16_at(22) == 1
            && u32_at(24) == 24_000
            && u32_at(28) == 96_000
            && u16_at(32) == 4
            && u16_at(34) == 32
            && &bytes[36..40] == b"fact"
            && u32_at(40) == 4
            && u32_at(44) as usize == preview.samples
            && &bytes[48..52] == b"data"
            && u32_at(52) as usize == data,
        "preview WAV is not the retained mono 24 kHz IEEE F32 encoding"
    );
    Ok(bytes[56..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&sample| f32::from_le_bytes(sample))
        .collect())
}

#[cfg(test)]
mod lifecycle_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_preview_decode_keeps_bits_and_rejects_changed_extent_or_format() -> anyhow::Result<()> {
        let samples = (0..1920).map(|i| (i as f32 * 0.031).sin() * 0.5).collect::<Vec<_>>();
        let wav = crate::synthesize::encode_wav(&samples, 24_000)?;
        let budget = output::Budget::new(1);
        let bytes = budget.reserve(wav.len() as u64)?.into_bytes(wav)?;
        let mut preview = Preview {
            id: "preview".into(),
            base: ModelIdentity {
                source: "Base".into(),
                revision: "base-revision".into(),
            },
            designer: ModelIdentity {
                source: "Designer".into(),
                revision: "designer-revision".into(),
            },
            description: "A clear voice".into(),
            input: "Hello.".into(),
            language: "english".into(),
            seed: 7,
            frames: 1,
            samples: samples.len(),
            finish: "stop",
            wav: bytes,
        };
        let decoded = decode_preview(&preview)?;
        assert_eq!(
            decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            samples.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        preview.samples -= 1;
        assert!(decode_preview(&preview).is_err());
        preview.samples += 1;
        let original = preview.wav.clone();
        let mut wrong_rate = original.to_vec();
        wrong_rate[24..28].copy_from_slice(&16_000u32.to_le_bytes());
        preview.wav = Bytes::from(wrong_rate);
        assert!(decode_preview(&preview).is_err());
        preview.wav = original.slice(..original.len() - 4);
        assert!(decode_preview(&preview).is_err());
        Ok(())
    }
}
