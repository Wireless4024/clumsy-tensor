//! Persistent transport state and the current single-instance admission policy.
//! Each Service owns an independent model lifetime. Default selection lives here,
//! so a future registry/router can retain several instances without changing
//! generation, activity accounting or the retirement boundary.
use super::*;

#[cfg(feature = "ggml")]
struct Preparing<'a>(&'a Cell<bool>);
#[cfg(feature = "ggml")]
impl Drop for Preparing<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ModelState {
    Loading,
    Cancelling,
    Cancelled,
    Ready,
    Releasing,
    Released,
    Reloading,
    Error,
    Retired,
}
impl ModelState {
    pub(super) fn admits(self) -> bool {
        matches!(
            self,
            Self::Loading | Self::Ready | Self::Releasing | Self::Released | Self::Reloading
        )
    }
    pub(super) fn wire_stage(self, stage: LoadStage) -> Value {
        match self {
            Self::Loading if stage == LoadStage::Pending => json!("starting"),
            Self::Reloading if stage == LoadStage::Pending => json!("reloading_model"),
            Self::Releasing => json!("unloading_model"),
            Self::Released | Self::Cancelling | Self::Cancelled => json!(self),
            Self::Ready => json!(LoadStage::Ready),
            Self::Error => json!(LoadStage::Failed),
            _ => json!(stage),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ControllerState {
    Idle,
    Stopping,
    Unloading,
    #[serde(untagged)]
    Model(ModelState),
}

pub(super) struct Selected {
    pub state: ControllerState,
    pub service: Option<Rc<Service>>,
}
impl Selected {
    pub fn model(&self) -> Option<&str> {
        self.service.as_ref().map(|s| s.model.as_str())
    }
    pub fn instance_id(&self) -> Option<u64> {
        self.service.as_ref().map(|s| s.instance_id)
    }
    pub fn wire_stage(&self) -> Value {
        self.service.as_ref().map_or_else(
            || json!(self.state),
            |s| s.phase.get().wire_stage(s.progress.current_stage()),
        )
    }
}

pub(super) enum Change {
    Release(residency::Transition),
    Restore(residency::Transition),
    Load {
        service: Rc<Service>,
        profile: Box<profiles::Profile>,
        source: Option<Box<PretrainedSource>>,
        save: bool,
    },
    Unload {
        done: oneshot::Sender<Value>,
    },
}

pub(super) struct Controller {
    pub(super) shared: Rc<Shared>,
    default: RefCell<Option<Rc<Service>>>,
    preparing: Cell<bool>,
    unloading: Cell<bool>,
    closing: Cell<bool>,
    changes: mpsc::Sender<Change>,
    pub models: Rc<RefCell<profiles::models::Registry>>,
    pub removing: Rc<Cell<bool>>,
    pub downloads: downloads::Downloads,
    pub exports: library_exports::Exports,
    pub audio: audio_transcription::Manager,
    pub speech: audio_speech::Manager,
}
impl std::ops::Deref for Controller {
    type Target = Shared;
    fn deref(&self) -> &Shared {
        &self.shared
    }
}
impl Controller {
    #[cfg(test)]
    pub fn with_instance(service: Rc<Service>) -> (Rc<Self>, mpsc::Receiver<Change>) {
        let (controller, changes) = Self::new(service.shared.clone()).expect("test model registry");
        *service.lifecycle.borrow_mut() = Some(controller.changes.clone());
        *controller.default.borrow_mut() = Some(service);
        (controller, changes)
    }
    pub fn new(shared: Rc<Shared>) -> Result<(Rc<Self>, mpsc::Receiver<Change>)> {
        let (changes, receiver) = mpsc::channel(1);
        let models = Rc::new(RefCell::new(profiles::models::Registry::open(
            shared.profiles_root.as_deref(),
        )?));
        let removing = Rc::new(Cell::new(false));
        let exports = library_exports::Exports::new(models.clone(), removing.clone(), shared.changed.clone());
        let downloads = downloads::Downloads::new(models.clone(), removing.clone(), shared.changed.clone());
        Ok((
            Rc::new(Self {
                shared,
                default: RefCell::new(None),
                preparing: Cell::new(false),
                unloading: Cell::new(false),
                closing: Cell::new(false),
                changes,
                downloads,
                exports,
                models,
                removing,
                audio: audio_transcription::Manager::default(),
                speech: audio_speech::Manager::default(),
            }),
            receiver,
        ))
    }

    pub fn acquiring(&self) -> bool {
        self.downloads.active().is_some() || self.exports.active().is_some()
    }
    pub fn selected(&self) -> Selected {
        Selected {
            state: self.state(),
            service: self.default.borrow().clone(),
        }
    }
    pub fn state(&self) -> ControllerState {
        if self.closing.get() {
            return ControllerState::Stopping;
        }
        if self.unloading.get() {
            return ControllerState::Unloading;
        }
        match self.default.borrow().as_ref().map(|service| service.phase.get()) {
            None | Some(ModelState::Retired) => ControllerState::Idle,
            Some(phase) => ControllerState::Model(phase),
        }
    }

    pub(super) fn lanes(&self) -> [(&'static str, &dyn Managed); 4] {
        [
            ("embeddings", &self.embeddings),
            ("image_generation", &self.images),
            ("audio_transcription", &self.audio),
            ("audio_speech", &self.speech),
        ]
    }
    pub fn status(&self) -> Value {
        let state = self.state();
        let selected = self.default.borrow();
        let mut status = if let Some(service) = selected.as_ref() {
            service.status()
        } else {
            let mut load = json!(LoadStatus::default());
            load["stage"] = json!(state);
            json!({"model":null,"instance_id":null,"ready":false,"load":load,
                "device":null,"device_memory":null,"max_seq_len":null,"compaction":null,"lanes":0,
                "runtime":RuntimeStatus::default().wire(None),"configuration":null})
        };
        status["state"] = json!(state);
        status["accepted_requests"] = self.transports.get().into();
        status["instance_requests"] = selected.as_ref().map_or(0, |service| service.accepted.get()).into();
        status["request_capacity"] = self.capacity.into();
        status["uptime_seconds"] = self.started.elapsed().as_secs_f64().into();
        status["sessions"] = json!(self.sessions.borrow().list());
        status["artifacts_revision"] = self.artifacts.borrow().revision.into();
        status["downloads"] = self.downloads.list();
        status["exports"] = self.exports.list();
        for (name, lane) in self.lanes() {
            status[name] = lane.status();
        }
        status["speech_output"] = self.output_budget.status();
        status["scheduler"] = self.fifo.status();
        status["host_cache_bytes"] = selected.as_ref().map_or(0, |service| service.host_cache_bytes()).into();
        status["disk_cache"] = selected
            .as_ref()
            .and_then(|service| service.disk_cache_status())
            .unwrap_or(Value::Null);
        status["host_cache"] = selected
            .as_ref()
            .map_or(Value::Null, |service| json!(service.host_cache_usage()));
        status
    }

    pub fn unavailable(&self) -> ApiError {
        let (code, message) = match self.state() {
            ControllerState::Idle => (
                "model_not_loaded",
                "load a model through /api/models/load before requesting inference",
            ),
            ControllerState::Model(ModelState::Error) => (
                "model_failed",
                "model loading or generation failed; inspect /api/status and submit a new load request",
            ),
            ControllerState::Model(ModelState::Loading) => {
                ("model_loading", "the selected model is loading; inspect /api/status")
            }
            ControllerState::Model(ModelState::Cancelled) => {
                ("load_cancelled", "model load cancelled; submit a new load request")
            }
            ControllerState::Model(ModelState::Released) => (
                "model_released",
                "the worker is suspended; the next text request restores it on demand",
            ),
            ControllerState::Model(ModelState::Releasing | ModelState::Reloading | ModelState::Cancelling) => (
                "model_transition",
                "the selected worker is changing residency; inspect /api/status",
            ),
            _ => (
                "model_unavailable",
                "the selected model is being retired; inspect /api/status",
            ),
        };
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, code, message)
    }

    /// Select once at admission, never again inside an operation after an await.
    pub fn serving(&self) -> Result<Rc<Service>, ApiError> {
        self.pending_instance().and_then(|service| {
            if service.phase.get() == ModelState::Ready {
                Ok(service)
            } else {
                Err(self.unavailable())
            }
        })
    }
    /// Terminal input may queue against an identified preload attempt.
    pub fn pending_instance(&self) -> Result<Rc<Service>, ApiError> {
        if self.closing.get() || self.unloading.get() {
            return Err(self.unavailable());
        }
        self.default
            .borrow()
            .as_ref()
            .filter(|service| service.phase.get().admits())
            .cloned()
            .ok_or_else(|| self.unavailable())
    }
    pub fn admit_transport(&self) -> Result<Rc<Admission>, ApiError> {
        Admission::acquire(&self.transports, self.capacity)
    }
    pub fn resolve(&self, request: &configuration::LoadRequest) -> Result<profiles::Profile, ApiError> {
        self.resolve_intent(request).map(|(profile, _)| profile)
    }
    fn resolve_intent(
        &self,
        request: &configuration::LoadRequest,
    ) -> Result<(profiles::Profile, profiles::catalog::SourceRequest), ApiError> {
        let mut profile =
            profiles::Profile::resolve(self.profiles_root.as_deref(), request, self.discovery.default_device())
                .map_err(|error| ApiError::invalid("configuration", format!("{error:#}")))?;
        let source = self.validated_source(&profile)?;
        profile.selection.cache_dir.clone_from(&source.cache_dir);
        profile
            .options
            .validate_capacity(self.capacity)
            .map_err(|error| ApiError::invalid("configuration", error.to_string()))?;
        Ok((profile, source))
    }
    fn validated_source(&self, profile: &profiles::Profile) -> Result<profiles::catalog::SourceRequest, ApiError> {
        self.models
            .borrow()
            .validate_load(&profile.options.served_id(), &profile.selection)
            .map_err(|error| ApiError::invalid("configuration", format!("{error:#}")))
    }
    pub fn cache_in_use(&self, id: &str, cache: &std::path::Path) -> Result<bool> {
        if let Some(service) = self.default.borrow().as_ref()
            && !matches!(service.phase.get(), ModelState::Retired | ModelState::Cancelled)
            && service.model == id
        {
            return Ok(true);
        }
        let storage = cache.parent().context("owned cache has no allocation directory")?;
        self.storage_in_use(storage)
    }
    pub fn storage_in_use(&self, storage: &Path) -> Result<bool> {
        if let Some(service) = self.default.borrow().as_ref()
            && !matches!(service.phase.get(), ModelState::Retired | ModelState::Cancelled)
            && profiles::models::paths_reference_storage(storage, service.source_paths.iter().map(PathBuf::as_path))?
        {
            return Ok(true);
        }
        for (_, lane) in self.lanes() {
            if lane.references_storage(storage)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub fn can_change(&self) -> Result<(), ApiError> {
        if self.closing.get()
            || self.removing.get()
            || self.preparing.get()
            || self.unloading.get()
            || !self.fifo.is_idle()
            || self.lanes().iter().any(|(_, lane)| lane.busy())
            || self.default.borrow().as_ref().is_some_and(|service| {
                matches!(service.phase.get(), ModelState::Loading | ModelState::Cancelling)
                    || service.accepted.get() != 0
            })
        {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_busy",
                "wait for loading, admitted requests and model cleanup to finish before changing the model",
            ));
        }
        Ok(())
    }
    fn load_profile(&self, request: &configuration::LoadRequest) -> Result<(profiles::Profile, Rc<Service>), ApiError> {
        self.can_change()?;
        // Pure profile/configuration rejection must preserve a healthy model.
        let (profile, source) =
            observability::trace_sync("inference.profile.resolve", || self.resolve_intent(request))?;
        self.check_load_source(&profile, &source)?;
        if let Some(directory) = profile.directory() {
            eprintln!(
                "Profile: {} (source: {}; request overrides: {:?}; environment placement: {})",
                directory.display(),
                profile.selection.model.identifier(),
                request.overrides,
                request.overrides.placement.is_none() && std::env::var_os("CLUMSY_PLACEMENT").is_some()
            );
        }
        let service = Service::new(self.shared.clone(), &profile.options, Some(&source), profile.snapshot());
        Ok((profile, service))
    }
    fn check_load_source(
        &self,
        profile: &profiles::Profile,
        source: &profiles::catalog::SourceRequest,
    ) -> Result<(), ApiError> {
        if source.cache_dir != profile.selection.cache_dir {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_source_changed",
                "model cache changed while preparing the source; retry the load request",
            ));
        }
        if self.downloads.blocks_load(source) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "download_busy",
                "wait for acquisition using this source or cache to finish before loading",
            ));
        }
        Ok(())
    }
    pub async fn load(&self, request: &configuration::LoadRequest, save: bool) -> Result<u64, ApiError> {
        let (profile, service) = self.load_profile(request)?;
        #[cfg(feature = "ggml")]
        let source = if profile.selection.model.is_split() {
            // Keep the selected worker live while opening the complete split set.
            // A dropped load future releases this management reservation.
            self.preparing.set(true);
            let preparing = Preparing(&self.preparing);
            let source = PretrainedSource::from_source(profile.selection.checkpoint(service.progress.clone()))
                .await
                .map_err(|error| ApiError::invalid("model", format!("{error:#}")))?;
            drop(preparing);
            Some(Box::new(source))
        } else {
            None
        };
        #[cfg(not(feature = "ggml"))]
        let source = None;
        self.commit_load(profile, service, source, save)
    }
    fn commit_load(
        &self,
        profile: profiles::Profile,
        service: Rc<Service>,
        source: Option<Box<PretrainedSource>>,
        save: bool,
    ) -> Result<u64, ApiError> {
        // Resolution may await I/O while the current worker admits new requests.
        if source.is_some() {
            self.can_change()?;
            self.check_load_source(&profile, &self.validated_source(&profile)?)?;
        }
        *service.lifecycle.borrow_mut() = Some(self.changes.clone());
        self.changes
            .try_send(Change::Load {
                service: service.clone(),
                profile: Box::new(profile),
                source,
                save,
            })
            .map_err(|_| ApiError::internal("model controller is unavailable"))?;
        // No await between the activity check and closing old admission.
        if let Some(old) = self.default.replace(Some(service.clone())) {
            old.set_phase(ModelState::Retired);
        } else {
            self.changed.notify_waiters();
        }
        Ok(service.instance_id)
    }
    pub fn preload(&self, request: &configuration::LoadRequest, save: bool) {
        let result = self
            .load_profile(request)
            .and_then(|(profile, service)| self.commit_load(profile, service, None, save));
        if let Err(error) = result {
            // Startup configuration errors are observable/retryable over HTTP,
            // while ordinary rejected API loads preserve the current attempt.
            let options = configuration::LoadOptions {
                default_id: configuration::default_model_id(&request.model, request.adapter.as_deref()),
                served_model_name: request.served_model_name.clone(),
                ..Default::default()
            };
            let service = Service::new(
                self.shared.clone(),
                &options,
                None,
                json!({"saved":null,"requested":null,"effective":null,"capabilities":null}),
            );
            service.fail(error.message.clone());
            *self.default.borrow_mut() = Some(service);
            eprintln!("Error loading model: {}", error.message);
        }
    }
    pub fn cancel_load(&self, id: &str) -> Result<(), ApiError> {
        // Close admission in the same turn as the identity check. The driver
        // might still be retiring the previous worker, before this one starts.
        let selected = self.default.borrow();
        let Some(service) = selected.as_ref().filter(|s| s.load_cancel_id().as_deref() == Some(id)) else {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "load_not_active",
                "this model load is no longer active",
            ));
        };
        service.set_phase(ModelState::Cancelling);
        Ok(())
    }
    pub fn unload(&self) -> Result<oneshot::Receiver<Value>, ApiError> {
        self.can_change()?;
        let (done, result) = oneshot::channel();
        self.changes
            .try_send(Change::Unload { done })
            .map_err(|_| ApiError::internal("model controller is unavailable"))?;
        self.unloading.set(true);
        if let Some(old) = self.default.borrow_mut().take() {
            old.set_phase(ModelState::Retired);
        } else {
            self.changed.notify_waiters();
        }
        Ok(result)
    }
    pub fn create_session(&self, settings: SessionSettings) -> Result<String, ApiError> {
        self.shared.create_session(settings)
    }
    pub async fn delete_session(&self, id: &str) -> Result<(), ApiError> {
        // Selection/removal belongs to the controller. With several loaded
        // instances this dispatch can fan out without changing eviction owners.
        let selected = self
            .pending_instance()
            .ok()
            .map(|service| {
                let permit = service.admit()?;
                Ok::<_, ApiError>((service, permit))
            })
            .transpose()?;
        let mut removed = self.sessions.borrow_mut().remove(id)?;
        if let Some((service, permit)) = selected {
            let deleted_id = id.to_owned();
            // Logical deletion is synchronous. Transfer the remaining numerical
            // cleanup before awaiting a bounded queue, so a disconnected caller
            // cannot leave a context behind or release its admission too early.
            let (reply, result) = oneshot::channel();
            clumsy_runtime::spawn(async move {
                let result = async {
                    permit.wait_turn().await?;
                    // A preceding image transaction may still be capturing this
                    // session. Clear numerical state only after that publication.
                    let context = if service.text_session.borrow().as_deref() == Some(deleted_id.as_str()) {
                        service.text_session.borrow_mut().take();
                        service.suspended.borrow_mut().take();
                        service.text_context.take()
                    } else {
                        None
                    };
                    if let Some(host) = service.host_cache.borrow().as_ref() {
                        host.clear_unused();
                    }
                    if service.phase.get() != ModelState::Ready {
                        return Ok(());
                    }
                    let contexts = removed
                        .contexts
                        .remove(&service.instance_id)
                        .into_iter()
                        .chain(context)
                        .collect();
                    service.release_contexts(contexts, permit.clone()).await?;
                    let paths = removed.histories.remove(&service.instance_id).unwrap_or_default();
                    service.evict_histories(paths, None, None, Vec::new(), permit).await?;
                    Ok::<_, ApiError>(())
                }
                .await;
                let _ = reply.send(result);
            })
            .detach();
            result.await.map_err(|_| ApiError::unavailable())??;
        }
        Ok(())
    }
    pub fn set_auto_compact(&self, id: &str, enabled: bool) -> Result<(), ApiError> {
        self.serving()?.set_auto_compact(id, enabled)
    }

    /// One driver owns every worker handle. Disconnecting a management caller
    /// cannot cancel a transition between retiring the old model and publishing
    /// the new attempt. The single slot is policy; retirement is per instance.
    pub async fn run(self: Rc<Self>, mut changes: mpsc::Receiver<Change>, stop: oneshot::Receiver<()>) {
        let mut stop = stop.fuse();
        let mut active: Option<OwnedInstance> = None;
        loop {
            futures_util::select_biased! {
                _ = stop => break,
                change = changes.recv().fuse() => {
                    let Some(change) = change else { break; };
                    match change {
                        Change::Load { service, profile, source, save } => {
                            if let Some(old) = active.take() { old.retire().await; }
                            let owner = service.clone();
                            let models = self.models.clone();
                            let worker = clumsy_runtime::spawn(async move {
                                // Watch the accepted attempt itself, not the management connection.
                                // Check cancellation before every poll, including the first.
                                let loaded = futures_util::select_biased! {
                                    _ = async {
                                        while owner.phase.get() == ModelState::Loading {
                                            owner.changed.notified().await;
                                        }
                                    }.fuse() => return Ok(()),
                                    result = load_text_model(&profile, source, save, &owner, models).fuse() => result,
                                };
                                let result = owner.serve(loaded, None).await;
                                if let Err(error) = &result {
                                    log::error!("model_failed instance_id={} error={error:#}", owner.instance_id);
                                    #[cfg(not(feature = "logforth"))]
                                    eprintln!("Error loading model: {error:#}");
                                }
                                result
                            });
                            active = Some(OwnedInstance { service, worker: Some(worker) });
                        },
                        Change::Unload { done } => {
                            if let Some(old) = active.take() { old.retire().await; }
                            self.unloading.set(false);
                            self.changed.notify_waiters();
                            let _ = done.send(self.status());
                        },
                        Change::Release(request) => {
                            let result = if request.cancel.is_cancelled() {
                                Err(ApiError::cancelled())
                            } else if let Some(instance) = active.as_mut().filter(|owner| owner.service.instance_id == request.instance_id) {
                                instance.release(&request.permit, request.tool.is_none()).await.map(|release| {
                                    if let Some(tool) = request.tool {
                                        instance.service.observe_release(&tool, release);
                                    }
                                })
                            } else {
                                Err(ApiError::unavailable())
                            };
                            // The driver owns the permit through destruction even
                            // when the response stopped waiting for its reply.
                            let _ = request.reply.send(result);
                        },
                        Change::Restore(request) => {
                            if let Some(instance) = active.as_mut().filter(|owner| owner.service.instance_id == request.instance_id) {
                                instance.restore(request).await;
                            } else {
                                let _ = request.reply.send(Err(ApiError::unavailable()));
                            }
                        },
                    }
                },
                result = async {
                    match active.as_mut().and_then(|instance| instance.worker.as_mut()) {
                        Some(worker) => worker.await,
                        None => std::future::pending().await,
                    }
                }.fuse() => {
                    let instance = active.as_mut().unwrap();
                    instance.worker.take(); // Never poll an already-completed handle again.
                    if instance.service.phase.get() == ModelState::Cancelling && result.is_ok() {
                        active.take().unwrap().retire().await;
                        continue;
                    }
                    match result {
                        Ok(Err(_)) => {}, // The worker already published its error.
                        Ok(Ok(())) => instance.service.fail("generation owner stopped"),
                        Err(error) => {
                            instance.service.ready.borrow_mut().take();
                            instance.service.drain_transfers().await;
                            instance.service.fail(format!("inference owner stopped: {error}"));
                        }
                    }
                },
            }
        }
        self.closing.set(true);
        self.embeddings.shutdown().await;
        self.audio.shutdown().await;
        self.speech.shutdown().await;
        self.images.shutdown().await;
        self.exports.shutdown().await;
        self.downloads.shutdown().await;
        if let Some(old) = active {
            old.retire().await;
        }
        self.changed.notify_waiters();
    }
}

struct OwnedInstance {
    service: Rc<Service>,
    worker: Option<clumsy_runtime::JoinHandle<Result<()>>>,
}
impl OwnedInstance {
    async fn restore(&mut self, request: residency::Transition) {
        let recipe = self.service.reload.borrow().clone();
        let Some(recipe) = recipe.filter(|_| {
            self.service.phase.get() == ModelState::Released && (request.tool.is_none() || self.worker.is_none())
        }) else {
            let _ = request.reply.send(Err(ApiError::unavailable()));
            return;
        };
        // A failed restore publishes Released before its final return. A queued
        // retry can win the driver's biased select before ordinary worker reaping.
        if let Some(worker) = self.worker.take() {
            let _ = worker.await;
        }
        self.service.set_phase(ModelState::Reloading);
        self.worker = Some(clumsy_runtime::spawn(residency::restore(
            self.service.clone(),
            recipe,
            request,
        )));
    }
    async fn release(&mut self, permit: &Rc<Admission>, fifo_suspend: bool) -> Result<residency::Release, ApiError> {
        let service = &self.service;
        if !permit.owns_turn()
            || (!fifo_suspend && !service.exclusive.get())
            || service.phase.get() != ModelState::Ready
        {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_busy",
                "worker release requires an exclusive idle segment boundary",
            ));
        }
        let ready = service.ready()?;
        let (reply, result) = oneshot::channel();
        ready
            .queue
            .send(Command::SaveContext {
                preserve: fifo_suspend && service.cache_mode != clumsy_transformer::decoder::CacheMode::Resident,
                reply,
            })
            .await
            .map_err(|_| ApiError::unavailable())?;
        *service.suspended.borrow_mut() = result.await.map_err(|_| ApiError::unavailable())??.map(Rc::new);
        service.set_phase(ModelState::Releasing);
        // Once SaveContext succeeds we must finish teardown, even if the
        // first synchronization or memory observation fails. Preserve that
        // original error until the driver no longer owns a pollable worker.
        let before = self.release_snapshot().await;
        service.ready.borrow_mut().take();
        service.sessions.borrow_mut().retire_instance(service.instance_id);
        service.pending_histories.borrow_mut().clear();
        service.text_context.set(None);
        let stopped = self.stop_worker().await;
        let service = &self.service;
        let release = before
            .and_then(|(device, mut release)| {
                stopped?;
                release.after = residency::Memory::read(&device)?;
                Ok(release)
            })
            .map_err(|error| {
                let message = format!("worker release failed: {error:#}");
                service.fail(message.clone());
                ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "model_release_failed", message)
            })?;
        service.set_phase(ModelState::Released);
        service.tuning.save().await;
        log::info!(
            "worker_released instance_id={} release={}",
            service.instance_id,
            json!(release)
        );
        Ok(release)
    }
    async fn release_snapshot(&self) -> Result<(Device, residency::Release)> {
        let service = &self.service;
        let device = service.device.borrow().clone().context("worker has no device")?;
        device.synchronize().await?;
        let status = service.status.borrow();
        let release = residency::Release {
            worker_generation: service.worker_generation.get(),
            resident_weight_bytes: status
                .weight_memory
                .as_ref()
                .context("ready worker has no placement snapshot")?
                .resident_weight_bytes
                .values()
                .sum(),
            cache_allocated_bytes: status
                .cache
                .as_ref()
                .context("ready worker has no cache snapshot")?
                .usage
                .allocated_bytes,
            before: residency::Memory::read(&device)?,
            after: None,
        };
        Ok((device, release))
    }
    // Cancellation drops the task future, not its outstanding transfers.
    // Finish stream-ordered frees before observing or releasing the device.
    async fn stop_worker(&mut self) -> Result<()> {
        if let Some(worker) = self.worker.take() {
            let _ = worker.cancel().await;
        }
        self.service.drain_transfers().await;
        let device = self.service.device.borrow().clone();
        if let Some(device) = device {
            device.synchronize().await?;
        }
        Ok(())
    }
    async fn retire(mut self) {
        let cancelling = self.service.phase.get() == ModelState::Cancelling;
        if !cancelling {
            self.service.set_phase(ModelState::Retired);
        }
        let cleanup = self.stop_worker().await;
        self.service.clear_worker();
        self.service.reload.borrow_mut().take();
        self.service.suspended.borrow_mut().take();
        self.service.host_cache.borrow_mut().take();
        self.service.text_context.set(None);
        self.service.text_session.borrow_mut().take();
        self.service.pending_histories.borrow_mut().clear();
        self.service
            .sessions
            .borrow_mut()
            .retire_instance(self.service.instance_id);
        self.service.tuning.save().await;
        if cancelling {
            match cleanup {
                Ok(()) => self.service.set_phase(ModelState::Cancelled),
                Err(error) => self.service.fail(format!("model load cleanup failed: {error:#}")),
            }
        } else if let Err(error) = cleanup {
            log::error!(
                "model_retirement_cleanup_failed instance_id={} error={error:#}",
                self.service.instance_id
            );
        }
    }
}
impl Drop for OwnedInstance {
    fn drop(&mut self) {
        // Unexpected driver cancellation/unwind must not detach a live model.
        // Normal retirement takes and awaits the handle above; this fallback
        // requests cancellation and leaves the runtime to drain the task.
        if let Some(worker) = &self.worker {
            self.service.set_phase(ModelState::Retired);
            worker.abort();
        }
    }
}

#[cfg(test)]
mod tests;
