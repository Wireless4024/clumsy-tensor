//! Persistent transport state and the current single-instance admission policy.
//! Each Service owns an independent model lifetime. Default selection lives here,
//! so a future registry/router can retain several instances without changing
//! generation, activity accounting or the retirement boundary.
use super::*;

struct Preparing<'a>(&'a Cell<bool>);
impl Drop for Preparing<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ModelState {
    Loading,
    Ready,
    Releasing,
    Released,
    Reloading,
    Error,
    Retired,
}

pub(super) enum Change {
    Suspend {
        instance_id: u64,
        reply: oneshot::Sender<Result<(), ApiError>>,
        cancel: Rc<engine::Cancellation>,
        permit: Rc<Admission>,
    },
    Resume {
        instance_id: u64,
        reply: oneshot::Sender<Result<(), ApiError>>,
        cancel: Rc<engine::Cancellation>,
        permit: Rc<Admission>,
    },
    Load {
        service: Rc<Service>,
        profile: Box<profiles::Profile>,
        source: Option<Box<PretrainedSource>>,
        save: bool,
    },
    Unload {
        done: oneshot::Sender<Value>,
    },
    Release {
        instance_id: u64,
        request_id: String,
        reply: oneshot::Sender<Result<(), ApiError>>,
        cancel: Rc<engine::Cancellation>,
        permit: Rc<Admission>,
        accounting: Rc<RefCell<tools::Accounting>>,
    },
    Restore {
        instance_id: u64,
        request_id: String,
        reply: oneshot::Sender<Result<(), ApiError>>,
        cancel: Rc<engine::Cancellation>,
        permit: Rc<Admission>,
        accounting: Rc<RefCell<tools::Accounting>>,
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
    pub downloads: catalog::Downloads,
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
        Ok((
            Rc::new(Self {
                shared,
                default: RefCell::new(None),
                preparing: Cell::new(false),
                unloading: Cell::new(false),
                closing: Cell::new(false),
                changes,
                downloads: catalog::Downloads::new(models.clone(), removing.clone()),
                exports,
                models,
                removing,
                audio: audio_transcription::Manager::default(),
                speech: audio_speech::Manager::default(),
            }),
            receiver,
        ))
    }

    pub fn state(&self) -> &'static str {
        if self.closing.get() {
            return "stopping";
        }
        if self.unloading.get() {
            return "unloading";
        }
        match self.default.borrow().as_ref().map(|service| service.phase.get()) {
            None | Some(ModelState::Retired) => "idle",
            Some(ModelState::Loading) => "loading",
            Some(ModelState::Ready) => "ready",
            Some(ModelState::Releasing) => "releasing",
            Some(ModelState::Released) => "released",
            Some(ModelState::Reloading) => "reloading",
            Some(ModelState::Error) => "error",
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
        let mut status = if let Some(service) = self.default.borrow().as_ref() {
            service.status()
        } else {
            let load = LoadProgress::default();
            load.stage(self.state());
            json!({"model":null,"instance_id":null,"ready":false,"load":load.snapshot(),
                "device":null,"device_memory":null,"max_seq_len":null,"compaction":null,"lanes":0,
                "runtime":RuntimeStatus::default(),"configuration":null})
        };
        status["state"] = self.state().into();
        status["accepted_requests"] = self.transports.get().into();
        status["instance_requests"] = self
            .default
            .borrow()
            .as_ref()
            .map_or(0, |service| service.accepted.get())
            .into();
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
        status["host_cache_bytes"] = self
            .default
            .borrow()
            .as_ref()
            .map_or(0, |service| service.host_cache_bytes())
            .into();
        status["disk_cache"] = self
            .default
            .borrow()
            .as_ref()
            .and_then(|service| service.disk_cache_status())
            .unwrap_or(Value::Null);
        status["host_cache"] = self
            .default
            .borrow()
            .as_ref()
            .map_or(Value::Null, |service| json!(service.host_cache_usage()));
        status
    }

    pub fn unavailable(&self) -> ApiError {
        let (code, message) = match self.state() {
            "idle" => (
                "model_not_loaded",
                "load a model through /api/models/load before requesting inference",
            ),
            "error" => (
                "model_failed",
                "model loading or generation failed; inspect /api/status and submit a new load request",
            ),
            "loading" => ("model_loading", "the selected model is loading; inspect /api/status"),
            "released" => (
                "model_released",
                "the worker is suspended; the next text request restores it on demand",
            ),
            "releasing" | "reloading" => (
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
            .filter(|service| {
                matches!(
                    service.phase.get(),
                    ModelState::Loading
                        | ModelState::Ready
                        | ModelState::Releasing
                        | ModelState::Released
                        | ModelState::Reloading
                )
            })
            .cloned()
            .ok_or_else(|| self.unavailable())
    }
    pub fn admit_transport(&self) -> Result<Rc<Admission>, ApiError> {
        Admission::acquire(&self.transports, self.capacity)
    }
    pub fn resolve(&self, request: &configuration::LoadRequest) -> Result<profiles::Profile, ApiError> {
        let mut profile =
            profiles::Profile::resolve(self.profiles_root.as_deref(), request, self.discovery.default_device())
                .map_err(|error| ApiError::invalid("configuration", format!("{error:#}")))?;
        let source = self.validated_source(&profile.options)?;
        profile.options.cache_dir = source.cache_dir;
        profile
            .options
            .validate_capacity(self.capacity)
            .map_err(|error| ApiError::invalid("configuration", error.to_string()))?;
        Ok(profile)
    }
    fn validated_source(
        &self,
        options: &configuration::LoadOptions,
    ) -> Result<profiles::catalog::SourceRequest, ApiError> {
        self.models
            .borrow()
            .validate_load(
                &options.served_id(),
                &profiles::catalog::SourceRequest {
                    model: options.model.clone(),
                    revision: Some(options.revision.clone()),
                    subfolder: Some(options.subfolder.clone()),
                    chat_assets: options.chat_assets.clone(),
                    cache_dir: options.cache_dir.clone(),
                    offline: options.offline,
                    adapter: options.adapter.clone(),
                    adapter_revision: options.adapter_revision.clone(),
                },
            )
            .map_err(|error| ApiError::invalid("configuration", format!("{error:#}")))
    }
    pub fn cache_in_use(&self, id: &str, cache: &std::path::Path) -> Result<bool> {
        if let Some(service) = self.default.borrow().as_ref()
            && service.phase.get() != ModelState::Retired
            && (service.model == id || service.cache_dir.as_deref() == Some(cache))
        {
            return Ok(true);
        }
        let storage = cache.parent().context("owned cache has no allocation directory")?;
        self.storage_in_use(storage)
    }
    pub fn storage_in_use(&self, storage: &Path) -> Result<bool> {
        if let Some(service) = self.default.borrow().as_ref()
            && service.phase.get() != ModelState::Retired
            && profiles::models::paths_reference_storage(
                storage,
                service
                    .source_paths
                    .iter()
                    .chain(service.cache_dir.iter())
                    .map(PathBuf::as_path),
            )?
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
            || self
                .default
                .borrow()
                .as_ref()
                .is_some_and(|service| service.phase.get() == ModelState::Loading || service.accepted.get() != 0)
        {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_busy",
                "wait for loading, admitted requests and model cleanup to finish before changing the model",
            ));
        }
        Ok(())
    }
    fn load_profile(&self, request: &configuration::LoadRequest) -> Result<profiles::Profile, ApiError> {
        self.can_change()?;
        // Pure profile/configuration rejection must preserve a healthy model.
        let profile = observability::trace_sync("inference.profile.resolve", || self.resolve(request))?;
        self.check_load_source(&profile.options)?;
        if let Some(directory) = &profile.directory {
            eprintln!(
                "Profile: {} (source: {}; request overrides: {:?}; environment placement: {})",
                directory.display(),
                profile.options.model,
                request.overrides,
                request.overrides.placement.is_none() && std::env::var_os("CLUMSY_PLACEMENT").is_some()
            );
        }
        Ok(profile)
    }
    fn check_load_source(&self, options: &configuration::LoadOptions) -> Result<(), ApiError> {
        let source = self.validated_source(options)?;
        if source.cache_dir != options.cache_dir {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_source_changed",
                "model cache changed while preparing the source; retry the load request",
            ));
        }
        if self.downloads.blocks_load(&source) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "download_busy",
                "wait for acquisition using this source or cache to finish before loading",
            ));
        }
        Ok(())
    }
    pub async fn load(&self, request: &configuration::LoadRequest, save: bool) -> Result<u64, ApiError> {
        let profile = self.load_profile(request)?;
        let service = Service::new(self.shared.clone(), &profile.options, profile.snapshot());
        let source = if configuration::split_source(&profile.options.model, &profile.options.subfolder).is_some() {
            // Keep the selected worker live while opening the complete split set.
            // A dropped load future releases this management reservation.
            self.preparing.set(true);
            let preparing = Preparing(&self.preparing);
            let source = resolve_source(&profile, &service)
                .await
                .map_err(|error| ApiError::invalid("model", format!("{error:#}")))?;
            drop(preparing);
            Some(Box::new(source))
        } else {
            None
        };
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
        self.can_change()?;
        self.check_load_source(&profile.options)?;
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
            old.phase.set(ModelState::Retired);
            old.ready.borrow_mut().take();
        }
        self.changed.notify_waiters();
        Ok(service.instance_id)
    }
    pub fn preload(&self, request: &configuration::LoadRequest, save: bool) {
        let result = self.load_profile(request).and_then(|profile| {
            let service = Service::new(self.shared.clone(), &profile.options, profile.snapshot());
            self.commit_load(profile, service, None, save)
        });
        if let Err(error) = result {
            // Startup configuration errors are observable/retryable over HTTP,
            // while ordinary rejected API loads preserve the current attempt.
            let options = configuration::LoadOptions {
                model: request.model.clone(),
                adapter: request.adapter.clone(),
                served_model_name: request.served_model_name.clone(),
                ..Default::default()
            };
            let service = Service::new(
                self.shared.clone(),
                &options,
                json!({"saved":null,"requested":null,"effective":null,"capabilities":null}),
            );
            service.fail(error.message.clone());
            *self.default.borrow_mut() = Some(service);
            eprintln!("Error loading model: {}", error.message);
        }
    }
    pub fn unload(&self) -> Result<oneshot::Receiver<Value>, ApiError> {
        self.can_change()?;
        let (done, result) = oneshot::channel();
        self.changes
            .try_send(Change::Unload { done })
            .map_err(|_| ApiError::internal("model controller is unavailable"))?;
        self.unloading.set(true);
        if let Some(old) = self.default.borrow_mut().take() {
            old.phase.set(ModelState::Retired);
            old.ready.borrow_mut().take();
        }
        self.changed.notify_waiters();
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
                                let result = load_and_generate(&profile, source, save, owner.clone(), models).await;
                                owner.ready.borrow_mut().take();
                                owner.drain_transfers().await;
                                if let Err(error) = &result {
                                    owner.fail(format!("{error:#}"));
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
                        Change::Release { instance_id, request_id, reply, cancel, permit, accounting } => {
                            let result = if cancel.is_cancelled() {
                                Err(ApiError::cancelled())
                            } else if let Some(instance) = active.as_mut().filter(|owner| owner.service.instance_id == instance_id) {
                                instance.release(&permit, false).await.map(|release| instance.service.observe_release(&request_id, &accounting, release))
                            } else {
                                Err(ApiError::unavailable())
                            };
                            // The driver owns the permit through destruction even
                            // when the response stopped waiting for its reply.
                            let _ = reply.send(result);
                            drop(permit);
                        },
                        Change::Suspend { instance_id, reply, cancel, permit } => {
                            let result = if cancel.is_cancelled() { Err(ApiError::cancelled()) }
                            else if let Some(instance) = active.as_mut().filter(|owner| owner.service.instance_id == instance_id) {
                                instance.release(&permit, true).await.map(|_| ())
                            } else { Err(ApiError::unavailable()) };
                            let _ = reply.send(result);
                            drop(permit);
                        },
                        Change::Resume { instance_id, reply, cancel, permit } => {
                            if let Some(instance) = active.as_mut().filter(|owner| owner.service.instance_id == instance_id) {
                                instance.resume(cancel, permit, reply).await;
                            } else { let _ = reply.send(Err(ApiError::unavailable())); }
                        },
                        Change::Restore { instance_id, request_id, reply, cancel, permit, accounting } => {
                            if let Some(instance) = active.as_mut().filter(|owner| owner.service.instance_id == instance_id
                                && owner.worker.is_none() && owner.service.phase.get() == ModelState::Released)
                                && let Some(recipe) = instance.service.reload.borrow().clone()
                            {
                                instance.service.phase.set(ModelState::Reloading);
                                instance.service.progress.stage("reloading_model");
                                self.changed.notify_waiters();
                                instance.worker = Some(clumsy_runtime::spawn(residency::restore(
                                    instance.service.clone(), request_id, recipe, cancel, permit, accounting, reply,
                                )));
                            } else {
                                let _ = reply.send(Err(ApiError::unavailable()));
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
                    instance.service.ready.borrow_mut().take();
                    instance.service.drain_transfers().await;
                    match result {
                        Ok(Err(_)) => {}, // The worker already published its error.
                        Ok(Ok(())) => instance.service.fail("generation owner stopped"),
                        Err(error) => instance.service.fail(format!("inference owner stopped: {error}")),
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

/// Preserve every local lookup path needed by a load. A resolved @alias can have
/// a different served name and no cache override, so identity alone is not a
/// storage-use test. Keep link paths for the storage owner's symlink checks.
pub(super) fn source_paths(options: &configuration::LoadOptions) -> Box<[PathBuf]> {
    let mut paths = Vec::new();
    let model = Path::new(&options.model);
    if model.is_absolute() {
        paths.push(model.to_path_buf());
        if !options.subfolder.is_empty() {
            paths.push(model.join(&options.subfolder));
        }
    }
    paths.extend(
        options
            .adapter
            .as_deref()
            .map(Path::new)
            .filter(|path| path.is_absolute())
            .map(Path::to_path_buf),
    );
    paths.extend(profiles::models::effective_cache_dir(
        &options.model,
        options.cache_dir.as_deref(),
    ));
    if let Some(adapter) = &options.adapter {
        paths.extend(profiles::models::effective_cache_dir(
            adapter,
            options.cache_dir.as_deref(),
        ));
    }
    for path in [
        &options.chat_assets,
        &options.cache_dir,
        &options.spec_draft_model,
        &options.disk_cache_dir,
    ]
    .into_iter()
    .flatten()
    {
        if path.is_absolute() {
            paths.push(path.clone());
        }
    }
    paths.into_boxed_slice()
}

struct OwnedInstance {
    service: Rc<Service>,
    worker: Option<clumsy_runtime::JoinHandle<Result<()>>>,
}
impl OwnedInstance {
    async fn resume(
        &mut self,
        cancel: Rc<engine::Cancellation>,
        permit: Rc<Admission>,
        reply: oneshot::Sender<Result<(), ApiError>>,
    ) {
        let recipe = self.service.reload.borrow().clone();
        let Some(recipe) = recipe.filter(|_| self.service.phase.get() == ModelState::Released) else {
            let _ = reply.send(Err(ApiError::unavailable()));
            return;
        };
        // A failed restore publishes Released before its final return. A queued
        // retry can win the driver's biased select before ordinary worker reaping.
        if let Some(worker) = self.worker.take() {
            let _ = worker.await;
        }
        self.service.phase.set(ModelState::Reloading);
        self.service.progress.stage("reloading_model");
        self.service.changed.notify_waiters();
        self.worker = Some(clumsy_runtime::spawn(residency::restore_fifo(
            self.service.clone(),
            recipe,
            cancel,
            permit,
            reply,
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
        service.phase.set(ModelState::Releasing);
        service.progress.stage("unloading_model");
        service.changed.notify_waiters();
        let result = async {
            let release = {
                let device = service.device.borrow().clone().context("worker has no device")?;
                device.synchronize().await?;
                let mut release = {
                    let status = service.status.borrow();
                    residency::Release {
                        worker_generation: service.worker_generation.get(),
                        resident_weight_bytes: status.weight_memory["resident_weight_bytes"]
                            .as_object()
                            .map_or(0, |weights| weights.values().filter_map(Value::as_u64).sum()),
                        cache_allocated_bytes: status.cache["allocated_bytes"].as_u64().unwrap_or(0),
                        before: residency::Memory::read(&device)?,
                        after: None,
                    }
                };
                service.ready.borrow_mut().take();
                service.sessions.borrow_mut().retire_instance(service.instance_id);
                service.pending_histories.borrow_mut().clear();
                service.text_context.set(None);
                if let Some(worker) = self.worker.take() {
                    let _ = worker.cancel().await;
                }
                service.drain_transfers().await;
                if let Some(store) = service.host_cache.borrow().as_ref() {
                    store.clear_unused_host();
                }
                // Complete stream-ordered frees before observing reusable allocator
                // backing. The temporary Device observer is dropped before the ack.
                device.synchronize().await?;
                release.after = residency::Memory::read(&device)?;
                service.mark_released();
                release
            };
            service.tuning.save().await;
            log::info!(
                "worker_released instance_id={} release={}",
                service.instance_id,
                json!(release)
            );
            Ok::<_, anyhow::Error>(release)
        }
        .await;
        result.map_err(|error| {
            service.fail(format!("worker release failed: {error:#}"));
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "model_release_failed",
                format!("worker release failed: {error:#}"),
            )
        })
    }
    async fn retire(mut self) {
        self.service.phase.set(ModelState::Retired);
        self.service.ready.borrow_mut().take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.cancel().await;
        }
        self.service.drain_transfers().await;
        let device = self.service.device.borrow().clone();
        if let Some(device) = device
            && let Err(error) = device.synchronize().await
        {
            log::error!(
                "model_retirement_cleanup_failed instance_id={} error={error:#}",
                self.service.instance_id
            );
        }
        // cancel().await is the task-future drop boundary, not an owned file-I/O
        // drain. Never overlap a new model with this worker's numerical owners.
        self.service.device.borrow_mut().take();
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
    }
}
impl Drop for OwnedInstance {
    fn drop(&mut self) {
        // Unexpected driver cancellation/unwind must not detach a live model.
        // Normal retirement takes and awaits the handle above; this fallback
        // requests cancellation and leaves the runtime to drain the task.
        if let Some(worker) = &self.worker {
            self.service.phase.set(ModelState::Retired);
            self.service.ready.borrow_mut().take();
            worker.abort();
        }
    }
}

#[cfg(test)]
mod tests;
