//! Device admission and temporary numerical worker replacement.
use super::*;

#[cfg(all(test, any(feature = "audio-io", feature = "image-io")))]
pub(super) mod loading_test;

/// Retention changes numerical lifetime, independently of FIFO scheduling.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Retention {
    #[default]
    Auto,
    Release,
}

fn memory_pressure(error: &anyhow::Error) -> bool {
    error.is::<clumsy_nn::resource::Denied>()
        || clumsy_tensor::memory::is_memory_pressure(error)
        || error
            .downcast_ref::<ApiError>()
            .is_some_and(|e| e.code == "memory_admission_failed")
}

/// A numerical value stays bound to its execution owner and persistent backing.
/// Request workspaces and outputs belong to their active operation instead.
pub(super) struct Resident<T> {
    pub value: T,
    pub device: Device,
    pub resources: clumsy_nn::resource::Bundle,
}
impl<T> Resident<T> {
    pub async fn retire(self) -> Result<(), ApiError> {
        let Self {
            value,
            device,
            resources: _,
        } = self;
        let before = device.synchronize().await.map_err(ApiError::internal);
        drop(value);
        let after = device.synchronize().await.map_err(ApiError::internal);
        before.and(after)
    }
}

/// Direct audio phases own the FIFO even on a server without selected text.
#[cfg(feature = "audio-io")]
pub(super) async fn prepare_media(
    shared: &Shared,
    text: Option<&Rc<Service>>,
    permit: &Rc<Admission>,
    cancel: &Rc<engine::Cancellation>,
) -> Result<(), ApiError> {
    ensure_head(permit)?;
    shared.embeddings.evict(Some(permit.clone()), "media").await?;
    if cancel.is_cancelled() {
        return Err(ApiError::cancelled());
    }
    if let Some(text) = text {
        text.prepare_for_peer(permit, cancel, Retention::Release).await?;
    }
    Ok(())
}

/// The inner work is cancellable; the enclosing runtime drains accepted file
/// reads and retained staging before its caller releases numerical admission.
pub(crate) async fn run_request_work<T>(
    runtime: &mut clumsy_runtime::Runtime,
    cancelled: impl std::future::Future<Output = ApiError>,
    work: impl std::future::Future<Output = Result<T, ApiError>>,
) -> Result<T, ApiError> {
    runtime
        .nested(async move {
            let work = work.fuse();
            futures_util::pin_mut!(work);
            futures_util::select_biased! {
                error = cancelled.fuse() => Err(error),
                result = work => result,
            }
        })
        .await
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Policy {
    #[default]
    Resident,
    ReleaseReplay,
}

/// Metadata and opened source handles for one immutable model generation. The
/// plan retains no tensor, placement, decoder, device or pinned weight cache.
/// A Service may separately own a detached text checkpoint in its selected
/// backing tier, bound to this recipe.
pub(super) struct Recipe {
    pub plan: clumsy_transformer::ModelLoadPlan,
    pub disk_cache: Option<clumsy_transformer::decoder::DiskCacheConfig>,
    pub device: DeviceSelector,
    pub tokenizer: Rc<ChatTokenizer>,
    pub sampling: Sampling,
    pub vocab_size: usize,
    pub model_max_seq_len: usize,
    pub prefill_chunk_size: std::num::NonZeroUsize,
    pub generation_limits: clumsy_transformer::decoder::GenerationLimits,
}
impl Recipe {
    pub async fn load(&self, service: &Rc<Service>) -> Result<(AutoGenerator, mpsc::Receiver<Command>)> {
        self.load_for(service, None, None).await
    }
    pub(super) async fn load_for(
        &self,
        service: &Rc<Service>,
        permit: Option<&Rc<Admission>>,
        observation: Option<(&str, &RefCell<tools::Accounting>)>,
    ) -> Result<(AutoGenerator, mpsc::Receiver<Command>)> {
        anyhow::ensure!(
            self.plan.memory_policy() == service.resources.policy,
            "captured memory policy differs from serving policy"
        );
        if service.embeddings.resident_device().is_some() && !self.plan.supports_retained_peer()? {
            service.embeddings.evict(permit.cloned(), "text_placement").await?;
        }
        service
            .load_text(permit, |peer| self.load_attempt(service, permit, observation, peer))
            .await
    }
    async fn load_attempt(
        &self,
        service: &Rc<Service>,
        permit: Option<&Rc<Admission>>,
        observation: Option<(&str, &RefCell<tools::Accounting>)>,
        peer: Option<clumsy_transformer::pretrained::RetainedPeer>,
    ) -> Result<(AutoGenerator, mpsc::Receiver<Command>)> {
        if let (Some(permit), Some((_, accounting))) = (permit, observation) {
            service.check_return_resources(permit, accounting)?;
        }
        // HTTP bodies can queue even during an initial load or replacement,
        // when the loader itself doesn't hold a request permit.
        let workspace_bytes = transport::retained_ingress_bytes(service.capacity)?
            .checked_add(permit.map_or(0, |permit| permit.phase_workspace.get()))
            .context("text request workspace overflow")?;
        let host_bytes = service
            .artifacts
            .borrow()
            .managed_bytes()
            .checked_add(workspace_bytes)
            .and_then(|bytes| bytes.checked_add(service.output_budget.managed_bytes()))
            .context("retained host extent overflow")?;
        #[cfg(any(feature = "image-io", test))]
        let host_bytes = host_bytes
            .checked_add(service.media_budget.managed_bytes())
            .context("retained source media extent overflow")?;
        let device = self.device.open().context("open serving device")?;
        *service.device.borrow_mut() = Some(device.clone());
        let _observation = LoadObservation {
            service,
            plan: &self.plan,
            request: observation,
        };
        let loaded = service
            .tuning
            .serving(self.plan.load_with_resources(device.clone(), host_bytes, peer))
            .await;
        let mut model = loaded?;
        *service.resources.bundle.borrow_mut() = self.plan.resource_bundle();
        service
            .tuning
            .attach(
                &mut model,
                self.prefill_chunk_size,
                self.generation_limits.max_batch_tokens,
            )
            .await?;
        let mut generator = model.into_generator(self.prefill_chunk_size)?;
        if let Some(config) = &self.disk_cache {
            let retained = service
                .host_cache
                .borrow()
                .clone()
                .filter(|store| store.is_disk())
                .or_else(|| {
                    service
                        .suspended
                        .borrow()
                        .as_ref()
                        .map(|checkpoint| checkpoint.backing_store())
                });
            let store = match retained {
                Some(store) => store,
                None => clumsy_transformer::decoder::BackingStore::disk(config.clone()).await?,
            };
            generator.set_backing_store(store)?;
        }
        service.attach_host_cache(&generator)?;
        generator.set_limits(clumsy_transformer::decoder::GenerationLimits {
            max_queued_requests: service.capacity,
            ..self.generation_limits
        })?;
        let checkpoint = service.suspended.borrow().clone();
        if let Some(checkpoint) = checkpoint {
            let mut inputs = generator.import_resources(&checkpoint)?;
            let workspace = inputs.reserve(
                "text_request",
                clumsy_nn::resource::Arena::Host { pinned: false },
                workspace_bytes,
            );
            inputs.component("text_request", [workspace])?;
            service.check_checkpoint_resources(&inputs)?;
            let context = generator.import_context(&checkpoint).await?;
            service.attach_host_cache(&generator)?;
            service.text_context.set(Some(context));
            // Keep the last valid checkpoint through all fallible load setup below.
        }
        let tools = self.tokenizer.supports_qwen3_tools();
        if tools {
            generator.add_stop_tokens(&[self.tokenizer.token_id("<|im_end|>").expect("checked tool turn token")])?;
        }
        let images = generator.image_input();
        if let Some(images) = &images {
            images.validate_tokenizer(&self.tokenizer)?;
        }
        // The first transition policy has one lane and one execution owner.
        // Split placement, streaming and visual owners need coordinated release.
        let resident = generator.placement().is_resident_on(&device)?;
        service
            .can_release
            .set(tools && service.lanes == 1 && images.is_none() && resident);
        let (queue, receiver) = mpsc::channel(service.capacity + 1);
        *service.ready.borrow_mut() = Some(Ready {
            resident_gpu: (resident && self.device != DeviceSelector::Cpu).then_some(self.device),
            tools,
            images,
            sampling: self.sampling,
            tokenizer: self.tokenizer.clone(),
            queue,
            vocab_size: self.vocab_size,
            model_max_seq_len: self.model_max_seq_len,
        });
        service.configure_compaction()?;
        engine::snapshot(service, &generator);
        service.suspended.borrow_mut().take();
        Ok((generator, receiver))
    }
}

// The loader publishes preflight before awaiting payloads. Its future can be
// dropped during that await, so reconcile observations through cleanup ownership.
struct LoadObservation<'a> {
    service: &'a Service,
    plan: &'a clumsy_transformer::ModelLoadPlan,
    request: Option<(&'a str, &'a RefCell<tools::Accounting>)>,
}
impl Drop for LoadObservation<'_> {
    fn drop(&mut self) {
        let Some(report) = self.plan.memory_admission() else {
            return;
        };
        let mut status = self.service.status.borrow_mut();
        status.memory_admission = Some(report.clone());
        if let Some((id, accounting)) = self.request {
            let mut accounting = accounting.borrow_mut();
            accounting.memory_admissions.push(report);
            if let Some(metrics) = status.recent.iter_mut().find(|metrics| metrics.request_id == id) {
                metrics.memory_admissions.clone_from(&accounting.memory_admissions);
            }
        }
        self.service.changed.notify_waiters();
    }
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Memory {
    free_bytes: u64,
    total_bytes: u64,
    pool_reserved_bytes: Option<u64>,
    pool_used_bytes: Option<u64>,
    reusable_pool_bytes: u64,
}
impl Memory {
    pub fn read(device: &Device) -> Result<Option<Self>> {
        Ok(device.allocation_memory()?.map(|memory| Self {
            free_bytes: memory.device.free_bytes,
            total_bytes: memory.device.total_bytes,
            pool_reserved_bytes: memory.pool.map(|pool| pool.reserved_bytes),
            pool_used_bytes: memory.pool.map(|pool| pool.used_bytes),
            reusable_pool_bytes: memory.pool.map_or(0, |pool| pool.reusable_bytes()),
        }))
    }
}
#[derive(Clone, Debug, Serialize)]
pub(super) struct Release {
    pub worker_generation: u64,
    pub resident_weight_bytes: u64,
    pub cache_allocated_bytes: u64,
    pub before: Option<Memory>,
    pub after: Option<Memory>,
}

impl Service {
    /// Loading and restoring share the same single idle eviction candidate.
    pub(super) async fn load_text<T>(
        &self,
        permit: Option<&Rc<Admission>>,
        attempt: impl AsyncFn(Option<clumsy_transformer::pretrained::RetainedPeer>) -> Result<T>,
    ) -> Result<T> {
        let Some(peer) = self.embeddings.retained_peer() else {
            return attempt(None).await;
        };
        let result = attempt(Some(peer)).await;
        if !result
            .as_ref()
            .is_err_and(|error| self.embeddings.should_evict(error, self.resources.policy))
        {
            return result;
        }
        // No speculative release credit: drop the failed attempt, drain its
        // transfers and finish peer retirement before a single fresh load.
        drop(result);
        self.discard_load().await?;
        self.embeddings.evict(permit.cloned(), "text_load").await?;
        attempt(None).await
    }
    async fn discard_load(&self) -> Result<()> {
        self.ready.borrow_mut().take();
        self.text_context.set(None);
        self.drain_transfers().await;
        // Keep the owner reachable by cancellation cleanup across the await.
        let device = self.device.borrow().clone();
        if let Some(device) = device {
            device.synchronize().await?;
        }
        self.device.borrow_mut().take();
        Ok(())
    }
    /// Complete, live text backing for a peer request. Multi-device placement
    /// without retained owner handles uses the ordinary suspension path.
    fn resident_resources(&self) -> Option<(clumsy_nn::resource::Bundle, Vec<Device>)> {
        let bundle = self.resources.bundle.borrow().clone()?;
        let device = self.device.borrow().clone()?;
        use clumsy_nn::resource::Arena;
        if bundle.backings.iter().any(|backing| match backing.arena {
            Arena::Host { .. }
            | Arena::Device {
                device: DeviceSelector::Cpu,
                ..
            } => false,
            Arena::Device { device: selector, .. } => {
                device.memory_domain() != clumsy_tensor::memory::MemoryDomain::Native(selector)
            }
            Arena::Provider { owner, domain } => {
                device.provider_owner() != Some(clumsy_tensor::memory::ProviderOwner { id: owner, domain })
            }
        }) {
            return None;
        }
        let mut devices = vec![device];
        if !matches!(devices[0], Device::Cpu) {
            devices.push(Device::Cpu);
        }
        Some((bundle, devices))
    }
    /// Acquire the logical transaction before loading or touching numerical state.
    /// Internal tool segments already own this admission and never re-enqueue.
    pub async fn enter(&self, permit: &Rc<Admission>, cancel: &Rc<engine::Cancellation>) -> Result<(), ApiError> {
        permit.wait_turn().await?;
        loop {
            let changed = self.changed.notified();
            if cancel.is_cancelled() {
                return Err(ApiError::cancelled());
            }
            match self.phase.get() {
                ModelState::Ready => return Ok(()),
                ModelState::Released => {
                    let queue = self.lifecycle.borrow().clone().ok_or_else(ApiError::unavailable)?;
                    let (reply, result) = oneshot::channel();
                    queue
                        .send(lifecycle::Change::Resume {
                            instance_id: self.instance_id,
                            reply,
                            cancel: cancel.clone(),
                            permit: permit.clone(),
                        })
                        .await
                        .map_err(|_| ApiError::unavailable())?;
                    return result.await.map_err(|_| ApiError::unavailable())?;
                }
                ModelState::Loading | ModelState::Releasing | ModelState::Reloading => changed.await,
                _ => return Err(ApiError::unavailable()),
            }
        }
    }
    fn resident_gpu(&self) -> Option<DeviceSelector> {
        if self.phase.get() != ModelState::Ready {
            return None;
        }
        self.ready.borrow().as_ref()?.resident_gpu
    }
    pub(super) async fn enter_request(
        &self,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
        plain_text: bool,
    ) -> Result<(), ApiError> {
        if plain_text {
            let ticket = permit.ticket()?;
            ticket.wait_for_placement().await;
            if let Some(gpu) = self.resident_gpu() {
                ticket.narrow(gpu);
            }
        }
        self.enter(permit, cancel).await
    }
    pub async fn enter_http(
        &self,
        permit: &Rc<Admission>,
        peer: &LocalSocket,
        plain_text: bool,
    ) -> Result<(), ApiError> {
        let cancel = Rc::new(engine::Cancellation::default());
        let _owner = CancelOnDrop(cancel.clone());
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => Err(transport::peer_error(read)),
            result = self.enter_request(permit, &cancel, plain_text).fuse() => result,
        }
    }
    /// A pending replacement has no usable plan yet. Wait for its actual
    /// residency before choosing between sharing and suspension.
    async fn wait_for_residency(
        &self,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
    ) -> Result<bool, ApiError> {
        ensure_head(permit)?;
        loop {
            let changed = self.changed.notified();
            if cancel.is_cancelled() {
                return Err(ApiError::cancelled());
            }
            match self.phase.get() {
                ModelState::Released => return Ok(false),
                ModelState::Ready => return Ok(true),
                ModelState::Loading | ModelState::Releasing | ModelState::Reloading => changed.await,
                _ => return Err(ApiError::unavailable()),
            }
        }
    }
    #[cfg(feature = "image-io")]
    pub(super) async fn prepare_for_image(
        &self,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
        image: DeviceSelector,
    ) -> Result<(), ApiError> {
        if !self.wait_for_residency(permit, cancel).await? {
            return Ok(());
        }
        if image != DeviceSelector::Cpu && self.resident_gpu().is_some_and(|gpu| gpu != image) {
            return Ok(());
        }
        self.suspend_for_peer(permit, cancel).await
    }
    pub(super) async fn prepare_for_peer(
        &self,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
        retention: Retention,
    ) -> Result<Option<(clumsy_nn::resource::Bundle, Vec<Device>)>, ApiError> {
        if !self.wait_for_residency(permit, cancel).await? {
            return Ok(None);
        }
        if retention == Retention::Auto
            && let Some(resources) = self.resident_resources()
        {
            return Ok(Some(resources));
        }
        self.suspend_for_peer(permit, cancel).await?;
        Ok(None)
    }
    async fn suspend_for_peer(
        &self,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
    ) -> Result<(), ApiError> {
        let queue = self.lifecycle.borrow().clone().ok_or_else(ApiError::unavailable)?;
        let (reply, result) = oneshot::channel();
        queue
            .send(lifecycle::Change::Suspend {
                instance_id: self.instance_id,
                reply,
                cancel: cancel.clone(),
                permit: permit.clone(),
            })
            .await
            .map_err(|_| ApiError::unavailable())?;
        result.await.map_err(|_| ApiError::unavailable())?
    }
    pub fn clear_numerical_status(&self) {
        let mut status = self.status.borrow_mut();
        status.active_lanes = 0;
        status.queued_requests = 0;
        status.cache = Value::Null;
        status.weight_memory = Value::Null;
    }
    pub fn mark_ready(&self) {
        self.phase.set(ModelState::Ready);
        self.progress.stage("ready");
        self.changed.notify_waiters();
    }
    pub fn mark_released(&self) {
        self.ready.borrow_mut().take();
        self.device.borrow_mut().take();
        self.clear_numerical_status();
        self.phase.set(ModelState::Released);
        self.progress.stage("released");
        self.changed.notify_waiters();
    }
    pub fn claim_residency(&self, policy: Policy, permit: &Rc<Admission>) -> Result<(), ApiError> {
        if policy == Policy::Resident {
            return Ok(());
        }
        if !self.can_release.get() || self.lifecycle.borrow().is_none() {
            return Err(ApiError::invalid(
                "tool_residency",
                "release_replay requires a single-lane text model with resident weights on one execution owner",
            ));
        }
        if self.exclusive.get() || !permit.owns_turn() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_busy",
                "release_replay requires exclusive access; wait for other admitted requests to finish",
            ));
        }
        self.exclusive.set(true);
        *permit.exclusive.borrow_mut() = Some(self.exclusive.clone());
        Ok(())
    }
    pub fn tool_phase(&self, operation: &engine::Operation, phase: &str) -> Result<(), ApiError> {
        operation.emit(Event::Phase(phase.into()))?;
        let mut metrics = operation.accounting.borrow().metrics(operation);
        metrics.phase = phase.into();
        self.record(metrics);
        self.changed.notify_waiters();
        Ok(())
    }
    pub fn observe_release(&self, request_id: &str, accounting: &RefCell<tools::Accounting>, release: Release) {
        let mut accounting = accounting.borrow_mut();
        accounting.releases.push(release);
        // Cleanup may finish after cancellation has published terminal metrics.
        // Reconcile only the late observation, preserving their phase and error.
        if let Some(metrics) = self
            .status
            .borrow_mut()
            .recent
            .iter_mut()
            .find(|metrics| metrics.request_id == request_id)
        {
            metrics.releases.clone_from(&accounting.releases);
        }
        self.changed.notify_waiters();
    }
    pub async fn release_for_tool(&self, operation: &engine::Operation) -> Result<(), ApiError> {
        self.tool_phase(operation, "unloading_model")?;
        let queue = self.lifecycle.borrow().clone().ok_or_else(ApiError::unavailable)?;
        let (reply, result) = oneshot::channel();
        queue
            .send(lifecycle::Change::Release {
                instance_id: self.instance_id,
                request_id: operation.meta.id.clone(),
                reply,
                cancel: operation.cancel.clone(),
                permit: operation.permit.clone(),
                accounting: operation.accounting.clone(),
            })
            .await
            .map_err(|_| ApiError::unavailable())?;
        result.await.map_err(|_| ApiError::unavailable())??;
        Ok(())
    }
    pub async fn restore_after_tool(&self, operation: &engine::Operation) -> Result<(), ApiError> {
        self.tool_phase(operation, "reloading_model")?;
        let queue = self.lifecycle.borrow().clone().ok_or_else(ApiError::unavailable)?;
        let (reply, result) = oneshot::channel();
        queue
            .send(lifecycle::Change::Restore {
                instance_id: self.instance_id,
                request_id: operation.meta.id.clone(),
                reply,
                cancel: operation.cancel.clone(),
                permit: operation.permit.clone(),
                accounting: operation.accounting.clone(),
            })
            .await
            .map_err(|_| ApiError::unavailable())?;
        result.await.map_err(|_| ApiError::unavailable())??;
        Ok(())
    }
}

fn ensure_head(permit: &Admission) -> Result<(), ApiError> {
    if permit.owns_turn() {
        Ok(())
    } else {
        Err(ApiError::internal("model transition requires the FIFO head"))
    }
}
/// Cancelling the HTTP future must not abandon the numerical worker.
pub(super) struct CancelOnDrop(pub Rc<engine::Cancellation>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel(ApiError::cancelled());
    }
}

/// On-demand reload for the FIFO head. Failure keeps the host checkpoint and
/// Released state so a later request can retry; no previous model is eagerly restored.
pub(super) async fn restore_fifo(
    service: Rc<Service>,
    recipe: Rc<Recipe>,
    cancel: Rc<engine::Cancellation>,
    permit: Rc<Admission>,
    reply: oneshot::Sender<Result<(), ApiError>>,
) -> Result<()> {
    let loaded = futures_util::select_biased! {
        error = cancel.wait().fuse() => Err(error),
        result = async {
            ensure_head(&permit)?;
            recipe.load_for(&service, Some(&permit), None).await.map_err(|error| ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE, "model_restore_failed", format!("restore suspended model: {error:#}")))
        }.fuse() => result,
    };
    let (generator, receiver) = match loaded {
        Ok(value) => value,
        Err(mut error) => {
            if let Err(cleanup) = service.discard_load().await {
                error = ApiError::internal(format!("{}; cleanup failed: {cleanup:#}", error.message));
            }
            service.mark_released();
            let _ = reply.send(Err(error.clone()));
            drop(permit);
            return Err(error.into());
        }
    };
    service.worker_generation.set(service.worker_generation.get() + 1);
    service.mark_ready();
    let _ = reply.send(Ok(()));
    drop(permit);
    let result = engine::generate(generator, receiver, service.clone()).await;
    service.ready.borrow_mut().take();
    service.drain_transfers().await;
    if let Err(error) = &result {
        service.fail(format!("{error:#}"));
    }
    result
}

pub(super) async fn restore(
    service: Rc<Service>,
    request_id: String,
    recipe: Rc<Recipe>,
    cancel: Rc<engine::Cancellation>,
    permit: Rc<Admission>,
    accounting: Rc<RefCell<tools::Accounting>>,
    reply: oneshot::Sender<Result<(), ApiError>>,
) -> Result<()> {
    let loaded = futures_util::select_biased! {
        error = cancel.wait().fuse() => Err(error),
        result = async {
            recipe.load_for(&service, Some(&permit), Some((&request_id, &accounting))).await
                .map_err(|error| {
                    if let Some(error) = error.downcast_ref::<ApiError>() {
                        return error.clone();
                    }
                    let (status, code) = if memory_pressure(&error) {
                        (StatusCode::SERVICE_UNAVAILABLE, "memory_admission_failed")
                    } else {
                        (StatusCode::INTERNAL_SERVER_ERROR, "model_restore_failed")
                    };
                    ApiError::new(status, code, format!("restore original model: {error:#}"))
                })
        }.fuse() => result,
    };
    let (generator, receiver) = match loaded {
        Ok(loaded) => loaded,
        Err(mut error) => {
            if let Err(cleanup) = service.discard_load().await {
                error = ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "model_restore_failed",
                    format!("{}; resource cleanup failed: {cleanup:#}", error.message),
                );
            }
            if error.code == "request_cancelled" {
                service.mark_released();
            } else {
                service.fail(error.message.clone());
            }
            let _ = reply.send(Err(error.clone()));
            drop(permit);
            return Err(error.into());
        }
    };
    service.worker_generation.set(service.worker_generation.get() + 1);
    accounting.borrow_mut().model_reloads += 1;
    service.mark_ready();
    log::info!(
        "worker_restored instance_id={} worker_generation={}",
        service.instance_id,
        service.worker_generation.get()
    );
    let _ = reply.send(Ok(()));
    drop(permit);
    let result = engine::generate(generator, receiver, service.clone()).await;
    service.ready.borrow_mut().take();
    service.drain_transfers().await;
    if let Err(error) = &result {
        service.fail(format!("{error:#}"));
    }
    result
}
