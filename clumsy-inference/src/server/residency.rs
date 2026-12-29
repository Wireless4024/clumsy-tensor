//! Device admission and temporary numerical worker replacement.
use super::*;
use lifecycle::Change;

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

pub(super) type TextWorker = (AutoGenerator, mpsc::Receiver<Command>);

/// Tool release replays the transcript instead of preserving a peer checkpoint.
/// Only a tool transition charges observations and reloads to an existing request.
pub(super) struct ToolObservation {
    pub request_id: Box<str>,
    pub accounting: Rc<RefCell<tools::Accounting>>,
}
impl From<&engine::Operation> for ToolObservation {
    fn from(operation: &engine::Operation) -> Self {
        Self {
            request_id: operation.meta.id.as_str().into(),
            accounting: operation.accounting.clone(),
        }
    }
}

pub(super) struct Transition {
    pub instance_id: u64,
    pub permit: Rc<Admission>,
    pub cancel: Rc<engine::Cancellation>,
    pub tool: Option<ToolObservation>,
    pub reply: oneshot::Sender<Result<(), ApiError>>,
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
    pub async fn load(&self, service: &Rc<Service>) -> Result<TextWorker> {
        self.load_for(service, None, None).await
    }
    pub(super) async fn load_for(
        &self,
        service: &Rc<Service>,
        permit: Option<&Rc<Admission>>,
        observation: Option<&ToolObservation>,
    ) -> Result<TextWorker> {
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
        observation: Option<&ToolObservation>,
        peer: Option<clumsy_transformer::pretrained::RetainedPeer>,
    ) -> Result<TextWorker> {
        if let (Some(permit), Some(tool)) = (permit, observation) {
            service.check_return_resources(permit, &tool.accounting)?;
        }
        // HTTP bodies can queue even during an initial load or replacement,
        // when the loader itself doesn't hold a request permit.
        let workspace = permit.map_or(0, |permit| permit.phase_workspace.get());
        let host = service.retained_host(resources::HostPhase::Request(workspace))?;
        let device = self.device.open().context("open serving device")?;
        *service.device.borrow_mut() = Some(device.clone());
        let _observation = LoadObservation {
            service,
            plan: &self.plan,
            request: observation,
        };
        let loaded = service
            .tuning
            .serving(self.plan.load_with_resources(device.clone(), host.total, peer))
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
                host.workspace,
            );
            inputs.component("text_request", [workspace])?;
            service.check_checkpoint_resources(&inputs)?;
            let context = generator.import_context(&checkpoint).await?;
            service.attach_host_cache(&generator)?;
            service.text_context.set(Some(context));
            // Keep the last valid checkpoint through all fallible load setup below.
        }
        let tool_stop = tools::tool_stop(&self.tokenizer);
        if let Some(stop) = tool_stop {
            generator.add_stop_tokens(&[stop])?;
        }
        let tools = tool_stop.is_some();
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
    request: Option<&'a ToolObservation>,
}
impl Drop for LoadObservation<'_> {
    fn drop(&mut self) {
        let Some(report) = self.plan.memory_admission() else {
            return;
        };
        let mut status = self.service.status.borrow_mut();
        status.memory_admission = Some(report.clone());
        if let Some(tool) = self.request {
            let mut accounting = tool.accounting.borrow_mut();
            accounting.memory_admissions.push(report);
            if let Some(metrics) = status
                .recent
                .iter_mut()
                .find(|metrics| metrics.request_id == tool.request_id.as_ref())
            {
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
        if !self.wait_for_residency(permit, cancel).await? {
            self.send_transition(Change::Restore, permit, cancel, None).await?;
        }
        Ok(())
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
        let waiting = CancelOnDrop::default();
        waiting
            .enter(Some(peer), self.enter_request(permit, &waiting.0, plain_text))
            .await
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
        self.send_transition(Change::Release, permit, cancel, None).await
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
        self.send_transition(Change::Release, permit, cancel, None).await?;
        Ok(None)
    }
    pub fn transition(
        &self,
        permit: Rc<Admission>,
        cancel: Rc<engine::Cancellation>,
        tool: Option<ToolObservation>,
    ) -> (Transition, oneshot::Receiver<Result<(), ApiError>>) {
        let (reply, result) = oneshot::channel();
        (
            Transition {
                instance_id: self.instance_id,
                permit,
                cancel,
                tool,
                reply,
            },
            result,
        )
    }
    async fn send_transition(
        &self,
        change: fn(Transition) -> Change,
        permit: &Rc<Admission>,
        cancel: &Rc<engine::Cancellation>,
        tool: Option<ToolObservation>,
    ) -> Result<(), ApiError> {
        let queue = self.lifecycle.borrow().clone().ok_or_else(ApiError::unavailable)?;
        let (request, result) = self.transition(permit.clone(), cancel.clone(), tool);
        queue.send(change(request)).await.map_err(|_| ApiError::unavailable())?;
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
        self.send_transition(
            Change::Release,
            &operation.permit,
            &operation.cancel,
            Some(operation.into()),
        )
        .await
    }
    pub async fn restore_after_tool(&self, operation: &engine::Operation) -> Result<(), ApiError> {
        self.tool_phase(operation, "reloading_model")?;
        self.send_transition(
            Change::Restore,
            &operation.permit,
            &operation.cancel,
            Some(operation.into()),
        )
        .await
    }
}

fn ensure_head(permit: &Admission) -> Result<(), ApiError> {
    if permit.owns_turn() {
        Ok(())
    } else {
        Err(ApiError::internal("model transition requires the FIFO head"))
    }
}
/// Dropping a transport future must not abandon the numerical worker.
#[derive(Default)]
pub(super) struct CancelOnDrop(pub Rc<engine::Cancellation>);
impl CancelOnDrop {
    pub async fn enter(
        &self,
        peer: Option<&LocalSocket>,
        entry: impl Future<Output = Result<(), ApiError>>,
    ) -> Result<(), ApiError> {
        let disconnected = async {
            match peer {
                Some(peer) => transport::peer_error(peer.peer_read().await),
                None => std::future::pending().await,
            }
        };
        futures_util::select_biased! {
            error = self.0.wait().fuse() => Err(error),
            error = disconnected.fuse() => Err(error),
            result = entry.fuse() => result,
        }
    }
}
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel(ApiError::cancelled());
    }
}

impl Transition {
    fn restore_error(&self, error: anyhow::Error) -> ApiError {
        if self.tool.is_none() {
            return ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_restore_failed",
                format!("restore suspended model: {error:#}"),
            );
        }
        if let Some(error) = error.downcast_ref::<ApiError>() {
            return error.clone();
        }
        let message = format!("restore original model: {error:#}");
        if resources::memory_pressure(&error) {
            ApiError::memory_failure(message)
        } else {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "model_restore_failed", message)
        }
    }
}

pub(super) async fn restore(service: Rc<Service>, recipe: Rc<Recipe>, request: Transition) -> Result<()> {
    let loaded = futures_util::select_biased! {
        error = request.cancel.wait().fuse() => Err(error),
        result = async {
            if request.tool.is_none() {
                ensure_head(&request.permit)?;
            }
            recipe.load_for(&service, Some(&request.permit), request.tool.as_ref()).await
                .map_err(|error| request.restore_error(error))
        }.fuse() => result,
    };
    match loaded {
        Ok(worker) => service.serve(Ok(worker), Some(request)).await,
        Err(mut error) => {
            if let Err(cleanup) = service.discard_load().await {
                error = if request.tool.is_some() {
                    ApiError::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "model_restore_failed",
                        format!("{}; resource cleanup failed: {cleanup:#}", error.message),
                    )
                } else {
                    ApiError::internal(format!("{}; cleanup failed: {cleanup:#}", error.message))
                };
            }
            // A peer keeps its detached checkpoint for a later FIFO retry. An
            // unsuccessful tool replay poisons this instance unless cancelled.
            if request.tool.is_none() || error.code == "request_cancelled" {
                service.mark_released();
            } else {
                service.fail(error.message.clone());
            }
            let _ = request.reply.send(Err(error.clone()));
            Err(error.into())
        }
    }
}

impl Service {
    pub(super) async fn serve(self: &Rc<Self>, loaded: Result<TextWorker>, restored: Option<Transition>) -> Result<()> {
        let result = match loaded {
            Ok((generator, receiver)) => {
                if let Some(request) = restored {
                    self.worker_generation.set(self.worker_generation.get() + 1);
                    if let Some(tool) = request.tool {
                        tool.accounting.borrow_mut().model_reloads += 1;
                        log::info!(
                            "worker_restored instance_id={} worker_generation={}",
                            self.instance_id,
                            self.worker_generation.get()
                        );
                    }
                    self.mark_ready();
                    let _ = request.reply.send(Ok(()));
                    drop(request.permit);
                } else {
                    self.mark_ready();
                    log::info!(
                        "server_ready model={} lanes={} context={} request_capacity={} startup_ms={}",
                        self.model,
                        self.lanes,
                        self.max_seq_len.get(),
                        self.capacity,
                        self.started.elapsed().as_millis()
                    );
                }
                engine::generate(generator, receiver, self.clone()).await
            }
            Err(error) => Err(error),
        };
        self.ready.borrow_mut().take();
        self.drain_transfers().await;
        if let Err(error) = &result {
            self.fail(format!("{error:#}"));
        }
        result
    }
}
