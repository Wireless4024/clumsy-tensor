//! Independent embedding requests on the shared FIFO, with captured checkpoint
//! metadata and optionally retained numerical state. Saved profiles retain source
//! intent; restarting a server requires explicit configuration again.
use super::residency::CancelOnDrop;
use super::*;
use clumsy_nn::resource::{
    Denied,
    MemoryPolicy,
};
use clumsy_transformer::qwen::qwen3_embedding::{
    Embedder,
    LoadOptions,
    Model,
    WeightSource,
};
use std::path::Path;

const EMBEDDING_BODY_LIMIT: usize = 8 * 1024 * 1024;
const MAX_BATCH: usize = 2048;
// Wire backing, decoded strings, parser escape scratch and bounded metadata.
pub(super) const INGRESS_BYTES: usize = 4 * EMBEDDING_BODY_LIMIT + MAX_BATCH * std::mem::size_of::<String>() + 4096;
const PROFILE_FORMAT: &str = "clumsy.embedding.v1";

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    source: String,
    revision: String,
    weights: Option<WeightSource>,
    /// Local PEFT directory, captured when configuring this profile.
    adapter: Option<PathBuf>,
    model: String,
    device: String,
    cache_dir: Option<PathBuf>,
    offline: bool,
    max_batch: usize,
    max_input_tokens: Option<usize>,
    weight_budget: u64,
    workspace_bytes: u64,
    phase_memory: MemoryPolicy,
    #[serde(default)]
    retention: residency::Retention,
}
impl Default for Settings {
    fn default() -> Self {
        serde_json::from_str(include_str!("presets/qwen3-embedding-0.6b-q8.json")).expect("built-in embedding preset")
    }
}
impl Settings {
    fn validate(&self) -> Result<DeviceSelector, ApiError> {
        if self.source.trim().is_empty()
            || self.source.len() > 4096
            || self.revision.is_empty()
            || self.revision.len() > 256
        {
            return Err(ApiError::invalid(
                "source",
                "provide a checkpoint directory or Hub ID and revision",
            ));
        }
        if self.model.trim().is_empty() || self.model.len() > 128 {
            return Err(ApiError::invalid("model", "embedding alias must contain 1–128 bytes"));
        }
        if !(1..=MAX_BATCH).contains(&self.max_batch)
            || self.max_input_tokens == Some(0)
            || self.weight_budget == 0
            || self.workspace_bytes > isize::MAX as u64
        {
            return Err(ApiError::invalid(
                "configuration",
                "positive memory/token limits and max_batch in 1–2048 are required",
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
            return Err(ApiError::invalid("device", "selected backend is not compiled"));
        }
        Ok(selector)
    }
    fn paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let source = Path::new(&self.source);
        if source.is_absolute() || source.exists() {
            paths.push(source.to_owned());
        }
        if let Some(WeightSource::Local(path)) = &self.weights {
            paths.push(path.clone());
        }
        if let Some(directory) = &self.adapter {
            paths.push(directory.clone());
            paths.push(directory.join(clumsy_nn::peft::CONFIG));
            paths.push(directory.join(clumsy_nn::peft::WEIGHTS));
        }
        if let Some(WeightSource::Hub { repository, .. }) = &self.weights
            && let Some(cache) = profiles::models::effective_cache_dir(repository, self.cache_dir.as_deref())
        {
            paths.push(cache);
        }
        if let Some(cache) = profiles::models::effective_cache_dir(&self.source, self.cache_dir.as_deref()) {
            paths.push(cache);
        }
        paths
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    #[serde(default = "default_profile")]
    profile: String,
    #[serde(default)]
    overrides: serde_json::Map<String, Value>,
}
fn default_profile() -> String {
    "qwen3-embedding".into()
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    format: String,
    settings: Settings,
}
fn resolve(root: Option<&Path>, request: Configuration) -> Result<(String, Option<PathBuf>, Settings)> {
    let id = request.profile;
    ensure!(
        id.len() <= 80
            && id.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
            && id.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
        "invalid embedding profile ID"
    );
    let directory = root.map(|root| root.join("embeddings").join(&id));
    let saved = directory
        .as_ref()
        .map(|p| profiles::read_optional(&p.join("embedding.json")))
        .transpose()?
        .flatten();
    let settings = if let Some(saved) = saved {
        let saved: Saved = serde_json::from_str(&saved)?;
        ensure!(saved.format == PROFILE_FORMAT, "unsupported embedding profile format");
        saved.settings
    } else {
        Settings::default()
    };
    let mut settings = serde_json::to_value(settings)?;
    settings.as_object_mut().unwrap().extend(request.overrides);
    let settings: Settings = serde_json::from_value(settings)?;
    if let Some(directory) = &directory {
        for path in settings.paths() {
            profiles::ensure_separate_profile(directory, &path)?;
        }
    }
    Ok((id, directory, settings))
}
struct Configured {
    settings: Settings,
    selector: DeviceSelector,
    embedder: Embedder,
}
struct Loaded {
    configuration: Rc<Configured>,
    numerical: residency::Resident<Model>,
}
#[derive(Default)]
struct State {
    busy: Cell<bool>,
    cancel: RefCell<Option<Rc<engine::Cancellation>>>,
    job: RefCell<Option<Value>>,
    progress: RefCell<LoadProgress>,
    changed: Notify,
    resident: RefCell<Option<Loaded>>,
    in_use: Cell<bool>,
    retiring: Cell<bool>,
    loads: Cell<u64>,
    hits: Cell<u64>,
    evictions: Cell<u64>,
    last_eviction: RefCell<Option<String>>,
}
struct Operation(Rc<State>);
impl Drop for Operation {
    fn drop(&mut self) {
        self.0.cancel.borrow_mut().take();
        self.0.busy.set(false);
        self.0.changed.notify_waiters();
    }
}
#[derive(Default)]
pub(crate) struct Manager {
    configured: RefCell<Option<Rc<Configured>>>,
    state: Rc<State>,
    worker: RefCell<Option<clumsy_runtime::JoinHandle<()>>>,
    retirement: RefCell<Option<clumsy_runtime::JoinHandle<()>>>,
    // Keep the real resident owner pending at the device-cleanup boundary.
    #[cfg(test)]
    retirement_gate: RefCell<Option<oneshot::Receiver<()>>>,
    closing: Cell<bool>,
}
impl Drop for Manager {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.get_mut() {
            worker.abort();
        }
        if let Some(worker) = self.retirement.get_mut() {
            worker.abort();
        }
    }
}
impl Manager {
    pub fn busy(&self) -> bool {
        self.state.busy.get() || self.state.retiring.get()
    }
    pub fn model(&self) -> Option<String> {
        self.configured.borrow().as_ref().map(|c| c.settings.model.clone())
    }
    pub fn capabilities(&self) -> Value {
        self.configured.borrow().as_ref().map_or(Value::Null, |c| {
            json!({"chat":false,"embeddings":true,
            "dimensions":c.embedder.config().embedding.hidden_size,"minimum_dimensions":32,
            "model_max_tokens":c.embedder.config().backbone.max_position_embeddings,"max_batch":c.settings.max_batch,
            "max_input_tokens":c.settings.max_input_tokens.unwrap_or(c.embedder.config().backbone.max_position_embeddings),
            "encoding_formats":["float"]})
        })
    }
    pub fn status(&self) -> Value {
        json!({"enabled":true,"busy":self.busy(),"configuration":self.configured.borrow().as_ref().map(|c| &c.settings),
            "capabilities":self.capabilities(),"job":*self.state.job.borrow(),"load":self.state.progress.borrow().snapshot(),
            "residency":{"resident":self.state.resident.borrow().is_some() || self.state.in_use.get(),
                "retiring":self.state.retiring.get(),"loads":self.state.loads.get(),"hits":self.state.hits.get(),
                "evictions":self.state.evictions.get(),"last_eviction":*self.state.last_eviction.borrow()}})
    }
    pub(super) fn retained_peer(&self) -> Option<clumsy_transformer::pretrained::RetainedPeer> {
        self.state
            .resident
            .borrow()
            .as_ref()
            .map(|entry| clumsy_transformer::pretrained::RetainedPeer {
                resources: entry.numerical.resources.clone(),
                device: entry.numerical.device.clone(),
                policy: entry.configuration.settings.phase_memory,
            })
    }
    pub(super) fn should_evict(&self, error: &anyhow::Error, remaining: MemoryPolicy) -> bool {
        if let Some(api) = error.downcast_ref::<ApiError>() {
            return api.retry_after_eviction;
        }
        self.state
            .resident
            .borrow()
            .as_ref()
            .is_some_and(|entry| entry.numerical.resources.can_relieve(error, remaining))
    }
    pub(super) fn resident_device(&self) -> Option<Device> {
        self.state
            .resident
            .borrow()
            .as_ref()
            .map(|entry| entry.numerical.device.clone())
    }
    /// Retirement keeps its own FIFO reference until device cleanup completes,
    /// even if the requesting transport or text operation disconnects.
    pub(super) async fn evict(&self, permit: Option<Rc<Admission>>, reason: &str) -> Result<(), ApiError> {
        let entry = self.state.resident.borrow_mut().take();
        let Some(entry) = entry else {
            loop {
                let changed = self.state.changed.notified();
                if !self.state.retiring.get() {
                    return Ok(());
                }
                changed.await;
            }
        };
        self.state.retiring.set(true);
        let state = self.state.clone();
        let reason = reason.to_owned();
        let (done, result) = oneshot::channel();
        #[cfg(test)]
        let gate = self.retirement_gate.borrow_mut().take();
        let worker = clumsy_runtime::spawn(async move {
            #[cfg(test)]
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            let result = entry.numerical.retire().await;
            state.evictions.set(state.evictions.get() + 1);
            *state.last_eviction.borrow_mut() = Some(reason);
            state.retiring.set(false);
            state.changed.notify_waiters();
            drop(permit);
            let _ = done.send(result);
        });
        self.retirement.borrow_mut().replace(worker);
        result
            .await
            .map_err(|_| ApiError::internal("embedding retirement stopped"))?
    }
    pub fn references_storage(&self, storage: &Path) -> Result<bool> {
        self.configured.borrow().as_ref().map_or(Ok(false), |c| {
            profiles::models::paths_reference_storage(storage, c.settings.paths().iter().map(PathBuf::as_path))
        })
    }
    fn begin(&self, controller: &Controller) -> Result<Operation, ApiError> {
        if self.closing.get() || controller.removing.get() || matches!(controller.state(), "stopping" | "unloading") {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "model_transition",
                "wait for model cleanup",
            ));
        }
        if self.state.busy.replace(true) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "embedding_busy",
                "wait for embedding cleanup",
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
        let retirement = self.retirement.borrow_mut().take();
        if let Some(retirement) = retirement {
            let _ = retirement.await;
        }
        loop {
            let changed = self.state.changed.notified();
            if !self.busy() {
                break;
            }
            changed.await;
        }
        if let Err(error) = self.evict(None, "shutdown").await {
            log::error!("embedding shutdown: {}", error.message);
        }
        self.configured.borrow_mut().take();
    }
}
pub(super) fn presets() -> Response<ResponseBody> {
    json_response(
        StatusCode::OK,
        json!({"presets":[{"id":"qwen3-embedding-0.6b-q8", "settings":Settings::default(),
        "description":"Official Q8_0 weights with the original Qwen3 embedding tokenizer and config"}]}),
    )
}
pub(super) async fn configure(
    request: Request<Incoming>,
    controller: &Controller,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    let permit = controller.admit_transport()?;
    let request: Configuration =
        serde_json::from_slice(&body(request).await?).map_err(|e| ApiError::invalid("body", e.to_string()))?;
    controller.can_change()?;
    let (profile, directory, settings) = resolve(controller.profiles_root.as_deref(), request)
        .map_err(|e| ApiError::invalid("profile", format!("{e:#}")))?;
    let selector = settings.validate()?;
    permit.enqueue(controller)?;
    permit.wait_turn().await?;
    let operation = controller.embeddings.begin(controller)?;
    let progress = LoadProgress::default();
    *operation.0.progress.borrow_mut() = progress.clone();
    *operation.0.job.borrow_mut() = None;
    let cancellation = Rc::new(engine::Cancellation::default());
    *operation.0.cancel.borrow_mut() = Some(cancellation.clone());
    let _owner = CancelOnDrop(cancellation.clone());
    let mut runtime = clumsy_runtime::Runtime::new().map_err(ApiError::internal)?;
    let embedder = {
        let opening = residency::run_request_work(&mut runtime, cancellation.wait(), async {
            let embedder = Embedder::resolve(
                &settings.source,
                settings.weights.as_ref(),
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
            if let Some(directory) = &settings.adapter {
                let file = clumsy_nn::peft::AdapterFile::open_peft_files(
                    directory.join(clumsy_nn::peft::CONFIG),
                    directory.join(clumsy_nn::peft::WEIGHTS),
                )
                .await
                .map_err(|e| ApiError::invalid("adapter", format!("{e:#}")))?;
                embedder
                    .with_adapter(file)
                    .map_err(|e| ApiError::invalid("adapter", format!("{e:#}")))
            } else {
                Ok(embedder)
            }
        })
        .fuse();
        futures_util::pin_mut!(opening);
        // The socket belongs to the server runtime. Keep its readiness monitor
        // outside the nested file runtime, and drain that runtime on disconnect.
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => {
                let error = transport::peer_error(read);
                cancellation.cancel(error.clone());
                let _ = opening.await;
                return Err(error);
            },
            result = opening => result?,
        }
    };
    if settings
        .max_input_tokens
        .is_some_and(|limit| limit > embedder.config().backbone.max_position_embeddings)
    {
        return Err(ApiError::invalid(
            "max_input_tokens",
            "request limit exceeds model context",
        ));
    }
    {
        let retirement = controller
            .embeddings
            .evict(Some(permit.clone()), "configuration")
            .fuse();
        futures_util::pin_mut!(retirement);
        futures_util::select_biased! {
            read = peer.peer_read().fuse() => {
                let _ = retirement.await;
                return Err(transport::peer_error(read));
            },
            result = retirement => result?,
        }
    }
    if let Some(directory) = &directory {
        std::fs::create_dir_all(directory).map_err(ApiError::internal)?;
        let saved = Saved {
            format: PROFILE_FORMAT.into(),
            settings: settings.clone(),
        };
        profiles::write_atomic(
            &directory.join("embedding.json"),
            &(serde_json::to_string_pretty(&saved).map_err(ApiError::internal)? + "\n"),
        )
        .map_err(ApiError::internal)?;
    }
    *controller.embeddings.configured.borrow_mut() = Some(Rc::new(Configured {
        settings,
        selector,
        embedder,
    }));
    drop(operation);
    let mut status = controller.embeddings.status();
    status["profile"] = profile.into();
    status["profile_directory"] = json!(directory);
    Ok(json_response(StatusCode::OK, status))
}
pub(super) async fn clear(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    controller.can_change()?;
    let permit = controller.admit_transport()?;
    permit.enqueue(controller)?;
    permit.wait_turn().await?;
    let operation = controller.embeddings.begin(controller)?;
    controller.embeddings.evict(Some(permit.clone()), "clear").await?;
    controller.embeddings.configured.borrow_mut().take();
    drop(operation);
    Ok(json_response(StatusCode::OK, controller.embeddings.status()))
}
pub(super) async fn cancel(
    request: Request<Incoming>,
    controller: &Controller,
    id: &str,
) -> Result<Response<ResponseBody>, ApiError> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Empty {}
    let _: Empty =
        serde_json::from_slice(&body(request).await?).map_err(|e| ApiError::invalid("body", e.to_string()))?;
    let state = &controller.embeddings.state;
    let mut job = state.job.borrow_mut();
    let job = job
        .as_mut()
        .filter(|job| job["id"].as_str() == Some(id))
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::NOT_FOUND,
                "embedding_not_found",
                "embedding request not found",
            )
        })?;
    if state.busy.get()
        && let Some(cancel) = state.cancel.borrow().as_ref()
    {
        job["state"] = "cancelling".into();
        cancel.cancel(ApiError::cancelled());
    }
    Ok(json_response(StatusCode::OK, job.clone()))
}

enum Input {
    One(String),
    Batch(Vec<String>),
}
impl<'de> Deserialize<'de> for Input {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Input;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string or at most 2048 strings")
            }
            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Input, E> {
                Ok(Input::One(value.to_owned()))
            }
            fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Input, E> {
                Ok(Input::One(value))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut sequence: A) -> Result<Input, A::Error> {
                let mut inputs = Vec::new();
                while let Some(input) = sequence.next_element::<String>()? {
                    if inputs.len() == MAX_BATCH {
                        return Err(serde::de::Error::custom("embedding batch exceeds 2048 inputs"));
                    }
                    inputs.push(input);
                }
                Ok(Input::Batch(inputs))
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingRequest {
    model: String,
    input: Input,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    user: Option<String>,
}
impl EmbeddingRequest {
    fn validate(self, config: &Configured) -> Result<(Vec<Vec<clumsy_nn::U24>>, usize), ApiError> {
        if self.model != config.settings.model {
            return Err(ApiError::invalid(
                "model",
                "model does not match configured embedding alias",
            ));
        }
        if self.encoding_format.as_deref().is_some_and(|format| format != "float") {
            return Err(ApiError::invalid(
                "encoding_format",
                "supported encoding_format is float",
            ));
        }
        if self.user.as_ref().is_some_and(|user| user.len() > 1024) {
            return Err(ApiError::invalid("user", "user metadata exceeds 1024 bytes"));
        }
        let dimensions = config
            .embedder
            .config()
            .dimensions(self.dimensions)
            .map_err(|e| ApiError::invalid("dimensions", e.to_string()))?;
        let inputs = match self.input {
            Input::One(input) => vec![input],
            Input::Batch(inputs) => inputs,
        };
        if inputs.is_empty() || inputs.len() > config.settings.max_batch {
            return Err(ApiError::invalid(
                "input",
                "input batch exceeds configured max_batch or is empty",
            ));
        }
        let mut tokens = Vec::with_capacity(inputs.len());
        for input in inputs {
            let input = config
                .embedder
                .tokenize(&input)
                .map_err(|e| ApiError::invalid("input", e.to_string()))?;
            if config
                .settings
                .max_input_tokens
                .is_some_and(|limit| input.len() > limit)
            {
                return Err(ApiError::invalid("input", "input exceeds configured token budget"));
            }
            tokens.push(input);
        }
        Ok((tokens, dimensions))
    }
}
fn phase(state: &State, phase: &str) {
    if let Some(job) = state.job.borrow_mut().as_mut() {
        job["phase"] = phase.into();
    }
}
fn execution_error(
    error: anyhow::Error,
    state: &State,
    peer: Option<&clumsy_nn::resource::Bundle>,
    remaining: MemoryPolicy,
) -> ApiError {
    if let Some(denied) = error.downcast_ref::<Denied>()
        && let Some(job) = state.job.borrow_mut().as_mut()
    {
        job["memory_admission"] = json!(denied.report);
    }
    if error.is::<Denied>() || clumsy_tensor::memory::is_memory_pressure(&error) {
        ApiError::memory_admission(error, peer, remaining)
    } else {
        ApiError::internal(format!("{error:#}"))
    }
}

struct BatchRequest<'a> {
    inputs: &'a [Vec<clumsy_nn::U24>],
    dimensions: usize,
    retained: u64,
}
struct InUse<'a>(&'a Cell<bool>);
impl Drop for InUse<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}
async fn execute(
    state: &Rc<State>,
    config: &Rc<Configured>,
    text: Option<&Rc<Service>>,
    permit: &Rc<Admission>,
    cancel: &Rc<engine::Cancellation>,
    batch: BatchRequest<'_>,
) -> Result<Vec<Vec<f32>>, ApiError> {
    let mut peer = if let Some(text) = text {
        phase(state, "checking_text");
        futures_util::select_biased! {
            error = cancel.wait().fuse() => return Err(error),
            result = text.prepare_for_peer(permit, cancel, config.settings.retention).fuse() => result?,
        }
    } else {
        None
    };
    let mut runtime = clumsy_runtime::Runtime::new().map_err(ApiError::internal)?;
    let mut loaded = state.resident.borrow_mut().take();
    if loaded
        .as_ref()
        .is_some_and(|entry| !Rc::ptr_eq(&entry.configuration, config))
    {
        loaded.take().unwrap().numerical.retire().await?;
    }
    let mut device = match &loaded {
        Some(entry) => {
            state.hits.set(state.hits.get() + 1);
            entry.numerical.device.clone()
        }
        None => config.selector.open_with_env_images().map_err(ApiError::internal)?,
    };
    state.in_use.set(loaded.is_some());
    let _in_use = InUse(&state.in_use);
    let mut result;
    loop {
        let retained = batch
            .retained
            .checked_add(if peer.is_some() {
                0
            } else {
                text.map_or(0, |text| text.host_cache_bytes())
            })
            .ok_or_else(|| ApiError::invalid("configuration", "retained checkpoint extent overflow"))?;
        let (retained_resources, retained_devices) = peer.clone().unwrap_or_default();
        let phase_memory = if peer.is_some() {
            config.settings.phase_memory.combined(text.unwrap().resources.policy)
        } else {
            config.settings.phase_memory
        };
        let options = LoadOptions {
            weight_budget: config.settings.weight_budget,
            phase_memory,
            retained_host_bytes: retained,
            retained_resources,
            retained_devices,
            workspace_bytes: config.settings.workspace_bytes,
            progress: Some(state.progress.borrow().clone()),
            ..Default::default()
        };
        phase(state, "embedding");
        let failure = |error| execution_error(error, state, peer.as_ref().map(|p| &p.0), config.settings.phase_memory);
        result = residency::run_request_work(&mut runtime, cancel.wait(), async {
            if loaded.is_none() {
                let model = config
                    .embedder
                    .load_for_batch(batch.inputs, Some(batch.dimensions), device.clone(), options.clone())
                    .await
                    .map_err(failure)?;
                let resources = model.resident_resources().map_err(ApiError::internal)?;
                state.loads.set(state.loads.get() + 1);
                state.in_use.set(true);
                loaded = Some(Loaded {
                    configuration: config.clone(),
                    numerical: residency::Resident {
                        value: model,
                        device: device.clone(),
                        resources,
                    },
                });
            }
            loaded
                .as_ref()
                .unwrap()
                .numerical
                .value
                .embed(batch.inputs, Some(batch.dimensions), options)
                .await
                .map_err(failure)
        })
        .await;
        phase(state, "draining");
        if let Err(error) = device.synchronize().await {
            result = Err(ApiError::internal(error));
            break;
        }
        if peer.is_some() && result.as_ref().is_err_and(|error| error.retry_after_eviction) {
            if let Some(job) = state.job.borrow_mut().as_mut() {
                job["residency_fallback"] = "suspend_text".into();
            }
            // Release the attempted peer owner before checkpoint capture. Its
            // host staging must not become unaccounted backing during teardown.
            if let Some(entry) = loaded.take() {
                if let Err(error) = entry.numerical.retire().await {
                    result = Err(error);
                    break;
                }
                state.evictions.set(state.evictions.get() + 1);
                *state.last_eviction.borrow_mut() = Some("embedding_pressure".into());
            }
            state.in_use.set(false);
            drop(std::mem::replace(&mut device, Device::Cpu));
            peer = None;
            phase(state, "suspending_text");
            let suspended = futures_util::select_biased! {
                error = cancel.wait().fuse() => Err(error),
                result = text.unwrap().prepare_for_peer(permit, cancel, residency::Retention::Release).fuse() => result,
            };
            if let Err(error) = suspended {
                result = Err(error);
                break;
            }
            match config.selector.open_with_env_images() {
                Ok(opened) => device = opened,
                Err(error) => {
                    result = Err(ApiError::internal(error));
                    break;
                }
            }
            continue;
        }
        break;
    }
    let reusable = !cancel.is_cancelled()
        && (result.is_ok()
            || result
                .as_ref()
                .is_err_and(|error| error.code == "memory_admission_failed"));
    if let Some(entry) = loaded {
        if reusable && config.settings.retention == residency::Retention::Auto {
            *state.resident.borrow_mut() = Some(entry);
        } else {
            let cleanup = entry.numerical.retire().await;
            state.evictions.set(state.evictions.get() + 1);
            *state.last_eviction.borrow_mut() = Some(if reusable { "release" } else { "request_failed" }.into());
            if let Err(error) = cleanup {
                result = Err(error);
            }
        }
    }
    result
}
fn response_bytes(batch: usize, dimensions: usize) -> Result<u64, ApiError> {
    dimensions
        .checked_mul(32)
        .and_then(|n| n.checked_add(128))
        .and_then(|n| n.checked_mul(batch))
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| n <= isize::MAX as usize)
        .map(|n| n as u64)
        .ok_or_else(|| ApiError::invalid("input", "embedding response extent overflow"))
}
#[derive(Serialize)]
struct EmbeddingResponse<'a> {
    object: &'static str,
    model: &'a str,
    data: EmbeddingData<'a>,
    usage: Usage,
}
#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}
struct EmbeddingData<'a>(&'a [Vec<f32>]);
impl Serialize for EmbeddingData<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        #[derive(Serialize)]
        struct Item<'a> {
            object: &'static str,
            index: usize,
            embedding: &'a [f32],
        }
        let mut data = serializer.serialize_seq(Some(self.0.len()))?;
        for (index, embedding) in self.0.iter().enumerate() {
            data.serialize_element(&Item {
                object: "embedding",
                index,
                embedding,
            })?;
        }
        data.end()
    }
}
pub(super) async fn create(
    request: Request<Incoming>,
    controller: &Controller,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    let permit = controller.admit_transport()?;
    permit.enqueue(controller)?;
    let text = controller.pending_instance().ok();
    let request: EmbeddingRequest = serde_json::from_slice(&body_limit(request, EMBEDDING_BODY_LIMIT).await?)
        .map_err(|e| ApiError::invalid("body", e.to_string()))?;
    let config = controller.embeddings.configured.borrow().clone().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "embeddings_not_configured",
            "configure /api/embeddings/configuration first",
        )
    })?;
    futures_util::select_biased! {
        read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
        ready = permit.wait_turn().fuse() => ready?,
    }
    // Queued requests retain their bounded wire text, not an expanded token
    // batch. Validate before suspending the current text instance.
    let (inputs, dimensions) = request.validate(&config)?;
    let prompt_tokens = inputs.iter().map(Vec::len).sum::<usize>();
    let wire_bytes = response_bytes(inputs.len(), dimensions)?;
    let output_lease = controller.output_budget.reserve_embedding(
        wire_bytes,
        response_bytes(
            config.settings.max_batch,
            config.embedder.config().embedding.hidden_size,
        )?,
    )?;
    let retained = transport::retained_ingress_bytes(controller.capacity)?
        .checked_add(controller.artifacts.borrow().managed_bytes())
        .and_then(|bytes| bytes.checked_add(controller.output_budget.managed_bytes()))
        .ok_or_else(|| ApiError::invalid("configuration", "retained embedding transport extent overflow"))?;
    #[cfg(any(feature = "image-io", test))]
    let retained = retained
        .checked_add(controller.media_budget.managed_bytes())
        .ok_or_else(|| ApiError::invalid("configuration", "retained media extent overflow"))?;
    let operation = controller.embeddings.begin(controller)?;
    let state = operation.0.clone();
    let id = controller.id("embedding");
    let response_id = id.clone();
    let model = config.settings.model.clone();
    if state.resident.borrow().is_none() {
        *state.progress.borrow_mut() = LoadProgress::default();
    }
    let cancellation = Rc::new(engine::Cancellation::default());
    *state.cancel.borrow_mut() = Some(cancellation.clone());
    *state.job.borrow_mut() = Some(
        json!({"id":id,"state":"running","phase":"opening","inputs":inputs.len(),"prompt_tokens":prompt_tokens,"error":null}),
    );
    let owner = CancelOnDrop(cancellation.clone());
    let (done, result) = oneshot::channel();
    let worker = clumsy_runtime::spawn(async move {
        let started = Instant::now();
        let result = execute(
            &state,
            &config,
            text.as_ref(),
            &permit,
            &cancellation,
            BatchRequest {
                inputs: &inputs,
                dimensions,
                retained,
            },
        )
        .await;
        let result = result.and_then(|vectors| {
            if cancellation.is_cancelled() {
                return Err(ApiError::cancelled());
            }
            let mut bytes = Vec::with_capacity(wire_bytes as usize);
            serde_json::to_writer(
                &mut bytes,
                &EmbeddingResponse {
                    object: "list",
                    model: &model,
                    data: EmbeddingData(&vectors),
                    usage: Usage {
                        prompt_tokens,
                        total_tokens: prompt_tokens,
                    },
                },
            )
            .map_err(ApiError::internal)?;
            output_lease.into_bytes(bytes)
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
        }
        drop(operation);
        drop(permit);
        let _ = done.send(result);
    });
    controller.embeddings.worker.borrow_mut().replace(worker);
    let output = futures_util::select_biased! {
        result = result.fuse() => result.map_err(|_| ApiError::internal("embedding worker stopped"))??,
        read = peer.peer_read().fuse() => return Err(transport::peer_error(read)),
    };
    drop(owner);
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .header(hyper::header::CACHE_CONTROL, "no-store")
        .body(ResponseBody::full(output))
        .map_err(ApiError::internal)?;
    response
        .headers_mut()
        .insert("x-request-id", response_id.parse().map_err(ApiError::internal)?);
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    async fn text_recipe(service: &Service, fixture: &str) -> Result<Rc<residency::Recipe>> {
        let tokenizer = service.ready()?.tokenizer;
        let text_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../clumsy-transformer/tests/fixtures/generated")
            .join(fixture);
        let source = PretrainedSource::resolve(
            text_path.to_str().context("text fixture path")?,
            PretrainedOptions {
                local_files_only: true,
                ..Default::default()
            },
        )
        .await?;
        let recipe = Rc::new(residency::Recipe {
            disk_cache: None,
            vocab_size: source.config().vocab_size(),
            model_max_seq_len: source.config().max_seq_len(),
            plan: source
                .model_load_plan(ModelLoadOptions {
                    lanes: Some(DecoderConfig {
                        max_seq_len: 64,
                        ..Default::default()
                    }),
                    phase_memory: service.resources.policy,
                    ..Default::default()
                })
                .await?,
            device: DeviceSelector::Cpu,
            tokenizer,
            sampling: Sampling::default(),
            prefill_chunk_size: std::num::NonZeroUsize::new(16).unwrap(),
            generation_limits: Default::default(),
        });
        Ok(recipe)
    }

    async fn retain_embedding(service: &Service, phase_memory: MemoryPolicy) -> Result<()> {
        let directory =
            std::env::var("CLUMSY_EMBEDDING_MODEL").context("set CLUMSY_EMBEDDING_MODEL to the tiny fixture")?;
        let settings = Settings {
            source: directory.clone(),
            weights: None,
            device: "cpu".into(),
            offline: true,
            phase_memory,
            ..Default::default()
        };
        let embedder = Embedder::resolve(
            &directory,
            None,
            PretrainedOptions {
                local_files_only: true,
                ..Default::default()
            },
        )
        .await?;
        let configuration = Rc::new(Configured {
            settings,
            selector: DeviceSelector::Cpu,
            embedder,
        });
        let model = Model::load(&directory, None, Device::Cpu).await?;
        let resources = model.resident_resources()?;
        *service.embeddings.state.resident.borrow_mut() = Some(Loaded {
            configuration,
            numerical: residency::Resident {
                value: model,
                device: Device::Cpu,
                resources,
            },
        });
        Ok(())
    }

    #[clumsy_compute_macros::test]
    #[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
    async fn text_switch_embedding_waits_for_a_compatible_replacement() -> Result<()> {
        let (service, _receiver) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        let recipe = text_recipe(&service, "smollm3").await?;
        retain_embedding(&service, MemoryPolicy::default()).await?;
        let state = &service.embeddings.state;
        let config = state.resident.borrow().as_ref().unwrap().configuration.clone();
        let inputs = [config.embedder.tokenize("alpha beta")?];
        let permit = service.admit()?;
        permit.wait_turn().await?;
        let cancel = Rc::new(engine::Cancellation::default());
        service.mark_released();
        service.phase.set(ModelState::Loading);
        let mut request = std::pin::pin!(execute(
            state,
            &config,
            Some(&service),
            &permit,
            &cancel,
            BatchRequest {
                inputs: &inputs,
                dimensions: 32,
                retained: transport::retained_ingress_bytes(service.capacity)?,
            },
        ));
        assert!(futures_util::poll!(&mut request).is_pending());
        let _worker = recipe.load(&service).await?;
        service.mark_ready();
        assert_eq!(request.await?[0].len(), 32);
        assert_eq!(service.phase.get(), ModelState::Ready);
        assert_eq!(state.hits.get(), 1);
        assert_eq!(state.evictions.get(), 0);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    #[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
    async fn text_switch_keeps_a_compatible_embedding_across_replacements() -> Result<()> {
        use clumsy_nn::resource::Arena;
        const GIB: u64 = 1 << 30;
        let (mut service, _receiver) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        Rc::get_mut(&mut service).unwrap().resources.policy.host_bytes = Some(12 * GIB);
        let a = text_recipe(&service, "smollm3").await?;
        let c = text_recipe(&service, "qwen3_5").await?;
        // Pad the real CPU declarations, not the allocations. Workspace and
        // resident backing together must fit exactly, including pinned staging.
        for recipe in [&a, &c] {
            drop(recipe.plan.load(Device::Cpu).await?);
        }
        let ingress = transport::retained_ingress_bytes(service.capacity)?;
        let a_bytes = a.plan.memory_admission().unwrap().peak_host_bytes + ingress;
        let c_bytes = c.plan.memory_admission().unwrap().peak_host_bytes + ingress;
        retain_embedding(&service, MemoryPolicy::default()).await?;
        let state = &service.embeddings.state;
        {
            let mut resident = state.resident.borrow_mut();
            let resources = &mut resident.as_mut().unwrap().numerical.resources;
            let bytes: u64 = resources.backings.iter().map(|b| b.bytes).sum();
            resources.backing("B", Arena::Host { pinned: false }, 4 * GIB - bytes);
        }
        let permit = service.admit()?;
        permit.wait_turn().await?;
        for (recipe, total, bytes) in [(&a, 8 * GIB, a_bytes), (&c, 6 * GIB, c_bytes), (&a, 8 * GIB, a_bytes)] {
            permit.phase_workspace.set(total - bytes);
            drop(recipe.load_for(&service, Some(&permit), None).await?);
            let report = recipe.plan.memory_admission().unwrap();
            assert_eq!(report.peak_host_bytes, total + 4 * GIB);
            assert!(report.accepted && !report.verified_fit);
            assert_eq!(state.evictions.get(), 0);
            assert!(state.resident.borrow().is_some());
            service.drain_transfers().await;
            service.mark_released();
        }
        drop(permit);
        // A replacement has no request permit. Pad B so the queued ingress
        // included in a_bytes is what puts the pair one byte over budget.
        {
            let mut resident = state.resident.borrow_mut();
            let resources = &mut resident.as_mut().unwrap().numerical.resources;
            resources.backing("extra", Arena::Host { pinned: false }, 8 * GIB - a_bytes + 1);
        }
        drop(a.load(&service).await?);
        assert_eq!(a.plan.memory_admission().unwrap().peak_host_bytes, a_bytes);
        assert_eq!(state.evictions.get(), 1);
        assert!(!state.retiring.get() && state.resident.borrow().is_none());
        service.drain_transfers().await;
        Ok(())
    }

    #[clumsy_compute_macros::test]
    #[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
    async fn text_switch_retries_only_typed_pressure_after_cleanup() -> Result<()> {
        let (service, _receiver) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        retain_embedding(&service, MemoryPolicy::default()).await?;
        let state = &service.embeddings.state;
        for reason in ["shader out of memory", "validation", "device lost", "source read"] {
            let error = service
                .load_text::<()>(None, async |peer| {
                    assert!(peer.is_some());
                    anyhow::bail!("{reason}")
                })
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), reason);
            assert_eq!(state.evictions.get(), 0);
        }
        let attempts = Cell::new(0);
        let error = service
            .load_text::<()>(None, async |peer| {
                attempts.set(attempts.get() + 1);
                if attempts.get() == 1 {
                    assert!(peer.is_some() && service.device.borrow().is_some());
                } else {
                    assert!(peer.is_none() && service.device.borrow().is_none());
                    assert!(service.ready.borrow().is_none());
                    assert!(!state.retiring.get() && state.resident.borrow().is_none());
                }
                Err(clumsy_tensor::memory::MemoryShortfall {
                    report: Default::default(),
                }
                .into())
            })
            .await
            .unwrap_err();
        assert!(error.is::<clumsy_tensor::memory::MemoryShortfall>());
        assert_eq!(attempts.get(), 2);
        assert_eq!(state.evictions.get(), 1);
        Ok(())
    }

    #[clumsy_compute_macros::test]
    #[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
    async fn text_switch_rechecks_headroom_after_peer_teardown() -> Result<()> {
        use clumsy_nn::resource::{
            Arena,
            Bundle,
        };
        use clumsy_tensor::memory::{
            AllocationMemory,
            MemoryDomain,
        };
        let (mut service, _receiver) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        Rc::get_mut(&mut service)
            .unwrap()
            .resources
            .policy
            .device_headroom_bytes = 8;
        retain_embedding(&service, service.resources.policy).await?;
        let domain = MemoryDomain::Shared { backend: "test", id: 1 };
        let mut bundle = Bundle::default();
        let weights = bundle.backing("live", Arena::Provider { owner: 1, domain }, 64);
        bundle.component("text", [weights])?;
        *service.resources.bundle.borrow_mut() = Some(bundle);
        let state = service.embeddings.state.clone();
        *service.resources.capacity.borrow_mut() = Some(Rc::new(move |requested| {
            if requested != domain {
                return Ok(None);
            }
            assert!(!state.retiring.get());
            Ok(Some(AllocationMemory {
                device: clumsy_tensor::DeviceMemory {
                    free_bytes: 6 + state.evictions.get(),
                    total_bytes: 128,
                },
                pool: None,
            }))
        }));
        // A CPU peer with the same policy cannot relieve this domain. Both
        // request admission and a loader denial must leave it in place.
        {
            let (op, _output, _done) = service.operation(None, 1, Sampling::default(), None, service.admit()?);
            op.permit.wait_turn().await?;
            let error = service.admit_retained_text(&op, false).await.unwrap_err();
            assert_eq!(error.code, "memory_admission_failed");
            let denied = {
                let accounting = op.accounting.borrow();
                assert_eq!(accounting.memory_admissions.len(), 1);
                accounting.memory_admissions[0].clone()
            };
            let error = service
                .load_text(None, async |peer| {
                    assert!(peer.is_some());
                    denied.require()
                })
                .await
                .unwrap_err();
            assert!(error.is::<Denied>());
            assert_eq!(service.embeddings.state.evictions.get(), 0);
        }
        // The same peer can matter if it imposes the larger headroom.
        {
            let mut resident = service.embeddings.state.resident.borrow_mut();
            let config = Rc::get_mut(&mut resident.as_mut().unwrap().configuration).unwrap();
            config.settings.phase_memory.device_headroom_bytes = 16;
        }
        let (op, _output, _done) = service.operation(None, 1, Sampling::default(), None, service.admit()?);
        op.permit.wait_turn().await?;
        let error = service.admit_retained_text(&op, false).await.unwrap_err();
        assert_eq!(error.code, "memory_admission_failed");
        let reports = &op.accounting.borrow().memory_admissions;
        assert_eq!(reports.len(), 2);
        for (report, headroom, free) in [(&reports[0], 16, 6), (&reports[1], 8, 7)] {
            let device = &report.phases[0].devices[0];
            assert_eq!(device.additional_bytes, headroom);
            assert_eq!(device.free_bytes, Some(free));
            assert_eq!(device.shortfall_bytes, Some(headroom - free));
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    #[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
    async fn cancelled_text_restore_retains_embedding_cleanup_admission() -> Result<()> {
        let (service, _receiver) = crate::server::tests::service(64, 2, "{{ messages[0].content }}")?;
        let recipe = text_recipe(&service, "smollm3").await?;
        retain_embedding(
            &service,
            MemoryPolicy {
                host_bytes: Some(1),
                ..Default::default()
            },
        )
        .await?;
        service.mark_released();
        service.phase.set(ModelState::Reloading);
        let first = service.admit()?;
        first.wait_turn().await?;
        let next = service.admit()?;
        assert!(next.wait_turn().now_or_never().is_none());
        let (release, gate) = oneshot::channel();
        *service.embeddings.retirement_gate.borrow_mut() = Some(gate);
        let cancel = Rc::new(engine::Cancellation::default());
        let (reply, response) = oneshot::channel();
        let mut restore = Box::pin(residency::restore_fifo(
            service.clone(),
            recipe,
            cancel.clone(),
            first,
            reply,
        ));
        while !service.embeddings.state.retiring.get() {
            assert!(futures_util::poll!(&mut restore).is_pending());
            clumsy_runtime::yield_now().await;
        }
        assert!(service.embeddings.state.resident.borrow().is_none());
        cancel.cancel(ApiError::cancelled());
        assert!(restore.await.is_err());
        assert_eq!(response.await?.unwrap_err().code, "request_cancelled");
        assert_eq!(service.phase.get(), ModelState::Released);
        let cleanup_retains_fifo = next.wait_turn().now_or_never().is_none();
        assert!(service.embeddings.busy());
        let _ = release.send(());
        let retirement = service
            .embeddings
            .retirement
            .borrow_mut()
            .take()
            .context("retirement worker")?;
        retirement.await?;
        next.wait_turn().await?;
        drop(next);
        assert!(!service.embeddings.busy());
        assert!(service.fifo.is_idle());
        assert!(
            cleanup_retains_fifo,
            "cancelled text restore released the FIFO before embedding cleanup completed"
        );
        Ok(())
    }
    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn preset_is_q8_and_profile_reopening_preserves_explicit_weights() -> Result<()> {
        let defaults = Settings::default();
        defaults.validate().map_err(|error| anyhow::anyhow!(error.message))?;
        assert!(
            matches!(defaults.weights, Some(WeightSource::Hub { ref filename, .. }) if filename.ends_with("Q8_0.gguf"))
        );
        assert_eq!(defaults.max_input_tokens, None);
        let directory = Directory(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target").join(
            format!("embedding-profile-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()),
        ));
        let request = |value| serde_json::from_value::<Configuration>(value);
        let (_, profile, settings) = resolve(
            Some(&directory.0),
            request(json!({"profile":"bf16", "overrides":{
            "weights":null,"source":"/example/qwen3-embedding","max_batch":3,"max_input_tokens":512}}))?,
        )?;
        let profile = profile.unwrap();
        std::fs::create_dir_all(&profile)?;
        profiles::write_atomic(
            &profile.join("embedding.json"),
            &serde_json::to_string(&Saved {
                format: PROFILE_FORMAT.into(),
                settings,
            })?,
        )?;
        let (_, _, reopened) = resolve(Some(&directory.0), request(json!({"profile":"bf16"}))?)?;
        assert!(reopened.weights.is_none());
        assert_eq!(reopened.source, "/example/qwen3-embedding");
        assert_eq!(reopened.max_batch, 3);
        assert_eq!(reopened.max_input_tokens, Some(512));
        for id in ["../escape", "", "/absolute", "a/b"] {
            assert!(resolve(Some(&directory.0), request(json!({"profile":id}))?).is_err());
        }
        assert!(resolve(None, request(json!({"overrides":{"unknown":true}}))?).is_err());
        Ok(())
    }
    #[test]
    fn wire_input_accepts_strings_without_implicit_token_array_conversion() -> Result<()> {
        for input in [json!("document"), json!(["document", "query"])] {
            serde_json::from_value::<EmbeddingRequest>(
                json!({"model":"embedding","input":input,"encoding_format":"float","dimensions":32}),
            )?;
        }
        for input in [json!([1, 2]), json!([[1, 2]]), json!(null), json!({"text":"document"})] {
            assert!(serde_json::from_value::<EmbeddingRequest>(json!({"model":"embedding","input":input})).is_err());
        }
        let input = json!({"model":"embedding","input":vec!["x";MAX_BATCH + 1]});
        assert!(serde_json::from_slice::<EmbeddingRequest>(&serde_json::to_vec(&input)?).is_err());
        Ok(())
    }
}
