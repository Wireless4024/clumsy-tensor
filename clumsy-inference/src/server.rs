//! Local HTTP, terminal and session adapters over one generation owner.
use crate::observability::{
    self,
    RequestSpan,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clap::Args;
use clumsy_tensor::{
    Device,
    DeviceSelector,
};
use clumsy_transformer::chat::{
    ChatDate,
    ChatTokenizer,
    Role,
};
use clumsy_transformer::decoder::{
    DecoderConfig,
    FinishReason,
    KvFormat,
    RequestId,
    Sampling,
};
use clumsy_transformer::progress::LoadProgress;
use clumsy_transformer::{
    AdapterSource,
    AutoGenerator,
    HubRuntime,
    ModelLoadOptions,
    PretrainedOptions,
    PretrainedSource,
    U24,
};
use futures_util::FutureExt;
use http_body_util::{
    BodyExt,
    Limited,
};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{
    Method,
    Request,
    Response,
    StatusCode,
    body::{
        Bytes,
        Incoming,
    },
};
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::{
    Value,
    json,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        HashMap,
        VecDeque,
    },
    convert::Infallible,
    net::SocketAddr,
    path::{
        Path,
        PathBuf,
    },
    rc::{
        Rc,
        Weak,
    },
    time::{
        Duration,
        Instant,
    },
};
use tokio::sync::{
    Notify,
    mpsc,
    oneshot,
};
mod audio_speech;
mod audio_transcription;
mod auth;
mod catalog;
mod chat_completions;
mod configuration;
mod embeddings;
mod engine;
mod extensions;
mod fifo;
#[cfg(test)]
mod fixture;
mod hub_search;
mod image_generation;
mod image_profiles;
mod lane;
mod library;
mod library_exports;
mod lifecycle;
mod local_api;
mod management_discovery;
mod media;
mod models;
mod openai;
mod output;
mod presets;
mod profiles;
mod reasoning;
mod residency;
mod resources;
mod routes;
mod schema;
mod sessions;
mod source_completion;
#[cfg(feature = "audio-io")]
mod speech_profiles;
mod terminal;
mod tools;
mod transport;
mod tuning;

const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 128;

use engine::{
    Command,
    Event,
    Metrics,
    Output,
    Prepared,
};
use lane::Managed;
use lifecycle::{
    Controller,
    ModelState,
};
use sessions::{
    SessionSettings,
    SessionStore,
    Turn,
};
use transport::{
    HyperStream,
    HyperTimer,
    LocalSocket,
    ResponseBody,
};
const BODY_LIMIT: usize = 1024 * 1024;
use media::Message;

#[derive(Args)]
pub(crate) struct Serve {
    /// Optional preload: local HF directory, native checkpoint, or Hugging Face repository ID.
    model: Option<String>,
    /// Local tokenizer/template directory; defaults to the model's chat assets.
    #[arg(long)]
    chat_assets: Option<PathBuf>,
    /// PEFT LoRA adapter applied to the model: a local directory or factor file, or a
    /// Hugging Face repository ID. Shares the model's --cache-dir and --offline.
    #[arg(long, requires = "model")]
    adapter: Option<String>,
    /// Hub revision of the adapter; main when omitted.
    #[arg(long, requires = "adapter")]
    adapter_revision: Option<String>,
    /// Load the paired still-image processor and vision weights (requires image-io).
    #[arg(long)]
    images: bool,
    /// Editable profile root; defaults to $XDG_CONFIG_HOME/clumsy-inference/profiles.
    #[arg(long, conflicts_with = "no_profile")]
    profiles_dir: Option<PathBuf>,
    /// Do not read or initialize saved model preferences.
    #[arg(long, conflicts_with = "save_profile")]
    no_profile: bool,
    /// Replace the saved preferences with this invocation's settings after loading succeeds.
    #[arg(long)]
    save_profile: bool,
    #[arg(long, default_value = "127.0.0.1:8000")]
    listen: SocketAddr,
    #[arg(long)]
    served_model_name: Option<String>,
    /// Managed phase limits as JSON: host_bytes, pinned_bytes, device_headroom_bytes.
    /// Omission inherits saved limits; '{}' resets them. Byte counts, resident loading only.
    #[arg(long, value_parser = configuration::parse_phase_memory)]
    phase_memory: Option<clumsy_nn::resource::MemoryPolicy>,
    /// Workload tuning as JSON: mode off/observe/prepare/bypass, effort plans/parameters,
    /// max_cases, max_tokens and max_lanes. Omission inherits saved settings.
    #[arg(long, value_parser = tuning::Options::parse)]
    tuning: Option<tuning::Options>,
    #[arg(long, default_value_t = configuration::LoadOptions::default().device)]
    device: DeviceSelector,
    /// Pack immutable weights into compact blocks up to this size in MiB.
    /// Larger tensors stay dedicated; zero keeps individual allocations.
    #[arg(long,default_value_t=configuration::LoadOptions::default().weight_block_mib,value_parser=clap::value_parser!(u64).range(..=(isize::MAX as u64/(1024*1024))))]
    weight_block_mib: u64,
    /// Group-prefix placement; overrides CLUMSY_PLACEMENT when supplied.
    #[arg(long)]
    placement: Option<String>,
    /// Stream weights within this device-weight limit; excludes KV/activations.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..=(isize::MAX as u64/(1024*1024))))]
    weight_budget_mib: Option<u64>,
    /// Reusable device weight slots, each filled with consecutive fitting layers.
    #[arg(long,default_value_t=configuration::LoadOptions::default().weight_slots,value_parser=clap::value_parser!(u32).range(2..=1024))]
    weight_slots: u32,
    /// Retain compact pinned source weights within this host limit.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..=(isize::MAX as u64/(1024*1024))),conflicts_with="disk_weights")]
    host_weight_budget_mib: Option<u64>,
    /// Stream from checkpoint files using bounded staging, without host retention.
    #[arg(long)]
    disk_weights: bool,
    /// Attention KV format: bf16, fp8, q8_0 or turboquant:K:V. Omit for the model/build default.
    #[arg(long)]
    kv_format: Option<KvFormat>,
    /// Shared persistent KV/recurrent bytes; omit for automatic lanes × context sizing.
    #[arg(long)]
    max_cache_bytes: Option<u64>,
    /// Retained host payload; disk mode uses this independently for prepared inputs.
    #[arg(long)]
    max_host_bytes: Option<u64>,
    /// Managed KV directory; used only with --cache-mode disk.
    #[arg(long)]
    disk_cache_dir: Option<PathBuf>,
    /// Managed disk payload budget; required with --cache-mode disk.
    #[arg(long)]
    max_disk_bytes: Option<u64>,
    /// Managed payload file limit; Unix admission also leaves process headroom.
    #[arg(long, default_value_t = configuration::LoadOptions::default().max_disk_files)]
    max_disk_files: usize,
    #[arg(long, default_value_t = configuration::LoadOptions::default().cache_mode)]
    cache_mode: clumsy_transformer::decoder::CacheMode,
    /// Host preservation: pressure, or bounded early backup of idle contexts.
    #[arg(long, default_value_t = configuration::LoadOptions::default().host_backup_policy)]
    host_backup_policy: clumsy_transformer::decoder::HostBackupPolicy,
    /// Aggregate tokens per model step, including decode tokens.
    #[arg(long, default_value_t = configuration::LoadOptions::default().max_batch_tokens)]
    max_batch_tokens: usize,
    /// Maximum prompt tokens waiting in the generator queue.
    #[arg(long, default_value_t = configuration::LoadOptions::default().max_queued_tokens)]
    max_queued_tokens: usize,
    /// Context limit; defaults to the smaller of 4096 and the model's limit.
    #[arg(long)]
    max_seq_len: Option<u32>,
    /// Handover output allowance; prompt/template overhead is reserved separately.
    #[arg(long, default_value_t = configuration::LoadOptions::default().compaction_max_tokens)]
    compaction_max_tokens: u32,
    #[arg(long, default_value_t = configuration::LoadOptions::default().lanes)]
    lanes: u32,
    #[arg(long, default_value_t = configuration::LoadOptions::default().prefill_chunk_size)]
    prefill_chunk_size: std::num::NonZeroUsize,
    /// Drafter for a lone greedy request: auto uses the draft model when one is named, else the
    /// checkpoint's MTP head when available. FP8 KV or off-device KV backing disables automatic
    /// drafting and rejects explicit drafters and draft models.
    #[arg(long, value_enum, default_value_t = configuration::SpecType::Auto)]
    spec_type: configuration::SpecType,
    /// Most tokens the drafter proposes per round, 1 to 16 [default: 4 for a DSpark draft model, 2
    /// for a Qwen3.5 MTP head or a Gemma 4 assistant]. A SmolLM3 MTP head always proposes 1.
    #[arg(long = "spec-draft-n-max")]
    spec_draft_n_max: Option<usize>,
    /// Local draft model: a DSpark draft model directory, or a dense checkpoint whose MTP head drafts
    /// for a model that carries none, such as a GGUF file; an empty value removes a saved one.
    #[arg(
        long = "spec-draft-model",
        value_parser = clap::builder::TypedValueParser::map(clap::builder::OsStringValueParser::new(), PathBuf::from)
    )]
    spec_draft_model: Option<PathBuf>,
    /// Includes body readers, preprocessing, compaction, queued and running work.
    #[arg(long, default_value_t = 16)]
    max_pending_requests: usize,
    #[arg(long, default_value_t = configuration::LoadOptions::default().revision)]
    revision: String,
    #[arg(long, default_value_t = configuration::LoadOptions::default().subfolder)]
    subfolder: String,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    offline: bool,
    /// Reproducible UTC date for chat templates (DD Month YYYY).
    #[arg(long)]
    chat_date: Option<ChatDate>,
    /// Read JSON commands and emit JSON events on stdout, one record per line.
    #[arg(long)]
    stdin_json: bool,
    /// Run only the stdin transport, without binding an HTTP listener.
    #[arg(long)]
    no_http: bool,
}

impl Serve {
    /// Clap explicitness is consumed at the boundary; the shared resolver only
    /// sees typed overrides, whether they came from the CLI or a JSON request.
    fn load_request(&self, matches: &clap::ArgMatches) -> Option<configuration::LoadRequest> {
        use configuration::{
            LoadRequest,
            Overrides,
            PlacementOverride,
            StreamingOverrides,
            StreamingSource,
        };
        let explicit = |name: &str| matches.value_source(name) == Some(clap::parser::ValueSource::CommandLine);
        let source = if self.disk_weights {
            Some(StreamingSource::Disk)
        } else {
            self.host_weight_budget_mib
                .map(|budget_mib| StreamingSource::Pinned { budget_mib })
        };
        Some(LoadRequest {
            model: self.model.clone()?,
            chat_assets: self.chat_assets.clone(),
            adapter: self.adapter.clone(),
            adapter_revision: self.adapter_revision.clone(),
            images: self.images,
            cache_dir: self.cache_dir.clone(),
            offline: self.offline,
            served_model_name: self.served_model_name.clone(),
            generation: None,
            overrides: Overrides {
                tuning: self.tuning.map(Some),
                phase_memory: self.phase_memory.map(Some),
                device: explicit("device").then_some(self.device),
                max_seq_len: explicit("max_seq_len").then_some(self.max_seq_len),
                kv_format: explicit("kv_format").then_some(self.kv_format),
                max_cache_bytes: explicit("max_cache_bytes").then_some(self.max_cache_bytes),
                max_host_bytes: explicit("max_host_bytes").then_some(self.max_host_bytes),
                disk_cache_dir: explicit("disk_cache_dir").then_some(self.disk_cache_dir.clone()),
                max_disk_bytes: explicit("max_disk_bytes").then_some(self.max_disk_bytes),
                max_disk_files: explicit("max_disk_files").then_some(self.max_disk_files),
                cache_mode: explicit("cache_mode").then_some(self.cache_mode),
                host_backup_policy: explicit("host_backup_policy").then_some(self.host_backup_policy),
                max_batch_tokens: explicit("max_batch_tokens").then_some(self.max_batch_tokens),
                max_queued_tokens: explicit("max_queued_tokens").then_some(self.max_queued_tokens),
                lanes: explicit("lanes").then_some(self.lanes),
                prefill_chunk_size: explicit("prefill_chunk_size").then_some(self.prefill_chunk_size),
                spec_type: explicit("spec_type").then_some(self.spec_type),
                spec_draft_n_max: self.spec_draft_n_max,
                spec_draft_model: explicit("spec_draft_model").then(|| {
                    self.spec_draft_model
                        .clone()
                        .filter(|path| !path.as_os_str().is_empty())
                }),
                compaction_max_tokens: explicit("compaction_max_tokens").then_some(self.compaction_max_tokens),
                revision: explicit("revision").then(|| self.revision.clone()),
                subfolder: explicit("subfolder").then(|| self.subfolder.clone()),
                weight_block_mib: explicit("weight_block_mib").then_some(self.weight_block_mib),
                placement: self
                    .placement
                    .clone()
                    .map(|value| Some(PlacementOverride::Inline(value))),
                weight_streaming: StreamingOverrides {
                    budget_mib: self.weight_budget_mib,
                    slots: explicit("weight_slots").then_some(self.weight_slots),
                    source,
                    ..Default::default()
                },
            },
        })
    }
}

fn parse_device(device: &str) -> Result<DeviceSelector, ApiError> {
    device
        .parse()
        .map_err(|e: anyhow::Error| ApiError::invalid("device", e.to_string()))
}

/// Saved intent is portable. Check the executable before claiming numerical work.
fn compiled_device(selector: DeviceSelector) -> Result<DeviceSelector, ApiError> {
    if !selector.is_compiled() {
        return Err(ApiError::invalid(
            "device",
            "the selected backend is not compiled into this executable",
        ));
    }
    Ok(selector)
}

#[derive(Clone, Debug)]
struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
    param: Option<&'static str>,
    // Keep the admission decision separate from the HTTP code: some
    // shortages are unrelated to the idle peer and must not evict it.
    retry_after_eviction: bool,
}
impl std::fmt::Display for ApiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for ApiError {}
impl ApiError {
    fn generation(error: anyhow::Error) -> Self {
        use clumsy_transformer::decoder::CapacityError;
        match error.downcast_ref::<CapacityError>() {
            Some(CapacityError::BackingBudget { .. } | CapacityError::BackingFiles { .. }) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "backing_capacity_exceeded",
                error.to_string(),
            ),
            Some(CapacityError::Impossible { .. }) => {
                Self::new(StatusCode::BAD_REQUEST, "kv_capacity_exceeded", error.to_string())
            }
            Some(CapacityError::Waiting { .. } | CapacityError::QueueFull { .. }) => {
                Self::new(StatusCode::TOO_MANY_REQUESTS, "server_busy", error.to_string())
            }
            None => Self::internal(error),
        }
    }
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            param: None,
            retry_after_eviction: false,
        }
    }
    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "invalid_parameter",
            message: message.into(),
            param: Some(param),
            retry_after_eviction: false,
        }
    }
    fn unavailable() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_loading",
            "the model is not ready; inspect /api/status",
        )
    }
    fn internal(error: impl std::fmt::Display) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "generation_error", error.to_string())
    }
    fn cancelled() -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "request_cancelled",
            "the request was cancelled",
        )
    }
    fn slow() -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            "slow_consumer",
            "output consumer fell behind; generation was cancelled",
        )
    }
    fn value(&self) -> Value {
        json!({"error":{"message":self.message,"type":if self.status.is_server_error() {"server_error"} else {"invalid_request_error"},"code":self.code,"param":self.param}})
    }
    fn response(self) -> Response<ResponseBody> {
        let mut response = json_response(self.status, self.value());
        if self.status == StatusCode::UNAUTHORIZED {
            response.headers_mut().insert(
                hyper::header::WWW_AUTHENTICATE,
                hyper::header::HeaderValue::from_static("Bearer"),
            );
        }
        if self.code == "pipelining_unsupported" {
            response.headers_mut().insert(
                hyper::header::CONNECTION,
                hyper::header::HeaderValue::from_static("close"),
            );
        }
        response
    }
}

/// Transport capacity and optional instance activity live through the last job
/// or cleanup command, even if their original transport has disappeared.
struct Admission {
    started: Instant,
    turn_started: Cell<Option<Instant>>,
    fifo: RefCell<Option<Rc<fifo::Ticket>>>,
    count: Rc<Cell<usize>>,
    activity: Option<Rc<Cell<usize>>>,
    live: Cell<bool>,
    exclusive: RefCell<Option<Rc<Cell<bool>>>>,
    phase_lease: RefCell<Option<Rc<Cell<bool>>>>,
    phase_workspace: Cell<u64>,
}
impl Admission {
    fn acquire(count: &Rc<Cell<usize>>, limit: usize) -> std::result::Result<Rc<Self>, ApiError> {
        if count.get() >= limit {
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "server_busy",
                "all request slots are occupied; retry later",
            ));
        }
        count.set(count.get() + 1);
        Ok(Rc::new(Self {
            started: Instant::now(),
            turn_started: Cell::new(None),
            fifo: RefCell::new(None),
            count: count.clone(),
            activity: None,
            live: Cell::new(true),
            exclusive: RefCell::new(None),
            phase_lease: RefCell::new(None),
            phase_workspace: Cell::new(0),
        }))
    }
    fn for_model(shared: &Shared, activity: &Rc<Cell<usize>>) -> std::result::Result<Rc<Self>, ApiError> {
        let mut permit = Self::acquire(&shared.transports, shared.capacity)?;
        permit.enqueue(shared)?;
        activity.set(activity.get() + 1);
        Rc::get_mut(&mut permit).unwrap().activity = Some(activity.clone());
        Ok(permit)
    }
    fn enqueue(&self, shared: &Shared) -> Result<(), ApiError> {
        if self.fifo.borrow().is_none() {
            *self.fifo.borrow_mut() = Some(shared.fifo.enqueue()?);
        }
        Ok(())
    }
    fn owns_turn(&self) -> bool {
        self.live.get() && self.fifo.borrow().as_ref().is_some_and(|ticket| ticket.is_head())
    }
    fn fifo_wait_ms(&self) -> f64 {
        self.turn_started
            .get()
            .map_or(0.0, |time| time.duration_since(self.started).as_secs_f64() * 1000.0)
    }
    fn ticket(&self) -> Result<Rc<fifo::Ticket>, ApiError> {
        self.fifo
            .borrow()
            .clone()
            .ok_or_else(|| ApiError::internal("missing inference admission"))
    }
    async fn wait_turn(&self) -> Result<(), ApiError> {
        self.ticket()?.wait().await;
        if !self.live.get() {
            return Err(ApiError::unavailable());
        }
        if self.turn_started.get().is_none() {
            self.turn_started.set(Some(Instant::now()));
        }
        Ok(())
    }
    fn release(&self) {
        if self.live.replace(false) {
            if let Some(lease) = self.phase_lease.borrow_mut().take() {
                lease.set(false);
            }
            if let Some(exclusive) = self.exclusive.borrow_mut().take() {
                exclusive.set(false);
            }
            self.count.set(self.count.get() - 1);
            if let Some(activity) = &self.activity {
                activity.set(activity.get() - 1);
            }
            self.fifo.borrow_mut().take();
        }
    }
}
impl Drop for Admission {
    fn drop(&mut self) {
        self.release();
    }
}

/// Queued terminal input has no numerical work yet. The instance can revoke it
/// on failure without waiting for a blocked writer to return to its input loop.
/// Activation unregisters it before handing the permit to real owner work.
#[cfg(any(target_os = "linux", test))]
struct PendingAdmission {
    permit: Rc<Admission>,
    pending: Rc<RefCell<Vec<Weak<Admission>>>>,
}
#[cfg(any(target_os = "linux", test))]
impl PendingAdmission {
    fn activate(self) -> Result<Rc<Admission>, ApiError> {
        if !self.permit.live.get() {
            return Err(ApiError::unavailable());
        }
        Ok(self.permit.clone())
    }
}
#[cfg(any(target_os = "linux", test))]
impl Drop for PendingAdmission {
    fn drop(&mut self) {
        let current = Rc::downgrade(&self.permit);
        self.pending
            .borrow_mut()
            .retain(|permit| !permit.ptr_eq(&current) && permit.strong_count() != 0);
    }
}

#[derive(Clone)]
struct Ready {
    resident_gpu: Option<DeviceSelector>,
    tools: bool,
    sampling: Sampling,
    tokenizer: Rc<ChatTokenizer>,
    queue: mpsc::Sender<Command>,
    vocab_size: usize,
    model_max_seq_len: usize,
    images: Option<Rc<dyn clumsy_transformer::image::ImageInput>>,
}
impl Ready {
    fn request_sampling(
        &self,
        temperature: Option<f64>,
        top_p: Option<f64>,
        seed: Option<u64>,
    ) -> Result<Sampling, ApiError> {
        Sampling::new(
            temperature.unwrap_or(self.sampling.temperature()),
            top_p.unwrap_or(self.sampling.top_p()),
            seed,
        )
        .map_err(|e| ApiError::invalid(e.parameter, e.to_string()))
    }
}
#[derive(Default, Serialize)]
struct RuntimeStatus {
    active_lanes: usize,
    queued_requests: usize,
    weight_memory: Value,
    cache: Value,
    recent: VecDeque<Metrics>,
    memory_admission: Option<clumsy_nn::resource::Report>,
}
/// Process state is independent of the selected model. In particular, request
/// IDs and conversation text survive changing the default instance.
struct Shared {
    fifo: Rc<fifo::Queue>,
    phase_busy: Rc<Cell<bool>>,
    pub(super) images: image_generation::Manager,
    pub(super) embeddings: embeddings::Manager,
    artifacts: RefCell<tools::ArtifactStore>,
    output_budget: std::sync::Arc<output::Budget>,
    routes: routes::Routes,
    hub_search: hub_search::Manager,
    discovery: management_discovery::Snapshot,
    profiles_root: Option<PathBuf>,
    sessions: Rc<RefCell<SessionStore>>,
    #[cfg(any(feature = "image-io", test))]
    media_budget: Rc<media::MediaBudget>,
    transports: Rc<Cell<usize>>,
    capacity: usize,
    next_id: Cell<u64>,
    instance: i128,
    date: Option<ChatDate>,
    started: Instant,
    changed: Rc<Notify>,
    shutdown: RefCell<Option<oneshot::Sender<()>>>,
}
impl Shared {
    fn new(
        profiles_root: Option<PathBuf>,
        capacity: usize,
        date: Option<ChatDate>,
        shutdown: oneshot::Sender<()>,
    ) -> Rc<Self> {
        let changed = Rc::new(Notify::new());
        Rc::new(Self {
            fifo: fifo::Queue::new(capacity, changed.clone()),
            phase_busy: Rc::new(Cell::new(false)),
            images: image_generation::Manager::default(),
            embeddings: embeddings::Manager::default(),
            artifacts: RefCell::new(tools::ArtifactStore::default()),
            output_budget: output::Budget::new(capacity),
            routes: routes::Routes::new(),
            hub_search: hub_search::Manager::new(),
            discovery: management_discovery::Snapshot::new(),
            profiles_root,
            sessions: Rc::new(RefCell::new(SessionStore::default())),
            #[cfg(any(feature = "image-io", test))]
            media_budget: Rc::new(media::MediaBudget::default()),
            transports: Rc::new(Cell::new(0)),
            capacity,
            next_id: Cell::new(0),
            instance: time::OffsetDateTime::now_utc().unix_timestamp_nanos(),
            date,
            started: Instant::now(),
            changed,
            shutdown: RefCell::new(Some(shutdown)),
        })
    }
    fn serial(&self) -> u64 {
        let serial = self.next_id.get();
        self.next_id
            .set(serial.checked_add(1).expect("process ID space exhausted"));
        serial
    }
    fn today(&self) -> ChatDate {
        self.date.unwrap_or_else(|| {
            let now = time::OffsetDateTime::now_utc();
            ChatDate::from_ymd(now.year(), now.month() as u8, now.day()).expect("current UTC calendar date")
        })
    }
    fn id(&self, prefix: &str) -> String {
        format!("{prefix}_{:x}_{}", self.instance, self.serial())
    }
}

/// One immutable load identity. Async operations capture this instance rather
/// than looking up the default model again after an await. Its activity, queue,
/// progress and numerical owners are independent of any other instance.
struct Service {
    tuning: tuning::State,
    resources: resources::State,
    shared: Rc<Shared>,
    instance_id: u64,
    phase: Cell<ModelState>,
    configuration: RefCell<Value>,
    model: String,
    cache_dir: Option<PathBuf>,
    /// Immutable paths retained by this load, including models selected via aliases.
    source_paths: Box<[PathBuf]>,
    accepts_images: bool,
    cache_mode: clumsy_transformer::decoder::CacheMode,
    max_seq_len: Cell<usize>,
    lanes: u32,
    compaction_max_tokens: u32,
    compaction: RefCell<Option<sessions::CompactionSupport>>,
    ready: RefCell<Option<Ready>>,
    device: RefCell<Option<Device>>,
    progress: LoadProgress,
    status: RefCell<RuntimeStatus>,
    pending_histories: Rc<RefCell<HashMap<String, Vec<Vec<U24>>>>>,
    json_buffers: RefCell<simd_json::Buffers>,
    accepted: Rc<Cell<usize>>,
    pending_admissions: Rc<RefCell<Vec<Weak<Admission>>>>,
    lifecycle: RefCell<Option<mpsc::Sender<lifecycle::Change>>>,
    reload: RefCell<Option<Rc<residency::Recipe>>>,
    suspended: RefCell<Option<Rc<clumsy_transformer::decoder::GenerationCheckpoint>>>,
    host_cache: RefCell<Option<clumsy_transformer::decoder::BackingStore>>,
    copy_retirement: RefCell<Option<clumsy_transformer::decoder::TransferRetirement>>,
    text_context: Cell<Option<clumsy_transformer::decoder::GenerationContextId>>,
    text_session: RefCell<Option<String>>,
    exclusive: Rc<Cell<bool>>,
    can_release: Cell<bool>,
    worker_generation: Cell<u64>,
}
impl std::ops::Deref for Service {
    type Target = Shared;
    fn deref(&self) -> &Shared {
        &self.shared
    }
}
impl Service {
    fn new(shared: Rc<Shared>, options: &configuration::LoadOptions, configuration: Value) -> Rc<Self> {
        let instance_id = shared.serial();
        let progress = LoadProgress::default();
        progress.stage("starting");
        Rc::new(Self {
            tuning: tuning::State::new(options.tuning),
            resources: resources::State::new(options.phase_memory),
            shared,
            instance_id,
            phase: Cell::new(ModelState::Loading),
            configuration: RefCell::new(configuration),
            model: options.served_id(),
            cache_dir: options.cache_dir.clone(),
            source_paths: lifecycle::source_paths(options),
            accepts_images: options.images,
            cache_mode: options.cache_mode,
            max_seq_len: Cell::new(
                options
                    .max_seq_len
                    .map(|context| context as usize)
                    .unwrap_or_else(|| configuration::LoadOptions::automatic_context_capacity(usize::MAX)),
            ),
            lanes: options.lanes,
            compaction_max_tokens: options.compaction_max_tokens,
            compaction: RefCell::new(None),
            ready: RefCell::new(None),
            device: RefCell::new(None),
            progress,
            status: RefCell::new(RuntimeStatus::default()),
            pending_histories: Rc::new(RefCell::new(HashMap::new())),
            json_buffers: RefCell::new(simd_json::Buffers::default()),
            accepted: Rc::new(Cell::new(0)),
            pending_admissions: Rc::new(RefCell::new(Vec::new())),
            lifecycle: RefCell::new(None),
            reload: RefCell::new(None),
            suspended: RefCell::new(None),
            host_cache: RefCell::new(None),
            copy_retirement: RefCell::new(None),
            text_context: Cell::new(None),
            text_session: RefCell::new(None),
            exclusive: Rc::new(Cell::new(false)),
            can_release: Cell::new(false),
            worker_generation: Cell::new(0),
        })
    }
    fn admit(&self) -> std::result::Result<Rc<Admission>, ApiError> {
        if !matches!(
            self.phase.get(),
            ModelState::Loading
                | ModelState::Ready
                | ModelState::Releasing
                | ModelState::Released
                | ModelState::Reloading
        ) {
            return Err(ApiError::unavailable());
        }
        Admission::for_model(&self.shared, &self.accepted)
    }
    fn host_cache_bytes(&self) -> u64 {
        let usage = self.host_cache_usage();
        usage.retained_bytes.saturating_add(usage.reserved_bytes)
    }
    fn host_cache_usage(&self) -> clumsy_transformer::decoder::BackingUsage {
        self.host_cache
            .borrow()
            .clone()
            .or_else(|| {
                self.suspended
                    .borrow()
                    .as_ref()
                    .map(|checkpoint| checkpoint.backing_store())
            })
            .map_or_else(Default::default, |store| store.host_usage())
    }
    fn disk_cache_status(&self) -> Option<Value> {
        self.host_cache
            .borrow()
            .clone()
            .or_else(|| {
                self.suspended
                    .borrow()
                    .as_ref()
                    .map(|checkpoint| checkpoint.backing_store())
            })
            .and_then(|store| store.disk_status())
    }
    async fn drain_transfers(&self) {
        let retirement = self.copy_retirement.borrow().clone();
        if let Some(retirement) = retirement {
            retirement.finish().await;
            self.copy_retirement.borrow_mut().take();
        }
        if let Some(host) = self.host_cache.borrow().as_ref() {
            host.clear_unused_host();
        }
    }
    #[cfg(any(target_os = "linux", test))]
    fn admit_pending(&self) -> Result<PendingAdmission, ApiError> {
        let permit = self.admit()?;
        self.pending_admissions.borrow_mut().push(Rc::downgrade(&permit));
        Ok(PendingAdmission {
            permit,
            pending: self.pending_admissions.clone(),
        })
    }
    fn fail(&self, error: impl Into<String>) {
        self.ready.borrow_mut().take();
        self.device.borrow_mut().take();
        self.compaction.borrow_mut().take();
        self.clear_numerical_status();
        self.phase.set(ModelState::Error);
        for permit in self
            .pending_admissions
            .borrow_mut()
            .drain(..)
            .filter_map(|permit| permit.upgrade())
        {
            permit.release();
        }
        self.progress.failed(error.into());
        self.changed.notify_waiters();
    }
    fn ready(&self) -> std::result::Result<Ready, ApiError> {
        self.ready.borrow().clone().ok_or_else(ApiError::unavailable)
    }
    fn status(&self) -> Value {
        let load = self.progress.snapshot();
        if matches!(self.phase.get(), ModelState::Loading | ModelState::Reloading)
            && matches!(load.stage.as_str(), "checking_memory" | "loading_weights")
            && let Some(report) = &load.memory_admission
        {
            self.status.borrow_mut().memory_admission = Some(report.clone());
        }
        let memory = self
            .device
            .borrow()
            .as_ref()
            .and_then(|device| device.memory_info().ok().flatten())
            .map(|memory| {
                json!({"free_bytes":memory.free_bytes,"total_bytes":memory.total_bytes,
                "used_bytes":memory.total_bytes.saturating_sub(memory.free_bytes)})
            });
        json!({"model":self.model,"instance_id":self.instance_id,"state":self.phase.get(),
            "tuning": self.tuning.status(),
            "worker_generation":self.worker_generation.get(),
            "ready":self.phase.get()==ModelState::Ready,"load":load,
            "device":self.device.borrow().as_ref().map(ToString::to_string),"device_memory":memory,
            "max_seq_len":self.max_seq_len.get(),"compaction":&*self.compaction.borrow(),"lanes":self.lanes,"accepted_requests":self.accepted.get(),
            "request_capacity":self.capacity,"uptime_seconds":self.started.elapsed().as_secs_f64(),
            "runtime":&*self.status.borrow(),"sessions":self.sessions.borrow().list(),"configuration":&*self.configuration.borrow()})
    }
    fn record(&self, metrics: Metrics) {
        let mut status = self.status.borrow_mut();
        if let Some(old) = status
            .recent
            .iter_mut()
            .find(|old| old.request_id == metrics.request_id)
        {
            *old = metrics;
        } else {
            status.recent.push_front(metrics);
            status.recent.truncate(32);
        }
    }
}

pub(crate) async fn run(options: Serve, matches: &clap::ArgMatches) -> Result<()> {
    let api_key = if options.no_http {
        None
    } else {
        auth::ApiKey::from_env()?
    };
    ensure!(
        !options.no_http || options.stdin_json,
        "--no-http requires --stdin-json"
    );
    ensure!(!options.no_http || options.model.is_some(), "--no-http requires MODEL");
    ensure!(
        (1..=65536).contains(&options.max_pending_requests),
        "request capacity must be between 1 and 65536"
    );
    ensure!(
        !options.save_profile || options.model.is_some(),
        "--save-profile requires MODEL"
    );
    #[cfg(not(target_os = "linux"))]
    ensure!(
        !options.stdin_json,
        "the stdin transport currently requires Linux; HTTP works on this platform"
    );
    let profiles_root = if options.no_profile {
        None
    } else {
        Some(match &options.profiles_dir {
            Some(root) => root.clone(),
            None => profiles::config_root()?,
        })
    };
    let preload = options.load_request(matches);
    let (shutdown_request, shutdown_requested) = oneshot::channel();
    let shared = Shared::new(
        profiles_root,
        options.max_pending_requests,
        options.chat_date,
        shutdown_request,
    );
    let (controller, changes) = Controller::new(shared)?;
    let listener = if options.no_http {
        None
    } else {
        let listener = clumsy_runtime::net::TcpListener::bind(options.listen)
            .await
            .context("bind HTTP listener")?;
        let address = listener.local_addr()?;
        log::info!("http_listening address={address} dashboard=http://{address}/");
        // An ephemeral listener must announce its address even without logging.
        if options.listen.port() == 0 && !log::log_enabled!(log::Level::Info) {
            eprintln!("http_listening address={address} dashboard=http://{address}/");
        }
        Some(listener)
    };
    if let Some(request) = preload {
        controller.preload(&request, options.save_profile);
    }
    let (driver_stop, driver_stopped) = oneshot::channel();
    let mut driver = clumsy_runtime::spawn(controller.clone().run(changes, driver_stopped));
    // Terminal and keep-alive connections retain the controller, not a model.
    let mut terminal = options
        .stdin_json
        .then(|| clumsy_runtime::spawn(terminal::run(controller.clone(), options.no_http)));
    let mut shutdown = Box::pin(shutdown_signal().fuse());
    let mut stop = shutdown_requested.fuse();
    let accept = || async {
        match &listener {
            Some(listener) => listener.accept().await,
            None => std::future::pending().await,
        }
    };
    let mut connection = Box::pin(accept().fuse());
    let mut driver_finished = false;
    let result: Result<()> = async {
        loop {
            futures_util::select_biased! {
                signal = &mut shutdown => { signal.context("listen for Ctrl-C")?; break; },
                _ = stop => break,
                result = (&mut driver).fuse() => {
                    driver_finished = true;
                    result.context("model controller stopped")?;
                    anyhow::bail!("model controller stopped unexpectedly");
                },
                result = async { match &mut terminal {
                    Some(terminal) => terminal.await,
                    None => std::future::pending().await,
                }}.fuse() => {
                    terminal = None;
                    if let Err(error) = result.map_err(|error| anyhow::anyhow!("terminal task stopped: {error}")).and_then(|result| result) {
                        log::warn!("terminal_closed error={error:#}");
                        if listener.is_none() { return Err(error); }
                    }
                    if listener.is_none() { break; }
                },
                accepted = &mut connection => {
                    let (stream, _) = accepted.context("accept HTTP connection")?;
                    connection.set(accept().fuse());
                    let peer = LocalSocket::new(stream.clone());
                    let controller = controller.clone();
                    clumsy_runtime::spawn(async move {
                        let handler = service_fn(move |request| {
                            let controller = controller.clone(); let peer = peer.clone();
                            async move {
                                let response = observability::trace("http.request", async {
                                    routes::handle(request, controller, peer, api_key.as_ref()).await.unwrap_or_else(|error| {
                                        log::debug!("http_request_rejected status={} code={}", error.status.as_u16(), error.code);
                                        error.response()
                                    })
                                }).await;
                                Ok::<_, Infallible>(response)
                            }
                        });
                        if let Err(error) = http1::Builder::new().half_close(true).timer(HyperTimer).header_read_timeout(Duration::from_secs(10))
                            .max_header_size(16384).serve_connection(HyperStream::new(stream), handler).await {
                            log::debug!("http_connection_ended error={error}");
                        }
                    }).detach();
                },
            }
        }
        if options.no_http && controller.state() == "error" {
            anyhow::bail!("inference service stopped after an error; see the diagnostics");
        }
        Ok(())
    }.await;
    if let Some(terminal) = terminal {
        let _ = terminal.cancel().await;
    }
    let _ = driver_stop.send(());
    if !driver_finished {
        driver.await.context("model controller shutdown")?;
    }
    log::info!("server_shutdown accepted_requests={}", controller.transports.get());
    result
}

async fn shutdown_signal() -> std::io::Result<()> {
    #[cfg(unix)]
    {
        clumsy_runtime::signal::ctrl_c().await
    }
    #[cfg(not(unix))]
    {
        // Keep the platform's default Ctrl-C disposition.
        std::future::pending().await
    }
}

async fn resolve_source(profile: &profiles::Profile, service: &Service) -> Result<PretrainedSource> {
    let options = &profile.options;
    PretrainedSource::resolve(
        &options.model,
        PretrainedOptions {
            revision: options.revision.clone(),
            subfolder: options.subfolder.clone(),
            cache_dir: options.cache_dir.clone(),
            local_files_only: options.offline,
            progress: Some(service.progress.clone()),
            hub_runtime: HubRuntime::CurrentTokio,
            ..Default::default()
        },
    )
    .await
}

/// Resolve a named adapter beside its model: the same cache, offline setting and
/// progress handle, at its own revision.
async fn resolve_adapter(
    adapter: &str,
    revision: Option<&str>,
    cache_dir: Option<&Path>,
    offline: bool,
    progress: LoadProgress,
) -> Result<AdapterSource> {
    progress.stage("resolving_adapter");
    AdapterSource::resolve(
        adapter,
        PretrainedOptions {
            revision: revision.unwrap_or("main").to_owned(),
            cache_dir: cache_dir.map(Path::to_path_buf),
            local_files_only: offline,
            progress: Some(progress),
            hub_runtime: HubRuntime::CurrentTokio,
            ..Default::default()
        },
    )
    .await
    .with_context(|| format!("resolve adapter {adapter}"))
}

/// A local source keeps its meaning from another working directory.
fn source_identity(source: &str) -> Result<String> {
    let path = Path::new(source);
    Ok(if path.is_file() || path.is_dir() {
        std::env::current_dir()?.join(path).to_string_lossy().into_owned()
    } else {
        source.to_owned()
    })
}

async fn load_and_generate(
    profile: &profiles::Profile,
    prepared_source: Option<Box<PretrainedSource>>,
    save_profile: bool,
    service: Rc<Service>,
    models: Rc<RefCell<profiles::models::Registry>>,
) -> Result<()> {
    let options = &profile.options;
    let (generator, receiver, recipe, generation_defaults, effective, adapter_commit) =
        observability::trace("inference.load", async {
            // The adapter is checked before this load resolves its model, so a refusal
            // costs no base acquisition. A split GGUF set arrives already opened.
            let adapter = match &options.adapter {
                Some(adapter) => Some(
                    resolve_adapter(
                        adapter,
                        options.adapter_revision.as_deref(),
                        options.cache_dir.as_deref(),
                        options.offline,
                        service.progress.clone(),
                    )
                    .await?,
                ),
                None => None,
            };
            let source = match prepared_source {
                Some(source) => *source,
                None => resolve_source(profile, &service).await?,
            };
            let config = source.config();
            service.configuration.borrow_mut()["capabilities"] = configuration::capabilities(config);
            let kv_format = config.capabilities().resolve_kv_format(
                options.kv_format.or(options.images.then_some(KvFormat::Bf16)),
                clumsy_nn::LoadMode::Inference,
            )?;
            let resolved_revision = source.resolved_revision().map(str::to_owned);
            ensure!(
                config.capabilities().generation,
                "serving is not supported for {}",
                config.architecture()
            );
            let context = options
                .max_seq_len
                .map(|context| context as usize)
                .unwrap_or_else(|| configuration::LoadOptions::automatic_context_capacity(config.max_seq_len()));
            ensure!(
                context > 1 && context <= config.max_seq_len(),
                "context capacity must be at least two and fit the model position range"
            );
            service.max_seq_len.set(context);
            let vocab_size = config.vocab_size();
            let model_max_seq_len = config.max_seq_len();
            let tokenizer = Rc::new(match &options.chat_assets {
                Some(directory) => ChatTokenizer::load(directory)
                    .with_context(|| format!("load chat assets from {}", directory.display()))?,
                None => source.load_chat_tokenizer().await.context(
                    "load model chat assets; use --chat-assets DIR for a separate tokenizer/template directory",
                )?,
            });
            let lanes = DecoderConfig {
                lane_count: options.lanes,
                max_seq_len: context as u32,
                max_cache_bytes: options.max_cache_bytes.unwrap_or(u64::MAX),
                max_host_bytes: options.host_cache_budget(),
                cache_mode: options.cache_mode,
                host_backup_policy: options.host_backup_policy,
                ..Default::default()
            };
            let generation_defaults = profile.generation(&source).await?;
            let sampling = profile.requested_generation(generation_defaults)?;
            let plan = source
                .model_load_plan(
                    ModelLoadOptions {
                        images: options.images.then(Default::default),
                        lanes: Some(lanes),
                        placement_profile: Some(profile.placement.clone()),
                        kv_format: Some(kv_format),
                        weight_streaming: options.weight_streaming()?,
                        phase_memory: options.phase_memory,
                        tuning_profile: service.tuning.profile(),
                        adapter: adapter.clone(),
                        drafting: options.drafting(),
                        draft_model: options.spec_draft_model.clone(),
                        ..Default::default()
                    },
                )
                .await?;
            if service.tuning.active() {
                let mut workload = json!({
                    "source": source_identity(&options.model)?, "revision": resolved_revision,
                    "subfolder": options.subfolder,
                    "metadata": plan.source_metadata()?,
                    "kv_format": kv_format.to_string(), "images": options.images,
                    "weight_budget_mib": options.weight_budget_mib,
                    "weight_slots": options.weight_slots,
                    "host_weight_budget_mib": options.host_weight_budget_mib,
                    "disk_weights": options.disk_weights,
                });
                // Adapted projections run more operations than their base, so the adapter
                // belongs to the identity. Without one the key is absent and the identity
                // is that of the model alone. A profile holds one history: the same base
                // under another adapter, or under none, replaces it.
                if let (Some(named), Some(adapter)) = (&options.adapter, &adapter) {
                    workload["adapter"] = json!({
                        "source": source_identity(named)?, "revision": adapter.resolved_revision(),
                        "rank": adapter.file().rank(), "modules": adapter.file().modules(),
                    });
                }
                service.tuning.configure(&workload, profile.directory())?;
            }
            let disk_cache = if options.cache_mode == clumsy_transformer::decoder::CacheMode::Disk {
                Some(clumsy_transformer::decoder::DiskCacheConfig {
                    directory: options.disk_cache_dir.clone().context("disk cache directory missing")?,
                    capacity_bytes: options.max_disk_bytes.context("disk cache capacity missing")?,
                    capacity_files: options.max_disk_files,
                    host_bytes: lanes.host_capacity(0)?,
                    namespace: format!("{}:{}", plan.disk_cache_identity().await?, options.device),
                })
            } else { None };
            let recipe = Rc::new(residency::Recipe {
                plan, disk_cache, device: options.device, tokenizer, sampling, vocab_size,
                model_max_seq_len, prefill_chunk_size: options.prefill_chunk_size,
                generation_limits: clumsy_transformer::decoder::GenerationLimits {
                    max_batch_tokens: options.max_batch_tokens,
                    max_queued_tokens: options.max_queued_tokens,
                    ..Default::default()
                },
            });
            let (generator, receiver) = recipe.load(&service).await?;
            let tools_protocol = service.ready()?.tools;
            let tools_error = service.require_tools().err();
            let tools_supported = tools_error.is_none();
            let mut available_tools = vec![json!({"type":"text_artifact","max_title_bytes":tools::MAX_TITLE_BYTES,"max_text_bytes":tools::MAX_TEXT_BYTES})];
            if cfg!(feature="image-io") && service.can_release.get() {
                available_tools.push(json!({"type":"image_generation","size":tools::image::SIZE,"max_tool_calls":tools::image::MAX_CALLS,
                    "tool_residency":"release_replay","requires_configured_image_pipeline":true}));
            }
            service.configuration.borrow_mut()["capabilities"]["tools"] = json!({
                "supported":tools_supported,"protocol":if tools_protocol {Some("qwen3_xml")} else {None},
                "available":available_tools,
                "default_max_tool_calls":tools::DEFAULT_CALLS,"max_tool_calls":tools::MAX_CALLS,"images":false,
                "client_functions":{"supported":tools_protocol,"strict":false,"parallel":true,
                    "max_definitions":tools::client::MAX_FUNCTIONS,"default_max_tool_calls":tools::MAX_CALLS,
                    "endpoints":["responses","chat/completions"],"result_content":["text"]},
                "residency":{"default":"resident","release_replay":service.can_release.get(),"continuation":"transcript_replay",
                    "reason":if service.can_release.get(){Value::Null}else{json!("Requires one lane, text-only loading and resident weights on one execution owner")}},
                "reason":tools_error.map(|error| error.message)
            });
            service.configuration.borrow_mut()["capabilities"]["image_input"] = json!({
                "supported": generator.image_input().is_some() && cfg!(feature="image-io"),
                "max_images": 1,
                "formats": ["image/png", "image/jpeg", "image/webp"],
                "max_encoded_bytes": media::MAX_ENCODED_BYTES,
                "max_checkpoint_bytes": generator.backing_store().host_usage().capacity_bytes,
                "reason": if generator.image_input().is_some() { Value::Null } else { json!("Reload with images enabled to attach an image") }
            });
            let effective = profile.effective(
                context,
                generator.backing_store().host_usage().capacity_bytes,
                kv_format,
                sampling,
                resolved_revision,
                generator.placement().report()?,
                adapter.as_ref(),
            );
            let adapter_commit = adapter
                .as_ref()
                .and_then(|adapter| adapter.resolved_revision())
                .map(str::to_owned);
            Ok::<_, anyhow::Error>((
                generator,
                receiver,
                recipe,
                generation_defaults,
                effective,
                adapter_commit,
            ))
        })
        .await?;
    *service.reload.borrow_mut() = Some(recipe);
    let saved = observability::trace("inference.profile.save", async {
        profile.save(generation_defaults, save_profile)
    })
    .await?;
    {
        let mut configuration = service.configuration.borrow_mut();
        configuration["saved"] = json!(saved);
        configuration["effective"] = effective;
    }
    // Registration follows successful numerical admission and profile saving,
    // just like existing launch defaults. Failed first loads leave no new record.
    let source = profiles::catalog::SourceRequest {
        model: options.model.clone(),
        revision: Some(
            service
                .progress
                .snapshot()
                .revision
                .unwrap_or_else(|| options.revision.clone()),
        ),
        subfolder: Some(options.subfolder.clone()),
        chat_assets: options.chat_assets.clone(),
        cache_dir: options.cache_dir.clone(),
        offline: options.offline,
        adapter: options.adapter.clone(),
        adapter_revision: options.adapter_revision.clone(),
    };
    let source = profiles::catalog::Selection::resolve(service.profiles_root.as_deref(), &source)?.request()?;
    models
        .borrow_mut()
        .record_loaded(
            &service.model,
            source,
            adapter_commit,
            options.images,
            service.configuration.borrow()["capabilities"].clone(),
        )
        .context("register loaded model")?;
    service.mark_ready();
    log::info!(
        "server_ready model={} lanes={} context={} request_capacity={} startup_ms={}",
        service.model,
        service.lanes,
        service.max_seq_len.get(),
        service.capacity,
        service.started.elapsed().as_millis()
    );
    engine::generate(generator, receiver, service).await
}

async fn body(request: Request<Incoming>) -> std::result::Result<hyper::body::Bytes, ApiError> {
    body_limit(request, BODY_LIMIT).await
}
async fn body_limit(request: Request<Incoming>, limit: usize) -> std::result::Result<hyper::body::Bytes, ApiError> {
    clumsy_runtime::time::timeout(
        Duration::from_secs(10),
        Limited::new(request.into_body(), limit).collect(),
    )
    .await
    .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "request_timeout", "request body timed out"))?
    .map_err(|error| {
        ApiError::new(
            if error.is::<http_body_util::LengthLimitError>() {
                StatusCode::PAYLOAD_TOO_LARGE
            } else {
                StatusCode::BAD_REQUEST
            },
            "invalid_body",
            error.to_string(),
        )
    })
    .map(|body| body.to_bytes())
}
fn validate_browser_request(request: &Request<Incoming>) -> std::result::Result<(), ApiError> {
    let host = request
        .headers()
        .get(hyper::header::HOST)
        .and_then(|host| host.to_str().ok())
        .ok_or_else(|| ApiError::invalid("host", "a Host header is required"))?;
    let authority: hyper::http::uri::Authority = host
        .parse()
        .map_err(|_| ApiError::invalid("host", "invalid Host header"))?;
    let name = authority.host().trim_start_matches('[').trim_end_matches(']');
    if !name.eq_ignore_ascii_case("localhost") && name.parse::<std::net::IpAddr>().is_err() {
        return Err(ApiError::new(
            StatusCode::MISDIRECTED_REQUEST,
            "invalid_host",
            "use localhost or a literal IP address for this local server",
        ));
    }
    if let Some(origin) = request.headers().get(hyper::header::ORIGIN) {
        let origin = origin.to_str().ok().and_then(|value| value.parse::<hyper::Uri>().ok());
        if origin.as_ref().is_none_or(|origin| {
            origin.scheme_str() != Some("http")
                || origin
                    .authority()
                    .is_none_or(|value| !value.as_str().eq_ignore_ascii_case(host))
        }) {
            return Err(ApiError::new(
                StatusCode::FORBIDDEN,
                "foreign_origin",
                "browser requests must come from this server's origin",
            ));
        }
    }
    if request.method() == Method::POST {
        let content_type = request
            .headers()
            .get(hyper::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let expected = if matches!(
            request.uri().path(),
            "/v1/images/edits"
                | "/api/openai/images/edits"
                | "/api/openai/v1/images/edits"
                | "/v1/audio/transcriptions"
                | "/api/openai/audio/transcriptions"
                | "/api/openai/v1/audio/transcriptions"
        ) {
            "multipart/form-data"
        } else {
            "application/json"
        };
        if !content_type.eq_ignore_ascii_case(expected) {
            return Err(ApiError::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_content_type",
                format!("this POST route requires Content-Type: {expected}"),
            ));
        }
    }
    Ok(())
}
fn json_response(status: StatusCode, value: Value) -> Response<ResponseBody> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(ResponseBody::full(Bytes::from(value.to_string())))
        .expect("fixed response headers")
}
#[cfg(test)]
mod tests;
