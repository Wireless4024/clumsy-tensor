//! Model load intent shared by CLI adaptation, profile merging and JSON requests.
//! Transport options and readiness stay with the server; automatic values remain
//! unresolved until a source supplies its architecture and context limits.
use super::tuning::Options as TuningOptions;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    LoadMode,
    PlacementProfile,
};
use clumsy_tensor::DeviceSelector;
use clumsy_transformer::{
    ModelLoadOptions,
    TransformerConfig,
    WeightSource,
    WeightStreaming,
    decoder::{
        CacheBudget,
        CacheMode,
        GenerationLimits,
        HostBackupPolicy,
        KvFormat,
    },
};
use serde::{
    Deserialize,
    Deserializer,
    Serialize,
    Serializer,
};
use serde_json::{
    Value,
    json,
};
use std::path::PathBuf;

pub(super) const MAX_MODEL_ID_BYTES: usize = 4096;

pub(super) fn split_source(model: &str, subfolder: &str) -> Option<PathBuf> {
    #[cfg(feature = "ggml")]
    {
        let path = std::path::Path::new(model);
        let selected = if path.is_dir() {
            path.join(subfolder)
        } else {
            path.to_path_buf()
        };
        (!selected.is_dir()
            && selected
                .to_str()
                .and_then(clumsy_transformer::pretrained::GgufSplit::select)
                .is_some())
        .then_some(selected)
    }
    #[cfg(not(feature = "ggml"))]
    {
        let _ = (model, subfolder);
        None
    }
}

/// Validate public identity before model replacement and when reading records.
pub(super) fn validate_model_id(id: &str) -> Result<()> {
    ensure!(
        !id.trim().is_empty() && id.len() <= MAX_MODEL_ID_BYTES && !id.chars().any(char::is_control),
        "model ID must be nonblank, at most {MAX_MODEL_ID_BYTES} bytes and contain no control characters"
    );
    Ok(())
}

/// Public ID of a source that names none. An adapted model is not its base, so
/// both sources name it and neither registration replaces the other.
pub(super) fn default_model_id(model: &str, adapter: Option<&str>) -> String {
    match adapter {
        Some(adapter) => format!("{model}+{adapter}"),
        None => model.to_owned(),
    }
}

/// A request supplies the authoritative source. Saved source metadata can supply
/// revision/subfolder preferences, but must never redirect this path or Hub ID.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct LoadRequest {
    #[schemars(length(min = 1), title = "Model source", extend("x-hidden" = true))]
    pub model: String,
    /// Enable image attachments for a supported vision model. This uses additional
    /// memory. Leave off for text-only conversations.
    #[serde(default)]
    #[schemars(title = "Load image input")]
    pub images: bool,
    #[serde(default)]
    #[schemars(title = "Model settings", extend("x-group" = true))]
    pub overrides: Overrides,
    /// Optional tokenizer and chat assets on the server.
    #[schemars(extend("x-null" = super::schema::null_unset(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub chat_assets: Option<PathBuf>,
    /// PEFT LoRA adapter applied to the model at load: a directory or factor file on
    /// the server, or a Hub repository ID. It shares the model's cache and offline
    /// setting, and is never read from saved preferences.
    #[schemars(length(min = 1), title = "LoRA adapter", extend("x-null" = super::schema::null_unset(), "x-widget" = "source", "x-source-scope" = "all"))]
    pub adapter: Option<String>,
    /// Hub revision of the adapter; main when omitted.
    #[schemars(length(min = 1), title = "Adapter revision", extend("x-null" = super::schema::null_unset()))]
    pub adapter_revision: Option<String>,
    /// Leave inherited to use hf-hub's normal cache and environment settings.
    #[schemars(extend("x-null" = super::schema::null_unset()))]
    pub cache_dir: Option<PathBuf>,
    #[serde(default)]
    pub offline: bool,
    #[schemars(extend("x-null" = super::schema::null_unset()))]
    pub served_model_name: Option<String>,
    /// Temporary model sampling defaults; per-turn options can still override them.
    #[schemars(extend("x-null" = super::schema::null_inherit()))]
    pub generation: Option<GenerationRequest>,
}

/// Request typos must fail even though stored generation files allow extra
/// model-specific fields. Seed belongs to individual generation requests.
#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct GenerationRequest {
    #[schemars(range(min = 0))]
    pub temperature: f64,
    #[schemars(range(max = 1), extend("exclusiveMinimum" = 0))]
    pub top_p: f64,
}

/// What proposes tokens ahead of the model during generation. The model checks
/// every proposal, so a drafter proposes and never decides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub(super) enum SpecType {
    /// The draft model when one is named, else the checkpoint's own drafting
    /// head, when the load can use it.
    #[default]
    Auto,
    /// No drafter; a head in the checkpoint is not loaded.
    None,
    /// The checkpoint's multi-token prediction head; loading fails without
    /// one, and with KV backed by the host or disk, where no request drafts.
    DraftMtp,
    /// A DSpark draft model, named by the draft model option; loading fails
    /// without one, and with KV backed by the host or disk.
    DraftDspark,
}

/// Missing fields inherit. Null resets context, KV, placement, streaming, tuning and
/// phase policy; nonnullable scalar overrides reject it rather than silently inherit.
#[derive(Debug, Default, Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Overrides {
    #[serde(deserialize_with = "provided")]
    #[schemars(title = "Workload tuning", extend("x-widget" = "json", "x-null" = super::schema::null_default()))]
    pub tuning: Option<Option<TuningOptions>>,
    #[serde(deserialize_with = "provided")]
    #[schemars(title = "Phase memory", extend("x-widget" = "json", "x-null" = super::schema::null_default()))]
    pub phase_memory: Option<Option<clumsy_nn::resource::MemoryPolicy>>,
    #[serde(deserialize_with = "text::provided")]
    #[schemars(schema_with = "super::schema::device")]
    pub device: Option<DeviceSelector>,
    #[serde(deserialize_with = "provided")]
    #[schemars(range(min = 2), title = "Context capacity", extend("x-null" = super::schema::null_automatic(), "x-automatic" = "default_max_seq_len"))]
    pub max_seq_len: Option<Option<u32>>,
    #[serde(deserialize_with = "text::nullable")]
    #[schemars(schema_with = "super::schema::kv", extend("x-null" = super::schema::null_automatic()))]
    pub kv_format: Option<Option<KvFormat>>,
    /// Shared encoded KV and recurrent backing; null selects automatic sizing.
    #[serde(deserialize_with = "provided")]
    #[schemars(range(min = 1), title = "Resident cache bytes", extend("x-null" = super::schema::null_automatic()))]
    pub max_cache_bytes: Option<Option<u64>>,
    /// Host snapshot payload; null uses the text/image default. Zero disables copies.
    #[serde(deserialize_with = "provided")]
    #[schemars(title = "Host cache bytes", extend("x-null" = super::schema::null_automatic()))]
    pub max_host_bytes: Option<Option<u64>>,
    #[serde(deserialize_with = "provided")]
    #[schemars(title = "Disk cache directory", extend("x-null" = super::schema::null_clear()))]
    pub disk_cache_dir: Option<Option<PathBuf>>,
    /// Disk cache mode requires a positive payload limit. Null clears this limit.
    #[serde(deserialize_with = "provided")]
    #[schemars(range(min = 1), title = "Disk cache payload bytes", extend("x-null" = super::schema::null_clear()))]
    pub max_disk_bytes: Option<Option<u64>>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "usize", range(min = 1), title = "Disk cache payload files")]
    pub max_disk_files: Option<usize>,
    #[serde(deserialize_with = "text::provided")]
    #[schemars(schema_with = "super::schema::cache_mode")]
    pub cache_mode: Option<CacheMode>,
    #[serde(deserialize_with = "text::provided")]
    #[schemars(schema_with = "super::schema::host_backup_policy")]
    pub host_backup_policy: Option<HostBackupPolicy>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "usize", range(min = 1))]
    pub max_batch_tokens: Option<usize>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "usize", range(min = 1))]
    pub max_queued_tokens: Option<usize>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "u32", range(min = 1))]
    pub lanes: Option<u32>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "usize", range(min = 1))]
    pub prefill_chunk_size: Option<std::num::NonZeroUsize>,
    #[serde(deserialize_with = "provided")]
    #[schemars(schema_with = "super::schema::spec_type")]
    pub spec_type: Option<SpecType>,
    /// Most tokens the drafter proposes per round. Unset, a DSpark draft model
    /// proposes 4 (at most its block size), a Qwen3.5 MTP head or a Gemma 4
    /// assistant 2; a SmolLM3 MTP head always proposes 1.
    #[serde(deserialize_with = "provided")]
    #[schemars(
        with = "usize",
        range(min = 1, max = clumsy_transformer::DraftOptions::MAX_TOKENS),
        title = "Draft tokens per round"
    )]
    pub spec_draft_n_max: Option<usize>,
    /// Local draft model: a DSpark draft model directory, or a dense
    /// safetensors file, index or directory whose MTP head drafts for a model
    /// that carries none, such as a GGUF file. Null removes it.
    #[serde(deserialize_with = "provided")]
    #[schemars(title = "Draft model", extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))]
    pub spec_draft_model: Option<Option<PathBuf>>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "u32", range(min = 1))]
    pub compaction_max_tokens: Option<u32>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "String", length(min = 1))]
    pub revision: Option<String>,
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "String")]
    pub subfolder: Option<String>,
    /// Compact weight blocks in whole MiB, or zero to disable packing.
    /// For fixed or fractional-MiB blocks, see placement.weight_blocks instead.
    #[serde(deserialize_with = "provided")]
    #[schemars(with = "u64", range(max = isize::MAX as u64 / (1024 * 1024)), extend("x-unit" = "MiB"))]
    pub weight_block_mib: Option<u64>,
    #[serde(deserialize_with = "provided")]
    #[schemars(extend("x-widget" = "json", "x-null" = super::schema::null_default()))]
    pub placement: Option<Option<PlacementOverride>>,
    #[schemars(with = "Option<Streaming>", extend("x-widget" = "json", "x-null" = super::schema::null_clear()))]
    pub weight_streaming: StreamingOverrides,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub(super) enum PlacementOverride {
    Inline(String),
    Profile(PlacementProfile),
}

/// Stored and JSON-request streaming policies use one tagged source choice.
/// CLI flags can override its budget, slots or source independently.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Streaming {
    Disk {
        #[schemars(range(min = 1, max = isize::MAX as u64 / (1024 * 1024)))]
        budget_mib: u64,
        #[schemars(range(min = 2, max = 1024))]
        slots: u32,
    },
    Pinned {
        #[schemars(range(min = 1, max = isize::MAX as u64 / (1024 * 1024)))]
        budget_mib: u64,
        #[schemars(range(min = 2, max = 1024))]
        slots: u32,
        #[schemars(range(min = 1, max = isize::MAX as u64 / (1024 * 1024)))]
        host_budget_mib: u64,
    },
}

#[derive(Debug, Default)]
pub(super) struct StreamingOverrides {
    pub reset: bool,
    pub budget_mib: Option<u64>,
    pub slots: Option<u32>,
    pub source: Option<StreamingSource>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum StreamingSource {
    Disk,
    Pinned { budget_mib: u64 },
}

impl<'de> Deserialize<'de> for StreamingOverrides {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Ok(match Option::<Streaming>::deserialize(deserializer)? {
            None => Self {
                reset: true,
                ..Self::default()
            },
            Some(policy) => {
                let (budget, slots, source) = policy.parts();
                Self {
                    reset: false,
                    budget_mib: Some(budget),
                    slots: Some(slots),
                    source: Some(source),
                }
            }
        })
    }
}

impl Streaming {
    fn parts(&self) -> (u64, u32, StreamingSource) {
        match *self {
            Self::Disk { budget_mib, slots } => (budget_mib, slots, StreamingSource::Disk),
            Self::Pinned {
                budget_mib,
                slots,
                host_budget_mib,
            } => (
                budget_mib,
                slots,
                StreamingSource::Pinned {
                    budget_mib: host_budget_mib,
                },
            ),
        }
    }

    pub(super) fn apply(&self, options: &mut LoadOptions) {
        let (budget, slots, source) = self.parts();
        options.weight_budget_mib = Some(budget);
        options.weight_slots = slots;
        options.set_weight_source(source);
    }
}

impl Overrides {
    pub(super) fn apply(&self, options: &mut LoadOptions) {
        if let Some(value) = self.tuning {
            options.tuning = value.unwrap_or_default();
        }
        if let Some(value) = self.phase_memory {
            options.phase_memory = value.unwrap_or_default();
        }
        if let Some(value) = self.device {
            options.device = value;
        }
        if let Some(value) = self.max_seq_len {
            options.max_seq_len = value;
        }
        if let Some(value) = self.kv_format {
            options.kv_format = value;
        }
        if let Some(value) = self.max_cache_bytes {
            options.max_cache_bytes = value;
        }
        if let Some(value) = self.max_host_bytes {
            options.max_host_bytes = value;
        }
        if let Some(value) = &self.disk_cache_dir {
            options.disk_cache_dir = value.clone();
        }
        if let Some(value) = self.max_disk_bytes {
            options.max_disk_bytes = value;
        }
        if let Some(value) = self.max_disk_files {
            options.max_disk_files = value;
        }
        if let Some(value) = self.cache_mode {
            options.cache_mode = value;
        }
        if let Some(value) = self.host_backup_policy {
            options.host_backup_policy = value;
        }
        if let Some(value) = self.max_batch_tokens {
            options.max_batch_tokens = value;
        }
        if let Some(value) = self.max_queued_tokens {
            options.max_queued_tokens = value;
        }
        if let Some(value) = self.lanes {
            options.lanes = value;
        }
        if let Some(value) = self.prefill_chunk_size {
            options.prefill_chunk_size = value;
        }
        if let Some(value) = self.spec_type {
            options.spec_type = value;
        }
        if let Some(value) = self.spec_draft_n_max {
            options.spec_draft_n_max = Some(value);
        }
        if let Some(value) = &self.spec_draft_model {
            options.spec_draft_model = value.clone();
        }
        if let Some(value) = self.compaction_max_tokens {
            options.compaction_max_tokens = value;
        }
        if let Some(value) = &self.revision {
            options.revision.clone_from(value);
        }
        if let Some(value) = &self.subfolder {
            options.subfolder.clone_from(value);
        }
        if let Some(value) = self.weight_block_mib {
            options.weight_block_mib = value;
        }
        let streaming = &self.weight_streaming;
        if streaming.reset {
            options.weight_budget_mib = None;
            options.weight_slots = 2;
            options.disk_weights = false;
            options.host_weight_budget_mib = None;
        }
        if let Some(value) = streaming.budget_mib {
            options.weight_budget_mib = Some(value);
        }
        if let Some(value) = streaming.slots {
            options.weight_slots = value;
        }
        if let Some(value) = streaming.source {
            options.set_weight_source(value);
        }
    }
}

/// Merged intent, before model-dependent context/KV resolution. These defaults
/// also supply the CLI's help/default values; parsing alone never selects which
/// saved fields an invocation overrides.
#[derive(Debug)]
pub(super) struct LoadOptions {
    pub tuning: TuningOptions,
    pub phase_memory: clumsy_nn::resource::MemoryPolicy,
    pub model: String,
    pub images: bool,
    pub chat_assets: Option<PathBuf>,
    pub adapter: Option<String>,
    pub adapter_revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
    pub served_model_name: Option<String>,
    pub device: DeviceSelector,
    pub max_seq_len: Option<u32>,
    pub kv_format: Option<KvFormat>,
    pub max_cache_bytes: Option<u64>,
    pub max_host_bytes: Option<u64>,
    pub disk_cache_dir: Option<PathBuf>,
    pub max_disk_bytes: Option<u64>,
    pub max_disk_files: usize,
    pub cache_mode: CacheMode,
    pub host_backup_policy: HostBackupPolicy,
    pub max_batch_tokens: usize,
    pub max_queued_tokens: usize,
    pub lanes: u32,
    pub prefill_chunk_size: std::num::NonZeroUsize,
    pub spec_type: SpecType,
    /// `None` leaves the count to the drafter, as
    /// [`clumsy_transformer::DraftOptions::max_tokens`] describes.
    pub spec_draft_n_max: Option<usize>,
    pub spec_draft_model: Option<PathBuf>,
    pub compaction_max_tokens: u32,
    pub revision: String,
    pub subfolder: String,
    pub weight_block_mib: u64,
    pub weight_budget_mib: Option<u64>,
    pub weight_slots: u32,
    pub host_weight_budget_mib: Option<u64>,
    pub disk_weights: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            tuning: Default::default(),
            phase_memory: Default::default(),
            model: String::new(),
            images: false,
            chat_assets: None,
            adapter: None,
            adapter_revision: None,
            cache_dir: None,
            offline: false,
            served_model_name: None,
            device: DeviceSelector::Cpu,
            max_seq_len: None,
            kv_format: None,
            max_cache_bytes: None,
            max_host_bytes: None,
            disk_cache_dir: None,
            max_disk_bytes: None,
            max_disk_files: clumsy_transformer::decoder::DiskCacheConfig::DEFAULT_CAPACITY_FILES,
            cache_mode: CacheMode::Host,
            host_backup_policy: HostBackupPolicy::Early,
            max_batch_tokens: GenerationLimits::default().max_batch_tokens,
            max_queued_tokens: GenerationLimits::default().max_queued_tokens,
            lanes: 1,
            prefill_chunk_size: std::num::NonZeroUsize::new(512).unwrap(),
            spec_type: SpecType::Auto,
            spec_draft_n_max: None,
            spec_draft_model: None,
            // Leave room for template overhead and normal turns at the automatic
            // 4096-token context. The tokenizer still decides compaction support.
            compaction_max_tokens: 1024,
            revision: "main".into(),
            subfolder: String::new(),
            weight_block_mib: ModelLoadOptions::default().weight_block_bytes.unwrap_or(0) / (1024 * 1024),
            weight_budget_mib: None,
            weight_slots: 2,
            host_weight_budget_mib: None,
            disk_weights: false,
        }
    }
}

impl LoadOptions {
    /// Automatic context is a bounded starting point, while saved and explicit
    /// context values keep their intent and are validated against the model.
    pub(super) fn automatic_context_capacity(model_limit: usize) -> usize {
        4096.min(model_limit)
    }

    /// Whether this load's generator can run a drafted round. It runs none
    /// while its KV store has capacity off the device: a Disk store always has
    /// its file budget, and a Host store has the host budget, which may be zero.
    fn drafts(&self) -> bool {
        if !self.kv_format.is_none_or(KvFormat::supports_drafted_prefix) {
            return false;
        }
        match self.cache_mode {
            CacheMode::Resident => true,
            CacheMode::Host => self.host_cache_budget() == CacheBudget::Bytes(0),
            CacheMode::Disk => false,
        }
    }
    /// The drafting policy of the model load. `auto` loads no head for a
    /// generator that cannot draft.
    pub(super) fn drafting(&self) -> clumsy_transformer::DraftOptions {
        use clumsy_transformer::Drafter;
        let drafter = match self.spec_type {
            SpecType::Auto if self.drafts() => Drafter::Auto,
            SpecType::Auto | SpecType::None => Drafter::None,
            SpecType::DraftMtp => Drafter::Mtp,
            SpecType::DraftDspark => Drafter::Dspark,
        };
        clumsy_transformer::DraftOptions {
            drafter,
            max_tokens: self.spec_draft_n_max,
        }
    }
    pub(super) fn host_cache_budget(&self) -> CacheBudget {
        match (self.cache_mode, self.max_host_bytes) {
            (CacheMode::Resident, _) => CacheBudget::Bytes(0),
            (_, Some(bytes)) => CacheBudget::Bytes(bytes),
            (_, None) if self.images => CacheBudget::Bytes(super::media::MAX_CHECKPOINT_BYTES),
            (_, None) => CacheBudget::Automatic,
        }
    }
    pub(super) fn for_request(request: &LoadRequest) -> Self {
        Self {
            model: request.model.clone(),
            images: request.images,
            chat_assets: request.chat_assets.clone(),
            adapter: request.adapter.clone(),
            adapter_revision: request.adapter_revision.clone(),
            cache_dir: request.cache_dir.clone(),
            offline: request.offline,
            served_model_name: request.served_model_name.clone(),
            ..Self::default()
        }
    }

    /// The ID clients address this load by.
    pub(super) fn served_id(&self) -> String {
        match &self.served_model_name {
            Some(name) => name.clone(),
            None => default_model_id(&self.model, self.adapter.as_deref()),
        }
    }

    fn set_weight_source(&mut self, source: StreamingSource) {
        match source {
            StreamingSource::Disk => {
                self.disk_weights = true;
                self.host_weight_budget_mib = None;
            }
            StreamingSource::Pinned { budget_mib } => {
                self.disk_weights = false;
                self.host_weight_budget_mib = Some(budget_mib);
            }
        }
    }

    pub(super) fn validate(&self, overrides: &Overrides) -> Result<()> {
        self.tuning.validate()?;
        self.phase_memory.validate()?;
        ensure!(self.max_disk_files > 0, "disk cache file budget must be positive");
        ensure!(
            self.cache_mode != CacheMode::Disk
                || (self
                    .disk_cache_dir
                    .as_ref()
                    .is_some_and(|path| !path.as_os_str().is_empty())
                    && self.max_disk_bytes.is_some_and(|bytes| bytes > 0)),
            "disk cache mode requires disk_cache_dir and positive max_disk_bytes"
        );
        ensure!(
            self.phase_memory == Default::default() || self.weight_budget_mib.is_none(),
            "phase memory policy requires resident inference loading"
        );
        ensure!(!self.model.is_empty(), "model source must not be empty");
        validate_model_id(&self.served_id())?;
        ensure!(
            !self.images || cfg!(feature = "image-io"),
            "image loading requires the image-io build feature"
        );
        ensure!(
            !self.images || self.kv_format.is_none_or(|format| format == KvFormat::Bf16),
            "image conversations currently require BF16 KV; select bf16 or automatic"
        );
        ensure!(
            self.spec_draft_n_max
                .is_none_or(|count| (1..=clumsy_transformer::DraftOptions::MAX_TOKENS).contains(&count)),
            "spec_draft_n_max must be 1 to {}",
            clumsy_transformer::DraftOptions::MAX_TOKENS
        );
        ensure!(
            !matches!(self.spec_type, SpecType::DraftMtp | SpecType::DraftDspark) || self.drafts(),
            "spec_type draft-mtp and draft-dspark require non-FP8 KV without host or disk backing"
        );
        ensure!(
            self.spec_type != SpecType::DraftDspark || self.spec_draft_model.is_some(),
            "spec_type draft-dspark requires spec_draft_model, the DSpark draft model"
        );
        ensure!(
            self.spec_draft_model.as_ref().is_none_or(|path| {
                !path.as_os_str().is_empty() && self.spec_type != SpecType::None && self.drafts()
            }),
            "spec_draft_model requires a drafter and non-FP8 KV without host or disk backing"
        );
        ensure!(self.lanes > 0, "lanes must be positive");
        ensure!(
            self.max_cache_bytes.is_none_or(|bytes| bytes > 0),
            "resident cache budget must be positive"
        );
        ensure!(
            self.max_batch_tokens > 0 && self.max_queued_tokens > 0,
            "generation work and queue limits must be positive"
        );
        ensure!(
            self.compaction_max_tokens > 0,
            "compaction token allowance must be positive"
        );
        ensure!(
            self.max_seq_len.is_none_or(|context| context > 1),
            "context capacity must be at least two"
        );
        ensure!(
            self.weight_block_mib <= isize::MAX as u64 / (1024 * 1024),
            "weight block size must be addressable in MiB"
        );
        ensure!(
            overrides.weight_streaming.slots.is_none() || self.weight_budget_mib.is_some(),
            "explicit weight slots require a weight budget from the profile or request"
        );
        self.weight_streaming()?;
        Ok(())
    }

    pub(super) fn validate_capacity(&self, capacity: usize) -> Result<()> {
        ensure!(
            capacity >= self.lanes as usize && capacity <= 65536,
            "request capacity must cover the lane count and be at most 65536"
        );
        Ok(())
    }

    pub(super) fn weight_streaming(&self) -> Result<Option<WeightStreaming>> {
        ensure!(
            (2..=1024).contains(&self.weight_slots),
            "weight slots must be in 2..=1024"
        );
        ensure!(
            !self.disk_weights || self.host_weight_budget_mib.is_none(),
            "select either disk weights or a host weight budget, not both"
        );
        for budget in [self.weight_budget_mib, self.host_weight_budget_mib]
            .into_iter()
            .flatten()
        {
            ensure!(
                budget > 0 && budget <= isize::MAX as u64 / (1024 * 1024),
                "weight budgets must be positive addressable sizes in MiB"
            );
        }
        let Some(bytes) = self.weight_budget_mib else {
            ensure!(
                !self.disk_weights && self.host_weight_budget_mib.is_none() && self.weight_slots == 2,
                "weight slots and source retention require a weight budget"
            );
            return Ok(None);
        };
        let source = if self.disk_weights {
            WeightSource::Disk
        } else {
            WeightSource::Pinned {
                budget: self.host_weight_budget_mib.context(
                    "pinned streaming requires --host-weight-budget-mib; use --disk-weights for bounded disk staging",
                )? * 1024
                    * 1024,
            }
        };
        Ok(Some(WeightStreaming {
            budget_bytes: bytes * 1024 * 1024,
            slots: self.weight_slots as usize,
            source,
        }))
    }
}

pub(super) fn parse_phase_memory(value: &str) -> Result<clumsy_nn::resource::MemoryPolicy, String> {
    let policy: clumsy_nn::resource::MemoryPolicy = serde_json::from_str(value).map_err(|error| error.to_string())?;
    policy.validate().map_err(|error| error.to_string())?;
    Ok(policy)
}

/// Architecture/build admission facts, not a claim that every advertised choice
/// has run on the selected device. Native image/hardware constraints remain with
/// model loading and execution (for example, an attention tile must fit the
/// device's shared memory).
pub(super) fn capabilities(config: &TransformerConfig) -> Value {
    let capabilities = config.capabilities();
    let formats = [
        ("bf16", KvFormat::Bf16),
        ("fp8", KvFormat::Fp8),
        ("q8_0", KvFormat::Q8_0),
        ("turboquant:K:V", KvFormat::TurboQuant { k: 6, v: 4 }),
    ]
    .map(|(name, format)| {
        let result = capabilities.resolve_kv_format(Some(format), LoadMode::Inference);
        json!({"format": name, "allowed": result.is_ok(), "reason": result.err().map(|error| error.to_string())})
    });
    json!({
        "architecture": config.architecture(),
        "model_max_seq_len": config.max_seq_len(),
        "default_max_seq_len": LoadOptions::automatic_context_capacity(config.max_seq_len()),
        "generation": capabilities.generation,
        "resident_placement": capabilities.resident_placement,
        "packed_weights": capabilities.packed_weights,
        "streamed_weights": capabilities.streamed_weights,
        "adapters": capabilities.inference_adapters,
        "kv_formats": formats,
        "default_kv_format": capabilities.default_kv_format.to_string(),
        "default_image_kv_format": KvFormat::Bf16.to_string(),
        "turboquant_bits": {"min":1, "max":8},
        "build": {
            "image_io": cfg!(feature = "image-io"),
            "cpu":DeviceSelector::Cpu.is_compiled(),
            "cuda":DeviceSelector::Cuda(0).is_compiled(),
            "hip":DeviceSelector::Hip(0).is_compiled(),
            "ggml":KvFormat::Q8_0.is_compiled()
        },
        "device_validation": "required"
    })
}

/// Serde invokes this only for a present field; container/field defaults cover
/// omission. In particular, Some(None) retains an explicit JSON null.
pub(super) fn provided<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

/// Public selector spellings are Display/FromStr, not the Rust enum's Serde names.
pub(super) mod text {
    use super::*;
    pub fn serialize<T: std::fmt::Display, S: Serializer>(
        value: &Option<T>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.as_ref().map(ToString::to_string).serialize(serializer)
    }
    pub fn deserialize<'de, T: std::str::FromStr, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<T>, D::Error>
    where
        T::Err: std::fmt::Display,
    {
        Option::<String>::deserialize(deserializer)?
            .map(|value| value.parse().map_err(serde::de::Error::custom))
            .transpose()
    }
    pub fn provided<'de, T: std::str::FromStr, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<T>, D::Error>
    where
        T::Err: std::fmt::Display,
    {
        String::deserialize(deserializer)?
            .parse()
            .map(Some)
            .map_err(serde::de::Error::custom)
    }
    pub fn nullable<'de, T: std::str::FromStr, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<Option<T>>, D::Error>
    where
        T::Err: std::fmt::Display,
    {
        deserialize(deserializer).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tuning::Mode;

    #[test]
    fn automatic_context_is_bounded_and_host_backing_is_the_default() {
        let options = LoadOptions::default();
        assert_eq!(
            options.max_seq_len, None,
            "automatic intent stays unset until the model is inspected"
        );
        assert_eq!(options.compaction_max_tokens, 1024);
        assert_eq!(options.cache_mode, CacheMode::Host);
        assert_eq!(
            options.max_host_bytes, None,
            "the decoder owns the automatic host budget"
        );
        assert_eq!(options.host_cache_budget(), CacheBudget::Automatic);
        assert_eq!(options.drafting().drafter, clumsy_transformer::Drafter::None);
        for (model_limit, expected) in [(usize::MAX, 4096), (32768, 4096), (4096, 4096), (2048, 2048), (2, 2)] {
            assert_eq!(LoadOptions::automatic_context_capacity(model_limit), expected);
        }
    }

    #[test]
    fn a_head_loads_only_where_the_generator_can_draft() {
        use clumsy_transformer::Drafter;
        let options = |spec_type, cache_mode, max_host_bytes| LoadOptions {
            model: "owner/repository".into(),
            spec_type,
            cache_mode,
            max_host_bytes,
            ..Default::default()
        };
        let drafter =
            |spec_type, cache_mode, max_host_bytes| options(spec_type, cache_mode, max_host_bytes).drafting().drafter;
        assert_eq!(drafter(SpecType::Auto, CacheMode::Resident, None), Drafter::Auto);
        assert_eq!(drafter(SpecType::Auto, CacheMode::Host, None), Drafter::None);
        assert_eq!(drafter(SpecType::Auto, CacheMode::Host, Some(0)), Drafter::Auto);
        // A Disk store's capacity is its file budget, whatever the host budget.
        assert_eq!(drafter(SpecType::Auto, CacheMode::Disk, None), Drafter::None);
        assert_eq!(drafter(SpecType::Auto, CacheMode::Disk, Some(0)), Drafter::None);
        assert_eq!(drafter(SpecType::None, CacheMode::Resident, None), Drafter::None);
        assert_eq!(drafter(SpecType::DraftMtp, CacheMode::Resident, None), Drafter::Mtp);
        // An unset count is left for the load to settle by drafter.
        let counted = |spec_draft_n_max| LoadOptions {
            spec_draft_n_max,
            ..options(SpecType::Auto, CacheMode::Resident, None)
        };
        assert_eq!(counted(None).drafting().max_tokens, None);
        assert_eq!(counted(Some(3)).drafting().max_tokens, Some(3));
        counted(None).validate(&Overrides::default()).unwrap();
        assert!(counted(Some(0)).validate(&Overrides::default()).is_err());
        let strict = |cache_mode, max_host_bytes| {
            options(SpecType::DraftMtp, cache_mode, max_host_bytes).validate(&Overrides::default())
        };
        strict(CacheMode::Resident, None).unwrap();
        strict(CacheMode::Host, Some(0)).unwrap();
        let error = strict(CacheMode::Host, None).unwrap_err().to_string();
        assert!(error.contains("draft-mtp"), "{error}");
        let fp8 = |spec_type, donor: bool| LoadOptions {
            kv_format: Some(KvFormat::Fp8),
            spec_draft_model: donor.then(|| "head".into()),
            ..options(spec_type, CacheMode::Resident, None)
        };
        let automatic = fp8(SpecType::Auto, false);
        automatic.validate(&Overrides::default()).unwrap();
        assert_eq!(automatic.drafting().drafter, Drafter::None);
        for load in [
            fp8(SpecType::DraftMtp, false),
            fp8(SpecType::DraftDspark, true),
            fp8(SpecType::Auto, true),
        ] {
            let error = load.validate(&Overrides::default()).unwrap_err().to_string();
            assert!(error.contains("FP8"), "{error}");
        }
        let disk = LoadOptions {
            disk_cache_dir: Some("kv-files".into()),
            max_disk_bytes: Some(1 << 20),
            ..options(SpecType::DraftMtp, CacheMode::Disk, Some(0))
        };
        let error = disk.validate(&Overrides::default()).unwrap_err().to_string();
        assert!(error.contains("draft-mtp"), "{error}");
        LoadOptions {
            spec_type: SpecType::Auto,
            ..disk
        }
        .validate(&Overrides::default())
        .unwrap();
        // A draft model is a request to draft, so it needs a drafter and a generator that can.
        let attached = |spec_type, cache_mode| {
            LoadOptions {
                spec_draft_model: Some("head".into()),
                ..options(spec_type, cache_mode, None)
            }
            .validate(&Overrides::default())
        };
        attached(SpecType::Auto, CacheMode::Resident).unwrap();
        attached(SpecType::DraftMtp, CacheMode::Resident).unwrap();
        for (spec_type, cache_mode) in [(SpecType::None, CacheMode::Resident), (SpecType::Auto, CacheMode::Host)] {
            let error = attached(spec_type, cache_mode).unwrap_err().to_string();
            assert!(error.contains("spec_draft_model"), "{error}");
        }
        // The flag and the JSON override spell the value alike.
        // DSpark names its draft model and drafts under the same KV rule.
        assert!(
            options(SpecType::DraftDspark, CacheMode::Resident, None)
                .validate(&Overrides::default())
                .unwrap_err()
                .to_string()
                .contains("spec_draft_model")
        );
        attached(SpecType::DraftDspark, CacheMode::Resident).unwrap();
        assert!(attached(SpecType::DraftDspark, CacheMode::Host).is_err());
        assert_eq!(
            <SpecType as clap::ValueEnum>::from_str("draft-dspark", false).unwrap(),
            SpecType::DraftDspark
        );
        let flag = <SpecType as clap::ValueEnum>::from_str("draft-mtp", false).unwrap();
        let overrides: Overrides = serde_json::from_value(json!({"spec_type":"draft-mtp"})).unwrap();
        assert_eq!(
            (flag, overrides.spec_type),
            (SpecType::DraftMtp, Some(SpecType::DraftMtp))
        );
    }

    #[test]
    fn tuning_override_distinguishes_inheritance_reset_and_replacement() -> Result<()> {
        let stored: TuningOptions = serde_json::from_value(json!({
            "mode":"observe", "effort":"parameters",
            "max_cases":3, "max_tokens":1024, "max_lanes":2
        }))?;
        for (value, expected) in [
            (json!({}), stored),
            (json!({"tuning":null}), TuningOptions::default()),
            (
                json!({"tuning":{"mode":"prepare"}}),
                TuningOptions {
                    mode: Mode::Prepare,
                    ..TuningOptions::default()
                },
            ),
        ] {
            let overrides: Overrides = serde_json::from_value(value)?;
            let mut options = LoadOptions {
                tuning: stored,
                ..LoadOptions::default()
            };
            overrides.apply(&mut options);
            assert_eq!(options.tuning, expected);
        }
        Ok(())
    }

    #[test]
    fn load_validation_checks_the_effective_registered_id() -> Result<()> {
        for id in [
            String::new(),
            " ".into(),
            "with\nnewline".into(),
            "with\u{007f}control".into(),
            "x".repeat(MAX_MODEL_ID_BYTES + 1),
            "é".repeat(MAX_MODEL_ID_BYTES / 2 + 1),
        ] {
            let aliased = LoadOptions {
                model: "owner/repository".into(),
                served_model_name: Some(id.clone()),
                ..Default::default()
            };
            assert!(aliased.validate(&Overrides::default()).is_err(), "alias {id:?}");
            let implicit = LoadOptions {
                model: id.clone(),
                ..Default::default()
            };
            assert!(implicit.validate(&Overrides::default()).is_err(), "source ID {id:?}");
        }
        for id in [
            "ordinary model name".into(),
            "x".repeat(MAX_MODEL_ID_BYTES),
            "é".repeat(MAX_MODEL_ID_BYTES / 2),
        ] {
            LoadOptions {
                model: id,
                ..Default::default()
            }
            .validate(&Overrides::default())?;
        }
        // The alias supplies public identity; the source remains a loader input.
        LoadOptions {
            model: "x".repeat(MAX_MODEL_ID_BYTES + 1),
            served_model_name: Some("valid-alias".into()),
            ..Default::default()
        }
        .validate(&Overrides::default())?;
        Ok(())
    }
}
