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
    /// Only registry replay uses canonical, already classified source names.
    #[serde(skip)]
    pub registered: bool,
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

pub(super) const MAX_REQUESTS: usize = 65536;
pub(super) const MAX_MIB: u64 = isize::MAX as u64 / (1024 * 1024);
pub(super) const MIN_SLOTS: u32 = 2;
pub(super) const MAX_SLOTS: u32 = 1024;

// One declaration per persisted knob. CLI attributes precede the field;
// schema attributes describe the JSON override, not the on-disk snapshot.
// Missing overrides always inherit. Reset policies accept null as Default;
// value fields reject null, clear fields accept it. Count is optional in
// storage but cannot be cleared by JSON. Only the draft path uses CLI "".
macro_rules! load_policy {
    (
        reset { $( $(#[$policy_arg:meta])* $policy:ident: $policy_ty:ty; $(#[$policy_json:meta])* , )* }
        fields: $( $(#[$arg:meta])* $field:ident:
            $(value $value:ty = $default:expr;)? $(clear $clear:ty;)? $(count $count:ty;)?
            $(cli_filter($filter:expr))?
            input($parser:literal) $(#[$json:meta])* $(stored($stored:meta))? , )*
    ) => {
        #[derive(clap::Args)]
        pub(super) struct LoadFlags {
            $( $(#[$policy_arg])* $policy: Option<$policy_ty>, )*
            $(
                $(#[$arg])*
                #[arg(long)]
                $(#[arg(default_value_t = $default)])?
                $field: $($value)? $(Option<$clear>)? $(Option<$count>)?,
            )*
        }

        #[derive(Debug, Default, Deserialize, schemars::JsonSchema)]
        #[serde(default, deny_unknown_fields)]
        pub(super) struct Overrides {
            $( #[serde(deserialize_with = "provided")] $(#[$policy_json])* pub $policy: Option<Option<$policy_ty>>, )*
            $(
                #[serde(deserialize_with = $parser)]
                $(#[$json])*
                pub $field: Option<$($value)? $(Option<$clear>)? $($count)?>,
            )*
            #[serde(deserialize_with = "provided")]
            #[schemars(with = "String", length(min = 1))]
            pub revision: Option<String>,
            #[serde(deserialize_with = "provided")]
            #[schemars(with = "String")]
            pub subfolder: Option<String>,
            /// Compact weight blocks in whole MiB, or zero to disable packing.
            /// For fixed or fractional-MiB blocks, see placement.weight_blocks instead.
            #[serde(deserialize_with = "provided")]
            #[schemars(with = "u64", range(max = MAX_MIB), extend("x-unit" = "MiB"))]
            pub weight_block_mib: Option<u64>,
            #[serde(deserialize_with = "provided")]
            #[schemars(extend("x-widget" = "json", "x-null" = super::schema::null_default()))]
            pub placement: Option<Option<PlacementOverride>>,
            #[schemars(with = "Option<Streaming>", extend("x-widget" = "json", "x-null" = super::schema::null_clear()))]
            pub weight_streaming: StreamingOverrides,
        }

        /// Merged intent, before model-dependent context/KV resolution.
        #[derive(Debug)]
        pub(super) struct LoadOptions {
            pub default_id: String,
            pub images: bool,
            pub served_model_name: Option<String>,
            $( pub $policy: $policy_ty, )*
            $( pub $field: $($value)? $(Option<$clear>)? $(Option<$count>)?, )*
            pub weight_block_mib: u64,
            pub streaming: Option<Streaming>,
        }
        impl Default for LoadOptions {
            fn default() -> Self {
                Self {
                    default_id: String::new(), images: false, served_model_name: None,
                    $( $policy: Default::default(), )*
                    $( $field: $($default)? $(Option::<$clear>::None)? $(Option::<$count>::None)?, )*
                    weight_block_mib: ModelLoadOptions::default().weight_block_bytes.unwrap_or(0) / (1024 * 1024),
                    streaming: None,
                }
            }
        }

        #[derive(Clone, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(super) struct Settings {
            $( #[serde(default)] pub $policy: $policy_ty, )*
            pub format: Box<str>,
            pub source: Option<super::profiles::Source>,
            $( $(#[$stored])* pub $field: Option<$($value)? $($clear)? $($count)?>, )*
            pub weight_streaming: Option<Streaming>,
        }
        impl Settings {
            pub fn from_options(options: &LoadOptions, source: super::profiles::Source) -> Self {
                Self {
                    format: super::profiles::FORMAT.into(), source: Some(source),
                    $( $policy: options.$policy, )*
                    $( $field: options.$field.to_owned().into(), )*
                    weight_streaming: options.streaming,
                }
            }
            pub fn apply(&self, options: &mut LoadOptions) {
                $( options.$policy = self.$policy; )*
                $( if let Some(value) = &self.$field { options.$field = value.to_owned().into(); } )*
                options.streaming = self.weight_streaming;
            }
        }
        impl Overrides {
            pub fn from_cli(flags: &LoadFlags, matches: &clap::ArgMatches) -> Self {
                Self {
                    $( $policy: flags.$policy.map(Some), )*
                    $( $field: load_policy!(@cli flags matches $field $(count $count)? $(filter($filter))?), )*
                    ..Self::default()
                }
            }
            pub fn apply(&self, options: &mut LoadOptions) -> Result<()> {
                $( if let Some(value) = self.$policy { options.$policy = value.unwrap_or_default(); } )*
                $( if let Some(value) = &self.$field { options.$field = value.to_owned().into(); } )*
                if let Some(value) = self.weight_block_mib { options.weight_block_mib = value; }
                options.streaming = self.weight_streaming.merge(options.streaming)?;
                Ok(())
            }
        }
    };
    (@cli $flags:ident $m:ident $f:ident count $count:ty) => { $flags.$f };
    (@cli $flags:ident $m:ident $f:ident $(filter($filter:expr))?) => {
        explicit($m, stringify!($f)).then(|| $flags.$f.to_owned()$(.filter($filter))?)
    };
}

pub(super) fn explicit(matches: &clap::ArgMatches, name: &str) -> bool {
    matches.value_source(name) == Some(clap::parser::ValueSource::CommandLine)
}

load_policy! {
    reset {
        /// Workload tuning as JSON: mode off/observe/prepare/bypass, effort plans/parameters,
        /// max_cases, max_tokens and max_lanes. Omission inherits saved settings.
        #[arg(long, value_parser = TuningOptions::parse)]
        tuning: TuningOptions;
            #[schemars(title = "Workload tuning", extend("x-widget" = "json", "x-null" = super::schema::null_default()))],

        /// Managed phase limits as JSON: host_bytes, pinned_bytes, device_headroom_bytes.
        /// Omission inherits saved limits; '{}' resets them. Byte counts, resident loading only.
        #[arg(long, value_parser = parse_phase_memory)]
        phase_memory: clumsy_nn::resource::MemoryPolicy;
            #[schemars(title = "Phase memory", extend("x-widget" = "json", "x-null" = super::schema::null_default()))],
    }

    fields:
    device: value DeviceSelector = DeviceSelector::Cpu;
        input("text::provided")
        #[schemars(schema_with = "super::schema::device")]
        stored(serde(default, with = "text")),

    /// Context limit; defaults to the smaller of 4096 and the model's limit.
    max_seq_len: clear u32;
        input("provided")
        #[schemars(range(min = 2), title = "Context capacity", extend("x-null" = super::schema::null_automatic(), "x-automatic" = "default_max_seq_len"))],

    /// Attention KV format: bf16, fp8, q8_0 or turboquant:K:V. Omit for the model/build default.
    kv_format: clear KvFormat;
        input("text::nullable")
        #[schemars(schema_with = "super::schema::kv", extend("x-null" = super::schema::null_automatic()))]
        stored(serde(default, with = "text")),

    /// Shared persistent KV/recurrent bytes; omit for automatic lanes × context sizing.
    max_cache_bytes: clear u64;
        input("provided")
        /// Shared encoded KV and recurrent backing; null selects automatic sizing.
        #[schemars(range(min = 1), title = "Resident cache bytes", extend("x-null" = super::schema::null_automatic()))],

    /// Retained host payload; disk mode uses this independently for prepared inputs.
    max_host_bytes: clear u64;
        input("provided")
        /// Host snapshot payload; null uses the text/image default. Zero disables copies.
        #[schemars(title = "Host cache bytes", extend("x-null" = super::schema::null_automatic()))],

    /// Managed KV directory; used only with --cache-mode disk.
    disk_cache_dir: clear PathBuf;
        input("provided")
        #[schemars(title = "Disk cache directory", extend("x-null" = super::schema::null_clear()))],

    /// Managed disk payload budget; required with --cache-mode disk.
    max_disk_bytes: clear u64;
        input("provided")
        /// Disk cache mode requires a positive payload limit. Null clears this limit.
        #[schemars(range(min = 1), title = "Disk cache payload bytes", extend("x-null" = super::schema::null_clear()))],

    /// Managed payload file limit; Unix admission also leaves process headroom.
    max_disk_files: value usize = clumsy_transformer::decoder::DiskCacheConfig::DEFAULT_CAPACITY_FILES;
        input("provided")
        #[schemars(with = "usize", range(min = 1), title = "Disk cache payload files")],

    cache_mode: value CacheMode = CacheMode::Host;
        input("text::provided")
        #[schemars(schema_with = "super::schema::cache_mode")],

    /// Host preservation: pressure, or bounded early backup of idle contexts.
    host_backup_policy: value HostBackupPolicy = HostBackupPolicy::Early;
        input("text::provided")
        #[schemars(schema_with = "super::schema::host_backup_policy")],

    /// Aggregate tokens per model step, including decode tokens.
    max_batch_tokens: value usize = GenerationLimits::default().max_batch_tokens;
        input("provided")
        #[schemars(with = "usize", range(min = 1))],

    /// Maximum prompt tokens waiting in the generator queue.
    max_queued_tokens: value usize = GenerationLimits::default().max_queued_tokens;
        input("provided")
        #[schemars(with = "usize", range(min = 1))],

    lanes: value u32 = 1;
        input("provided")
        #[schemars(with = "u32", range(min = 1))],

    prefill_chunk_size: value std::num::NonZeroUsize = std::num::NonZeroUsize::new(512).unwrap();
        input("provided")
        #[schemars(with = "usize", range(min = 1))],

    /// Drafter for a lone greedy request: auto uses the draft model when one is named, else the
    /// checkpoint's MTP head when available. FP8 KV or off-device KV backing disables automatic
    /// drafting and rejects explicit drafters and draft models.
    #[arg(value_enum)]
    spec_type: value SpecType = SpecType::Auto;
        input("provided")
        #[schemars(schema_with = "super::schema::spec_type")],

    /// Most tokens the drafter proposes per round, 1 to 16 [default: 4 for a DSpark draft model, 2
    /// for a Qwen3.5 MTP head or a Gemma 4 assistant]. A SmolLM3 MTP head always proposes 1.
    spec_draft_n_max: count usize;
        input("provided")
        /// Most tokens the drafter proposes per round. Unset, a DSpark draft model
        /// proposes 4 (at most its block size), a Qwen3.5 MTP head or a Gemma 4
        /// assistant 2; a SmolLM3 MTP head always proposes 1.
        #[schemars(
            with = "usize",
            range(min = 1, max = clumsy_transformer::DraftOptions::MAX_TOKENS),
            title = "Draft tokens per round"
        )],

    /// Local draft model: a DSpark draft model directory, or a dense checkpoint whose MTP head drafts
    /// for a model that carries none, such as a GGUF file; an empty value removes a saved one.
    #[arg(
        value_parser = clap::builder::TypedValueParser::map(clap::builder::OsStringValueParser::new(), PathBuf::from)
    )]
    spec_draft_model: clear PathBuf;
        cli_filter(|path| !path.as_os_str().is_empty())
        input("provided")
        /// Local draft model: a DSpark draft model directory, or a dense
        /// safetensors file, index or directory whose MTP head drafts for a model
        /// that carries none, such as a GGUF file. Null removes it.
        #[schemars(title = "Draft model", extend("x-null" = super::schema::null_clear(), "x-widget" = "source", "x-source-scope" = "local"))],

    // Leave room in the automatic 4096-token context for template overhead and turns.
    /// Handover output allowance; prompt/template overhead is reserved separately.
    compaction_max_tokens: value u32 = 1024;
        input("provided")
        #[schemars(with = "u32", range(min = 1))],

}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub(super) enum PlacementOverride {
    Inline(String),
    Profile(PlacementProfile),
}

/// Stored and JSON-request streaming policies use one tagged source choice.
/// CLI flags can override its budget, slots or source independently.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Streaming {
    Disk {
        #[schemars(range(min = 1, max = MAX_MIB))]
        budget_mib: u64,
        #[schemars(range(min = MIN_SLOTS, max = MAX_SLOTS))]
        slots: u32,
    },
    Pinned {
        #[schemars(range(min = 1, max = MAX_MIB))]
        budget_mib: u64,
        #[schemars(range(min = MIN_SLOTS, max = MAX_SLOTS))]
        slots: u32,
        #[schemars(range(min = 1, max = MAX_MIB))]
        host_budget_mib: u64,
    },
}

#[derive(Debug, Default)]
pub(super) enum StreamingOverrides {
    #[default]
    Inherit,
    Replace(Option<Streaming>),
    Cli {
        budget_mib: Option<u64>,
        slots: Option<u32>,
        source: Option<StreamingSource>,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) enum StreamingSource {
    Disk,
    Pinned { host_budget_mib: u64 },
}

impl<'de> Deserialize<'de> for StreamingOverrides {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Option::<Streaming>::deserialize(deserializer).map(Self::Replace)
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
            } => (budget_mib, slots, StreamingSource::Pinned { host_budget_mib }),
        }
    }
}

impl StreamingOverrides {
    fn merge(&self, saved: Option<Streaming>) -> Result<Option<Streaming>> {
        let (budget, slots, source) = match *self {
            Self::Inherit => return Ok(saved),
            Self::Replace(policy) => return Ok(policy),
            Self::Cli {
                budget_mib,
                slots,
                source,
            } => (budget_mib, slots, source),
        };
        let saved = saved.map(|policy| policy.parts());
        let Some(budget_mib) = budget.or(saved.map(|(budget, _, _)| budget)) else {
            ensure!(
                slots.is_none(),
                "explicit weight slots require a weight budget from the profile or request"
            );
            ensure!(
                source.is_none(),
                "weight slots and source retention require a weight budget"
            );
            return Ok(None);
        };
        let slots = slots.or(saved.map(|(_, slots, _)| slots)).unwrap_or(MIN_SLOTS);
        let source = source.or(saved.map(|(_, _, source)| source)).context(
            "pinned streaming requires --host-weight-budget-mib; use --disk-weights for bounded disk staging",
        )?;
        Ok(Some(match source {
            StreamingSource::Disk => Streaming::Disk { budget_mib, slots },
            StreamingSource::Pinned { host_budget_mib } => Streaming::Pinned {
                budget_mib,
                slots,
                host_budget_mib,
            },
        }))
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

    /// The ID clients address this load by.
    pub(super) fn served_id(&self) -> String {
        self.served_model_name.as_ref().unwrap_or(&self.default_id).clone()
    }

    pub(super) fn validate(&self) -> Result<()> {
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
            self.phase_memory == Default::default() || self.streaming.is_none(),
            "phase memory policy requires resident inference loading"
        );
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
            self.weight_block_mib <= MAX_MIB,
            "weight block size must be addressable in MiB"
        );
        self.weight_streaming()?;
        Ok(())
    }

    pub(super) fn validate_capacity(&self, capacity: usize) -> Result<()> {
        ensure!(
            capacity >= self.lanes as usize && capacity <= MAX_REQUESTS,
            "request capacity must cover the lane count and be at most {MAX_REQUESTS}"
        );
        Ok(())
    }

    pub(super) fn weight_streaming(&self) -> Result<Option<WeightStreaming>> {
        let Some(policy) = self.streaming else { return Ok(None) };
        let (budget_mib, slots, source) = policy.parts();
        ensure!(
            (MIN_SLOTS..=MAX_SLOTS).contains(&slots),
            "weight slots must be in {MIN_SLOTS}..={MAX_SLOTS}"
        );
        let bytes = |mib: u64| -> Result<u64> {
            ensure!(
                (1..=MAX_MIB).contains(&mib),
                "weight budgets must be positive addressable sizes in MiB"
            );
            Ok(mib * 1024 * 1024)
        };
        Ok(Some(WeightStreaming {
            budget_bytes: bytes(budget_mib)?,
            slots: slots as usize,
            source: match source {
                StreamingSource::Disk => WeightSource::Disk,
                StreamingSource::Pinned { host_budget_mib } => WeightSource::Pinned {
                    budget: bytes(host_budget_mib)?,
                },
            },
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
            default_id: "owner/repository".into(),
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
        counted(None).validate().unwrap();
        assert!(counted(Some(0)).validate().is_err());
        let strict = |cache_mode, max_host_bytes| options(SpecType::DraftMtp, cache_mode, max_host_bytes).validate();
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
        automatic.validate().unwrap();
        assert_eq!(automatic.drafting().drafter, Drafter::None);
        for load in [
            fp8(SpecType::DraftMtp, false),
            fp8(SpecType::DraftDspark, true),
            fp8(SpecType::Auto, true),
        ] {
            let error = load.validate().unwrap_err().to_string();
            assert!(error.contains("FP8"), "{error}");
        }
        let disk = LoadOptions {
            disk_cache_dir: Some("kv-files".into()),
            max_disk_bytes: Some(1 << 20),
            ..options(SpecType::DraftMtp, CacheMode::Disk, Some(0))
        };
        let error = disk.validate().unwrap_err().to_string();
        assert!(error.contains("draft-mtp"), "{error}");
        LoadOptions {
            spec_type: SpecType::Auto,
            ..disk
        }
        .validate()
        .unwrap();
        // A draft model is a request to draft, so it needs a drafter and a generator that can.
        let attached = |spec_type, cache_mode| {
            LoadOptions {
                spec_draft_model: Some("head".into()),
                ..options(spec_type, cache_mode, None)
            }
            .validate()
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
                .validate()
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
            overrides.apply(&mut options)?;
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
                default_id: "owner/repository".into(),
                served_model_name: Some(id.clone()),
                ..Default::default()
            };
            assert!(aliased.validate().is_err(), "alias {id:?}");
            let implicit = LoadOptions {
                default_id: id.clone(),
                ..Default::default()
            };
            assert!(implicit.validate().is_err(), "source ID {id:?}");
        }
        for id in [
            "ordinary model name".into(),
            "x".repeat(MAX_MODEL_ID_BYTES),
            "é".repeat(MAX_MODEL_ID_BYTES / 2),
        ] {
            LoadOptions {
                default_id: id,
                ..Default::default()
            }
            .validate()?;
        }
        // The alias supplies public identity; the source remains a loader input.
        LoadOptions {
            default_id: "x".repeat(MAX_MODEL_ID_BYTES + 1),
            served_model_name: Some("valid-alias".into()),
            ..Default::default()
        }
        .validate()?;
        Ok(())
    }
}
