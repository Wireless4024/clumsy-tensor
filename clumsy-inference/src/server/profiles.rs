//! Editable launch intent, separate from resolved model state and process transports.
//! Defaults < saved preferences < CLUMSY_PLACEMENT < explicit request overrides.
//! Local basenames intentionally share preferences; recorded sources never redirect
//! an invocation. Automatic persistence follows model/generator admission;
//! explicit default editing saves intent without changing or admitting a model.
//! Catalog source hints have their own acquisition-only record.
use super::Sampling;
use super::configuration::{
    LoadOptions,
    LoadRequest,
    PlacementOverride,
    Streaming,
    text,
};
use super::tuning::Options as TuningOptions;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    PlacementProfile,
    ResolvedPlacement,
    WeightBlocks,
};
use clumsy_tensor::DeviceSelector;
use clumsy_transformer::{
    WeightSource,
    decoder::KvFormat,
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
    fs,
    io::Write,
    path::{
        Component,
        Path,
        PathBuf,
    },
};

const FORMAT: &str = "clumsy.inference.settings.v1";
const GENERATION: &str = "generation_config.json";
const FIRST_BOOT: &str = include_str!("profiles/generation_config.json");
const MAX_PROFILE_DEPTH: usize = 32;

pub(super) mod catalog;
pub(super) mod models;

/// Do not follow a symlink in place of a profile or cache directory.
pub(super) fn real_directory(path: &Path, allow_missing: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            ensure!(metadata.is_dir(), "expected a real directory: {}", path.display());
            Ok(true)
        }
        Err(error) if allow_missing && error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("inspect directory {}", path.display())),
    }
}

/// A complete deployment policy; omitted request fields come from this snapshot,
/// never from the installed binary's first-boot template.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct GenerationDefaults {
    temperature: f64,
    top_p: f64,
}
impl GenerationDefaults {
    fn validated(self) -> Result<Sampling> {
        Ok(Sampling::new(self.temperature, self.top_p, None)?)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    #[serde(default)]
    tuning: TuningOptions,
    #[serde(default)]
    phase_memory: clumsy_nn::resource::MemoryPolicy,
    format: String,
    source: Option<Source>,
    #[serde(default, with = "text")]
    device: Option<DeviceSelector>,
    max_seq_len: Option<u32>,
    #[serde(default, with = "text")]
    kv_format: Option<KvFormat>,
    max_cache_bytes: Option<u64>,
    max_host_bytes: Option<u64>,
    disk_cache_dir: Option<PathBuf>,
    max_disk_bytes: Option<u64>,
    max_disk_files: Option<usize>,
    cache_mode: Option<clumsy_transformer::decoder::CacheMode>,
    host_backup_policy: Option<clumsy_transformer::decoder::HostBackupPolicy>,
    max_batch_tokens: Option<usize>,
    max_queued_tokens: Option<usize>,
    lanes: Option<u32>,
    prefill_chunk_size: Option<std::num::NonZeroUsize>,
    spec_type: Option<super::configuration::SpecType>,
    spec_draft_n_max: Option<usize>,
    spec_draft_model: Option<PathBuf>,
    compaction_max_tokens: Option<u32>,
    weight_streaming: Option<Streaming>,
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    kind: SourceKind,
    /// Informational only: the invocation always supplies the loading source.
    id: String,
    revision: Option<String>,
    subfolder: Option<String>,
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SourceKind {
    Local,
    Hub,
}

/// A read-time snapshot, not a subscription to hand-edited files. Missing files
/// stay null; requested overrides and resolved model facts have separate owners.
#[derive(Default, Serialize)]
pub(super) struct SavedProfile {
    settings: Option<Settings>,
    placement: Option<PlacementProfile>,
    generation: Option<GenerationDefaults>,
}
impl SavedProfile {
    fn read(directory: &Path) -> Result<Self> {
        Ok(Self {
            settings: Settings::read(&directory.join("settings.json"))?,
            placement: read_placement(directory)?,
            generation: read_generation(directory)?,
        })
    }
}

/// One effective policy and the intended settings to persist, not a second loader.
/// Existing files are untouched unless save was explicitly requested. Each file
/// is published atomically; the profile as a whole is not a transaction.
pub(super) struct Profile {
    pub(super) directory: Option<PathBuf>,
    pub(super) options: LoadOptions,
    settings: Settings,
    saved: SavedProfile,
    generation: Option<GenerationDefaults>,
    pub(super) placement: PlacementProfile,
}
impl Profile {
    pub(super) fn directory(&self) -> Option<&Path> {
        self.directory.as_deref()
    }

    pub(super) fn resolve(root: Option<&Path>, request: &LoadRequest, default_device: DeviceSelector) -> Result<Self> {
        // Explicit placement, including empty/reset, must bypass even an invalid
        // environment value. Request adapters never need process-global mutation.
        let environment = if request.overrides.placement.is_none() {
            match std::env::var("CLUMSY_PLACEMENT") {
                Ok(value) => Some(value),
                Err(std::env::VarError::NotPresent) => None,
                Err(error) => return Err(error).context("read CLUMSY_PLACEMENT"),
            }
        } else {
            None
        };
        Self::resolve_with_environment(root, request, environment.as_deref(), default_device)
    }

    fn resolve_with_environment(
        root: Option<&Path>,
        request: &LoadRequest,
        environment: Option<&str>,
        default_device: DeviceSelector,
    ) -> Result<Self> {
        let reference = clumsy_transformer::pretrained::HubReference::parse_url(&request.model)?;
        let normalized = reference
            .as_ref()
            .map(clumsy_transformer::pretrained::HubReference::source);
        let identifier = normalized.as_deref().unwrap_or(&request.model);
        let directory = root
            .map(|root| Ok::<_, anyhow::Error>(root.join(profile_key(identifier)?)))
            .transpose()?;
        let mut options = LoadOptions::for_request(request);
        options.model = identifier.to_owned();
        (options.adapter, options.adapter_revision) =
            catalog::normalize_adapter(request.adapter.as_deref(), request.adapter_revision.as_deref())?;
        options.device = default_device;
        let mut saved = SavedProfile::default();
        if let Some(directory) = &directory {
            ensure_separate_profile(directory, Path::new(identifier))?;
            saved.settings = Settings::read(&directory.join("settings.json"))?;
            if let Some(settings) = &saved.settings {
                settings.apply(&mut options);
            }
        }
        request.overrides.apply(&mut options);
        if let Some(reference) = &reference {
            if let Some(revision) = reference.resolve_revision(request.overrides.revision.as_deref())? {
                options.revision = revision.to_owned();
            }
            if let Some(folder) = reference.resolve_subfolder(request.overrides.subfolder.as_deref())? {
                options.subfolder = folder.to_owned();
            }
        }
        options.validate(&request.overrides)?;
        if let Some(directory) = &directory {
            // The effective subfolder may be a symlink outside the source root.
            // Check it after both saved and explicit source preferences apply.
            let model = Path::new(identifier);
            if !options.subfolder.is_empty() && model.is_dir() {
                ensure_separate_profile(directory, &model.join(&options.subfolder))?;
            }
            saved.placement = read_placement(directory)?;
            saved.generation = read_generation(directory)?;
        }

        let weight_blocks =
            std::num::NonZeroU64::new(options.weight_block_mib * 1024 * 1024).map(WeightBlocks::Compact);
        let default_placement = || PlacementProfile {
            weight_blocks,
            ..Default::default()
        };
        let inline = |spec: &str| -> Result<PlacementProfile> {
            Ok(PlacementProfile {
                weight_blocks,
                ..PlacementProfile::from_spec(spec)?
            })
        };
        let mut placement = match &request.overrides.placement {
            Some(Some(PlacementOverride::Inline(spec))) => inline(spec)?,
            Some(Some(PlacementOverride::Profile(profile))) => profile.clone(),
            Some(None) => default_placement(),
            None => match environment {
                Some(spec) => inline(spec)?,
                None => saved.placement.clone().unwrap_or_else(default_placement),
            },
        };
        if request.overrides.weight_block_mib.is_some() {
            placement.weight_blocks = weight_blocks;
        }
        let settings = Settings::from_options(&options)?;
        let generation = request.generation.map(|value| GenerationDefaults {
            temperature: value.temperature,
            top_p: value.top_p,
        });
        if let Some(generation) = generation {
            generation
                .validated()
                .context("invalid requested generation defaults")?;
        }
        Ok(Self {
            directory,
            options,
            settings,
            saved,
            generation,
            placement,
        })
    }

    pub(super) fn snapshot(&self) -> Value {
        // The scalar override always selects compact packing. Only show it
        // when it represents the resolved placement without changing policy.
        const MIB: u64 = 1024 * 1024;
        let weight_block_mib = match self.placement.weight_blocks {
            None => Some(0),
            Some(WeightBlocks::Compact(bytes)) if bytes.get().is_multiple_of(MIB) => Some(bytes.get() / MIB),
            Some(_) => None,
        };
        json!({
            "profile_directory": self.directory,
            "form_values": {
                "model": self.options.model, "images": self.options.images,
                "chat_assets": self.options.chat_assets, "cache_dir": self.options.cache_dir,
                "adapter": self.options.adapter, "adapter_revision": self.options.adapter_revision,
                "offline": self.options.offline, "served_model_name": self.options.served_model_name,
                "generation": self.generation.or(self.saved.generation),
                "overrides": {
                    "tuning": self.settings.tuning,
                    "device": self.options.device.to_string(), "max_seq_len": self.settings.max_seq_len,
                    "kv_format": self.settings.kv_format.map(|value| value.to_string()), "lanes": self.settings.lanes,
                    "prefill_chunk_size": self.settings.prefill_chunk_size,
                    "spec_type": self.settings.spec_type, "spec_draft_n_max": self.settings.spec_draft_n_max,
                    "spec_draft_model": self.settings.spec_draft_model,
                    "max_cache_bytes": self.settings.max_cache_bytes, "max_host_bytes": self.settings.max_host_bytes,
                    "disk_cache_dir": self.settings.disk_cache_dir, "max_disk_bytes": self.settings.max_disk_bytes,
                    "max_disk_files": self.settings.max_disk_files,
                    "cache_mode": self.settings.cache_mode, "host_backup_policy":self.settings.host_backup_policy, "max_batch_tokens": self.settings.max_batch_tokens,
                    "max_queued_tokens": self.settings.max_queued_tokens,
                    "compaction_max_tokens": self.settings.compaction_max_tokens,
                    "revision": self.options.revision, "subfolder": self.options.subfolder,
                    "weight_block_mib": weight_block_mib,
                    "placement": self.placement, "weight_streaming": self.settings.weight_streaming,
                    "phase_memory": self.settings.phase_memory
                }
            },
            "saved": self.saved,
            "requested": {
                "settings": self.settings,
                "placement": self.placement,
                "chat_assets": self.options.chat_assets,
                "adapter": self.options.adapter,
                "adapter_revision": self.options.adapter_revision,
                "images": self.options.images,
                "cache_dir": self.options.cache_dir,
                "offline": self.options.offline,
                "served_model_name": self.options.served_model_name,
                "generation": self.generation
            },
            "effective": null,
            "capabilities": null
        })
    }

    pub(super) fn effective(
        &self,
        context: usize,
        host_capacity: u64,
        kv_format: KvFormat,
        generation: Sampling,
        revision: Option<String>,
        placement: ResolvedPlacement,
        adapter: Option<&clumsy_transformer::AdapterSource>,
    ) -> Value {
        let mut settings = self.settings.clone();
        settings.max_seq_len = Some(context as u32);
        settings.kv_format = Some(kv_format);
        settings.max_host_bytes = Some(host_capacity);
        json!({
            "settings": settings,
            "images": self.options.images,
            "placement": placement,
            "generation": {"temperature": generation.temperature(), "top_p": generation.top_p()},
            "resolved_revision": revision,
            "adapter": adapter.map(|adapter| json!({
                "source": self.options.adapter, "resolved_revision": adapter.resolved_revision(),
                "rank": adapter.file().rank(), "alpha": adapter.file().alpha(), "modules": adapter.file().modules().len()
            }))
        })
    }

    pub(super) fn requested_generation(&self, defaults: Sampling) -> Result<Sampling> {
        self.generation.map_or(Ok(defaults), GenerationDefaults::validated)
    }

    /// Resolve initialization policy separately from temporary load overrides so
    /// creating a missing generation file does not persist invocation-only values.
    pub(super) async fn generation(&self, source: &clumsy_transformer::PretrainedSource) -> Result<Sampling> {
        if let Some(generation) = self.saved.generation {
            return generation.validated();
        }
        let mut initial: GenerationDefaults = serde_json::from_str(FIRST_BOOT)?;
        if let Some(hints) = source.load_sampling_hints().await? {
            initial.temperature = match hints.do_sample {
                Some(false) => 0.,
                Some(true) => hints.temperature.unwrap_or(1.),
                None => hints.temperature.unwrap_or(initial.temperature),
            };
            initial.top_p = hints.top_p.unwrap_or(initial.top_p);
        }
        initial.validated().context("invalid initial generation defaults")
    }

    /// Save explicitly edited preferences without acquiring a source or touching
    /// the running instance. Sampling is required because the action writes all
    /// three profile files and reads no source that could supply generation defaults.
    pub(super) fn save_defaults(mut self) -> Result<Value> {
        let generation = self
            .generation
            .context("supply generation.temperature and generation.top_p to save defaults")?;
        generation.validated()?;
        let directory = self
            .directory
            .as_ref()
            .context("profile saving is disabled by --no-profile")?;
        let model = Path::new(&self.options.model);
        ensure_separate_profile(directory, model)?;
        if model.is_dir() && !self.options.subfolder.is_empty() {
            ensure_separate_profile(directory, &model.join(&self.options.subfolder))?;
        }
        let files = [
            ("settings.json", serde_json::to_string_pretty(&self.settings)? + "\n"),
            ("placement.json", self.placement.to_json()? + "\n"),
            (GENERATION, serde_json::to_string_pretty(&generation)? + "\n"),
        ];
        fs::create_dir_all(directory).with_context(|| format!("create profile {}", directory.display()))?;
        for (name, json) in files {
            write_atomic(&directory.join(name), &json).with_context(|| format!("save {name}"))?;
        }
        self.saved = SavedProfile::read(directory)?;
        Ok(self.snapshot())
    }

    pub(super) fn save(&self, generation: Sampling, replace: bool) -> Result<SavedProfile> {
        let Some(directory) = &self.directory else {
            return Ok(SavedProfile::default());
        };
        let settings = serde_json::to_string_pretty(&self.settings)? + "\n";
        let placement = self.placement.to_json()? + "\n";
        fs::create_dir_all(directory).with_context(|| format!("create profile {}", directory.display()))?;
        let path = directory.join(GENERATION);
        if !path.try_exists()? {
            let defaults = GenerationDefaults {
                temperature: generation.temperature(),
                top_p: generation.top_p(),
            };
            write_atomic(&path, &(serde_json::to_string_pretty(&defaults)? + "\n"))
                .with_context(|| format!("initialize {}", path.display()))?;
        }
        for (name, json) in [("settings.json", settings), ("placement.json", placement)] {
            let path = directory.join(name);
            if !replace && path.try_exists()? {
                continue;
            }
            write_atomic(&path, &json).with_context(|| format!("save {}", path.display()))?;
        }
        // Some files may have been preserved while others were initialized.
        // Report the actual disk snapshot, not the requested replacement policy.
        SavedProfile::read(directory)
    }
}

impl Settings {
    fn read(path: &Path) -> Result<Option<Self>> {
        let Some(json) = read_optional(path)? else {
            return Ok(None);
        };
        let settings: Self = serde_json::from_str(&json).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            settings.format == FORMAT,
            "unsupported settings format {:?} in {}",
            settings.format,
            path.display()
        );
        Ok(Some(settings))
    }

    fn from_options(options: &LoadOptions) -> Result<Self> {
        Ok(Self {
            tuning: options.tuning,
            phase_memory: options.phase_memory,
            format: FORMAT.into(),
            source: Some(Source {
                kind: if Path::new(&options.model).is_dir() || Path::new(&options.model).is_file() {
                    SourceKind::Local
                } else {
                    SourceKind::Hub
                },
                id: options.model.clone(),
                revision: Some(options.revision.clone()),
                subfolder: Some(options.subfolder.clone()),
            }),
            device: Some(options.device),
            max_seq_len: options.max_seq_len,
            kv_format: options.kv_format,
            max_cache_bytes: options.max_cache_bytes,
            max_host_bytes: options.max_host_bytes,
            disk_cache_dir: options.disk_cache_dir.clone(),
            max_disk_bytes: options.max_disk_bytes,
            max_disk_files: Some(options.max_disk_files),
            cache_mode: Some(options.cache_mode),
            host_backup_policy: Some(options.host_backup_policy),
            max_batch_tokens: Some(options.max_batch_tokens),
            max_queued_tokens: Some(options.max_queued_tokens),
            lanes: Some(options.lanes),
            prefill_chunk_size: Some(options.prefill_chunk_size),
            spec_type: Some(options.spec_type),
            spec_draft_n_max: options.spec_draft_n_max,
            spec_draft_model: options.spec_draft_model.clone(),
            compaction_max_tokens: Some(options.compaction_max_tokens),
            weight_streaming: options.weight_streaming()?.map(|policy| match policy.source {
                WeightSource::Disk => Streaming::Disk {
                    budget_mib: policy.budget_bytes / (1024 * 1024),
                    slots: policy.slots as u32,
                },
                WeightSource::Pinned { budget } => Streaming::Pinned {
                    budget_mib: policy.budget_bytes / (1024 * 1024),
                    slots: policy.slots as u32,
                    host_budget_mib: budget / (1024 * 1024),
                },
            }),
        })
    }

    fn apply(&self, options: &mut LoadOptions) {
        options.tuning = self.tuning;
        options.phase_memory = self.phase_memory;
        if let Some(value) = self.device {
            options.device = value;
        }
        options.max_seq_len = self.max_seq_len;
        options.kv_format = self.kv_format;
        options.max_cache_bytes = self.max_cache_bytes;
        options.max_host_bytes = self.max_host_bytes;
        options.disk_cache_dir = self.disk_cache_dir.clone();
        options.max_disk_bytes = self.max_disk_bytes;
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
        options.spec_draft_model = self.spec_draft_model.clone();
        if let Some(value) = self.compaction_max_tokens {
            options.compaction_max_tokens = value;
        }
        if let Some(source) = &self.source {
            if let Some(value) = &source.revision {
                options.revision.clone_from(value);
            }
            if let Some(value) = &source.subfolder {
                options.subfolder.clone_from(value);
            }
        }
        if let Some(streaming) = &self.weight_streaming {
            streaming.apply(options);
        }
    }
}

fn read_placement(directory: &Path) -> Result<Option<PlacementProfile>> {
    let path = directory.join("placement.json");
    read_optional(&path)?
        .map(|json| PlacementProfile::from_json(&json).with_context(|| format!("parse {}", path.display())))
        .transpose()
}
fn read_generation(directory: &Path) -> Result<Option<GenerationDefaults>> {
    let path = directory.join(GENERATION);
    read_optional(&path)?
        .map(|json| {
            let generation: GenerationDefaults =
                serde_json::from_str(&json).with_context(|| format!("load generation defaults {}", path.display()))?;
            generation
                .validated()
                .with_context(|| format!("load generation defaults {}", path.display()))?;
            Ok(generation)
        })
        .transpose()
}

/// A new profile may not exist yet. Inspect its nearest existing ancestor
/// before reading or creating any files, following local directory symlinks.
pub(super) fn ensure_separate_profile(directory: &Path, model: &Path) -> Result<()> {
    if model.is_dir() {
        let checkpoint = model.canonicalize()?;
        let absolute = std::path::absolute(directory)?;
        for ancestor in absolute.ancestors() {
            match ancestor.canonicalize() {
                Ok(existing) => {
                    ensure!(
                        !existing.starts_with(&checkpoint),
                        "profile {} must be outside the checkpoint {}; select a separate --profiles-dir",
                        directory.display(),
                        checkpoint.display()
                    );
                    break;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound && ancestor.file_name().is_some() => (),
                Err(error) => return Err(error).with_context(|| format!("resolve profile {}", ancestor.display())),
            }
        }
    }
    Ok(())
}

pub(super) fn config_root() -> Result<PathBuf> {
    let base = match std::env::var_os("XDG_CONFIG_HOME").filter(|value| !value.is_empty()) {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(
            std::env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .context("set HOME, XDG_CONFIG_HOME or --profiles-dir; use --no-profile for a disposable run")?,
        )
        .join(".config"),
    };
    Ok(base.join("clumsy-inference/profiles"))
}
fn profile_key(source: &str) -> Result<PathBuf> {
    let path = Path::new(source);
    if path.is_dir() || path.is_file() {
        // Resolve lexical dot components without canonicalizing symlinks or using
        // the absolute path as identity. A moved model retains its basename.
        let mut absolute = PathBuf::new();
        for component in std::env::current_dir()?.join(path).components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    absolute.pop();
                }
                other => absolute.push(other.as_os_str()),
            }
        }
        let basename = absolute.file_name().context("local model path needs a basename")?;
        ensure!(
            basename != models::MANAGED_DIRECTORY,
            "model-cache is reserved for managed storage"
        );
        return Ok(PathBuf::from(basename));
    }
    ensure!(
        !path.is_absolute() && !source.starts_with('.'),
        "local model path does not exist: {source}"
    );
    let parts: Vec<_> = source.split('/').collect();
    ensure!(
        parts.first().copied() != Some(models::MANAGED_DIRECTORY),
        "model-cache is reserved for managed storage"
    );
    ensure!(
        (parts.len() == 2 || ((3..=MAX_PROFILE_DEPTH).contains(&parts.len()) && source.ends_with(".gguf")))
            && parts.iter().all(|part| !part.is_empty()
                && *part != "."
                && *part != ".."
                && part
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))),
        "expected a local model path, Hub owner/repository ID or owner/repository/file.gguf selector, got {source:?}"
    );
    Ok(parts.iter().collect())
}
pub(super) fn read_optional(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(json) => Ok(Some(json)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}
pub(super) fn write_atomic(path: &Path, json: &str) -> Result<()> {
    let temporary = path.with_extension("json.tmp");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .with_context(|| {
            format!(
                "create {}; remove a stale temporary file before retrying",
                temporary.display()
            )
        })?;
    let result = (|| {
        file.write_all(json.as_bytes())?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.context("replace profile file")
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{
        CommandFactory,
        FromArgMatches,
    };

    #[test]
    fn hub_namespace_and_streaming_overrides_use_the_merged_settings() -> Result<()> {
        let directory = crate::server::fixture::Directory::new()?;
        let key = profile_key("Qwen/Qwen3.5-0.8B")?;
        assert_eq!(key, Path::new("Qwen/Qwen3.5-0.8B"));
        for source in ["org/../model", "org/..", "org/", "org//model", "../missing-model"] {
            assert!(profile_key(source).is_err(), "{source}");
        }
        fs::create_dir_all(directory.0.join(&key))?;
        let path = directory.0.join(&key).join("settings.json");
        fs::write(
            &path,
            r#"{
            "format":"clumsy.inference.settings.v1", "device":"cuda(1)",
            "max_seq_len":128, "lanes":3, "kv_format":"turboquant:6:4",
            "source":{"kind":"hub","id":"old/source","revision":"saved","subfolder":"text"},
            "weight_streaming":{"source":"disk","budget_mib":64,"slots":2}
        }"#,
        )?;
        let resolve = |extra: &[&str]| -> Result<Profile> {
            let mut args = vec![
                "inference",
                "serve",
                "Qwen/Qwen3.5-0.8B",
                "--profiles-dir",
                directory.0.to_str().unwrap(),
                "--placement",
                "",
            ];
            args.extend_from_slice(extra);
            let matches = crate::Cli::command().try_get_matches_from(args)?;
            let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
                unreachable!()
            };
            let request = options
                .load_request(matches.subcommand_matches("serve").unwrap())
                .unwrap();
            Profile::resolve(Some(&directory.0), &request, DeviceSelector::Cpu)
        };
        let profile = resolve(&[])?;
        let saved = &profile.options;
        assert_eq!(profile.directory, Some(directory.0.join(&key)));
        assert_eq!(saved.model, "Qwen/Qwen3.5-0.8B");
        assert_eq!(saved.device, DeviceSelector::Cuda(1));
        assert_eq!(saved.kv_format, Some(KvFormat::TurboQuant { k: 6, v: 4 }));
        assert_eq!(saved.revision, "saved");
        assert_eq!(saved.subfolder, "text");
        assert_eq!(saved.lanes, 3);
        let overridden = resolve(&[
            "--device",
            "cpu",
            "--weight-slots",
            "4",
            "--host-weight-budget-mib",
            "128",
            "--revision",
            "main",
        ])?;
        let overridden = &overridden.options;
        assert_eq!(overridden.device, DeviceSelector::Cpu);
        assert_eq!(overridden.weight_budget_mib, Some(64));
        assert_eq!(overridden.weight_slots, 4);
        assert_eq!(overridden.host_weight_budget_mib, Some(128));
        assert!(!overridden.disk_weights);
        assert_eq!(overridden.revision, "main");
        let mut settings: serde_json::Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
        settings["weight_streaming"] =
            serde_json::json!({"source":"pinned","budget_mib":32,"slots":2,"host_budget_mib":64});
        fs::write(&path, settings.to_string())?;
        let disk = resolve(&["--disk-weights"])?;
        let disk = &disk.options;
        assert!(disk.disk_weights);
        assert!(disk.host_weight_budget_mib.is_none());
        settings["weight_streaming"] = serde_json::Value::Null;
        fs::write(&path, settings.to_string())?;
        assert!(resolve(&["--weight-slots", "4"]).is_err());
        assert!(resolve(&["--weight-slots", "2"]).is_err());
        settings["weight_streaming"] = serde_json::json!({"source":"disk","budget_mib":0,"slots":2});
        fs::write(&path, settings.to_string())?;
        assert!(resolve(&[]).is_err());
        Ok(())
    }

    struct ConfigurationFixture {
        root: PathBuf,
        files: Vec<(PathBuf, Vec<u8>)>,
    }
    impl ConfigurationFixture {
        fn new() -> Result<Self> {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target")
                .join(format!(
                    "inference-configuration-{}-{}-{}",
                    std::process::id(),
                    time::OffsetDateTime::now_utc().unix_timestamp_nanos(),
                    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                ));
            let directory = root.join("configuration-tests/model");
            fs::create_dir_all(&directory)?;
            let mut files = Vec::new();
            for (name, value) in [
                (
                    "settings.json",
                    json!({
                        "format": FORMAT, "device":"cuda(1)", "max_seq_len":128,
                        "kv_format":"turboquant:6:4", "lanes":3, "prefill_chunk_size":32,
                        "spec_type":"none", "spec_draft_n_max":3,
                        "compaction_max_tokens":256,
                        "source":{"kind":"hub", "id":"stale/location", "revision":"saved", "subfolder":"text"},
                        "weight_streaming":{"source":"disk", "budget_mib":64, "slots":2}
                    }),
                ),
                (
                    "placement.json",
                    json!({
                        "format":"clumsy.placement.v1", "default_compute":"cpu", "weight_blocks":{"fixed":65536},
                        "host_cache_bytes":1024, "pin_host_cache":true
                    }),
                ),
                (GENERATION, json!({"temperature":0.7, "top_p":0.9})),
            ] {
                let path = directory.join(name);
                let bytes = serde_json::to_vec_pretty(&value)?;
                fs::write(&path, &bytes)?;
                files.push((path, bytes));
            }
            Ok(Self { root, files })
        }
        fn resolve(&self, overrides: Value, environment: Option<&str>) -> Result<Profile> {
            let request: LoadRequest = serde_json::from_value(json!({
                "model":"configuration-tests/model", "overrides":overrides
            }))?;
            Profile::resolve_with_environment(Some(&self.root), &request, environment, DeviceSelector::Cpu)
        }
        fn assert_unchanged(&self) -> Result<()> {
            for (path, before) in &self.files {
                assert_eq!(&fs::read(path)?, before, "resolution must not write {}", path.display());
            }
            Ok(())
        }
    }
    impl Drop for ConfigurationFixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn form_weight_block_size_reflects_resolved_packing() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let defaults = fixture.resolve(json!({"placement":null}), None)?;
        assert_eq!(
            defaults.snapshot()["form_values"]["overrides"]["weight_block_mib"],
            defaults.options.weight_block_mib
        );
        for (blocks, mib) in [
            (json!(null), json!(0)),
            (json!({"compact": 16 * 1024 * 1024}), json!(16)),
            (json!({"compact": 65536}), json!(null)),
            (json!({"fixed": 16 * 1024 * 1024}), json!(null)),
        ] {
            let profile = fixture.resolve(
                json!({"placement":{"format":"clumsy.placement.v1", "weight_blocks":blocks}}),
                None,
            )?;
            let form = &profile.snapshot()["form_values"]["overrides"];
            assert_eq!(form["weight_block_mib"], mib);
            assert_eq!(form["placement"]["weight_blocks"], blocks);
        }
        Ok(())
    }

    #[test]
    fn json_omission_resets_and_saved_snapshots_are_distinct() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let inherited = fixture.resolve(json!({}), None)?;
        let status = inherited.snapshot();
        assert_eq!(status["requested"]["settings"]["max_seq_len"], 128);
        assert_eq!(status["requested"]["settings"]["kv_format"], "turboquant:6:4");
        assert_eq!(status["requested"]["settings"]["spec_type"], "none");
        assert_eq!(status["requested"]["settings"]["spec_draft_n_max"], 3);
        assert_eq!(
            status["requested"]["settings"]["source"]["id"],
            "configuration-tests/model"
        );
        assert_eq!(status["saved"]["settings"]["source"]["id"], "stale/location");
        assert_eq!(status["saved"]["generation"]["temperature"], 0.7);
        assert_eq!(
            status["requested"]["placement"]["weight_blocks"],
            json!({"fixed":65536})
        );
        assert!(status["effective"].is_null() && status["capabilities"].is_null());

        let reset = fixture.resolve(
            json!({
                "device":"cpu", "max_seq_len":null, "kv_format":null, "weight_streaming":null,
                "subfolder":"", "revision":"main", "lanes":1, "prefill_chunk_size":512,
                "compaction_max_tokens":8192, "placement":null, "weight_block_mib":0
            }),
            Some("invalid environment placement"),
        )?;
        let status = reset.snapshot();
        assert_eq!(status["saved"]["settings"]["max_seq_len"], 128);
        assert!(status["requested"]["settings"]["max_seq_len"].is_null());
        assert!(status["requested"]["settings"]["kv_format"].is_null());
        assert!(status["requested"]["settings"]["weight_streaming"].is_null());
        assert_eq!(status["requested"]["settings"]["device"], "cpu");
        assert_eq!(status["requested"]["settings"]["source"]["subfolder"], "");
        assert_eq!(status["requested"]["settings"]["source"]["revision"], "main");
        assert!(status["requested"]["placement"]["weight_blocks"].is_null());
        assert_eq!(status["requested"]["placement"]["rules"], json!([]));

        let defaults = fixture.resolve(json!({"placement":null}), Some("invalid environment placement"))?;
        assert_eq!(
            defaults.placement.weight_blocks,
            clumsy_transformer::ModelLoadOptions::default()
                .weight_block_bytes
                .map(WeightBlocks::compact)
                .transpose()?
        );
        assert!(
            fixture
                .resolve(json!({}), Some("invalid environment placement"))
                .is_err()
        );
        let full = fixture.resolve(
            json!({
                "placement":{"format":"clumsy.placement.v1", "pin_host_cache":false}
            }),
            Some("invalid environment placement"),
        )?;
        assert!(!full.placement.pin_host_cache);
        assert!(full.placement.weight_blocks.is_none());
        assert!(full.saved.placement.as_ref().unwrap().pin_host_cache);

        let new_request: LoadRequest = serde_json::from_value(json!({"model":"configuration-tests/new-model"}))?;
        let new = Profile::resolve_with_environment(Some(&fixture.root), &new_request, None, DeviceSelector::Cpu)?;
        assert!(new.snapshot()["saved"]["settings"].is_null());
        assert!(!fixture.root.join("configuration-tests/new-model").exists());
        fixture.assert_unchanged()
    }

    #[test]
    fn discovered_device_is_only_the_unsaved_default() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let request: LoadRequest = serde_json::from_value(json!({"model":"configuration-tests/new"}))?;
        let fresh = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Hip(2))?;
        assert_eq!(fresh.options.device, DeviceSelector::Hip(2));
        let saved: LoadRequest = serde_json::from_value(json!({"model":"configuration-tests/model"}))?;
        let inherited = Profile::resolve_with_environment(Some(&fixture.root), &saved, None, DeviceSelector::Hip(2))?;
        assert_eq!(inherited.options.device, DeviceSelector::Cuda(1));
        let explicit: LoadRequest =
            serde_json::from_value(json!({"model":"configuration-tests/model","overrides":{"device":"cpu"}}))?;
        let overridden =
            Profile::resolve_with_environment(Some(&fixture.root), &explicit, None, DeviceSelector::Hip(2))?;
        assert_eq!(overridden.options.device, DeviceSelector::Cpu);
        fixture.assert_unchanged()
    }

    #[test]
    fn cli_parses_calendar_dates_before_loading() {
        use clumsy_transformer::chat::ChatDate;
        let parse =
            |date| crate::Cli::command().try_get_matches_from(["inference", "serve", "model", "--chat-date", date]);
        assert_eq!(
            parse("29 February 2025").unwrap_err().kind(),
            clap::error::ErrorKind::ValueValidation
        );
        let matches = parse("29 February 2024").unwrap();
        let serve = matches.subcommand_matches("serve").unwrap();
        assert_eq!(
            serve.get_one::<ChatDate>("chat_date").unwrap().to_string(),
            "29 February 2024"
        );
    }

    #[test]
    fn cli_and_json_requests_share_the_same_merged_policy() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let error = crate::Cli::command()
            .try_get_matches_from([
                "inference",
                "serve",
                "configuration-tests/model",
                "--prefill-chunk-size",
                "0",
            ])
            .unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        let matches = crate::Cli::command().try_get_matches_from([
            "inference",
            "serve",
            "configuration-tests/model",
            "--device",
            "cpu",
            "--max-seq-len",
            "64",
            "--kv-format",
            "bf16",
            "--lanes",
            "1",
            "--prefill-chunk-size",
            "512",
            "--max-cache-bytes",
            "2097152",
            "--max-host-bytes",
            "1048576",
            "--cache-mode",
            "disk",
            "--disk-cache-dir",
            "kv-files",
            "--max-disk-bytes",
            "8388608",
            "--max-disk-files",
            "256",
            "--host-backup-policy",
            "pressure",
            "--max-batch-tokens",
            "128",
            "--max-queued-tokens",
            "4096",
            "--compaction-max-tokens",
            "8192",
            "--revision",
            "main",
            "--subfolder",
            "",
            "--placement",
            "",
            "--weight-block-mib",
            "0",
            "--weight-slots",
            "4",
            "--host-weight-budget-mib",
            "128",
            "--spec-type",
            "auto",
            "--spec-draft-n-max",
            "4",
        ])?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        let cli = Profile::resolve_with_environment(
            Some(&fixture.root),
            &request,
            Some("invalid environment placement"),
            DeviceSelector::Cpu,
        )?;
        let json = fixture.resolve(
            json!({
                "device":"cpu", "max_seq_len":64, "kv_format":"bf16",
                "lanes":1, "prefill_chunk_size":512, "compaction_max_tokens":8192,
                "max_cache_bytes":2097152, "max_host_bytes":1048576, "cache_mode":"disk", "host_backup_policy":"pressure",
                "disk_cache_dir":"kv-files", "max_disk_bytes":8388608, "max_disk_files":256,
                "max_batch_tokens":128, "max_queued_tokens":4096, "spec_type":"auto", "spec_draft_n_max":4,
                "revision":"main", "subfolder":"", "placement":"", "weight_block_mib":0,
                "weight_streaming":{"source":"pinned", "budget_mib":64, "slots":4, "host_budget_mib":128}
            }),
            Some("invalid environment placement"),
        )?;
        assert_eq!(cli.snapshot(), json.snapshot());
        assert_eq!(json.options.spec_type, crate::server::configuration::SpecType::Auto);
        assert_eq!(json.options.spec_draft_n_max, Some(4));
        let policy = json.options.weight_streaming()?.unwrap();
        assert_eq!(policy.budget_bytes, 64 * 1024 * 1024);
        assert_eq!(policy.slots, 4);
        assert!(matches!(policy.source, WeightSource::Pinned {budget} if budget == 128 * 1024 * 1024));
        fixture.assert_unchanged()
    }

    #[test]
    fn a_draft_model_is_a_saved_path_that_needs_a_drafter() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let matches = crate::Cli::command().try_get_matches_from([
            "inference",
            "serve",
            "configuration-tests/model",
            "--spec-type",
            "auto",
            "--spec-draft-model",
            "head",
            "--cache-mode",
            "resident",
        ])?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        let cli = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Cpu)?;
        let json = fixture.resolve(
            json!({"spec_type":"auto", "spec_draft_model":"head", "cache_mode":"resident"}),
            None,
        )?;
        assert_eq!(cli.snapshot(), json.snapshot());
        assert_eq!(json.options.spec_draft_model, Some("head".into()));
        assert_eq!(json.snapshot()["requested"]["settings"]["spec_draft_model"], "head");
        let removed = fixture.resolve(json!({"spec_type":"auto", "spec_draft_model":null}), None)?;
        assert!(removed.options.spec_draft_model.is_none());
        // An empty flag value removes a saved draft model, as `null` does.
        let matches = crate::Cli::command().try_get_matches_from([
            "inference",
            "serve",
            "configuration-tests/model",
            "--spec-draft-model",
            "",
        ])?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        assert_eq!(request.overrides.spec_draft_model, Some(None));
        // The fixture saves no drafter, and Host KV runs no drafted round.
        for overrides in [
            json!({"spec_draft_model":"head"}),
            json!({"spec_type":"auto", "spec_draft_model":""}),
            json!({"spec_type":"auto", "spec_draft_model":"head", "cache_mode":"host"}),
        ] {
            assert!(fixture.resolve(overrides.clone(), None).is_err(), "{overrides}");
        }
        fixture.assert_unchanged()
    }

    #[test]
    fn an_adapter_is_per_request_and_names_the_load_with_its_base() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let resolve = |extra: Value| -> Result<Profile> {
            let mut body = json!({"model":"configuration-tests/model"});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            Profile::resolve_with_environment(
                Some(&fixture.root),
                &serde_json::from_value(body)?,
                None,
                DeviceSelector::Cpu,
            )
        };
        let base = resolve(json!({}))?;
        assert_eq!(base.options.served_id(), "configuration-tests/model");
        assert!(base.snapshot()["requested"]["adapter"].is_null());

        let adapted = resolve(json!({"adapter":"someone/adapter", "adapter_revision":"trained"}))?;
        assert_eq!(adapted.options.served_id(), "configuration-tests/model+someone/adapter");
        assert_eq!(
            resolve(json!({"adapter":"someone/adapter", "served_model_name":"tuned"}))?
                .options
                .served_id(),
            "tuned"
        );
        // Preferences stay those of the base model and never hold the adapter.
        assert_eq!(adapted.directory, base.directory);
        assert_eq!(
            serde_json::to_value(&adapted.settings)?,
            serde_json::to_value(&base.settings)?
        );
        let snapshot = adapted.snapshot();
        for view in ["requested", "form_values"] {
            assert_eq!(snapshot[view]["adapter"], "someone/adapter", "{view}");
            assert_eq!(snapshot[view]["adapter_revision"], "trained", "{view}");
        }

        let arguments = [
            "inference",
            "serve",
            "configuration-tests/model",
            "--adapter",
            "someone/adapter",
            "--adapter-revision",
            "trained",
        ];
        let matches = crate::Cli::command().try_get_matches_from(arguments)?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        let cli = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Cpu)?;
        assert_eq!(cli.snapshot(), snapshot);
        for refused in [
            &["inference", "serve", "--adapter", "someone/adapter"][..],
            &[
                "inference",
                "serve",
                "configuration-tests/model",
                "--adapter-revision",
                "trained",
            ],
        ] {
            assert!(
                crate::Cli::command().try_get_matches_from(refused).is_err(),
                "{refused:?}"
            );
        }
        fixture.assert_unchanged()
    }

    #[test]
    fn new_defaults_keep_automatic_context_intent_and_saved_explicit_settings() -> Result<()> {
        let matches =
            crate::Cli::command().try_get_matches_from(["inference", "serve", "configuration-tests/model"])?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        assert!(request.overrides.max_seq_len.is_none());
        assert!(request.overrides.cache_mode.is_none());
        assert!(request.overrides.compaction_max_tokens.is_none());
        let fresh = Profile::resolve_with_environment(None, &request, None, DeviceSelector::Cpu)?;
        assert_eq!(fresh.options.max_seq_len, None);
        assert_eq!(fresh.options.cache_mode, clumsy_transformer::decoder::CacheMode::Host);
        assert_eq!(fresh.options.compaction_max_tokens, 1024);
        let snapshot = fresh.snapshot();
        assert!(snapshot["requested"]["settings"]["max_seq_len"].is_null());
        assert!(snapshot["form_values"]["overrides"]["max_seq_len"].is_null());
        assert_eq!(snapshot["form_values"]["overrides"]["cache_mode"], "host");
        assert!(
            snapshot["effective"].is_null(),
            "a preview does not claim model-dependent resolution"
        );

        let mut fixture = ConfigurationFixture::new()?;
        let (path, bytes) = &mut fixture.files[0];
        let mut stored: Value = serde_json::from_slice(bytes)?;
        stored["max_seq_len"] = 16384.into();
        stored["cache_mode"] = "resident".into();
        stored["compaction_max_tokens"] = 8192.into();
        *bytes = serde_json::to_vec_pretty(&stored)?;
        fs::write(path, bytes)?;
        let inherited = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Cpu)?;
        assert_eq!(inherited.options.max_seq_len, Some(16384));
        assert_eq!(
            inherited.options.cache_mode,
            clumsy_transformer::decoder::CacheMode::Resident
        );
        assert_eq!(inherited.options.compaction_max_tokens, 8192);
        let explicit = fixture.resolve(
            json!({"max_seq_len":2048, "cache_mode":"host", "compaction_max_tokens":512}),
            None,
        )?;
        assert_eq!(explicit.options.max_seq_len, Some(2048));
        assert_eq!(
            explicit.options.cache_mode,
            clumsy_transformer::decoder::CacheMode::Host
        );
        assert_eq!(explicit.options.compaction_max_tokens, 512);
        fixture.assert_unchanged()
    }

    #[test]
    fn cache_limits_inherit_reset_and_keep_explicit_preservation_modes() -> Result<()> {
        use clumsy_transformer::decoder::CacheBudget;
        let mut fixture = ConfigurationFixture::new()?;
        let defaults = fixture.resolve(json!({}), None)?;
        assert_eq!(
            defaults.options.cache_mode,
            clumsy_transformer::decoder::CacheMode::Host
        );
        assert_eq!(defaults.options.host_cache_budget(), CacheBudget::Automatic);
        assert_eq!(
            defaults.options.host_backup_policy,
            clumsy_transformer::decoder::HostBackupPolicy::Early
        );
        let (path, bytes) = &mut fixture.files[0];
        let mut stored: Value = serde_json::from_slice(bytes)?;
        stored["max_cache_bytes"] = 2097152.into();
        stored["max_host_bytes"] = 1048576.into();
        stored["cache_mode"] = "host".into();
        stored["host_backup_policy"] = "pressure".into();
        stored["max_batch_tokens"] = 32.into();
        stored["max_queued_tokens"] = 4096.into();
        *bytes = serde_json::to_vec_pretty(&stored)?;
        fs::write(path, bytes)?;
        let inherited = fixture.resolve(json!({}), None)?;
        assert_eq!(inherited.options.max_cache_bytes, Some(2097152));
        assert_eq!(inherited.options.host_cache_budget(), CacheBudget::Bytes(1048576));
        assert_eq!(
            inherited.options.host_backup_policy,
            clumsy_transformer::decoder::HostBackupPolicy::Pressure
        );
        let early = fixture.resolve(json!({"host_backup_policy":"early"}), None)?;
        assert_eq!(
            early.options.host_backup_policy,
            clumsy_transformer::decoder::HostBackupPolicy::Early
        );
        assert_eq!(inherited.options.max_batch_tokens, 32);
        assert_eq!(inherited.options.max_queued_tokens, 4096);
        let reset = fixture.resolve(
            json!({"max_cache_bytes":null, "max_host_bytes":null, "cache_mode":"resident"}),
            None,
        )?;
        assert_eq!(reset.options.max_cache_bytes, None);
        assert_eq!(reset.options.max_host_bytes, None);
        assert_eq!(reset.options.host_cache_budget(), CacheBudget::Bytes(0));
        let resident = fixture.resolve(json!({"cache_mode":"resident", "max_host_bytes":123}), None)?;
        assert_eq!(resident.options.host_cache_budget(), CacheBudget::Bytes(0));
        assert_eq!(resident.snapshot()["requested"]["settings"]["max_host_bytes"], 123);
        let disabled = fixture.resolve(json!({"cache_mode":"host", "max_host_bytes":0}), None)?;
        assert_eq!(disabled.options.host_cache_budget(), CacheBudget::Bytes(0));
        fixture.assert_unchanged()
    }

    #[test]
    fn disk_cache_requires_explicit_storage_and_keeps_host_admission_consistent() -> Result<()> {
        let mut fixture = ConfigurationFixture::new()?;
        for invalid in [
            json!({"cache_mode":"disk"}),
            json!({"cache_mode":"disk","disk_cache_dir":"cache"}),
            json!({"cache_mode":"disk","disk_cache_dir":"","max_disk_bytes":4096}),
            json!({"cache_mode":"disk","disk_cache_dir":"cache","max_disk_bytes":0}),
            json!({"cache_mode":"disk","disk_cache_dir":"cache","max_disk_bytes":4096,"max_disk_files":0}),
            json!({"max_disk_files":null}),
        ] {
            assert!(fixture.resolve(invalid, None).is_err());
        }
        let mut request =
            json!({"cache_mode":"disk","disk_cache_dir":"cache","max_disk_bytes":4096,"max_host_bytes":null});
        let profile = fixture.resolve(request.clone(), None)?;
        assert_eq!(
            profile.options.max_disk_files,
            clumsy_transformer::decoder::DiskCacheConfig::DEFAULT_CAPACITY_FILES
        );
        request["max_disk_files"] = 17.into();
        let profile = fixture.resolve(request.clone(), None)?;
        assert_eq!(profile.snapshot()["form_values"]["overrides"]["max_disk_files"], 17);
        use clumsy_transformer::decoder::CacheBudget;
        assert_eq!(profile.options.host_cache_budget(), CacheBudget::Automatic);
        assert_eq!(profile.snapshot()["requested"]["settings"]["disk_cache_dir"], "cache");
        let decoder = clumsy_transformer::decoder::DecoderConfig {
            cache_mode: profile.options.cache_mode,
            max_host_bytes: profile.options.host_cache_budget(),
            ..Default::default()
        };
        assert_eq!(decoder.host_capacity(4096)?, 0);
        let mut explicit = request.clone();
        explicit["max_host_bytes"] = u64::MAX.into();
        let explicit = fixture.resolve(explicit, None)?;
        assert_eq!(explicit.options.host_cache_budget(), CacheBudget::Bytes(u64::MAX));
        let (path, data) = &mut fixture.files[0];
        let mut stored: Value = serde_json::from_slice(data)?;
        for (key, value) in request.as_object().unwrap() {
            stored[key] = value.clone();
        }
        *data = serde_json::to_vec_pretty(&stored)?;
        fs::write(path, data)?;
        let inherited = fixture.resolve(json!({}), None)?;
        assert_eq!(inherited.options.max_disk_bytes, Some(4096));
        assert_eq!(inherited.options.max_disk_files, 17);
        assert_eq!(inherited.options.disk_cache_dir, Some("cache".into()));
        for mode in ["resident", "host"] {
            let dormant = fixture.resolve(json!({"cache_mode":mode}), None)?;
            assert_ne!(dormant.options.cache_mode, clumsy_transformer::decoder::CacheMode::Disk);
        }
        let reset = fixture.resolve(
            json!({"cache_mode":"resident","disk_cache_dir":null,"max_disk_bytes":null}),
            None,
        )?;
        assert!(reset.options.disk_cache_dir.is_none() && reset.options.max_disk_bytes.is_none());
        fixture.assert_unchanged()
    }

    #[test]
    fn missing_generation_file_takes_checkpoint_hints_beside_saved_settings() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        let (saved, _) = fixture.files.last().unwrap();
        assert!(saved.ends_with(GENERATION));
        fs::remove_file(saved)?;
        let checkpoint = fixture.root.join("checkpoint");
        fs::create_dir_all(&checkpoint)?;
        fs::write(
            checkpoint.join("config.json"),
            include_str!("../../../clumsy-transformer/tests/fixtures/smollm3/config.json"),
        )?;
        fs::write(
            checkpoint.join("generation_config.json"),
            r#"{"do_sample":true,"temperature":0.8,"top_p":0.95}"#,
        )?;
        let profile = fixture.resolve(json!({}), None)?;
        assert!(profile.saved.settings.is_some() && profile.saved.placement.is_some());
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let sampling = runtime.block_on(async {
            let source =
                clumsy_transformer::PretrainedSource::resolve(checkpoint.to_str().unwrap(), Default::default()).await?;
            profile.generation(&source).await
        })?;
        assert_eq!((sampling.temperature(), sampling.top_p()), (0.8, 0.95));
        Ok(())
    }

    #[test]
    fn phase_memory_policy_roundtrips_inherits_and_resets_as_one_object() -> Result<()> {
        let mut fixture = ConfigurationFixture::new()?;
        let legacy = fixture.resolve(json!({}), None)?;
        assert_eq!(legacy.options.phase_memory, Default::default());
        let policy = json!({"host_bytes":4194304,"pinned_bytes":2097152,"device_headroom_bytes":65536});
        let (path, bytes) = &mut fixture.files[0];
        let mut stored: Value = serde_json::from_slice(bytes)?;
        stored["weight_streaming"] = Value::Null;
        stored["phase_memory"] = policy.clone();
        *bytes = serde_json::to_vec_pretty(&stored)?;
        fs::write(path, bytes)?;
        let inherited = fixture.resolve(json!({}), None)?.snapshot();
        assert_eq!(inherited["requested"]["settings"]["phase_memory"], policy);
        let reset = fixture.resolve(json!({"phase_memory":null}), None)?.snapshot();
        assert!(reset["requested"]["settings"]["phase_memory"]["host_bytes"].is_null());
        assert_eq!(
            reset["requested"]["settings"]["phase_memory"]["device_headroom_bytes"],
            0
        );
        assert_eq!(reset["saved"]["settings"]["phase_memory"], policy);
        let replacement = fixture.resolve(json!({"phase_memory":{"host_bytes":0}}), None)?;
        assert_eq!(replacement.options.phase_memory.host_bytes, Some(0));
        assert_eq!(replacement.options.phase_memory.pinned_bytes, None);
        assert_eq!(replacement.options.phase_memory.device_headroom_bytes, 0);
        let encoded = policy.to_string();
        let matches = crate::Cli::command().try_get_matches_from([
            "inference",
            "serve",
            "configuration-tests/model",
            "--phase-memory",
            &encoded,
        ])?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        let cli = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Cpu)?;
        assert_eq!(
            cli.snapshot(),
            fixture.resolve(json!({"phase_memory":policy}), None)?.snapshot()
        );
        fixture.assert_unchanged()
    }

    #[test]
    fn tuning_policy_roundtrips_inherits_and_resets_as_one_object() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        assert_eq!(
            fixture.resolve(json!({}), None)?.options.tuning,
            TuningOptions::default()
        );
        let policy = json!({
            "mode":"prepare", "effort":"parameters",
            "max_cases":3, "max_tokens":1024, "max_lanes":2
        });
        let profile = fixture.resolve(json!({"tuning":policy}), None)?;
        let saved = profile.save(Sampling::new(0.7, 0.9, None)?, true)?;
        assert_eq!(serde_json::to_value(saved)?["settings"]["tuning"], policy);

        let inherited = fixture.resolve(json!({}), None)?;
        let status = inherited.snapshot();
        assert_eq!(status["requested"]["settings"]["tuning"], policy);
        assert_eq!(status["form_values"]["overrides"]["tuning"], policy);
        assert_eq!(status["saved"]["settings"]["tuning"], policy);
        let reset = fixture.resolve(json!({"tuning":null}), None)?;
        assert_eq!(reset.options.tuning, TuningOptions::default());
        assert_eq!(reset.snapshot()["saved"]["settings"]["tuning"], policy);
        let replacement = fixture.resolve(json!({"tuning":{"mode":"bypass"}}), None)?;
        assert!(replacement.options.tuning.mode.bypassed());
        assert!(replacement.options.tuning.mode.active());
        assert_eq!(replacement.options.tuning.max_tokens, 8192);
        assert_eq!(
            replacement.options.tuning.effort.level(),
            clumsy_tensor::TuningLevel::Plans
        );
        let encoded = policy.to_string();
        let matches = crate::Cli::command().try_get_matches_from([
            "inference",
            "serve",
            "configuration-tests/model",
            "--tuning",
            &encoded,
        ])?;
        let crate::Command::Serve(options) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let request = options
            .load_request(matches.subcommand_matches("serve").unwrap())
            .unwrap();
        let cli = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Cpu)?;
        assert_eq!(
            cli.snapshot(),
            fixture.resolve(json!({"tuning":policy}), None)?.snapshot()
        );
        Ok(())
    }

    #[test]
    fn invalid_json_configuration_preserves_saved_preferences() -> Result<()> {
        let fixture = ConfigurationFixture::new()?;
        for overrides in [
            json!({"device":null}),
            json!({"lanes":null}),
            json!({"revision":null}),
            json!({"subfolder":null}),
            json!({"weight_block_mib":null}),
            json!({"misspelled":1}),
            json!({"kv_format":"turboquant:0:4"}),
            json!({"kv_format":"f16"}),
            json!({"device":"unknown"}),
            json!({"lanes":0}),
            json!({"prefill_chunk_size":0}),
            json!({"max_cache_bytes":0}),
            json!({"max_batch_tokens":0}),
            json!({"max_queued_tokens":0}),
            json!({"cache_mode":"unknown"}),
            json!({"cache_mode":null}),
            json!({"compaction_max_tokens":0}),
            json!({"max_seq_len":1}),
            json!({"weight_block_mib":u64::MAX}),
            json!({"weight_streaming":{"source":"disk", "budget_mib":0, "slots":2}}),
            json!({"weight_streaming":{"source":"disk", "budget_mib":16, "slots":1}}),
            json!({"weight_streaming":{"source":"pinned", "budget_mib":16, "slots":2, "host_budget_mib":u64::MAX}}),
            json!({"spec_draft_n_max":0}),
            json!({"spec_draft_n_max":clumsy_transformer::DraftOptions::MAX_TOKENS + 1}),
            json!({"spec_type":"ngram"}),
            json!({"spec_type":null}),
            json!({"placement":{"format":"wrong"}}),
            json!({"placement":["clumsy.placement.v1",0,false,null,{"fixed":64},null,"resident",[],{}]}),
            json!({"placement":{"format":{"clumsy.placement.v1":null}}}),
            json!({"placement":{"format":"clumsy.placement.v1", "unknown":true}}),
            json!({"placement":{"format":"clumsy.placement.v1", "weight_blocks":{"compact":1,"fixed":1}}}),
            json!({"placement":{"format":"clumsy.placement.v1", "weight_blocks":{"compact":0}}}),
            json!({"phase_memory":{"unknown":1}}),
            json!({"phase_memory":{"host_bytes":u64::MAX},"weight_streaming":null}),
            json!({"phase_memory":{"host_bytes":-1}}),
            json!({"phase_memory":{"host_bytes":1.5}}),
            json!({"phase_memory":{"pinned_bytes":"128"}}),
            json!({"phase_memory":{"device_headroom_bytes":null}}),
            json!({"phase_memory":[]}),
            json!({"tuning":{"mode":"unknown"}}),
            json!({"tuning":{"mode":null}}),
            json!({"tuning":{"max_cases":0}}),
            json!({"tuning":{"max_tokens":u64::MAX}}),
            json!({"tuning":{"max_lanes":65}}),
            json!({"tuning":{"unknown":true}}),
            json!({"tuning":[]}),
        ] {
            assert!(fixture.resolve(overrides.clone(), None).is_err(), "{overrides}");
        }
        for body in [
            json!({"model":"configuration-tests/model", "unknown":true}),
            json!({"model":"configuration-tests/model", "offline":null}),
            json!({"model":"configuration-tests/model", "overrides":null}),
        ] {
            assert!(serde_json::from_value::<LoadRequest>(body.clone()).is_err(), "{body}");
        }
        for offline in [true, false] {
            let request: LoadRequest =
                serde_json::from_value(json!({"model":"configuration-tests/model", "offline":offline}))?;
            let profile = Profile::resolve_with_environment(Some(&fixture.root), &request, None, DeviceSelector::Cpu)?;
            assert_eq!(profile.snapshot()["requested"]["offline"], offline);
        }
        let request: LoadRequest = serde_json::from_value(json!({"model":"unvalidated-source"}))?;
        assert!(
            Profile::resolve_with_environment(None, &request, None, DeviceSelector::Cpu)?
                .directory
                .is_none()
        );
        fixture.assert_unchanged()
    }
}
