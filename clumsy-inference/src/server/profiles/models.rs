//! Explicit model IDs retain acquisition intent without owning a second loader.
//! Preparation metadata is a past observation, not proof that files still exist.
//! Only allocations created here authorize removal; caller paths remain external.
use super::super::configuration;
use super::super::library::cache_cleanup::Plan;
use super::catalog::{
    Selection,
    SourceRequest,
};
use super::*;
use std::collections::BTreeSet;

const MODEL_FORMAT: &str = "clumsy.inference.models.v1";
const MODEL_FILE: &str = "models.json";
const MAX_MODELS: usize = 1024;

impl SourceRequest {
    pub fn is_local(&self) -> bool {
        Path::new(&self.model).is_absolute()
    }
    /// A captured request stores absolute local paths and relative Hub IDs.
    /// Admission and removal must agree even when an ID has a local namesake.
    pub(in crate::server) fn storage_paths(&self, load: Option<&configuration::LoadOptions>) -> Box<[PathBuf]> {
        let mut paths = Vec::new();
        let local = Path::new(&self.model);
        let mut hub = !self.is_local();
        if !hub {
            paths.push(local.to_owned());
            if let Some(folder) = self.subfolder.as_deref().filter(|folder| !folder.is_empty()) {
                paths.push(local.join(folder));
            }
        }
        if let Some(adapter) = self.adapter.as_deref().map(Path::new) {
            if adapter.is_absolute() {
                paths.push(adapter.to_owned());
                // Reopening a record must not reclassify its inputs or require
                // them to exist. A live load also needs the actual PEFT lookups.
                if load.is_some() {
                    if adapter.is_dir() {
                        paths.extend(adapter_files(adapter));
                    } else if adapter.is_file() {
                        paths.push(adapter.with_file_name(clumsy_nn::peft::CONFIG));
                    }
                }
            } else {
                hub = true;
            }
        }
        paths.extend(cache_for(hub, self.cache_dir.as_deref()));
        paths.extend(self.chat_assets.iter().cloned());
        // Drafts (including resolved aliases) and disk backing belong to a
        // live load, not the acquisition record. Keep relative lookup paths
        // and symlinks intact for the storage owner's removal checks.
        if let Some(load) = load {
            paths.extend(load.spec_draft_model.iter().chain(&load.disk_cache_dir).cloned());
        }
        paths.into_boxed_slice()
    }
}

mod storage;
pub(crate) use storage::paths_reference_storage;
pub(crate) use storage::{
    Removal,
    cache_for,
    effective_cache_dir,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OwnedCache {
    pub key: Box<str>,
    #[serde(default)]
    removing: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AcquisitionPhase {
    Running,
    Interrupted,
    Succeeded,
    Failed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JobPhase {
    Running,
    Cancelling,
    Succeeded,
    Failed,
    Cancelled,
}
impl JobPhase {
    pub fn active(self) -> bool {
        matches!(self, Self::Running | Self::Cancelling)
    }
}
impl From<JobPhase> for AcquisitionPhase {
    fn from(phase: JobPhase) -> Self {
        match phase {
            JobPhase::Running | JobPhase::Cancelling => Self::Running,
            JobPhase::Succeeded => Self::Succeeded,
            JobPhase::Failed => Self::Failed,
            JobPhase::Cancelled => Self::Cancelled,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Acquisition {
    pub id: Box<str>,
    pub phase: AcquisitionPhase,
    pub resolved_revision: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) enum RemovePlan {
    AliasRemoved,
    Cache(Removal),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum LibraryKind {
    #[default]
    Model,
    File,
    Directory,
    Adapter,
}

/// Generic library acquisitions retain their scope without claiming a text loader.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LibrarySource {
    pub kind: LibraryKind,
    pub file: Option<Box<str>>,
    /// The exact acquisition set; cache readiness checks every member and size.
    pub files: Box<[LibraryFile]>,
    /// Repository-relative file or directory opened by this alias; empty is root.
    pub entrypoint: Box<str>,
    /// Keep the user's ref alongside the pinned commit used by retries.
    pub requested_revision: Box<str>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LibraryFile {
    pub path: Box<str>,
    pub bytes: u64,
}

pub(crate) const LIBRARY_FILE_LIMIT: usize = 4096;

/// Persisted library paths and incoming selections share one traversal boundary.
pub(crate) fn valid_library_path(path: &str) -> bool {
    path.len() <= 2048 && !path.contains([':', '*', '?', '[', ']']) && clumsy_nn::is_asset_path(path)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Operation {
    Export,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Availability {
    Local,
    Downloaded,
}

/// The preparation is also a wire document. Keep opaque inventory and report
/// fields intact; facts used for decisions are decoded once, not on every poll.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Preparation {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operation: Option<Operation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub availability: Option<Availability>,
    // Text preparation includes an explicit null for local files; other shapes omit the key.
    #[serde(
        default,
        deserialize_with = "configuration::provided",
        skip_serializing_if = "Option::is_none"
    )]
    pub resolved_revision: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_resolved_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_removal: Option<Box<Plan>>,
    #[serde(flatten)]
    pub details: serde_json::Map<String, Value>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RemovalIntent<'a> {
    Owned(&'a OwnedCache),
    Shared(&'a Plan),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Record {
    pub id: Box<str>,
    pub source: SourceRequest,
    #[serde(default)]
    pub images: bool,
    pub prepared: Option<Preparation>,
    pub capabilities: Option<Value>,
    #[serde(default)]
    pub owned_cache: Option<OwnedCache>,
    #[serde(default)]
    pub acquisition: Option<Acquisition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library: Option<LibrarySource>,
}
impl Record {
    /// The v1 file stores these in different places because only shared-cache
    /// deletion needs an exact, durable list of files and identities.
    pub fn removal(&self) -> Option<RemovalIntent<'_>> {
        if let Some(owned) = self.owned_cache.as_ref().filter(|owned| owned.removing) {
            return Some(RemovalIntent::Owned(owned));
        }
        self.prepared
            .as_ref()?
            .cache_removal
            .as_deref()
            .map(RemovalIntent::Shared)
    }
    pub fn shared_cache(&self) -> bool {
        self.owned_cache.is_none() && !self.source.is_local()
    }
    pub fn exported(&self) -> bool {
        self.prepared
            .as_ref()
            .is_some_and(|p| p.operation == Some(Operation::Export))
    }
    pub fn local_path(&self) -> Option<&Path> {
        self.prepared.as_ref()?.local_path.as_deref()
    }
    pub fn snapshot_path(&self) -> Option<&Path> {
        self.prepared.as_ref()?.snapshot_path.as_deref()
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.source.model.trim().is_empty(),
            "registered model source must not be empty"
        );
        configuration::validate_model_id(&self.id)?;
        ensure!(
            self.source
                .revision
                .as_ref()
                .is_some_and(|revision| !revision.is_empty())
                && self.source.subfolder.is_some(),
            "registered model source must capture revision and subfolder"
        );
        ensure!(
            self.source.adapter.is_some() == self.source.adapter_revision.is_some(),
            "a registered adapter and its revision are captured together"
        );
        if let Some(owned) = &self.owned_cache {
            storage::validate_key(&owned.key)?;
        }
        if let Some(acquisition) = &self.acquisition {
            configuration::validate_model_id(&acquisition.id)?;
            ensure!(
                acquisition
                    .resolved_revision
                    .as_ref()
                    .is_none_or(|revision| !revision.is_empty()),
                "resolved acquisition revision must not be empty"
            );
        }
        if let Some(library) = &self.library {
            ensure!(
                library.files.len() <= LIBRARY_FILE_LIMIT,
                "library selection exceeds 4096 files"
            );
            ensure!(
                !library.requested_revision.is_empty(),
                "library revision must not be empty"
            );
            ensure!(
                library.entrypoint.is_empty() || valid_library_path(&library.entrypoint),
                "invalid library entrypoint"
            );
            let mut files = BTreeSet::new();
            for file in library.files.iter() {
                ensure!(
                    valid_library_path(&file.path) && files.insert(&file.path),
                    "invalid or duplicate library file"
                );
            }
            if let Some(file) = &library.file {
                ensure!(
                    file == &library.entrypoint && files.contains(file),
                    "library file entrypoint must be selected"
                );
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    format: Box<str>,
    records: Vec<Record>,
    /// Unaliased managed files remain discoverable and can be registered again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    retained: Vec<Record>,
}

/// The controller owns one registry. Writes publish atomically before changing
/// its in-memory view; disabling profiles keeps the same API entirely ephemeral.
pub(crate) struct Registry {
    root: Option<PathBuf>,
    records: Vec<Record>,
    retained: Vec<Record>,
}
/// A record holds an attempt's source when the two are equal up to pinning:
/// the model's revision and a Hub adapter's are each the one the attempt
/// requested or the commit it resolved, which a finished download records.
pub(crate) fn source_matches(
    source: &SourceRequest,
    current: &SourceRequest,
    revision: Option<&str>,
    adapter_revision: Option<&str>,
) -> bool {
    let mut pinned = source.clone();
    if revision.is_some() && current.revision.as_deref() == revision {
        pinned.revision.clone_from(&current.revision);
    }
    if adapter_revision.is_some() && current.adapter_revision.as_deref() == adapter_revision {
        pinned.adapter_revision.clone_from(&current.adapter_revision);
    }
    pinned == *current
}

pub(crate) enum AttemptUpdate<'a> {
    Download {
        source: &'a SourceRequest,
        revision: Option<String>,
        prepared: Option<&'a Preparation>,
    },
    Export(Option<&'a Value>),
}

impl Registry {
    /// A download may have been superseded. An export owns an exclusive durable
    /// reservation through publication, so a missing binding is an error there.
    pub fn record_attempt(
        &mut self,
        model: &str,
        id: &str,
        phase: JobPhase,
        error: Option<&str>,
        update: AttemptUpdate<'_>,
    ) -> Result<()> {
        let current = self.get(model).filter(|record| {
            record
                .acquisition
                .as_ref()
                .is_some_and(|attempt| attempt.id.as_ref() == id)
        });
        let Some(mut record) = current.cloned() else {
            ensure!(
                matches!(update, AttemptUpdate::Download { .. }),
                "export reservation disappeared or was rebound"
            );
            return Ok(());
        };
        let attempt = record.acquisition.as_mut().expect("matched acquisition");
        match update {
            AttemptUpdate::Download {
                source,
                revision,
                prepared,
            } => {
                let adapter = prepared.and_then(|p| p.adapter_resolved_revision.as_deref());
                if !source_matches(source, &record.source, attempt.resolved_revision.as_deref(), adapter) {
                    return Ok(());
                }
                if let Some(revision) = &revision {
                    record.source.revision = Some(revision.clone());
                }
                if let Some(adapter) = adapter {
                    record.source.adapter_revision = Some(adapter.to_owned());
                }
                attempt.resolved_revision = revision;
                record.prepared = prepared.cloned();
            }
            AttemptUpdate::Export(Some(result)) => {
                let prepared = record.prepared.as_mut().context("export metadata disappeared")?;
                prepared.local_path = Some(PathBuf::from(&record.source.model));
                prepared.details.insert("report".into(), result.clone());
            }
            AttemptUpdate::Export(None) => {}
        }
        attempt.phase = phase.into();
        attempt.error = error.map(str::to_owned);
        self.upsert(record)
    }

    pub fn open(root: Option<&Path>) -> Result<Self> {
        let (mut records, retained) = match root
            .map(|root| {
                read_versioned::<Stored>(
                    &root.join(MODEL_FILE),
                    MODEL_FORMAT,
                    |s| &s.format,
                    None,
                    |e| anyhow::Error::from(e).context("parse registered models"),
                    |_| "unsupported registered model format".into(),
                )
            })
            .transpose()?
            .flatten()
        {
            Some(stored) => {
                ensure!(
                    stored.records.len() <= MAX_MODELS,
                    "model registry exceeds {MAX_MODELS} records"
                );
                let mut ids = BTreeSet::new();
                for record in &stored.records {
                    record.validate()?;
                    ensure!(ids.insert(&record.id), "duplicate registered model ID {:?}", record.id);
                }
                ensure!(
                    stored.retained.len() <= MAX_MODELS,
                    "too many retained library allocations"
                );
                let mut keys = BTreeSet::new();
                for record in &stored.retained {
                    record.validate()?;
                    let owned = record
                        .owned_cache
                        .as_ref()
                        .context("retained files require managed storage")?;
                    ensure!(
                        record.library.is_some() && record.removal().is_none() && keys.insert(&owned.key),
                        "invalid retained library allocation"
                    );
                    ensure!(
                        !stored
                            .records
                            .iter()
                            .any(|active| active.owned_cache.as_ref().is_some_and(|other| other.key == owned.key)),
                        "retained storage still has a registered alias"
                    );
                }
                (stored.records, stored.retained)
            }
            None => (Vec::new(), Vec::new()),
        };
        for record in &mut records {
            if let Some(acquisition) = &mut record.acquisition
                && acquisition.phase == AcquisitionPhase::Running
            {
                acquisition.phase = AcquisitionPhase::Interrupted;
            }
        }
        let registry = Self {
            root: root.map(storage::projected).transpose()?,
            records,
            retained,
        };
        for record in registry.records.iter().chain(&registry.retained) {
            registry.validate_storage(record)?;
        }
        Ok(registry)
    }

    pub fn list(&self) -> &[Record] {
        &self.records
    }

    pub fn retained(&self) -> &[Record] {
        &self.retained
    }

    pub fn get(&self, id: &str) -> Option<&Record> {
        self.records.iter().find(|record| record.id.as_ref() == id)
    }

    #[cfg(test)]
    pub fn selection(&self, id: &str) -> Result<Selection> {
        let record = self
            .get(id)
            .with_context(|| format!("unknown registered model {id:?}"))?;
        ensure!(record.removal().is_none(), "model removal is pending");
        Selection::captured(self.root.as_deref(), &record.source)
    }

    /// Only publish captured records. Updating an acquisition or export must
    /// not reinterpret its source or require its files to still be present.
    pub fn upsert(&mut self, record: Record) -> Result<()> {
        record.validate()?;
        self.validate_storage(&record)?;
        if let Some(previous) = self.get(&record.id) {
            if let Some(pending @ RemovalIntent::Shared(_)) = previous.removal() {
                ensure!(
                    record.removal() == Some(pending),
                    "pending cache removal intent cannot be replaced"
                );
            }
            ensure!(
                previous.owned_cache == record.owned_cache,
                "model cache ownership cannot be replaced"
            );
            if previous.owned_cache.is_some() {
                ensure!(
                    previous.source.model == record.source.model
                        && previous.source.cache_dir == record.source.cache_dir,
                    "remove the owned model before rebinding its source or cache"
                );
                ensure!(previous.removal().is_none(), "model removal is pending");
            }
        } else if let Some(owned) = &record.owned_cache {
            ensure!(
                self.records
                    .iter()
                    .any(|existing| existing.owned_cache.as_ref() == Some(owned)
                        && existing.source.model == record.source.model
                        && existing.source.cache_dir == record.source.cache_dir),
                "owned cache is not registered; removed acquisitions cannot be resurrected"
            );
        }
        let model = Path::new(&record.source.model);
        if let Some(root) = &self.root
            && record.source.is_local()
        {
            ensure_separate_profile(root, model)?;
            if model.is_dir()
                && let Some(folder) = record.source.subfolder.as_deref().filter(|folder| !folder.is_empty())
            {
                ensure_separate_profile(root, &model.join(folder))?;
            }
        }
        if self.get(&record.id) == Some(&record) {
            return Ok(());
        }
        let mut records = self.records.clone();
        if let Some(existing) = records.iter_mut().find(|existing| existing.id == record.id) {
            *existing = record;
        } else {
            ensure!(records.len() < MAX_MODELS, "model registry has {MAX_MODELS} records");
            records.push(record);
        }
        self.publish(records)
    }

    fn publish(&mut self, records: Vec<Record>) -> Result<()> {
        self.publish_with_retained(records, self.retained.clone())
    }

    fn publish_with_retained(&mut self, records: Vec<Record>, retained: Vec<Record>) -> Result<()> {
        if let Some(root) = &self.root {
            let stored = Stored {
                format: MODEL_FORMAT.into(),
                records,
                retained,
            };
            let json = pretty(&stored)?;
            fs::create_dir_all(root).context("create model registry directory")?;
            write_atomic(&root.join(MODEL_FILE), &json)?;
            (self.records, self.retained) = (stored.records, stored.retained);
        } else {
            (self.records, self.retained) = (records, retained);
        }
        Ok(())
    }

    /// Reserve a fresh native output durably before the exporter can publish it.
    /// A failed/interrupted export stays visible and owns only this allocation.
    pub fn begin_export(&mut self, id: &str, attempt_id: &str, description: Value) -> Result<PathBuf> {
        configuration::validate_model_id(id)?;
        configuration::validate_model_id(attempt_id)?;
        ensure!(!id.starts_with('@'), "alias names must not start with @");
        ensure!(self.get(id).is_none(), "choose a new output alias");
        ensure!(
            self.records.len() < MAX_MODELS,
            "model registry has {MAX_MODELS} records"
        );
        let root = self
            .root
            .as_deref()
            .context("Library export requires persistent profiles")?;
        let allocation = storage::allocate(root, &format!("export-{attempt_id}"))?;
        let output = allocation.cache_dir().join("model.safetensors");
        let record = Record {
            id: id.into(),
            source: SourceRequest {
                model: output.to_str().context("export path is not UTF-8")?.into(),
                revision: Some("local".into()),
                subfolder: Some(String::new()),
                chat_assets: None,
                cache_dir: Some(allocation.cache_dir().to_path_buf()),
                offline: true,
                adapter: None,
                adapter_revision: None,
            },
            images: false,
            prepared: Some(Preparation {
                operation: Some(Operation::Export),
                details: [("conversion".into(), description)].into_iter().collect(),
                ..Default::default()
            }),
            capabilities: None,
            owned_cache: Some(OwnedCache {
                key: allocation.key().into(),
                removing: false,
            }),
            acquisition: Some(Acquisition {
                id: attempt_id.into(),
                phase: AcquisitionPhase::Running,
                resolved_revision: None,
                error: None,
            }),
            library: Some(LibrarySource {
                kind: LibraryKind::File,
                file: None,
                files: Box::default(),
                entrypoint: Box::default(),
                requested_revision: "local".into(),
            }),
        };
        let registered = (|| {
            record.validate()?;
            self.validate_storage(&record)?;
            let mut records = self.records.clone();
            records.push(record);
            self.publish(records)
        })();
        if let Err(error) = registered {
            allocation.remove_files().context("rollback unused export allocation")?;
            return Err(error);
        }
        Ok(output)
    }

    /// Forgetting an alias never removes files. The last reference to an owned
    /// allocation moves to retained storage in the same durable transaction.
    pub fn forget_library(&mut self, id: &str) -> Result<()> {
        let record = self.get(id).context("unknown library alias")?;
        ensure!(
            !matches!(record.removal(), Some(RemovalIntent::Shared(_))),
            "cache file removal is pending; retry it before removing the alias"
        );
        ensure!(
            record.library.is_some(),
            "use model management for this registered model"
        );
        ensure!(record.removal().is_none(), "file removal is pending");
        ensure!(
            !record
                .acquisition
                .as_ref()
                .is_some_and(|attempt| attempt.phase == AcquisitionPhase::Running),
            "wait for the active operation before removing its alias"
        );
        let mut retained = self.retained.clone();
        if let Some(owned) = &record.owned_cache
            && !self.records.iter().any(|other| {
                other.id.as_ref() != id && other.owned_cache.as_ref().is_some_and(|cache| cache.key == owned.key)
            })
        {
            ensure!(retained.len() < MAX_MODELS, "too many retained library allocations");
            retained.push(record.clone());
        }
        self.publish_with_retained(
            self.records
                .iter()
                .filter(|record| record.id.as_ref() != id)
                .cloned()
                .collect(),
            retained,
        )
    }

    pub fn begin_cache_remove(&mut self, mut record: Record, plan: &Plan) -> Result<()> {
        record.prepared.get_or_insert_with(Preparation::default).cache_removal = Some(Box::new(plan.clone()));
        self.upsert(record)
    }

    pub fn restore_library(&mut self, key: &str, alias: &str) -> Result<()> {
        configuration::validate_model_id(alias)?;
        ensure!(!alias.starts_with('@'), "alias names must not start with @");
        ensure!(self.get(alias).is_none(), "choose an unused alias");
        ensure!(
            self.records.len() < MAX_MODELS,
            "model registry has {MAX_MODELS} records"
        );
        let mut retained = self.retained.clone();
        let index = retained
            .iter()
            .position(|record| {
                record
                    .owned_cache
                    .as_ref()
                    .is_some_and(|owned| owned.key.as_ref() == key)
            })
            .context("unknown retained storage")?;
        let mut record = retained.remove(index);
        record.id = alias.into();
        record.validate()?;
        self.validate_storage(&record)?;
        Removal::new(self.root.as_deref().context("retained storage requires profiles")?, key)?.validate(false)?;
        let mut records = self.records.clone();
        records.push(record);
        self.publish_with_retained(records, retained)
    }

    fn validate_storage(&self, record: &Record) -> Result<()> {
        match &record.owned_cache {
            Some(owned) => {
                let root = self
                    .root
                    .as_deref()
                    .context("owned storage requires persistent profiles")?;
                let removal = Removal::new(root, &owned.key)?;
                ensure!(
                    record.source.cache_dir.as_deref() == Some(removal.cache_dir()),
                    "owned source must use its registered cache directory"
                );
                self.validate_paths(&record.source, Some(removal.directory()))
            }
            None => self.validate_paths(&record.source, None),
        }
    }

    fn validate_paths(&self, source: &SourceRequest, permitted: Option<&Path>) -> Result<()> {
        let Some(root) = &self.root else { return Ok(()) };
        let managed = root.join(MANAGED_DIRECTORY);
        for path in &source.storage_paths(None) {
            if storage::within(path, &managed)? {
                ensure!(
                    permitted
                        .map(|root| storage::within(path, root))
                        .transpose()?
                        .unwrap_or(false),
                    "caller paths cannot adopt or reference unregistered managed storage"
                );
            }
        }
        Ok(())
    }

    fn matching_owned(&self, source: &SourceRequest) -> Option<OwnedCache> {
        self.records.iter().find_map(|record| {
            (record.source.model == source.model && record.source.cache_dir == source.cache_dir)
                .then(|| record.owned_cache.clone())
                .flatten()
        })
    }

    /// Record whose managed cache already holds `model`: the model's own
    /// registration first, then any other record of it.
    fn managed_base(&self, model: &str) -> Option<&Record> {
        self.get(model)
            .into_iter()
            .chain(&self.records)
            .find(|record| record.source.model == model && record.owned_cache.is_some() && record.removal().is_none())
    }

    /// Resolve a pure load request before retiring the current numerical owner.
    /// An owned alias may inherit its cache, but cannot move to another source.
    /// A new adapted ID that names no cache joins the managed cache of its base,
    /// so the adapter is acquired beside the base's registered allocation.
    pub fn validate_load(&self, id: &str, source: &Selection) -> Result<SourceRequest> {
        self.validate(id, source, true, false)
    }

    /// `join_base` lets a new adapted ID take its base's cache. A finished load
    /// passes `false`: it read the cache it names, and only an owned record of
    /// its own ID still supplies one.
    fn validate(&self, id: &str, selection: &Selection, join_base: bool, library: bool) -> Result<SourceRequest> {
        configuration::validate_model_id(id)?;
        selection.recheck()?;
        let mut source = selection.request()?;
        let previous = self.get(id);
        ensure!(
            library || previous.is_none_or(|record| record.library.is_none()),
            "this served name belongs to a library alias; choose another served name or select the alias with @"
        );
        if join_base
            && previous.is_none()
            && source.adapter.is_some()
            && source.cache_dir.is_none()
            && let Some(base) = self.managed_base(&source.model)
        {
            source.cache_dir = base.source.cache_dir.clone();
        }
        let owned = if let Some(owned) = previous.and_then(|record| record.owned_cache.clone()) {
            let previous = previous.unwrap();
            ensure!(
                previous.source.model == source.model,
                "remove the owned model before rebinding its source"
            );
            if source.cache_dir.is_none() {
                source.cache_dir = previous.source.cache_dir.clone();
            }
            ensure!(
                source.cache_dir == previous.source.cache_dir,
                "remove the owned model before rebinding its cache"
            );
            Some(owned)
        } else {
            let owned = self.matching_owned(&source);
            ensure!(
                previous.is_none() || owned.is_none(),
                "existing external models cannot adopt managed storage"
            );
            owned
        };
        let record = Record {
            id: id.into(),
            source: source.clone(),
            images: false,
            prepared: None,
            capabilities: None,
            owned_cache: owned,
            acquisition: None,
            library: None,
        };
        self.validate_storage(&record)?;
        if let Some(owned) = record.owned_cache.as_ref() {
            ensure!(record.removal().is_none(), "model removal is pending");
            Removal::new(self.root.as_deref().unwrap(), &owned.key)?.validate(false)?;
        }
        Ok(source)
    }

    /// Register before acquisition starts. Only a new Hub ID without an explicit
    /// cache receives a fresh allocation; retries preserve that ownership unit.
    pub fn begin_acquisition(&mut self, id: &str, selection: Selection, attempt_id: &str) -> Result<Selection> {
        self.begin(id, selection, attempt_id, None, true)
    }

    pub fn begin_library(
        &mut self,
        id: &str,
        selection: Selection,
        attempt_id: &str,
        library: LibrarySource,
        acquiring: bool,
    ) -> Result<Selection> {
        self.begin(id, selection, attempt_id, Some(library), acquiring)
    }

    fn begin(
        &mut self,
        id: &str,
        mut selection: Selection,
        attempt_id: &str,
        library: Option<LibrarySource>,
        acquiring: bool,
    ) -> Result<Selection> {
        configuration::validate_model_id(attempt_id)?;
        let mut source = self.validate(id, &selection, true, library.is_some())?;
        selection.cache_dir.clone_from(&source.cache_dir);
        let previous = self.get(id).cloned();
        ensure!(
            previous.as_ref().is_none_or(|record| record.library == library),
            "an existing alias cannot change its acquisition kind"
        );
        // Add handlers can both observe an unused alias before asynchronous
        // inspection completes. Bind its source at this synchronous mutation.
        ensure!(
            library.is_none() || previous.as_ref().is_none_or(|record| record.source == source),
            "an existing library alias cannot change its acquisition source"
        );
        ensure!(
            previous.is_some() || self.records.len() < MAX_MODELS,
            "model registry has {MAX_MODELS} records"
        );
        if library.is_none() {
            selection.remember()?;
        }
        let allocation =
            if previous.is_none() && !selection.is_local() && selection.cache_dir.is_none() && self.root.is_some() {
                let removal = storage::allocate(self.root.as_deref().unwrap(), &format!("cache-{attempt_id}"))?;
                selection.cache_dir = Some(removal.cache_dir().to_path_buf());
                Some(removal)
            } else {
                None
            };
        source.cache_dir.clone_from(&selection.cache_dir);
        let owned_cache = allocation
            .as_ref()
            .map(|allocation| OwnedCache {
                key: allocation.key().into(),
                removing: false,
            })
            .or_else(|| previous.as_ref().and_then(|record| record.owned_cache.clone()))
            .or_else(|| self.matching_owned(&source));
        let capabilities = previous
            .as_ref()
            .filter(|record| record.source == source)
            .and_then(|record| record.capabilities.clone());
        let record = Record {
            id: id.into(),
            source,
            images: previous.as_ref().is_some_and(|record| record.images),
            prepared: None,
            capabilities,
            owned_cache,
            acquisition: acquiring.then(|| Acquisition {
                id: attempt_id.into(),
                phase: AcquisitionPhase::Running,
                resolved_revision: None,
                error: None,
            }),
            library,
        };
        let registered = (|| {
            if allocation.is_some() {
                record.validate()?;
                self.validate_storage(&record)?;
                let mut records = self.records.clone();
                records.push(record);
                self.publish(records)
            } else {
                self.upsert(record)
            }
        })();
        if let Err(error) = registered {
            if let Some(allocation) = allocation {
                allocation.remove_files().context("rollback unused cache allocation")?;
            }
            return Err(error);
        }
        Ok(selection)
    }

    /// Register the source a finished load ran with. Its cache is the one the
    /// load read, so an allocation its base received meanwhile is not joined.
    /// A Hub adapter is recorded at `adapter_commit`, the commit its requested
    /// revision resolved to, so reloading the ID reads the same factors after
    /// the adapter's branch moves. Download results stay with a record that
    /// already held this source at that commit, which a finished download pins.
    pub fn record_loaded(
        &mut self,
        id: &str,
        selection: &Selection,
        model_commit: Option<String>,
        adapter_commit: Option<String>,
        images: bool,
        capabilities: Value,
    ) -> Result<()> {
        let mut source = self.validate(id, selection, false, false)?;
        if let Some(commit) = model_commit {
            source.revision = Some(commit);
        }
        if source.adapter.is_some() && adapter_commit.is_some() {
            source.adapter_revision = adapter_commit;
        }
        let previous = self.get(id).cloned();
        let matching = previous.as_ref().filter(|record| record.source == source);
        self.upsert(Record {
            id: id.into(),
            owned_cache: self.matching_owned(&source),
            source,
            images,
            prepared: matching.and_then(|record| record.prepared.clone()),
            capabilities: Some(capabilities),
            acquisition: matching
                .and_then(|record| record.acquisition.clone())
                .filter(|acquisition| acquisition.phase == AcquisitionPhase::Succeeded),
            library: None,
        })
    }

    pub fn owned_cache_path(&self, id: &str) -> Result<Option<PathBuf>> {
        self.get(id)
            .context("unknown registered model")?
            .owned_cache
            .as_ref()
            .map(|owned| {
                Ok(Removal::new(
                    self.root.as_deref().context("owned storage requires profiles")?,
                    &owned.key,
                )?
                .cache_dir()
                .to_path_buf())
            })
            .transpose()
    }

    /// The caller excludes live owners before entering this synchronous mutation.
    /// Final-reference removal records intent first; failures remain retryable.
    pub fn begin_remove(&mut self, id: &str) -> Result<RemovePlan> {
        let record = self.get(id).context("unknown registered model")?;
        let owned = record
            .owned_cache
            .as_ref()
            .context("model files are externally managed")?;
        let removal = Removal::new(
            self.root.as_deref().context("owned storage requires profiles")?,
            &owned.key,
        )?;
        let pending = matches!(record.removal(), Some(RemovalIntent::Owned(_)));
        removal.validate(pending)?;
        let shared = self.records.iter().any(|record| {
            record.id.as_ref() != id && record.owned_cache.as_ref().is_some_and(|other| other.key == owned.key)
        });
        ensure!(!pending || !shared, "pending removal acquired another reference");
        if shared {
            self.publish(
                self.records
                    .iter()
                    .filter(|record| record.id.as_ref() != id)
                    .cloned()
                    .collect(),
            )?;
            return Ok(RemovePlan::AliasRemoved);
        }
        if !pending {
            let mut records = self.records.clone();
            records
                .iter_mut()
                .find(|record| record.id.as_ref() == id)
                .unwrap()
                .owned_cache
                .as_mut()
                .unwrap()
                .removing = true;
            self.publish(records)?;
        }
        Ok(RemovePlan::Cache(removal.after_tombstone()))
    }

    /// The worker has completed the persisted plan. Shared files can remain
    /// referenced elsewhere; an owned allocation must be gone in its entirety.
    pub fn finish_remove(&mut self, id: &str) -> Result<()> {
        let record = self.get(id).context("unknown registered model")?;
        match record.removal().context("model removal was not started")? {
            RemovalIntent::Owned(owned) => {
                let removal = Removal::new(
                    self.root.as_deref().context("owned storage requires profiles")?,
                    &owned.key,
                )?;
                ensure!(!removal.validate(true)?, "owned cache still exists");
            }
            RemovalIntent::Shared(_) => ensure!(
                record.library.is_some() && record.shared_cache(),
                "shared-cache removal was not started"
            ),
        }
        self.publish(
            self.records
                .iter()
                .filter(|record| record.id.as_ref() != id)
                .cloned()
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests;
