//! Remove a captured Hub selection without claiming ownership of the shared cache.
//!
//! The layout and per-blob locks match `hf-hub::cache::storage`. The SDK has no
//! deletion API. Snapshot links are removed individually; a blob is removed only
//! after a bounded scan proves no remaining snapshot in its repository uses it.
//! Other applications' live readers are not registered here. The caller excludes
//! Clumsy's active owners and durably stores the plan before executing it.
use super::*;
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    fs::{
        self,
        File,
        Metadata,
        OpenOptions,
    },
    io,
    path::Component,
    time::UNIX_EPOCH,
};

const SCAN_LIMIT: usize = 100_000;
const DEPTH_LIMIT: usize = 128;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Identity {
    bytes: u64,
    modified: Option<(u64, u32)>,
    inode: Option<(u64, u64)>,
}
impl Identity {
    fn read(metadata: &Metadata) -> Self {
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt;
            Some((metadata.dev(), metadata.ino()))
        };
        #[cfg(not(unix))]
        let inode = None;
        Self {
            bytes: metadata.len(),
            modified: metadata
                .modified()
                .ok()
                .and_then(|value| value.duration_since(UNIX_EPOCH).ok())
                .map(|value| (value.as_secs(), value.subsec_nanos())),
            inode,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Member {
    path: Box<str>,
    bytes: u64,
    /// Retained through pointer removal so interrupted cleanup can reclaim an
    /// orphaned blob on retry, without guessing its name from model metadata.
    blob: Option<Box<str>>,
    identity: Option<Identity>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Plan {
    alias: Box<str>,
    cache_dir: PathBuf,
    repository: Box<str>,
    revision: Box<str>,
    members: Box<[Member]>,
    #[serde(skip, default)]
    preview: Option<Value>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct Outcome {
    pub removed_files: usize,
    pub reclaimed_bytes: u64,
    pub shared_files: usize,
}

struct Layout {
    cache: PathBuf,
    repository: PathBuf,
    folder: String,
    snapshots: PathBuf,
    snapshot: PathBuf,
    blobs: PathBuf,
}
impl Layout {
    fn new(cache: &Path, repository: &str, revision: &str) -> Result<Self> {
        let (repo, suffix) = hub_parts(repository).map_err(|error| anyhow::anyhow!(error.message))?;
        ensure!(
            repo == repository && suffix.is_empty(),
            "cache removal requires a repository identity"
        );
        ensure!(
            revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "cache removal requires a pinned 40-character Hub commit"
        );
        ensure!(cache.is_absolute(), "cache directory must be absolute");
        let folder = format!("models--{}", repository.replace('/', "--"));
        let repository = cache.join(&folder);
        let snapshots = repository.join("snapshots");
        Ok(Self {
            cache: cache.into(),
            snapshot: snapshots.join(revision),
            blobs: repository.join("blobs"),
            repository,
            folder,
            snapshots,
        })
    }

    fn validate(&self) -> Result<bool> {
        if !real_directory(&self.cache, true)? {
            return Ok(false);
        }
        ensure!(
            self.cache.canonicalize()? == self.cache,
            "cache root changed since inspection"
        );
        if !real_directory(&self.repository, true)? {
            return Ok(false);
        }
        real_directory(&self.snapshots, true)?;
        real_directory(&self.snapshot, true)?;
        real_directory(&self.blobs, true)?;
        Ok(true)
    }

    fn pointer(&self, path: &str) -> Result<PathBuf> {
        ensure!(
            profiles::models::valid_library_path(path),
            "invalid captured cache path"
        );
        let pointer = self.snapshot.join(path);
        validate_parents(&self.snapshot, pointer.parent().context("cache file has no parent")?)?;
        Ok(pointer)
    }

    fn blob(&self, name: &str) -> Result<PathBuf> {
        ensure!(
            !name.is_empty()
                && name.len() <= 256
                && !matches!(name, "." | "..")
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte)),
            "invalid cache blob name"
        );
        Ok(self.blobs.join(name))
    }

    fn linked_blob(&self, pointer: &Path) -> Result<Box<str>> {
        let link = fs::read_link(pointer).context("read cached snapshot link")?;
        let target = lexical(&pointer.parent().context("cache pointer has no parent")?.join(link))?;
        ensure!(
            target.parent() == Some(self.blobs.as_path()),
            "snapshot link does not point to a blob in this repository"
        );
        let name = target
            .file_name()
            .and_then(|value| value.to_str())
            .context("cache blob name is not UTF-8")?;
        self.blob(name)?;
        Ok(name.into())
    }
}

fn real_directory(path: &Path, missing: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            ensure!(
                metadata.file_type().is_dir(),
                "cache parent is not a real directory: {}",
                path.display()
            );
            Ok(true)
        }
        Err(error) if missing && error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("inspect cache directory {}", path.display())),
    }
}

fn validate_parents(root: &Path, parent: &Path) -> Result<()> {
    let relative = parent
        .strip_prefix(root)
        .context("cache file is outside its snapshot")?;
    let mut current = root.to_path_buf();
    real_directory(&current, true)?;
    for part in relative.components() {
        ensure!(
            matches!(part, Component::Normal(_)),
            "invalid snapshot parent component"
        );
        current.push(part);
        if !real_directory(&current, true)? {
            break;
        }
    }
    Ok(())
}

fn lexical(path: &Path) -> Result<PathBuf> {
    let mut result = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => (),
            Component::ParentDir => {
                ensure!(result.pop(), "cache link escapes its root");
            }
            _ => result.push(part),
        }
    }
    ensure!(result.is_absolute(), "cache link must resolve to an absolute path");
    Ok(result)
}

fn metadata(path: &Path) -> Result<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("inspect cache file {}", path.display())),
    }
}

fn hardlinked(metadata: &Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        metadata.nlink() > 1
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        false
    }
}

impl Plan {
    pub fn new(record: &Record, records: &[Record]) -> Result<Self> {
        ensure!(
            record.owned_cache.is_none() && !Path::new(&record.source.model).is_absolute(),
            "this cleanup applies only to shared Hugging Face cache selections"
        );
        let library = record
            .library
            .as_ref()
            .context("cache cleanup requires an exact Library selection")?;
        ensure!(
            !library.files.is_empty() && library.files.len() <= 4096,
            "no bounded cache selection is recorded"
        );
        let cache_dir = record
            .source
            .cache_dir
            .as_deref()
            .context("no shared cache directory was captured")?
            .canonicalize()
            .context("resolve shared Hugging Face cache")?;
        let revision = record
            .source
            .revision
            .as_deref()
            .context("no pinned revision was captured")?;
        let layout = Layout::new(&cache_dir, &record.source.model, revision)?;
        layout.validate()?;
        if let Some(snapshot) = record
            .prepared
            .as_ref()
            .and_then(|value| value["snapshot_path"].as_str())
        {
            let selected = Path::new(snapshot);
            ensure!(
                lexical(selected)? == layout.snapshot
                    || selected.canonicalize().ok().as_ref() == Some(&layout.snapshot),
                "recorded snapshot does not match its repository and pinned revision"
            );
        }
        let mut members = Vec::with_capacity(library.files.len());
        let mut seen = BTreeSet::new();
        for file in library.files.iter() {
            ensure!(seen.insert(&file.path), "duplicate cache selection");
            let pointer = layout.pointer(&file.path)?;
            let observed = metadata(&pointer)?;
            let (blob, identity) = if let Some(observed) = observed {
                if observed.file_type().is_symlink() {
                    let blob = layout.linked_blob(&pointer)?;
                    let payload = metadata(&layout.blob(&blob)?)?;
                    if let Some(payload) = &payload {
                        ensure!(
                            payload.file_type().is_file() && payload.len() == file.bytes,
                            "cached payload changed or is not a regular file: {}",
                            file.path
                        );
                    }
                    (Some(blob), payload.as_ref().map(Identity::read))
                } else {
                    ensure!(
                        observed.file_type().is_file() && observed.len() == file.bytes,
                        "cached snapshot entry changed or is not a regular file: {}",
                        file.path
                    );
                    (None, Some(Identity::read(&observed)))
                }
            } else {
                (None, None)
            };
            members.push(Member {
                path: file.path.clone().into(),
                bytes: file.bytes,
                blob,
                identity,
            });
        }
        let mut plan = Self {
            alias: record.id.clone().into(),
            cache_dir,
            repository: record.source.model.clone().into(),
            revision: revision.into(),
            members: members.into_boxed_slice(),
            preview: None,
        };
        plan.preview = Some(plan.inspect(records)?.summary);
        Ok(plan)
    }

    pub fn snapshot_path(&self) -> PathBuf {
        self.cache_dir
            .join(format!("models--{}", self.repository.replace('/', "--")))
            .join("snapshots")
            .join(&*self.revision)
    }

    pub fn affected_paths(&self) -> Vec<PathBuf> {
        let snapshot = self.snapshot_path();
        let blobs = snapshot.parent().unwrap().parent().unwrap().join("blobs");
        let mut paths = BTreeSet::new();
        for member in &self.members {
            paths.insert(snapshot.join(&*member.path));
            if let Some(blob) = &member.blob {
                paths.insert(blobs.join(&**blob));
            }
        }
        paths.into_iter().collect()
    }

    /// Deserialized pending plans should refresh their preview before display.
    pub fn summary(&self) -> Value {
        self.preview.clone().unwrap_or_else(|| {
            json!({"can_delete_files":true,
            "removal_reason":"Retry the interrupted selected-file cache cleanup.","files":[],
            "reclaimable_bytes":0,"shared_files":0})
        })
    }

    pub fn refreshed_summary(&self, records: &[Record]) -> Result<Value> {
        Ok(self.inspect(records)?.summary)
    }

    fn layout(&self) -> Result<Layout> {
        ensure!(
            !self.members.is_empty() && self.members.len() <= 4096,
            "invalid cache removal selection"
        );
        let mut seen = BTreeSet::new();
        let layout = Layout::new(&self.cache_dir, &self.repository, &self.revision)?;
        for member in &self.members {
            ensure!(
                profiles::models::valid_library_path(&member.path) && seen.insert(&member.path),
                "invalid or repeated cache removal member"
            );
            if let Some(blob) = &member.blob {
                layout.blob(blob)?;
            }
        }
        Ok(layout)
    }

    fn validate_binding(&self, records: &[Record]) -> Result<()> {
        let current = records
            .iter()
            .find(|record| record.id == *self.alias)
            .context("cache alias no longer exists")?;
        ensure!(
            current.owned_cache.is_none()
                && current.source.model == *self.repository
                && current.source.revision.as_deref() == Some(&*self.revision),
            "cache alias binding changed"
        );
        let cache = current
            .source
            .cache_dir
            .as_deref()
            .context("cache alias has no captured directory")?;
        if cache.exists() {
            ensure!(cache.canonicalize()? == self.cache_dir, "cache alias directory changed");
        } else {
            ensure!(lexical(cache)? == self.cache_dir, "cache alias directory changed");
        }
        let library = current.library.as_ref().context("cache alias lost its manifest")?;
        ensure!(
            library.files.len() == self.members.len()
                && library.files.iter().all(|file| self
                    .members
                    .iter()
                    .any(|member| member.path.as_ref() == file.path && member.bytes == file.bytes)),
            "cache alias file selection changed"
        );
        Ok(())
    }

    fn inspect(&self, records: &[Record]) -> Result<Inspection> {
        self.validate_binding(records)?;
        let layout = self.layout()?;
        let exists = layout.validate()?;
        let references = if exists {
            snapshot_references(&layout)?
        } else {
            References::default()
        };
        let mut pointers = BTreeSet::new();
        let mut kept = BTreeMap::new();
        for member in &self.members {
            let pointer = layout.pointer(&member.path)?;
            if let Some(reason) = protection(self, &layout, member, records)? {
                kept.insert(member.path.clone(), reason);
            } else {
                pointers.insert(pointer);
            }
        }
        let mut removable_blobs = BTreeSet::new();
        let mut shared_blobs = BTreeSet::new();
        for member in &self.members {
            let Some(blob) = &member.blob else {
                continue;
            };
            let payload = metadata(&layout.blob(blob)?)?;
            let shared = references.uncertain
                || references
                    .blobs
                    .get(blob.as_ref())
                    .is_some_and(|paths| paths.iter().any(|path| !pointers.contains(path)))
                || payload.as_ref().is_some_and(hardlinked)
                || self
                    .members
                    .iter()
                    .any(|other| other.blob.as_ref() == Some(blob) && kept.contains_key(&other.path));
            if shared {
                shared_blobs.insert(blob.clone());
            } else {
                removable_blobs.insert(blob.clone());
            }
        }
        let mut reclaimable_bytes = 0u64;
        let mut counted = BTreeSet::new();
        let mut shared_files = 0usize;
        let mut rows = Vec::with_capacity(self.members.len());
        for member in &self.members {
            let pointer = layout.pointer(&member.path)?;
            self.validate_member(&layout, member)?;
            let protected = kept.get(&member.path);
            let shared = member.blob.as_ref().is_some_and(|blob| shared_blobs.contains(blob));
            if protected.is_some() || shared {
                shared_files += 1;
            }
            let reason = if let Some(reason) = protected {
                reason.clone()
            } else if shared {
                "Remove this snapshot link; keep the backing blob because another snapshot or hard link still uses it."
                    .into()
            } else if member.blob.is_some() {
                "Remove this selected snapshot link and its unreferenced backing blob.".into()
            } else if metadata(&pointer)?.is_none() {
                "Already absent; finish removing the alias without deleting other cache files.".into()
            } else {
                "Remove this cached file copy. Any unidentified backing blob is retained.".into()
            };
            if protected.is_none() {
                if let Some(blob) = &member.blob {
                    if removable_blobs.contains(blob)
                        && counted.insert(blob.clone())
                        && let Some(payload) = metadata(&layout.blob(blob)?)?
                    {
                        reclaimable_bytes = reclaimable_bytes
                            .checked_add(payload.len())
                            .context("cache byte count overflow")?;
                    }
                } else if let Some(payload) = metadata(&pointer)?
                    && !hardlinked(&payload)
                {
                    reclaimable_bytes = reclaimable_bytes
                        .checked_add(payload.len())
                        .context("cache byte count overflow")?;
                }
            }
            rows.push(json!({"path":member.path,"bytes":member.bytes,
                "action":if protected.is_some(){"keep"}else{"remove"},"reason":reason}));
        }
        let can_delete_files = kept.len() < self.members.len();
        let summary = json!({"can_delete_files":can_delete_files,
            "removal_reason":if can_delete_files {"Remove only this alias's selected cache files. Shared references are checked again when removal starts."}
                else {"Other aliases or registered models still require every selected file. Remove the alias to keep those files."},
            "files":rows,"reclaimable_bytes":reclaimable_bytes,"shared_files":shared_files});
        Ok(Inspection {
            summary,
            pointers,
            removable_blobs,
            shared_files,
        })
    }

    fn validate_member(&self, layout: &Layout, member: &Member) -> Result<()> {
        let pointer = layout.pointer(&member.path)?;
        if let Some(observed) = metadata(&pointer)? {
            if let Some(blob) = &member.blob {
                ensure!(
                    observed.file_type().is_symlink() && layout.linked_blob(&pointer)? == *blob,
                    "snapshot entry changed since removal was prepared: {}",
                    member.path
                );
            } else {
                ensure!(
                    observed.file_type().is_file() && member.identity.as_ref() == Some(&Identity::read(&observed)),
                    "snapshot entry changed since removal was prepared: {}",
                    member.path
                );
            }
        }
        if let Some(blob) = &member.blob
            && let Some(payload) = metadata(&layout.blob(blob)?)?
        {
            ensure!(
                payload.file_type().is_file() && member.identity.as_ref() == Some(&Identity::read(&payload)),
                "cache blob changed since removal was prepared: {}",
                member.path
            );
        }
        Ok(())
    }

    /// Run on a blocking owner after persisting this plan. The caller freezes
    /// registry mutations and live consumers until this operation finishes.
    pub fn execute(&self, records: &[Record]) -> Result<Outcome> {
        self.validate_binding(records)?;
        let layout = self.layout()?;
        if !layout.validate()? {
            return Ok(Outcome::default());
        }
        let _locks = lock_blobs(&layout, &self.members)?;
        let observed = self.inspect(records)?;
        let mut outcome = Outcome {
            shared_files: observed.shared_files,
            ..Default::default()
        };
        for member in &self.members {
            let pointer = layout.pointer(&member.path)?;
            if !observed.pointers.contains(&pointer) {
                continue;
            }
            self.validate_member(&layout, member)?;
            if let Some(payload) = metadata(&pointer)? {
                fs::remove_file(&pointer).with_context(|| format!("remove selected snapshot file {}", member.path))?;
                outcome.removed_files += 1;
                if member.blob.is_none() && !hardlinked(&payload) {
                    outcome.reclaimed_bytes = outcome
                        .reclaimed_bytes
                        .checked_add(payload.len())
                        .context("cache byte count overflow")?;
                }
            }
        }
        // Recheck links after removing our pointers. SDK locks cover transfers;
        // its cached-pointer fast paths do not always lock. The controller also
        // excludes this server's downloads. Unrelated cache writers must avoid
        // concurrent mutation while cleanup runs.
        let references = snapshot_references(&layout)?;
        for blob in observed.removable_blobs {
            if references.uncertain
                || references
                    .blobs
                    .get(blob.as_ref())
                    .is_some_and(|paths| !paths.is_empty())
            {
                continue;
            }
            let path = layout.blob(&blob)?;
            if let Some(payload) = metadata(&path)? {
                ensure!(payload.file_type().is_file(), "cache blob became a non-file");
                if hardlinked(&payload) {
                    continue;
                }
                let expected = self
                    .members
                    .iter()
                    .find(|member| member.blob.as_ref() == Some(&blob))
                    .unwrap();
                ensure!(
                    expected.identity.as_ref() == Some(&Identity::read(&payload)),
                    "cache blob changed during removal"
                );
                fs::remove_file(&path).context("remove unreferenced cache blob")?;
                outcome.reclaimed_bytes = outcome
                    .reclaimed_bytes
                    .checked_add(payload.len())
                    .context("cache byte count overflow")?;
            }
        }
        Ok(outcome)
    }
}

struct Inspection {
    summary: Value,
    pointers: BTreeSet<PathBuf>,
    removable_blobs: BTreeSet<Box<str>>,
    shared_files: usize,
}

#[derive(Default)]
struct References {
    blobs: BTreeMap<Box<str>, Vec<PathBuf>>,
    uncertain: bool,
}

fn snapshot_references(layout: &Layout) -> Result<References> {
    let mut result = References::default();
    if !real_directory(&layout.snapshots, true)? {
        return Ok(result);
    }
    let mut pending = vec![(layout.snapshots.clone(), 0usize)];
    let mut count = 0usize;
    while let Some((directory, depth)) = pending.pop() {
        ensure!(
            depth <= DEPTH_LIMIT,
            "cache snapshot tree exceeds the cleanup depth bound"
        );
        for entry in fs::read_dir(&directory).context("scan cached snapshot references")? {
            let entry = entry?;
            count += 1;
            ensure!(
                count <= SCAN_LIMIT,
                "cache repository exceeds the {SCAN_LIMIT}-entry cleanup scan bound"
            );
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push((entry.path(), depth + 1));
            } else if kind.is_symlink() {
                match layout.linked_blob(&entry.path()) {
                    Ok(blob) => result.blobs.entry(blob).or_default().push(entry.path()),
                    Err(_) => result.uncertain = true,
                }
            } else if !kind.is_file() {
                result.uncertain = true;
            }
        }
    }
    Ok(result)
}

fn same_cache(record: &Record, cache: &Path, source: &str) -> Result<bool> {
    let Some(other) = profiles::models::effective_cache_dir(source, record.source.cache_dir.as_deref()) else {
        return Ok(false);
    };
    match other.canonicalize() {
        Ok(path) => Ok(path == cache),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).context("check another registered cache"),
    }
}

fn protection(plan: &Plan, layout: &Layout, member: &Member, records: &[Record]) -> Result<Option<String>> {
    let pointer = layout.pointer(&member.path)?;
    let blob = member.blob.as_ref().map(|blob| layout.blob(blob)).transpose()?;
    for record in records.iter().filter(|record| record.id != *plan.alias) {
        if record.source.model == *plan.repository && same_cache(record, &plan.cache_dir, &record.source.model)? {
            if let Some(library) = &record.library {
                if record.source.revision.as_deref() == Some(&*plan.revision)
                    && library.files.iter().any(|file| file.path == *member.path)
                {
                    return Ok(Some(format!("Keep: alias @{} also selects this file.", record.id)));
                }
            } else {
                let folder = record.source.subfolder.as_deref().unwrap_or_default();
                if folder.is_empty() || member.path.starts_with(&format!("{folder}/")) {
                    return Ok(Some(format!(
                        "Keep: registered model {} uses this repository without an exact asset manifest.",
                        record.id
                    )));
                }
            }
        }
        // A file-shaped model/adapter registration is an entrypoint, not an
        // exact dependency manifest. Preserve its component folder so loader-
        // required configuration and sibling shards survive without duplicating
        // loader filename rules here. Captured Library manifests remain exact.
        for (remote, exact) in [
            (Some(record.source.model.as_str()), record.library.is_some()),
            (record.source.adapter.as_deref(), false),
        ] {
            let Some(remote) = remote else { continue };
            if Path::new(remote).is_absolute() {
                continue;
            }
            if let Ok((repository, suffix)) = hub_parts(remote)
                && repository == &*plan.repository
                && !suffix.is_empty()
                && same_cache(record, &plan.cache_dir, remote)?
            {
                let folder = suffix.rsplit_once('/').map_or("", |(folder, _)| folder);
                if if exact {
                    suffix == &*member.path
                } else {
                    folder.is_empty() || member.path.starts_with(&format!("{folder}/"))
                } {
                    return Ok(Some(format!(
                        "Keep: registered model {} uses this cached component.",
                        record.id
                    )));
                }
            }
        }
        if record.source.adapter.as_deref() == Some(&*plan.repository)
            && same_cache(record, &plan.cache_dir, &plan.repository)?
        {
            return Ok(Some(format!(
                "Keep: registered model {} uses an adapter from this repository.",
                record.id
            )));
        }
        // A captured remote manifest is the exact reference set. Its prepared
        // snapshot root may also contain another alias's unrelated component.
        if record.library.is_some() && !Path::new(&record.source.model).is_absolute() {
            continue;
        }
        let model = Path::new(&record.source.model);
        let model = model.is_absolute().then(|| {
            let folder = record.source.subfolder.as_deref().unwrap_or_default();
            if folder.is_empty() {
                model.to_path_buf()
            } else {
                model.join(folder)
            }
        });
        let adapter = record
            .source
            .adapter
            .as_deref()
            .map(Path::new)
            .filter(|path| path.is_absolute());
        let prepared = record
            .prepared
            .as_ref()
            .and_then(|value| value["local_path"].as_str())
            .map(Path::new);
        for (consumer, component) in model
            .as_deref()
            .into_iter()
            .map(|path| (path, record.library.is_none()))
            .chain(adapter.map(|path| (path, true)))
            .chain(record.source.chat_assets.as_deref().map(|path| (path, false)))
            .chain(prepared.map(|path| (path, record.library.is_none())))
        {
            let lookup = std::path::absolute(consumer)?;
            let logical = lexical(&lookup)?;
            // Resolve the original parent: symlink/.. lookup differs from a
            // lexical parent, and the final file may itself link to a blob.
            let component = if component && !consumer.is_dir() {
                lookup
                    .parent()
                    .context("registered file source has no component directory")?
            } else {
                &lookup
            };
            let resolved = component.canonicalize().ok();
            if pointer.starts_with(component)
                || logical.starts_with(&pointer)
                || resolved.as_ref().is_some_and(|consumer| pointer.starts_with(consumer))
                || profiles::models::paths_reference_storage(&pointer, [consumer, component])?
                || blob.as_ref().is_some_and(|blob| {
                    profiles::models::paths_reference_storage(blob, [consumer, component]).unwrap_or(true)
                })
            {
                return Ok(Some(format!(
                    "Keep: registered source {} references this cached path.",
                    record.id
                )));
            }
        }
    }
    Ok(None)
}

fn lock_blobs(layout: &Layout, members: &[Member]) -> Result<Vec<File>> {
    let names: BTreeSet<_> = members.iter().filter_map(|member| member.blob.as_deref()).collect();
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let locks = layout.cache.join(".locks");
    for path in [&locks, &locks.join(&layout.folder)] {
        match fs::create_dir(path) {
            Ok(()) => (),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                real_directory(path, false)?;
            }
            Err(error) => return Err(error).context("open Hub cache lock directory"),
        }
    }
    let mut held = Vec::with_capacity(names.len());
    for name in names {
        layout.blob(name)?;
        let path = locks.join(&layout.folder).join(format!("{name}.lock"));
        if let Some(metadata) = metadata(&path)? {
            ensure!(metadata.file_type().is_file(), "cache lock is not a regular file");
        }
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW);
        }
        let file = options.open(path).context("open Hub cache blob lock")?;
        file.try_lock().map_err(|error| {
            anyhow::anyhow!("a cache transfer owns this blob; retry removal after it finishes: {error}")
        })?;
        held.push(file);
    }
    Ok(held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use profiles::models::{
        LibraryFile,
        LibraryKind,
        LibrarySource,
    };

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Result<Self> {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target")
                .join(format!(
                    "library-cache-cleanup-{}-{}",
                    std::process::id(),
                    std::time::SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
                ));
            fs::create_dir_all(&root)?;
            Ok(Self(root.canonicalize()?))
        }
        fn layout(&self, revision: &str) -> Result<Layout> {
            let layout = Layout::new(&self.0, "owner/repo", revision)?;
            fs::create_dir_all(&layout.snapshot)?;
            fs::create_dir_all(&layout.blobs)?;
            Ok(layout)
        }
        fn record(&self, alias: &str, revision: &str, files: &[(&str, u64)]) -> Result<Record> {
            let layout = self.layout(revision)?;
            Ok(Record {
                id: alias.into(),
                source: serde_json::from_value(json!({"model":"owner/repo","revision":revision,
                    "subfolder":"","cache_dir":self.0}))?,
                images: false,
                prepared: Some(json!({"snapshot_path":layout.snapshot,"local_path":layout.snapshot})),
                capabilities: None,
                owned_cache: None,
                acquisition: None,
                library: Some(LibrarySource {
                    kind: LibraryKind::Directory,
                    file: None,
                    files: files
                        .iter()
                        .map(|(path, bytes)| LibraryFile {
                            path: (*path).into(),
                            bytes: *bytes,
                        })
                        .collect(),
                    entrypoint: String::new(),
                    requested_revision: "main".into(),
                }),
            })
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn revision(character: char) -> String {
        character.to_string().repeat(40)
    }

    #[cfg(unix)]
    fn linked(layout: &Layout, name: &str, blob: &str, bytes: &[u8]) -> Result<()> {
        fs::write(layout.blob(blob)?, bytes)?;
        let pointer = layout.snapshot.join(name);
        fs::create_dir_all(pointer.parent().unwrap())?;
        std::os::unix::fs::symlink(layout.blob(blob)?, pointer)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn selected_cache_cleanup_preserves_other_aliases_and_components() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        linked(&layout, "text/model.safetensors", "text-blob", b"BF16")?;
        linked(&layout, "vae/model.safetensors", "vae-blob", b"VAE")?;
        let first = directory.record("text", &commit, &[("text/model.safetensors", 4)])?;
        let duplicate = directory.record("another-text", &commit, &[("text/model.safetensors", 4)])?;
        let vae = directory.record("vae", &commit, &[("vae/model.safetensors", 3)])?;
        let records = [first.clone(), duplicate.clone(), vae.clone()];
        let plan = Plan::new(&first, &records)?;
        assert_eq!(plan.summary()["can_delete_files"], false);
        assert_eq!(plan.execute(&records)?.removed_files, 0);
        assert!(layout.snapshot.join("text/model.safetensors").is_file());
        let records = [first.clone(), vae];
        let plan = Plan::new(&first, &records)?;
        assert_eq!(plan.summary()["reclaimable_bytes"], 4);
        let outcome = plan.execute(&records)?;
        assert_eq!(outcome.removed_files, 1);
        assert_eq!(outcome.reclaimed_bytes, 4);
        assert!(!layout.blob("text-blob")?.exists());
        assert_eq!(fs::read(layout.snapshot.join("vae/model.safetensors"))?, b"VAE");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn another_snapshot_keeps_a_blob_until_its_last_pointer_is_removed() -> Result<()> {
        let directory = Directory::new()?;
        let first_commit = revision('a');
        let next_commit = revision('b');
        let first = directory.layout(&first_commit)?;
        let next = directory.layout(&next_commit)?;
        linked(&first, "model.safetensors", "shared-blob", b"shared")?;
        std::os::unix::fs::symlink(next.blob("shared-blob")?, next.snapshot.join("model.safetensors"))?;
        let old = directory.record("old", &first_commit, &[("model.safetensors", 6)])?;
        let new = directory.record("new", &next_commit, &[("model.safetensors", 6)])?;
        let records = [old.clone(), new.clone()];
        let plan = Plan::new(&old, &records)?;
        assert_eq!(plan.summary()["reclaimable_bytes"], 0);
        assert_eq!(plan.summary()["files"][0]["action"], "remove");
        let outcome = plan.execute(&records)?;
        assert_eq!(outcome.removed_files, 1);
        assert_eq!(outcome.reclaimed_bytes, 0);
        assert_eq!(fs::read(next.snapshot.join("model.safetensors"))?, b"shared");
        let plan = Plan::new(&new, std::slice::from_ref(&new))?;
        assert_eq!(plan.execute(std::slice::from_ref(&new))?.reclaimed_bytes, 6);
        assert!(!first.blob("shared-blob")?.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn persisted_plan_finishes_after_pointer_removal_and_rechecks_new_aliases() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        linked(&layout, "model.safetensors", "weights", b"weights")?;
        let record = directory.record("bf16", &commit, &[("model.safetensors", 7)])?;
        let plan = Plan::new(&record, std::slice::from_ref(&record))?;
        let saved = serde_json::to_value(&plan)?;
        let duplicate = directory.record("shared", &commit, &[("model.safetensors", 7)])?;
        assert_eq!(
            plan.execute(&[record.clone(), duplicate])?.removed_files,
            0,
            "a reference added after preview must be retained"
        );
        fs::remove_file(layout.snapshot.join("model.safetensors"))?;
        let retry: Plan = serde_json::from_value(saved)?;
        assert_eq!(retry.execute(std::slice::from_ref(&record))?.reclaimed_bytes, 7);
        assert!(!layout.blob("weights")?.exists());
        assert_eq!(retry.execute(std::slice::from_ref(&record))?.removed_files, 0);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn unsafe_snapshot_links_and_parent_traversal_never_authorize_cleanup() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        let external = directory.0.join("quantized-output.safetensors");
        fs::write(&external, b"keep")?;
        std::os::unix::fs::symlink(&external, layout.snapshot.join("model.safetensors"))?;
        let record = directory.record("bad", &commit, &[("model.safetensors", 4)])?;
        assert!(Plan::new(&record, std::slice::from_ref(&record)).is_err());
        fs::remove_file(layout.snapshot.join("model.safetensors"))?;
        std::os::unix::fs::symlink(&directory.0, layout.snapshot.join("component"))?;
        let record = directory.record("bad", &commit, &[("component/quantized-output.safetensors", 4)])?;
        assert!(Plan::new(&record, std::slice::from_ref(&record)).is_err());
        assert_eq!(fs::read(external)?, b"keep");
        let record = directory.record("bad", &commit, &[("../model.safetensors", 4)])?;
        assert!(Plan::new(&record, std::slice::from_ref(&record)).is_err());
        Ok(())
    }

    #[test]
    fn cached_file_copies_are_removable_without_guessing_a_backing_blob() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        fs::write(layout.snapshot.join("model.safetensors"), b"copy")?;
        fs::write(layout.blob("unknown-copy-source")?, b"copy")?;
        let record = directory.record("copy", &commit, &[("model.safetensors", 4)])?;
        let plan = Plan::new(&record, std::slice::from_ref(&record))?;
        let outcome = plan.execute(std::slice::from_ref(&record))?;
        assert_eq!(outcome.removed_files, 1);
        assert_eq!(outcome.reclaimed_bytes, 4);
        assert_eq!(fs::read(layout.blob("unknown-copy-source")?)?, b"copy");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn blob_locks_and_hard_links_keep_payload_owners_safe() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        linked(&layout, "model.safetensors", "weights", b"weights")?;
        let record = directory.record("bf16", &commit, &[("model.safetensors", 7)])?;
        let plan = Plan::new(&record, std::slice::from_ref(&record))?;
        let held = lock_blobs(&layout, &plan.members)?;
        assert!(plan.execute(std::slice::from_ref(&record)).is_err());
        assert!(layout.snapshot.join("model.safetensors").is_file());
        drop(held);
        let external = directory.0.join("other-owner");
        fs::hard_link(layout.blob("weights")?, &external)?;
        let plan = Plan::new(&record, std::slice::from_ref(&record))?;
        assert_eq!(plan.summary()["reclaimable_bytes"], 0);
        let outcome = plan.execute(std::slice::from_ref(&record))?;
        assert_eq!(outcome.reclaimed_bytes, 0);
        assert_eq!(fs::read(external)?, b"weights");
        assert!(layout.blob("weights")?.is_file());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn registered_text_sources_are_conservative_without_a_file_manifest() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        linked(&layout, "model.safetensors", "weights", b"weights")?;
        let record = directory.record("bf16", &commit, &[("model.safetensors", 7)])?;
        let mut text = record.clone();
        text.id = "served-text".into();
        text.library = None;
        text.prepared = None;
        let plan = Plan::new(&record, &[record.clone(), text.clone()])?;
        assert_eq!(plan.summary()["can_delete_files"], false);
        text.source.model = layout.snapshot.to_string_lossy().into_owned();
        text.source.cache_dir = None;
        let plan = Plan::new(&record, &[record.clone(), text])?;
        assert_eq!(plan.summary()["can_delete_files"], false);
        Ok(())
    }

    #[cfg(unix)]
    fn registered_file_keeps_component(entrypoint: &str, dependency: &str, adapter: bool, local: bool) -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        linked(&layout, entrypoint, "entrypoint", b"weights")?;
        linked(&layout, dependency, "dependency", b"required")?;
        linked(&layout, "unrelated/model.safetensors", "unrelated", b"other")?;
        let assets = directory.record(
            "assets",
            &commit,
            &[(entrypoint, 7), (dependency, 8), ("unrelated/model.safetensors", 5)],
        )?;
        let mut text = assets.clone();
        text.id = "served-text".into();
        text.library = None;
        text.prepared = None;
        let source = if local {
            layout.snapshot.join(entrypoint).to_string_lossy().into_owned()
        } else {
            format!("owner/repo/{entrypoint}")
        };
        if adapter {
            text.source.model = "owner/base".into();
            text.source.adapter = Some(source);
            text.source.adapter_revision = Some(commit);
        } else {
            text.source.model = source;
        }
        let records = [assets.clone(), text];
        let plan = Plan::new(&assets, &records)?;
        let outcome = plan.execute(&records)?;
        assert!(
            layout.snapshot.join(dependency).is_file(),
            "registered file source still needs {dependency}"
        );
        assert!(layout.snapshot.join(entrypoint).is_file());
        assert_eq!(outcome.removed_files, 1);
        assert_eq!(outcome.reclaimed_bytes, 5);
        assert!(!layout.snapshot.join("unrelated/model.safetensors").exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn registered_adapter_file_preserves_its_sibling_configuration() -> Result<()> {
        registered_file_keeps_component(
            "checkpoint-500/adapter_model.safetensors",
            "checkpoint-500/adapter_config.json",
            true,
            false,
        )
    }

    #[cfg(unix)]
    #[test]
    fn registered_gguf_part_preserves_its_required_siblings() -> Result<()> {
        registered_file_keeps_component(
            "weights/model-00001-of-00002.gguf",
            "weights/model-00002-of-00002.gguf",
            false,
            false,
        )
    }

    #[cfg(unix)]
    #[test]
    fn local_adapter_file_preserves_its_sibling_configuration() -> Result<()> {
        registered_file_keeps_component(
            "checkpoint-500/adapter_model.safetensors",
            "checkpoint-500/adapter_config.json",
            true,
            true,
        )
    }

    #[cfg(unix)]
    #[test]
    fn local_gguf_part_preserves_its_required_siblings() -> Result<()> {
        registered_file_keeps_component(
            "weights/model-00001-of-00002.gguf",
            "weights/model-00002-of-00002.gguf",
            false,
            true,
        )
    }

    #[cfg(unix)]
    #[test]
    fn local_adapter_component_keeps_symlink_parent_lookup_semantics() -> Result<()> {
        let directory = Directory::new()?;
        let commit = revision('a');
        let layout = directory.layout(&commit)?;
        let weights = "checkpoint-500/adapter_model.safetensors";
        let config = "checkpoint-500/adapter_config.json";
        linked(&layout, weights, "weights", b"factors")?;
        linked(&layout, config, "config", b"config")?;
        linked(&layout, "unrelated/model.safetensors", "unrelated", b"other")?;
        let external = directory.0.join("external");
        fs::create_dir_all(&external)?;
        fs::create_dir_all(layout.snapshot.join("nested"))?;
        std::os::unix::fs::symlink(layout.snapshot.join("nested"), external.join("jump"))?;
        let alias_path = external.join("jump/..").join(weights);
        assert!(alias_path.is_file());
        let assets = directory.record(
            "assets",
            &commit,
            &[(weights, 7), (config, 6), ("unrelated/model.safetensors", 5)],
        )?;
        let mut text = assets.clone();
        text.id = "served-text".into();
        text.library = None;
        text.prepared = None;
        text.source.model = "owner/base".into();
        text.source.adapter = Some(alias_path.to_string_lossy().into_owned());
        let records = [assets.clone(), text];
        let outcome = Plan::new(&assets, &records)?.execute(&records)?;
        assert!(
            layout.snapshot.join(config).is_file(),
            "the adapter's actual sibling config must survive"
        );
        assert!(alias_path.is_file());
        assert_eq!(outcome.removed_files, 1);
        assert_eq!(outcome.reclaimed_bytes, 5);
        assert!(!layout.snapshot.join("unrelated/model.safetensors").exists());
        Ok(())
    }
}
