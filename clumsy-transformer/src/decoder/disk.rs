//! Managed immutable cache files. Numerical representation and publication stay
//! with decoder state; the directory owns bounded optional restart records.
use super::{
    BackingStore,
    backing::{
        CopyLease,
        CopyValue,
    },
    state::{
        HOST_COPY_CHUNK,
        StateCheckpoint,
        StateData,
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    EncodedHistory,
    EncodedLayout,
    EncodedParameters,
    EncodedRange,
    FileBacking,
    FileChecksum,
    Result,
    StoredBytes,
    StoredTensor,
    U24,
};
use clumsy_runtime::fs::{
    File,
    OpenOptions,
};
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    any::Any,
    cell::{
        Cell,
        RefCell,
    },
    collections::HashMap,
    io::{
        Read,
        Seek,
        SeekFrom,
    },
    path::{
        Path,
        PathBuf,
    },
    rc::{
        Rc,
        Weak,
    },
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

const MAX_RESTART_RECORDS: usize = 64;
const MAX_INDEX_BYTES: u64 = 1024 * 1024;
const RESTART_VERSION: u32 = 2;

/// Each namespace identifies immutable model artifacts and interpretation. It
/// is separate from the process-local namespace that guards live publication.
#[derive(Clone, Debug)]
pub struct DiskCacheConfig {
    pub directory: PathBuf,
    pub capacity_bytes: u64,
    /// Maximum managed payload files, including reservations and in-flight
    /// owners. Unix admission also leaves headroom below the soft process limit.
    pub capacity_files: usize,
    pub host_bytes: u64,
    pub namespace: String,
}
impl DiskCacheConfig {
    pub const DEFAULT_CAPACITY_FILES: usize = 1024;
}
struct FileBudget {
    configured: usize,
    capacity: usize,
    used: Cell<usize>,
    peak: Cell<usize>,
    failures: Cell<u64>,
    open_failures: Cell<u64>,
}
/// Reserve before yielding; one slot moves into each immutable Record. Shared
/// regions and submitted transfers keep that slot until the physical owner
/// retires. An export reserves its whole inventory at preflight so a quota
/// failure cannot arrive later as a failed asynchronous preservation job.
pub(super) struct FileReservation {
    budget: Rc<FileBudget>,
    count: usize,
}
impl FileReservation {
    pub(super) fn take(&mut self) -> Self {
        assert!(self.count > 0, "file creation exceeds its reserved inventory");
        self.count -= 1;
        Self {
            budget: self.budget.clone(),
            count: 1,
        }
    }
}
impl Drop for FileReservation {
    fn drop(&mut self) {
        self.budget.used.set(self.budget.used.get() - self.count);
    }
}
fn file_capacity(configured: usize) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit writes one valid, initialized rlimit value.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if limit.rlim_cur != libc::RLIM_INFINITY {
            let soft = usize::try_from(limit.rlim_cur).unwrap_or(usize::MAX);
            // Leave up to 64 handles for the lock, indexes, runtime, weights
            // and sockets; at very small limits retain half as headroom.
            return Ok(configured.min(soft - soft.div_ceil(2).min(64)));
        }
    }
    Ok(configured)
}
fn descriptor_pressure(error: &anyhow::Error) -> bool {
    #[cfg(unix)]
    {
        error
            .chain()
            .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
            .any(|cause| matches!(cause.raw_os_error(), Some(libc::EMFILE | libc::ENFILE)))
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}
struct DirectoryLock(std::fs::File);
impl Drop for DirectoryLock {
    fn drop(&mut self) {
        // A concurrent spawn can inherit the descriptor until exec. Release
        // the lock at the last intentional owner, not that unrelated close.
        // Scan workers share this guard, including during runtime cancellation.
        if let Err(error) = self.0.unlock() {
            log::warn!("KV directory unlock failed: {error}");
        }
    }
}
struct Directory {
    path: PathBuf,
    _lock: std::sync::Arc<DirectoryLock>,
    closing: Cell<bool>,
    poisoned: Cell<bool>,
    quarantine: RefCell<Vec<Rc<dyn Any>>>,
    files: Rc<FileBudget>,
}
pub(super) struct Record {
    directory: Rc<Directory>,
    _files: FileReservation,
    name: String,
    path: RefCell<PathBuf>,
    bytes: Cell<u64>,
    checksums: RefCell<Vec<FileChecksum>>,
    published_refs: Cell<usize>,
    charge: RefCell<Option<Weak<dyn Any>>>,
}
impl Record {
    pub(super) fn charge(&self, charge: Rc<dyn Any>) {
        *self.charge.borrow_mut() = Some(Rc::downgrade(&charge));
    }
    fn metadata(&self) -> RecordMetadata {
        RecordMetadata {
            name: self.name.clone(),
            bytes: self.bytes.get(),
            checksums: self.checksums.borrow().clone(),
        }
    }
}
impl Drop for Record {
    fn drop(&mut self) {
        if self.directory.closing.get() && self.published_refs.get() != 0 {
            return;
        }
        if let Err(error) = std::fs::remove_file(self.path.get_mut())
            && error.kind() != std::io::ErrorKind::NotFound
        {
            // A failed unlink cannot earn capacity. Keep any completed charge
            // and refuse further files until this directory owner is reopened.
            self.directory.poisoned.set(true);
            if let Some(charge) = self.charge.get_mut().as_ref().and_then(Weak::upgrade) {
                self.directory.quarantine.borrow_mut().push(charge);
            }
            log::warn!("KV file reclamation failed: {error}");
        }
    }
}
pub(super) struct PendingFile {
    pub(super) file: File,
    pub(super) record: Rc<Record>,
}
impl PendingFile {
    pub(super) async fn publish(self, mut checksums: Vec<FileChecksum>) -> Result<()> {
        checksums.sort_by_key(|part| part.offset);
        let mut end = 0u64;
        for part in &checksums {
            ensure!(
                (1..=HOST_COPY_CHUNK).contains(&part.bytes),
                "invalid disk record chunk size"
            );
            ensure!(part.offset == end, "disk record writes have a gap or overlap");
            end = end
                .checked_add(part.bytes as u64)
                .context("disk record extent overflow")?;
        }
        ensure!(
            self.file.metadata().await?.length == end,
            "disk record has incomplete payload"
        );
        let from = self.record.path.borrow().clone();
        let to = self.record.directory.path.join(&self.record.name);
        let target = to.clone();
        clumsy_runtime::run_blocking(move || std::fs::rename(from, target)).await??;
        *self.record.path.borrow_mut() = to;
        self.record.bytes.set(end);
        *self.record.checksums.borrow_mut() = checksums;
        Ok(())
    }
}
struct SavedEntry {
    tokens: Vec<U24>,
    data: StateData,
    records: Vec<Rc<Record>>,
    path: PathBuf,
    directory: Rc<Directory>,
}
impl Drop for SavedEntry {
    fn drop(&mut self) {
        if self.directory.closing.get() {
            return;
        }
        if let Err(error) = std::fs::remove_file(&self.path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            self.directory.poisoned.set(true);
            log::warn!("KV index reclamation failed: {error}");
        }
        for record in &self.records {
            record.published_refs.set(record.published_refs.get() - 1);
        }
    }
}
pub(super) struct DiskBackend {
    directory: Rc<Directory>,
    namespace: String,
    saved: RefCell<Vec<SavedEntry>>,
    pub(super) restart_hits: Cell<u64>,
    pub(super) prefix_restores: Cell<u64>,
    pub(super) restart_rejected: Cell<u64>,
    pub(super) publication_failures: Cell<u64>,
    io: Cell<[u64; 23]>,
    observed: RefCell<HashMap<usize, (Weak<()>, [u64; 23])>>,
    registration_errors: RefCell<Vec<String>>,
}
impl Drop for DiskBackend {
    fn drop(&mut self) {
        self.directory.closing.set(true);
    }
}
fn unique(prefix: &str, extension: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!(
        "{prefix}-{time:032x}-{:08x}-{:016x}.{extension}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}
fn managed_name(value: &str, prefix: &str, extension: &str) -> bool {
    let Some(middle) = value
        .strip_prefix(prefix)
        .and_then(|value| value.strip_suffix(extension))
    else {
        return false;
    };
    let parts = middle.split('-').collect::<Vec<_>>();
    parts.len() == 3
        && parts
            .iter()
            .zip([32, 8, 16])
            .all(|(part, length)| part.len() == length && part.bytes().all(|b| b.is_ascii_hexdigit()))
}
impl DiskBackend {
    pub(super) async fn open(config: &DiskCacheConfig) -> Result<Self> {
        ensure!(
            config.capacity_bytes > 0
                && config.capacity_files > 0
                && !config.namespace.is_empty()
                && config.namespace.len() <= 4096,
            "disk backing needs positive payload and file budgets and an immutable namespace"
        );
        let capacity = file_capacity(config.capacity_files)?;
        let path = config.directory.clone();
        let selected = path.clone();
        let lock = clumsy_runtime::run_blocking(move || -> std::io::Result<_> {
            std::fs::create_dir_all(&selected)?;
            let lock = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(selected.join("owner.lock"))?;
            lock.try_lock().map_err(std::io::Error::other)?;
            Ok(DirectoryLock(lock))
        })
        .await??;
        Ok(Self {
            directory: Rc::new(Directory {
                path,
                _lock: std::sync::Arc::new(lock),
                closing: Cell::new(false),
                poisoned: Cell::new(false),
                quarantine: RefCell::new(Vec::new()),
                files: Rc::new(FileBudget {
                    configured: config.capacity_files,
                    capacity,
                    used: Cell::new(0),
                    peak: Cell::new(0),
                    failures: Cell::new(0),
                    open_failures: Cell::new(0),
                }),
            }),
            namespace: config.namespace.clone(),
            saved: RefCell::new(Vec::new()),
            restart_hits: Cell::new(0),
            prefix_restores: Cell::new(0),
            restart_rejected: Cell::new(0),
            publication_failures: Cell::new(0),
            io: Cell::new([0; 23]),
            observed: RefCell::new(HashMap::new()),
            registration_errors: RefCell::new(Vec::new()),
        })
    }
    pub(super) fn available_files(&self) -> usize {
        self.directory.files.capacity - self.directory.files.used.get()
    }
    pub(super) fn reserve_files(&self, store: &BackingStore, count: usize) -> Result<FileReservation> {
        let budget = &self.directory.files;
        loop {
            let required = budget
                .used
                .get()
                .checked_add(count)
                .context("disk file inventory overflow")?;
            if required <= budget.capacity {
                budget.used.set(required);
                budget.peak.set(budget.peak.get().max(required));
                return Ok(FileReservation {
                    budget: budget.clone(),
                    count,
                });
            }
            if count > budget.capacity || !store.evict_one() {
                budget.failures.set(budget.failures.get() + 1);
                return Err(super::CapacityError::BackingFiles {
                    required_files: required,
                    capacity_files: budget.capacity,
                }
                .into());
            }
        }
    }
    pub(super) async fn create(&self, files: FileReservation) -> Result<PendingFile> {
        assert!(files.count == 1 && Rc::ptr_eq(&files.budget, &self.directory.files));
        ensure!(
            !self.directory.poisoned.get(),
            "disk backing has unreclaimed files; reopen it before further writes"
        );
        let name = unique("kv", "data");
        let path = self.directory.path.join(format!("{name}.partial"));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .await
            .inspect_err(|_| {
                self.directory
                    .files
                    .open_failures
                    .set(self.directory.files.open_failures.get() + 1)
            })?;
        let record = Rc::new(Record {
            directory: self.directory.clone(),
            _files: files,
            name,
            path: RefCell::new(path),
            bytes: Cell::new(0),
            checksums: RefCell::new(Vec::new()),
            published_refs: Cell::new(0),
            charge: RefCell::new(None),
        });
        Ok(PendingFile { file, record })
    }
    pub(super) fn evict_one(&self) -> bool {
        let mut saved = self.saved.borrow_mut();
        if saved.is_empty() {
            false
        } else {
            saved.remove(0);
            true
        }
    }
    pub(super) fn clear_unused(&self) {
        self.saved.borrow_mut().clear();
    }
    pub(super) fn observe_io(&self, queue: &clumsy_nn::TransferQueue) {
        let identity = queue.observation_identity();
        let mut latest = [0u64; 23];
        for stats in queue.file_io_stats() {
            for (index, route) in [stats.fixed, stats.ordinary, stats.worker, stats.standard]
                .into_iter()
                .enumerate()
            {
                for (column, value) in [
                    route.reads,
                    route.writes,
                    route.completions,
                    route.completed_bytes,
                    route.errors,
                ]
                .into_iter()
                .enumerate()
                {
                    latest[index * 5 + column] = latest[index * 5 + column].saturating_add(value);
                }
            }
            for (index, value) in [stats.staging_copy_bytes, stats.region_splits, stats.fallback_selections]
                .into_iter()
                .enumerate()
            {
                latest[20 + index] = latest[20 + index].saturating_add(value);
            }
        }
        let mut observed = self.observed.borrow_mut();
        observed.retain(|_, (owner, _)| owner.strong_count() != 0);
        let previous = observed
            .insert(identity.as_ptr() as usize, (identity, latest))
            .map_or([0; 23], |(_, stats)| stats);
        let mut total = self.io.get();
        for i in 0..23 {
            total[i] = total[i].saturating_add(latest[i].saturating_sub(previous[i]));
        }
        self.io.set(total);
        *self.registration_errors.borrow_mut() = queue.file_registration_errors();
    }
    pub(super) fn status(&self, usage: super::BackingUsage) -> serde_json::Value {
        let stats = self.io.get();
        let files = &self.directory.files;
        let route = |index| {
            serde_json::json!({"reads":stats[index],"writes":stats[index+1],
            "completions":stats[index+2],"completed_bytes":stats[index+3],"errors":stats[index+4]})
        };
        serde_json::json!({"usage":usage,"optional_checkpoints":self.saved.borrow().len(),
            "prefix_matches":self.restart_hits.get(),"prefix_restores":self.prefix_restores.get(),"rejected_checkpoints":self.restart_rejected.get(),
            "publication_failures":self.publication_failures.get(),"reclamation_blocked":self.directory.poisoned.get(),
            "files":{"configured":files.configured,"capacity":files.capacity,"used":files.used.get(),
                "peak":files.peak.get(),"admission_failures":files.failures.get(),"open_failures":files.open_failures.get()},
            "io":{"fixed":route(0),"ordinary":route(5),"worker":route(10),"standard":route(15),
                "staging_copy_bytes":stats[20],"region_splits":stats[21],"fallback_selections":stats[22],
                "registration_errors":*self.registration_errors.borrow()}})
    }
    pub(super) fn optional_leases(&self, mut visit: impl FnMut(&CopyLease)) {
        for entry in self.saved.borrow().iter() {
            for lease in entry.data.history_objects.iter().flatten().chain(&entry.data.objects) {
                visit(lease);
            }
        }
    }
    pub(super) fn reject(&self, snapshot: &StateCheckpoint) {
        self.saved
            .borrow_mut()
            .retain(|entry| !Rc::ptr_eq(&entry.data.identity, &snapshot.data.identity));
        self.restart_rejected.set(self.restart_rejected.get() + 1);
    }
    pub(super) fn lookup(&self, tokens: &[U24], store: &BackingStore) -> Option<StateCheckpoint> {
        let saved = self.saved.borrow();
        let entry = saved
            .iter()
            .filter(|entry| tokens.starts_with(&entry.tokens))
            .max_by_key(|entry| entry.tokens.len())?;
        self.restart_hits.set(self.restart_hits.get() + 1);
        Some(StateCheckpoint {
            data: entry.data.clone(),
            host: store.clone(),
        })
    }
    pub(super) async fn remember(&self, tokens: &[U24], snapshot: &StateCheckpoint) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        ensure!(
            !self.directory.poisoned.get(),
            "disk backing has unreclaimed files; reopen it before further writes"
        );
        if self.saved.borrow().iter().any(|entry| entry.tokens == tokens) {
            return Ok(());
        }
        let descriptor = SnapshotRecord::capture(&self.namespace, tokens, snapshot)?;
        let json = serde_json::to_vec(&descriptor)?;
        ensure!(
            json.len() as u64 <= MAX_INDEX_BYTES,
            "optional disk index exceeds metadata limit"
        );
        let name = unique("snapshot", "json");
        let path = self.directory.path.join(name);
        let temporary = path.with_extension("partial");
        let destination = path.clone();
        clumsy_runtime::run_blocking(move || -> std::io::Result<()> {
            use std::io::Write;
            let result = (|| {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temporary)?;
                file.write_all(&json)?;
                drop(file);
                std::fs::rename(&temporary, destination)
            })();
            if result.is_err() {
                let _ = std::fs::remove_file(&temporary);
            }
            result
        })
        .await??;
        let records = snapshot_records(snapshot)?;
        for record in &records {
            record.published_refs.set(record.published_refs.get() + 1);
        }
        let mut saved = self.saved.borrow_mut();
        if saved.len() == MAX_RESTART_RECORDS {
            saved.remove(0);
        }
        saved.push(SavedEntry {
            tokens: tokens.to_vec(),
            data: snapshot.data.clone(),
            records,
            path,
            directory: self.directory.clone(),
        });
        Ok(())
    }
    pub(super) async fn load(&self, store: &BackingStore) -> Result<()> {
        let path = self.directory.path.clone();
        let namespace = self.namespace.clone();
        let capacity = store.usage().capacity_bytes;
        let capacity_files = self.directory.files.capacity;
        let lock = self.directory._lock.clone();
        let (records, rejected) = clumsy_runtime::run_blocking(move || {
            let _lock = lock;
            scan(&path, &namespace, capacity, capacity_files)
        })
        .await??;
        self.restart_rejected.set(rejected);
        let candidates = records
            .iter()
            .flat_map(|(_, record)| record.files.iter().map(|file| file.name.clone()))
            .collect::<std::collections::HashSet<_>>();
        let mut files = HashMap::new();
        for (path, descriptor) in records {
            let result = async {
                let count = descriptor
                    .files
                    .iter()
                    .filter(|file| !files.contains_key(&file.name))
                    .count();
                let mut reservations = self.reserve_files(store, count)?;
                let mut pending = Vec::new();
                for metadata in &descriptor.files {
                    if files.contains_key(&metadata.name) {
                        continue;
                    }
                    let location = self.directory.path.join(&metadata.name);
                    let file = File::open(&location).await.inspect_err(|_| {
                        self.directory
                            .files
                            .open_failures
                            .set(self.directory.files.open_failures.get() + 1)
                    })?;
                    let expected = file.metadata().await?;
                    ensure!(
                        expected.is_file && expected.length == metadata.bytes && expected.length <= i64::MAX as u64,
                        "restart file changed during admission"
                    );
                    pending.push((metadata, location, file, expected));
                }
                // Failed tentative opens only close handles. Unlinking here
                // could destroy a shared file needed by a later candidate.
                for (metadata, location, file, expected) in pending {
                    let owner = Rc::new(Record {
                        directory: self.directory.clone(),
                        _files: reservations.take(),
                        name: metadata.name.clone(),
                        path: RefCell::new(location),
                        bytes: Cell::new(metadata.bytes),
                        checksums: RefCell::new(metadata.checksums.clone()),
                        published_refs: Cell::new(0),
                        charge: RefCell::new(None),
                    });
                    let backing = FileBacking::new(file, expected, owner.clone())?;
                    store.charge_file(&backing)?;
                    files.insert(metadata.name.clone(), (backing, owner));
                }
                descriptor.restore(store, &files)
            }
            .await;
            match result {
                Ok((tokens, data)) => {
                    let owners = descriptor
                        .files
                        .iter()
                        .map(|metadata| files[&metadata.name].1.clone())
                        .collect::<Vec<_>>();
                    for owner in &owners {
                        owner.published_refs.set(owner.published_refs.get() + 1);
                    }
                    self.saved.borrow_mut().push(SavedEntry {
                        tokens,
                        data,
                        records: owners,
                        path,
                        directory: self.directory.clone(),
                    });
                }
                Err(error) => {
                    self.restart_rejected.set(self.restart_rejected.get() + 1);
                    std::fs::remove_file(path)?;
                    if descriptor_pressure(&error) {
                        log::debug!("evicted optional KV record under descriptor pressure: {error:#}");
                    } else {
                        log::debug!("ignored optional KV record: {error:#}");
                    }
                }
            }
        }
        // Use the collected names: even opening a directory iterator can fail
        // under descriptor pressure. Rejected, unopened payloads must not
        // remain outside the physical byte budget; shared opened files keep
        // their existing Record ownership and reclamation rules.
        for name in candidates {
            if !files.contains_key(&name) {
                std::fs::remove_file(self.directory.path.join(name))?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct RecordMetadata {
    name: String,
    bytes: u64,
    checksums: Vec<FileChecksum>,
}
#[derive(Serialize, Deserialize)]
struct BytesRecord {
    file: usize,
    offset: u64,
    bytes: usize,
}
#[derive(Serialize, Deserialize)]
struct RangeRecord {
    part: usize,
    offset: usize,
    source: BytesRecord,
}
#[derive(Serialize, Deserialize)]
struct HistoryRecord {
    layout: EncodedLayout,
    tokens: std::ops::Range<usize>,
    ranges: Vec<RangeRecord>,
}
#[derive(Serialize, Deserialize)]
struct ParameterRecord {
    layout: EncodedLayout,
    ranges: Vec<RangeRecord>,
}
#[derive(Serialize, Deserialize)]
struct TensorRecord {
    dtype: DType,
    dims: Vec<usize>,
    source: BytesRecord,
}
#[derive(Serialize, Deserialize)]
struct SnapshotRecord {
    version: u32,
    namespace: String,
    tokens: Vec<u32>,
    manifest: super::StateManifest,
    files: Vec<RecordMetadata>,
    histories: Vec<HistoryRecord>,
    parameters: Vec<ParameterRecord>,
    recurrent: Vec<Option<Vec<TensorRecord>>>,
}
fn snapshot_records(snapshot: &StateCheckpoint) -> Result<Vec<Rc<Record>>> {
    let mut records = HashMap::new();
    for bytes in snapshot.stored_bytes() {
        let file = bytes.file_backing().context("disk snapshot contains host payload")?;
        let record = file
            .owner()
            .downcast_ref::<Record>()
            .context("disk snapshot has foreign file ownership")?;
        // The retained FileBacking owns this Record. Recover a strong owner from
        // the store's own immutable record registry supplied by capture below.
        records.entry(record.name.clone()).or_insert_with(|| file.clone());
    }
    records
        .into_values()
        .map(|file| file.owner_rc::<Record>().context("disk record owner mismatch"))
        .collect()
}
impl BytesRecord {
    fn capture(bytes: &StoredBytes, files: &HashMap<&str, usize>) -> Result<Self> {
        let StoredBytes::File { backing, offset, bytes } = bytes else {
            anyhow::bail!("restart requires file payload")
        };
        let record = backing
            .owner()
            .downcast_ref::<Record>()
            .context("unknown disk payload owner")?;
        Ok(Self {
            file: *files.get(record.name.as_str()).context("restart extent has no file")?,
            offset: *offset,
            bytes: *bytes,
        })
    }
    fn restore(&self, files: &[&FileBacking]) -> Result<StoredBytes> {
        files
            .get(self.file)
            .context("restart extent has no file")?
            .region(self.offset, self.bytes)
    }
}
impl RangeRecord {
    fn capture(ranges: &[EncodedRange], files: &HashMap<&str, usize>) -> Result<Vec<Self>> {
        // Compact only persistence; live history objects retain page ownership.
        let mut compact: Vec<Self> = Vec::new();
        for range in ranges {
            let next = Self {
                part: range.part(),
                offset: range.offset(),
                source: BytesRecord::capture(range.bytes(), files)?,
            };
            if let Some(previous) = compact.last_mut()
                && previous.part == next.part
                && previous.source.file == next.source.file
                && previous.offset.checked_add(previous.source.bytes) == Some(next.offset)
                && previous.source.offset.checked_add(previous.source.bytes as u64) == Some(next.source.offset)
            {
                previous.source.bytes = previous
                    .source
                    .bytes
                    .checked_add(next.source.bytes)
                    .context("restart extent overflow")?;
            } else {
                compact.push(next);
            }
        }
        Ok(compact)
    }
    fn restore(&self, files: &[&FileBacking]) -> Result<EncodedRange> {
        EncodedRange::new(self.part, self.offset, self.source.restore(files)?)
    }
}
impl SnapshotRecord {
    fn capture(namespace: &str, tokens: &[U24], snapshot: &StateCheckpoint) -> Result<Self> {
        let mut records = snapshot_records(snapshot)?;
        records.sort_by(|a, b| a.name.cmp(&b.name));
        let files = records
            .iter()
            .enumerate()
            .map(|(id, record)| (record.name.as_str(), id))
            .collect();
        Ok(Self {
            version: RESTART_VERSION,
            namespace: namespace.into(),
            tokens: tokens.iter().map(|token| u32::from(*token)).collect(),
            manifest: snapshot.manifest().clone(),
            files: records.iter().map(|record| record.metadata()).collect(),
            histories: snapshot
                .histories
                .iter()
                .map(|history| {
                    Ok(HistoryRecord {
                        layout: history.layout(),
                        tokens: history.tokens(),
                        ranges: RangeRecord::capture(history.ranges(), &files)?,
                    })
                })
                .collect::<Result<_>>()?,
            parameters: snapshot
                .parameters
                .iter()
                .map(|parameters| {
                    Ok(ParameterRecord {
                        layout: parameters.layout(),
                        ranges: RangeRecord::capture(parameters.ranges(), &files)?,
                    })
                })
                .collect::<Result<_>>()?,
            recurrent: snapshot
                .recurrent
                .iter()
                .map(|group| {
                    group
                        .as_ref()
                        .map(|group| {
                            group
                                .iter()
                                .map(|value| {
                                    Ok(TensorRecord {
                                        dtype: value.dtype(),
                                        dims: value.dims().to_vec(),
                                        source: BytesRecord::capture(value.bytes(), &files)?,
                                    })
                                })
                                .collect::<Result<_>>()
                        })
                        .transpose()
                })
                .collect::<Result<_>>()?,
        })
    }
    fn restore(
        &self,
        store: &BackingStore,
        files: &HashMap<String, (FileBacking, Rc<Record>)>,
    ) -> Result<(Vec<U24>, StateData)> {
        ensure!(
            self.version == RESTART_VERSION && self.manifest.end() == self.tokens.len() && !self.tokens.is_empty(),
            "invalid restart boundary"
        );
        let declared = self
            .files
            .iter()
            .map(|file| file.name.as_str())
            .collect::<std::collections::HashSet<_>>();
        let referenced = self
            .histories
            .iter()
            .flat_map(|history| &history.ranges)
            .map(|range| range.source.file)
            .chain(
                self.parameters
                    .iter()
                    .flat_map(|parameters| &parameters.ranges)
                    .map(|range| range.source.file),
            )
            .chain(self.recurrent.iter().flatten().flatten().map(|value| value.source.file))
            .collect::<std::collections::HashSet<_>>();
        ensure!(
            declared.len() == self.files.len()
                && referenced.len() == self.files.len()
                && referenced.iter().all(|&id| id < self.files.len()),
            "restart file inventory differs from payload references"
        );
        // IDs belong to this snapshot, while opened files are shared by name.
        let files = self
            .files
            .iter()
            .map(|file| {
                files
                    .get(&file.name)
                    .map(|(backing, _)| backing)
                    .context("restart extent has no file")
            })
            .collect::<Result<Vec<_>>>()?;
        let tokens = self
            .tokens
            .iter()
            .map(|&token| {
                ensure!(token < U24::MAX, "invalid restart token");
                Ok(U24::new(token))
            })
            .collect::<Result<Vec<_>>>()?;
        let histories = self
            .histories
            .iter()
            .map(|history| {
                EncodedHistory::from_ranges(
                    history.layout,
                    history.tokens.clone(),
                    history
                        .ranges
                        .iter()
                        .map(|range| range.restore(&files))
                        .collect::<Result<_>>()?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let parameters = self
            .parameters
            .iter()
            .map(|parameters| {
                EncodedParameters::from_ranges(
                    parameters.layout,
                    parameters
                        .ranges
                        .iter()
                        .map(|range| range.restore(&files))
                        .collect::<Result<_>>()?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let recurrent = self
            .recurrent
            .iter()
            .map(|group| {
                group
                    .as_ref()
                    .map(|group| {
                        group
                            .iter()
                            .map(|value| {
                                StoredTensor::new(value.source.restore(&files)?, value.dtype, value.dims.clone())
                            })
                            .collect::<Result<_>>()
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut history_objects = Vec::new();
        for history in &histories {
            let mut pieces = Vec::new();
            let tokens = history.tokens();
            let block = history.layout().block_size as usize;
            ensure!(block > 0, "invalid restart page size");
            for page in tokens.start / block..tokens.end.div_ceil(block) {
                pieces.push(store.adopt(CopyValue::History(
                    history.slice_tokens(tokens.start.max(page * block), tokens.end.min((page + 1) * block))?,
                ))?);
            }
            history_objects.push(pieces);
        }
        let mut objects = parameters
            .iter()
            .map(|value| store.adopt(CopyValue::Parameters(value.clone())))
            .collect::<Result<Vec<CopyLease>>>()?;
        objects.push(store.adopt(CopyValue::Recurrent(recurrent.clone()))?);
        let bytes = StoredBytes::retained_bytes(
            histories
                .iter()
                .flat_map(|history| history.ranges())
                .map(|range| range.bytes())
                .chain(
                    parameters
                        .iter()
                        .flat_map(|value| value.ranges())
                        .map(|range| range.bytes()),
                )
                .chain(recurrent.iter().flatten().flatten().map(StoredTensor::bytes)),
        )?;
        Ok((
            tokens,
            StateData {
                identity: Rc::new(()),
                manifest: self.manifest.clone(),
                histories,
                parameters,
                recurrent,
                bytes,
                history_objects,
                objects,
            },
        ))
    }
}
fn scan(
    path: &Path,
    namespace: &str,
    capacity: u64,
    capacity_files: usize,
) -> Result<(Vec<(PathBuf, SnapshotRecord)>, u64)> {
    let mut indexes = Vec::new();
    let mut managed = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if managed_name(&name, "snapshot-", ".json") {
            indexes.push(entry.path());
        } else if managed_name(&name, "kv-", ".data")
            || managed_name(&name, "kv-", ".data.partial")
            || managed_name(&name, "snapshot-", ".partial")
        {
            managed.push(entry.path());
        }
    }
    indexes.sort();
    indexes.reverse();
    let mut accepted = Vec::new();
    // Reuse integrity checks only for admitted immutable files. Rejected
    // candidates cannot grow this memo or consume byte/file admission budget.
    let mut files: HashMap<String, RecordMetadata> = HashMap::new();
    let mut used = 0u64;
    let mut rejected = 0u64;
    for index in indexes {
        let result = (|| -> Result<SnapshotRecord> {
            ensure!(
                accepted.len() < MAX_RESTART_RECORDS && std::fs::metadata(&index)?.len() <= MAX_INDEX_BYTES,
                "restart metadata capacity exceeded"
            );
            let record: SnapshotRecord = serde_json::from_slice(&std::fs::read(&index)?)?;
            ensure!(
                record.version == RESTART_VERSION && record.namespace == namespace,
                "incompatible optional disk record"
            );
            let mut additional = 0u64;
            let mut additional_files = 0usize;
            let mut seen = std::collections::HashSet::new();
            for file in &record.files {
                ensure!(
                    managed_name(&file.name, "kv-", ".data") && seen.insert(file.name.clone()),
                    "invalid managed filename"
                );
                if let Some(verified) = files.get(&file.name) {
                    ensure!(
                        file.bytes == verified.bytes
                            && file
                                .checksums
                                .iter()
                                .map(|part| (part.offset, part.bytes, part.sha256))
                                .eq(verified
                                    .checksums
                                    .iter()
                                    .map(|part| (part.offset, part.bytes, part.sha256))),
                        "conflicting metadata for shared disk payload"
                    );
                } else {
                    additional = additional.checked_add(file.bytes).context("restart size overflow")?;
                    additional_files += 1;
                }
            }
            ensure!(
                used.checked_add(additional).is_some_and(|bytes| bytes <= capacity),
                "restart payload budget exceeded"
            );
            ensure!(
                files.len() + additional_files <= capacity_files,
                "restart file budget exceeded"
            );
            for file in &record.files {
                if !files.contains_key(&file.name) {
                    verify_file(&path.join(&file.name), file)?;
                }
            }
            Ok(record)
        })();
        match result {
            Ok(record) => {
                for file in &record.files {
                    if let std::collections::hash_map::Entry::Vacant(entry) = files.entry(file.name.clone()) {
                        entry.insert(file.clone());
                        used += file.bytes;
                    }
                }
                accepted.push((index, record));
            }
            Err(error) => {
                rejected += 1;
                std::fs::remove_file(index)?;
                if descriptor_pressure(&error) {
                    log::debug!("evicted optional KV record under descriptor pressure: {error:#}");
                } else {
                    log::debug!("ignored optional KV record: {error:#}");
                }
            }
        }
    }
    for file in managed {
        if !file
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| files.contains_key(name))
        {
            std::fs::remove_file(file)?;
        }
    }
    accepted.reverse();
    Ok((accepted, rejected))
}
fn verify_file(path: &Path, record: &RecordMetadata) -> Result<()> {
    #[cfg(test)]
    tests::verification_work(1, 0);
    let mut file = std::fs::File::open(path)?;
    ensure!(
        file.metadata()?.is_file() && file.metadata()?.len() == record.bytes,
        "incomplete disk payload"
    );
    let mut cursor = 0u64;
    let mut buffer = vec![0u8; 64 * 1024];
    for checksum in &record.checksums {
        ensure!(
            (1..=HOST_COPY_CHUNK).contains(&checksum.bytes),
            "invalid disk record chunk size"
        );
        ensure!(checksum.offset == cursor, "invalid disk integrity extent");
        file.seek(SeekFrom::Start(cursor))?;
        let mut remaining = checksum.bytes;
        let mut digest = Sha256::new();
        while remaining != 0 {
            let count = remaining.min(buffer.len());
            file.read_exact(&mut buffer[..count])?;
            #[cfg(test)]
            tests::verification_work(0, count);
            digest.update(&buffer[..count]);
            remaining -= count;
        }
        ensure!(
            <[u8; 32]>::from(digest.finalize()) == checksum.sha256,
            "disk payload checksum differs"
        );
        cursor = cursor
            .checked_add(checksum.bytes as u64)
            .context("disk integrity extent overflow")?;
    }
    ensure!(cursor == record.bytes, "disk integrity coverage is incomplete");
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
