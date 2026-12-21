//! Resolve local or Hugging Face checkpoint files, then use the shared model loader.
//! Hub acquisition owns a Tokio download runtime by default. Applications can
//! explicitly use their current Tokio runtime while Clumsy work runs in
//! `clumsy_runtime::nested`. Local loading needs neither Hub nor network access.
use crate::chat::{
    ChatAssets,
    ChatTokenizer,
};
use crate::decoder::DecoderConfig;
use crate::image::ImageAssets;
use crate::model::checkpoint::GenerationMetadata;
use crate::{
    ArchiveConfig,
    AutoTransformerModel,
    ModelLoadOptions,
    TransformerConfig,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
    SourceArchive,
};
use clumsy_tensor::bytes::to_le_bytes;
use std::path::{
    Component,
    Path,
    PathBuf,
};
#[cfg(feature = "hf-hub")]
use std::{
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
    time::Instant,
};

mod adapter;
mod archive;
mod generation;
mod hub_reference;
pub use adapter::AdapterSource;
pub(crate) use adapter::text_decoder_target;
pub use archive::open_archive;
pub(crate) use archive::{
    checkpoint_sidecar,
    open_sidecar_directory,
};
use generation::GenerationConfig;
pub(crate) use generation::{
    EosTokens,
    GreedyControls,
    one_or_many,
};
pub use hub_reference::HubReference;
#[cfg(feature = "hf-hub")]
mod hub;
/// Resolve the cache used by Hub requests without an explicit cache directory.
/// This reads the same environment defaults as the transport, without network I/O.
#[cfg(feature = "hf-hub")]
pub use hf_hub::resolve_cache_dir as default_hub_cache_dir;
mod split;
pub use split::GgufSplit;
#[cfg(feature = "ggml")]
pub use split::PreparedGgufSplit;

/// Read a local JSON asset up to its caller's byte limit, rejecting overflow
/// before parsing even if the prefix would be valid JSON.
pub(crate) fn read_bounded_json(path: &Path, max_bytes: u64) -> Result<serde_json::Value> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= max_bytes,
        "{} exceeds {max_bytes} bytes",
        path.display()
    );
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}

/// Named assets from one immutable Hub revision, independent of model architecture.
/// Files stay in hf-hub's shared cache. Dropping an acquisition discards staged
/// HTTP files but retains cached blobs. See [`HubRuntime::CurrentTokio`] for
/// Xet cancellation limits. Composite recipes can share one
/// progress observer because asset names include repository and commit identity.
#[cfg(feature = "hf-hub")]
pub struct HubFiles {
    hub: hub::Hub,
    revision: String,
    offline: bool,
    progress: Option<crate::progress::LoadProgress>,
}
#[cfg(feature = "hf-hub")]
impl HubFiles {
    /// Resolve an anchor file at a branch, tag or commit, then pin every later
    /// asset to the immutable snapshot that supplied it. This does not parse
    /// architecture-specific configuration or open model weights.
    pub async fn resolve(repository: &str, options: PretrainedOptions, anchor: &str) -> Result<(Self, PathBuf)> {
        Self::resolve_kind(hf_hub::RepoTypeAny::Model, repository, options, anchor, true).await
    }

    /// Resolve a file that accompanies a model load, such as an adapter. A
    /// progress handle reports its assets like any other; the revision the
    /// handle reports stays the model's.
    pub(crate) async fn resolve_beside_model(
        repository: &str,
        options: PretrainedOptions,
        anchor: &str,
    ) -> Result<(Self, PathBuf)> {
        Self::resolve_kind(hf_hub::RepoTypeAny::Model, repository, options, anchor, false).await
    }

    /// Resolve a file in the Hub dataset namespace (distinct from model repositories).
    pub async fn resolve_dataset(
        repository: &str,
        options: PretrainedOptions,
        anchor: &str,
    ) -> Result<(Self, PathBuf)> {
        Self::resolve_kind(hf_hub::RepoTypeAny::Dataset, repository, options, anchor, true).await
    }

    async fn resolve_kind(
        kind: hf_hub::RepoTypeAny,
        repository: &str,
        options: PretrainedOptions,
        anchor: &str,
        reports_revision: bool,
    ) -> Result<(Self, PathBuf)> {
        validate_relative(anchor)?;
        ensure!(
            !anchor
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == ".."),
            "asset filename must be a relative repository path"
        );
        ensure!(
            options.subfolder.is_empty(),
            "asset resolution uses explicit repository-relative filenames"
        );
        ensure!(!options.revision.is_empty(), "Hub revision must not be empty");
        let hub = hub::Hub::for_kind(kind, repository, &options).await?;
        let name = format!("{repository}@{}/{anchor}", options.revision);
        if let Some(progress) = &options.progress {
            progress.stage("resolving");
            progress.asset(&name, false);
        }
        let path = hub
            .download_named(
                anchor.into(),
                name.clone(),
                options.revision,
                options.local_files_only,
                options.progress.clone(),
            )
            .await?;
        let revision = snapshot_revision(&path, anchor)?;
        ensure!(path.is_file(), "required Hub asset is missing: {anchor}");
        if let Some(progress) = &options.progress {
            progress.asset(&name, true);
            if reports_revision {
                progress.revision(Some(&revision));
            }
        }
        Ok((
            Self {
                hub,
                revision,
                offline: options.local_files_only,
                progress: options.progress,
            },
            path,
        ))
    }

    pub fn revision(&self) -> &str {
        &self.revision
    }

    pub async fn new(repository: &str, options: PretrainedOptions) -> Result<Self> {
        ensure!(
            hub::is_commit(&options.revision),
            "asset recipes require an immutable 40-digit Hub commit"
        );
        ensure!(
            options.subfolder.is_empty(),
            "asset recipes use explicit repository-relative filenames"
        );
        Ok(Self {
            hub: hub::Hub::new(repository, &options).await?,
            revision: options.revision,
            offline: options.local_files_only,
            progress: options.progress,
        })
    }

    /// Acquire exactly this required file. A partial snapshot is not success.
    pub async fn file(&self, filename: &str) -> Result<PathBuf> {
        ensure!(
            !filename.is_empty()
                && !filename.contains('\\')
                && filename
                    .split('/')
                    .all(|part| !part.is_empty() && part != "." && part != "..")
                && Path::new(filename)
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))),
            "asset filename must be a relative repository path"
        );
        let name = format!("{}@{}/{}", self.hub.repository(), self.revision, filename);
        if let Some(progress) = &self.progress {
            progress.asset(&name, false);
        }
        let path = self
            .hub
            .download_named(
                filename.into(),
                name.clone(),
                self.revision.clone(),
                self.offline,
                self.progress.clone(),
            )
            .await?;
        ensure!(
            snapshot_revision(&path, filename)? == self.revision,
            "Hub returned a different asset revision"
        );
        ensure!(path.is_file(), "required Hub asset is missing: {filename}");
        if let Some(progress) = &self.progress {
            progress.asset(&name, true);
        }
        Ok(path)
    }
}

/// Select the executor that drives optional Hugging Face acquisition.
/// Local checkpoints ignore this setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HubRuntime {
    /// Own a dedicated download thread and Tokio runtime. The caller needs no
    /// Tokio context and can use any Clumsy runtime.
    #[default]
    Owned,
    /// Use the current Tokio runtime without a separate Clumsy Hub worker.
    ///
    /// Resolution and later asset downloads must run in the same actively
    /// driven Tokio runtime, with I/O and time enabled. Entering a handle alone
    /// does not drive its scheduler. Use `clumsy_runtime::nested` for local
    /// model work inside that runtime. The Hub client can still start its own
    /// transfer workers, and its synchronous cache writes can pause this thread.
    /// Cancelled cache-lock jobs can outlive a download; the application owns
    /// Tokio shutdown and may use `shutdown_background` to avoid waiting on them.
    /// The workspace's hf-hub backport aborts dropped Xet progress tasks. Cargo
    /// patches do not propagate to dependents; external workspaces must carry
    /// an equivalent fix for that cancellation guarantee.
    CurrentTokio,
}

#[derive(Clone, Debug)]
pub struct PretrainedOptions {
    pub revision: String,
    pub subfolder: String,
    pub cache_dir: Option<PathBuf>,
    pub local_files_only: bool,
    /// Optional Hub mirror; authentication otherwise follows the Hub client's
    /// ordinary HF_TOKEN/token-file configuration.
    pub endpoint: Option<String>,
    pub progress: Option<crate::progress::LoadProgress>,
    /// Hub execution policy. Defaults to an independently owned runtime.
    pub hub_runtime: HubRuntime,
}
impl Default for PretrainedOptions {
    fn default() -> Self {
        Self {
            revision: "main".into(),
            subfolder: String::new(),
            cache_dir: None,
            local_files_only: false,
            endpoint: None,
            progress: None,
            hub_runtime: HubRuntime::default(),
        }
    }
}
enum Location {
    Local,
    #[cfg(feature = "ggml")]
    Gguf {
        archive: Box<clumsy_nn::GgufArchive<'static>>,
        revision: Option<String>,
    },
    // Boxed: an archive is several hundred bytes, the other locations a few words.
    Native {
        archive: Box<SourceArchive<'static>>,
        generation: GenerationMetadata,
    },
    #[cfg(feature = "hf-hub")]
    Hub {
        hub: hub::Hub,
        revision: String,
        subfolder: String,
        offline: bool,
    },
}

// Hub callbacks carry transfer metadata only; no model or tensor leaves its owner.
#[cfg(feature = "hf-hub")]
struct DownloadLog {
    filename: String,
    started: Instant,
    last_interval: AtomicU64,
    observer: Option<crate::progress::LoadProgress>,
}
#[cfg(feature = "hf-hub")]
impl DownloadLog {
    fn new(filename: impl Into<String>, observer: Option<crate::progress::LoadProgress>) -> Self {
        Self {
            filename: filename.into(),
            started: Instant::now(),
            last_interval: AtomicU64::new(0),
            observer,
        }
    }
    fn progress(&self, stage: &str, completed: u64, total: u64) {
        if let Some(observer) = &self.observer {
            observer.download(&self.filename, completed, total);
        }
        let interval = self.started.elapsed().as_secs() / 5;
        let previous = self.last_interval.load(Ordering::Relaxed);
        if interval > previous
            && self
                .last_interval
                .compare_exchange(previous, interval, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            log::info!(
                "hub_download_progress file={} stage={stage} completed_bytes={completed} total_bytes={total} elapsed_ms={}",
                self.filename,
                self.started.elapsed().as_millis()
            );
        }
    }
}
#[cfg(feature = "hf-hub")]
impl hf_hub::progress::ProgressHandler for DownloadLog {
    fn on_progress(&self, event: &hf_hub::progress::ProgressEvent) {
        use hf_hub::progress::{
            DownloadEvent,
            ProgressEvent,
        };
        match event {
            ProgressEvent::Download(DownloadEvent::Start { total_bytes, .. }) => {
                self.progress("start", 0, *total_bytes);
                log::info!("hub_download_started file={} total_bytes={total_bytes}", self.filename);
            }
            ProgressEvent::Download(DownloadEvent::Progress { files }) => {
                for file in files {
                    self.progress("file", file.bytes_completed, file.total_bytes);
                }
            }
            ProgressEvent::Download(DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            }) => self.progress("transfer", *bytes_completed, *total_bytes),
            _ => {}
        }
    }
}

/// A parsed transformer configuration and one resolved file source. Resolving
/// reads HF config.json or native checkpoint headers, never tensor payloads.
/// Native bundles prefer embedded chat assets; weights-only archives use sidecars.
/// Hub files use the same resolved commit even when the requested branch moves.
pub struct PretrainedSource {
    config: TransformerConfig,
    sidecar: Option<serde_json::Value>,
    directory: PathBuf,
    location: Location,
    progress: Option<crate::progress::LoadProgress>,
}

/// Acquired weight files and validated source metadata, without model/device
/// admission. Bytes count stored tensor payloads, excluding file headers and chat
/// assets; they are neither runtime memory demand nor a whole-cache disk total.
#[derive(Clone, Debug, serde::Serialize)]
pub struct PreparedSource {
    pub architecture: &'static str,
    pub model_type: &'static str,
    pub resolved_revision: Option<Box<str>>,
    pub weight_files: usize,
    pub weight_bytes: u64,
    pub tensors: usize,
}
/// A resolved configuration, opened weight generation and immutable loading
/// policy. Repeated loads use those same file handles, configuration and generation
/// settings; they do not resolve Hub branches or reread profile/chat assets.
/// No model, device allocation or decoder state is retained between loads.
/// Source files must remain immutable, as required by [`SourceArchive`].
pub struct ModelLoadPlan {
    namespace: crate::decoder::CacheNamespace,
    config: TransformerConfig,
    archive: SourceArchive<'static>,
    options: ModelLoadOptions,
    generation: GenerationMetadata,
}
/// A resident model sharing capacity with one load. Its allocations already
/// reduce measured free space, but still count toward explicit limits.
#[derive(Clone, Debug)]
pub struct RetainedPeer {
    pub resources: clumsy_nn::resource::Bundle,
    pub device: Device,
    pub policy: clumsy_nn::resource::MemoryPolicy,
}

impl ModelLoadPlan {
    /// Resolved configuration and weight headers for application compatibility
    /// checks. Includes physical layouts and declared encoding metadata, never
    /// tensor payloads. Local files still obey the immutable-source contract;
    /// this is not a content digest or permission to reuse measured recipes.
    pub fn source_metadata(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value((
            self.config.source_json(self.options.images.is_some())?,
            self.archive.index_metadata(),
            self.archive.shards(),
            self.archive.tensors(),
        ))?)
    }

    /// Persistent optional-KV compatibility from captured file generations and
    /// interpretation. No weight payload hashing or live namespace replacement.
    /// An adapter source counts by its interpreted configuration and captured file
    /// generation. Saved LoRA factors supplied directly have no file generation,
    /// so their selection and values are hashed. Either way a state written with
    /// one adapter, or with none, is not accepted with another.
    pub async fn disk_cache_identity(&self) -> Result<String> {
        use sha2::{
            Digest,
            Sha256,
        };
        let mut identity = serde_json::json!({"format":"clumsy-kv-state-v1", "model":self.config.cache_identity()?,
            "source":self.archive.file_generation_identity().await?, "kv":self.options.kv_format,
            "images":self.options.images.is_some(), "placement":self.options.resolved_placement()?});
        if let Some(adapter) = &self.options.adapter {
            identity["adapter"] = adapter.file().identity().await?;
        } else if let Some(lora) = &self.options.lora {
            let mut values = Sha256::new();
            for (scope, a, b) in self.options.lora_factors.iter().flat_map(clumsy_nn::LoraFactors::iter) {
                values.update((scope.len() as u64).to_le_bytes());
                values.update(scope);
                for factor in [a, b] {
                    for extent in factor.shape() {
                        values.update((extent as u64).to_le_bytes());
                    }
                    values.update(to_le_bytes(factor).await?);
                }
            }
            let values: String = values.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
            identity["adapter"] = serde_json::json!({"selection":lora, "values":values});
        }
        Ok(Sha256::digest(serde_json::to_vec(&identity)?)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect())
    }
    pub fn memory_policy(&self) -> clumsy_nn::resource::MemoryPolicy {
        self.options.phase_memory
    }
    /// Streaming and lazy groups do not declare a complete coexistence bound.
    pub fn supports_retained_peer(&self) -> Result<bool> {
        Ok(self.options.weight_streaming.is_none() && self.options.resolved_placement()?.fully_resident())
    }
    /// Full detached geometry from the most recent declaration boundary. A
    /// failed attempt that never reaches that boundary leaves this absent.
    pub fn resource_bundle(&self) -> Option<clumsy_nn::resource::Bundle> {
        self.options.progress.as_ref()?.snapshot().resource_bundle
    }
    pub fn memory_admission(&self) -> Option<clumsy_nn::resource::Report> {
        self.options.progress.as_ref()?.snapshot().memory_admission
    }
    /// Instantiate independent numerical owners from the captured source.
    pub async fn load(&self, device: Device) -> Result<AutoTransformerModel> {
        self.load_with_resources(device, self.options.retained_host_bytes, None)
            .await
    }
    /// Include live caller backing and an optional resident peer in this
    /// pre-payload admission, without adding either to the model's own bundle.
    pub async fn load_with_resources(
        &self,
        device: Device,
        retained_host_bytes: u64,
        peer: Option<RetainedPeer>,
    ) -> Result<AutoTransformerModel> {
        let mut options = self.options.clone();
        options.retained_host_bytes = retained_host_bytes;
        options.retained_peer = peer;
        let mut model = AutoTransformerModel::from_archive_in_namespace(
            self.config.clone(),
            self.archive.fork(),
            device,
            options,
            self.namespace.clone(),
        )
        .await?;
        model.generation = self.generation.clone();
        Ok(model)
    }
}
impl PretrainedSource {
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "pretrained.resolve"))]
    pub async fn resolve(identifier: impl AsRef<str>, mut options: PretrainedOptions) -> Result<Self> {
        let identifier = identifier.as_ref();
        let reference = HubReference::parse_url(identifier)?;
        let normalized = reference.as_ref().map(HubReference::source);
        if let Some(reference) = &reference {
            ensure!(
                reference.file.as_deref().is_none_or(|file| file.ends_with(".gguf")),
                "a model file URL must select GGUF; use a repository or tree URL for a configured checkpoint"
            );
            reference.apply_options(&mut options)?;
        }
        let identifier = normalized.as_deref().unwrap_or(identifier);
        let progress = options.progress.clone();
        if let Some(progress) = &progress {
            progress.stage("resolving");
        }
        log::debug!(
            "resolving_pretrained source={identifier} revision={} subfolder={} offline={}",
            options.revision,
            options.subfolder,
            options.local_files_only
        );
        ensure!(!identifier.is_empty(), "pretrained source must not be empty");
        if !options.subfolder.is_empty() {
            validate_relative(&options.subfolder)?;
        }
        let path = Path::new(identifier);
        if path.is_dir() {
            return Self::resolve_local(&path.join(&options.subfolder), progress).await;
        } else if path.is_file() {
            ensure!(
                options.subfolder.is_empty(),
                "a native checkpoint file cannot have a subfolder"
            );
            return Self::resolve_local(path, progress).await;
        }
        #[cfg(feature = "ggml")]
        if let Some(split) = GgufSplit::select(identifier) {
            let set = split.acquire(options).await?;
            let archive = clumsy_nn::GgufArchive::open_split(&set.files).await?;
            return Self::from_gguf_archive(&set.files[0], archive, set.resolved_revision, progress);
        }
        ensure!(
            !Path::new(identifier).is_absolute() && !identifier.starts_with('.'),
            "local model path does not exist: {identifier}"
        );
        #[cfg(not(feature = "hf-hub"))]
        anyhow::bail!("Hub model IDs require the hf-hub feature; a local model path also works");
        #[cfg(feature = "hf-hub")]
        {
            ensure!(!options.revision.is_empty(), "Hub revision must not be empty");
            if identifier.ends_with(".gguf")
                && let Some((owner, rest)) = identifier.split_once('/')
                && let Some((repo, file)) = rest.split_once('/')
            {
                validate_relative(owner)?;
                validate_relative(repo)?;
                #[cfg(not(feature = "ggml"))]
                anyhow::bail!("Hub GGUF file {file} requires the ggml feature");
                #[cfg(feature = "ggml")]
                {
                    let (hub, path) = HubFiles::resolve(&format!("{owner}/{repo}"), options, file).await?;
                    return Self::gguf(&path, Some(hub.revision().to_owned()), progress).await;
                }
            }
            let hub = hub::Hub::new(identifier, &options).await?;
            let filename = repo_file(&options.subfolder, "config.json");
            if let Some(progress) = &progress {
                progress.asset(&filename, false);
            }
            let path = hub
                .download(
                    filename.clone(),
                    options.revision.clone(),
                    options.local_files_only,
                    progress.clone(),
                )
                .await
                .with_context(|| format!("resolve {identifier} config.json at {}", options.revision))?;
            if let Some(progress) = &progress {
                progress.asset(&filename, true);
            }
            // Keep the snapshot pointer: canonicalizing it would select a blob.
            let revision = snapshot_revision(&path, &filename)?;
            let directory = path.parent().context("Hub config has no parent directory")?.to_owned();
            Self::from_location(
                directory,
                Location::Hub {
                    hub,
                    revision,
                    subfolder: options.subfolder,
                    offline: options.local_files_only,
                },
                progress,
            )
        }
    }
    #[cfg(all(feature = "ggml", feature = "hf-hub"))]
    async fn gguf(
        path: &Path,
        revision: Option<String>,
        progress: Option<crate::progress::LoadProgress>,
    ) -> Result<Self> {
        if let Some(progress) = &progress {
            progress.asset(&path.to_string_lossy(), false);
        }
        let archive = clumsy_nn::GgufArchive::open(path).await?;
        Self::from_gguf_archive(path, archive, revision, progress)
    }
    #[cfg(feature = "ggml")]
    fn from_gguf_archive(
        path: &Path,
        archive: clumsy_nn::GgufArchive<'static>,
        revision: Option<String>,
        progress: Option<crate::progress::LoadProgress>,
    ) -> Result<Self> {
        let config = TransformerConfig::from_gguf_archive(&archive)?;
        if let Some(progress) = &progress {
            progress.asset(&path.to_string_lossy(), true);
            progress.revision(revision.as_deref());
        }
        Ok(Self {
            config,
            sidecar: None,
            directory: path.parent().context("GGUF file has no parent directory")?.to_owned(),
            location: Location::Gguf {
                archive: Box::new(archive),
                revision,
            },
            progress,
        })
    }
    async fn native(path: &Path, progress: Option<crate::progress::LoadProgress>) -> Result<Self> {
        let asset = path.to_string_lossy();
        if let Some(progress) = &progress {
            progress.asset(&asset, false);
        }
        let archive = SourceArchive::open(path).await?;
        let (config, generation) = crate::model::checkpoint::read(&archive)?;
        let directory = if path.is_dir() {
            path
        } else {
            path.parent().context("native checkpoint has no parent directory")?
        }
        .to_owned();
        if let Some(progress) = &progress {
            progress.asset(&asset, true);
        }
        Ok(Self {
            config,
            sidecar: None,
            directory,
            location: Location::Native {
                archive: Box::new(archive),
                generation,
            },
            progress,
        })
    }
    fn from_location(
        directory: PathBuf,
        location: Location,
        progress: Option<crate::progress::LoadProgress>,
    ) -> Result<Self> {
        if matches!(location, Location::Local)
            && let Some(progress) = &progress
        {
            progress.asset("config.json", false);
        }
        let sidecar = archive::sidecar(&directory)?;
        let config = TransformerConfig::from_json(sidecar.clone())?;
        // Refuse an unimplemented model before any weight file is acquired.
        config.supports()?;
        if matches!(location, Location::Local)
            && let Some(progress) = &progress
        {
            progress.asset("config.json", true);
        }
        ensure!(
            config.capabilities().pretrained,
            "pretrained loading is not supported for {}",
            config.architecture()
        );
        let source = Self {
            config,
            sidecar: Some(sidecar),
            directory,
            location,
            progress,
        };
        if let Some(progress) = &source.progress {
            progress.revision(source.resolved_revision());
        }
        log::info!(
            "pretrained_resolved model_type={} revision={} directory={}",
            source.config.model_type(),
            source.resolved_revision().unwrap_or("local"),
            source.directory.display()
        );
        Ok(source)
    }
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }
    /// Local checkpoints have no implicit revision identity.
    pub fn resolved_revision(&self) -> Option<&str> {
        match &self.location {
            Location::Local | Location::Native { .. } => None,
            #[cfg(feature = "ggml")]
            Location::Gguf { revision, .. } => revision.as_deref(),
            #[cfg(feature = "hf-hub")]
            Location::Hub { revision, .. } => Some(revision),
        }
    }
    /// Acquire every selected weight file and validate its headers plus inference
    /// generation metadata. No Device, model, Tensor or decoder state is created.
    /// A found shard index requires every referenced shard, even when a monolithic
    /// file also exists. Local/native/GGUF sources retain their normal precedence.
    ///
    /// Chat assets are independent: call [`Self::load_chat_tokenizer`] as well for
    /// chat preparation, or validate an explicit asset directory with ChatTokenizer.
    /// With `local_files_only`, this checks the existing local/cache contents and
    /// performs no network acquisition. Failure is not proof of remote absence.
    /// Success does not validate numerical payloads or promise model admission.
    pub async fn prepare(&self) -> Result<PreparedSource> {
        self.load_generation_eos().await?;
        let archive;
        let weights = match &self.location {
            Location::Native { archive, .. } => archive.as_ref(),
            #[cfg(feature = "ggml")]
            Location::Gguf { archive, revision } => {
                return Ok(PreparedSource {
                    architecture: self.config.architecture(),
                    model_type: self.config.model_type(),
                    resolved_revision: revision.as_deref().map(Box::from),
                    weight_files: archive.shard_count(),
                    weight_bytes: archive.tensors().values().try_fold(0u64, |bytes, tensor| {
                        bytes
                            .checked_add(tensor.length as u64)
                            .context("weight byte count overflow")
                    })?,
                    tensors: archive.tensors().len(),
                });
            }
            _ => {
                archive = self.open_weights().await?;
                &archive
            }
        };
        Ok(PreparedSource {
            architecture: self.config.architecture(),
            model_type: self.config.model_type(),
            resolved_revision: self.resolved_revision().map(Box::from),
            weight_files: weights.shards().len(),
            weight_bytes: weights.tensors().values().try_fold(0u64, |bytes, tensor| {
                bytes
                    .checked_add(tensor.length as u64)
                    .context("weight byte count overflow")
            })?,
            tensors: weights.tensors().len(),
        })
    }
    /// Load a text tokenizer without requiring a chat template or applying
    /// saved padding and truncation. The caller controls sequence lengths.
    /// GGUF uses the registered family and embedded tokenizer metadata only.
    /// Pass `true` to `encode` to request the file's automatic special tokens.
    pub async fn load_text_tokenizer(&self) -> Result<tokenizers::Tokenizer> {
        #[cfg(feature = "ggml")]
        if let Location::Gguf { archive, .. } = &self.location {
            return (self.config.gguf()?.tokenizer)(archive, self.config.vocab_size());
        }
        if let Location::Native { archive, .. } = &self.location
            && let Some(assets) = ChatAssets::from_archive(archive)?
        {
            return assets.text_tokenizer();
        }
        crate::chat::text_tokenizer(&std::fs::read(self.required_file("tokenizer.json").await?)?)
    }
    /// Load only the text tokenizer/template, independently of model weights.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "pretrained.load_tokenizer"))]
    pub async fn load_chat_tokenizer(&self) -> Result<ChatTokenizer> {
        ChatTokenizer::from_assets(&self.load_chat_assets().await?)
    }
    /// Read exact chat assets for rendering or export. Embedded assets are
    /// authoritative when present; malformed records never fall back to sidecars.
    pub async fn load_chat_assets(&self) -> Result<ChatAssets> {
        #[cfg(feature = "ggml")]
        if let Location::Gguf { archive, .. } = &self.location {
            return ChatAssets::from_gguf(archive, self.load_text_tokenizer().await?);
        }
        if let Location::Native { archive, .. } = &self.location
            && let Some(assets) = ChatAssets::from_archive(archive)?
        {
            return Ok(assets);
        }
        self.required_file("tokenizer.json").await?;
        self.required_file("chat_template.jinja").await?;
        self.optional_file("tokenizer_config.json").await?;
        ChatAssets::load(&self.directory)
    }
    /// Resolve the family-selected still-image processor without acquiring
    /// weights. Native image checkpoints require their embedded asset record;
    /// adjacent files cannot silently replace a missing or malformed component.
    pub async fn load_image_assets(&self) -> Result<ImageAssets> {
        let filename = self
            .config
            .image_asset_filename()
            .context("checkpoint has no visual component configuration")?;
        if let Location::Native { archive, .. } = &self.location {
            return ImageAssets::from_archive(archive)?
                .context("native checkpoint has no embedded image processor assets");
        }
        ImageAssets::new(
            std::fs::read_to_string(self.required_file(filename).await?)
                .with_context(|| format!("read image processor asset {filename}"))?,
        )
    }
    /// Load the decoder and explicitly selected visual component. Chat assets
    /// remain independent, including caller overrides; image-chat callers must
    /// validate their selected tokenizer through the returned image owner.
    pub async fn load_model(self, device: Device, options: ModelLoadOptions) -> Result<AutoTransformerModel> {
        let plan = self.model_load_plan(options).await?;
        let mut model = AutoTransformerModel::from_archive_in_namespace(
            plan.config,
            plan.archive,
            device,
            plan.options,
            plan.namespace,
        )
        .await?;
        model.generation = plan.generation;
        Ok(model)
    }
    /// Resolve all selected weight files and capture the configuration and load
    /// policy without allocating a model. Keep the plan to reload the same
    /// variant after releasing numerical state. Chat tokenizers remain separate.
    pub async fn model_load_plan(self, mut options: ModelLoadOptions) -> Result<ModelLoadPlan> {
        ensure!(
            options.retained_peer.is_none(),
            "supply live peers at load time, not when capturing a plan"
        );
        if options.progress.is_none() {
            options.progress = Some(self.progress.clone().unwrap_or_default());
        }
        options.validate(&self.config)?;
        if let Some(images) = &mut options.images
            && (images.assets.is_none() || matches!(self.location, Location::Native { .. }))
        {
            images.assets = Some(self.load_image_assets().await?);
        }
        let (archive, config, generation) = match self.location {
            #[cfg(feature = "ggml")]
            Location::Gguf { archive, .. } => {
                let stops = if options.mode == clumsy_nn::LoadMode::Training && options.weight_qat.is_empty() {
                    ensure!(
                        options.lora.is_some() || options.adapter.is_some(),
                        "GGUF base weights cannot be trained"
                    );
                    None
                } else {
                    Some(crate::chat::gguf::generation_eos(&archive, &self.config)?)
                };
                (
                    archive.into_inference_weight_source()?,
                    self.config,
                    GenerationMetadata {
                        eos: stops,
                        sampling: None,
                    },
                )
            }
            Location::Native { archive, generation } => (*archive, self.config, generation),
            _ => {
                let generation = if options.mode == clumsy_nn::LoadMode::Inference {
                    self.hf_generation().await?
                } else {
                    GenerationMetadata {
                        eos: None,
                        sampling: self.load_sampling_hints().await?,
                    }
                };
                let archive = self.open_weights().await?;
                let config = TransformerConfig::from_archive(&archive)?;
                (archive, config, generation)
            }
        };
        let archive = options.attach_weight_sources(archive, &config).await?;
        Ok(ModelLoadPlan {
            namespace: crate::decoder::CacheNamespace::new(),
            config,
            archive,
            options,
            generation,
        })
    }
    /// Optional read-only HF generation configuration. Self-describing archives
    /// do not acquire settings from files beside them.
    async fn hf_generation_config<T: serde::de::DeserializeOwned>(&self) -> Result<Option<T>> {
        match &self.location {
            Location::Native { .. } => return Ok(None),
            #[cfg(feature = "ggml")]
            Location::Gguf { .. } => return Ok(None),
            _ => (),
        }
        let Some(path) = self.optional_file("generation_config.json").await? else {
            return Ok(None);
        };
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .with_context(|| format!("parse {}", path.display()))
    }
    /// A scalar or list overrides model EOS; absent/null retains the model default.
    /// Validate before acquiring weights. An explicit empty list disables EOS stops.
    pub async fn load_generation_eos(&self) -> Result<Option<Vec<clumsy_nn::U24>>> {
        match &self.location {
            Location::Native { generation, .. } => return Ok(generation.eos.clone()),
            #[cfg(feature = "ggml")]
            Location::Gguf { archive, .. } => {
                return Ok(Some(crate::chat::gguf::generation_eos(archive, &self.config)?));
            }
            _ => (),
        }
        Ok(self.hf_generation().await?.eos)
    }
    async fn hf_generation(&self) -> Result<GenerationMetadata> {
        let Some(config) = self.hf_generation_config::<GenerationConfig>().await? else {
            return Ok(GenerationMetadata::default());
        };
        let eos = config
            .eos_token_id
            .map(|tokens| {
                tokens
                    .ids()
                    .iter()
                    .map(|&token| {
                        ensure!(
                            (token as usize) < self.config.vocab_size(),
                            "generation EOS token is outside the vocabulary"
                        );
                        clumsy_nn::U24::checked(token).context("generation EOS token exceeds U24 capacity")
                    })
                    .collect()
            })
            .transpose()?;
        Ok(GenerationMetadata {
            eos,
            sampling: generation::hints(config.sampling),
        })
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "pretrained.open_weights"))]
    async fn open_weights(&self) -> Result<SourceArchive<'static>> {
        let mut archive = if let Some(index) = self.optional_file("model.safetensors.index.json").await? {
            log::debug!("pretrained_weights format=sharded index={}", index.display());
            SourceArchive::open_index_with_resolver(index, |name| async move { self.required_file(&name).await }).await
        } else {
            log::debug!("pretrained_weights format=monolithic");
            SourceArchive::open(self.required_file("model.safetensors").await?).await
        }?;
        let sidecar = self
            .sidecar
            .as_ref()
            .context("HF weights need their resolved config.json")?;
        archive.attach_metadata(TransformerConfig::MODEL_CONFIG, sidecar.clone())?;
        Ok(archive)
    }
    async fn required_file(&self, name: &str) -> Result<PathBuf> {
        self.optional_file(name)
            .await?
            .with_context(|| format!("required pretrained file is unavailable: {name}"))
    }
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "pretrained.asset"))]
    async fn optional_file(&self, name: &str) -> Result<Option<PathBuf>> {
        validate_relative(name)?;
        match &self.location {
            #[cfg(feature = "ggml")]
            Location::Gguf { .. } => anyhow::bail!("GGUF does not resolve sidecar assets"),
            Location::Local | Location::Native { .. } => {
                if let Some(progress) = &self.progress {
                    progress.asset(name, false);
                }
                let path = self.directory.join(name);
                let exists = path.try_exists()?;
                if let Some(progress) = &self.progress {
                    if exists {
                        progress.asset(name, true);
                    } else {
                        progress.asset_missing(name);
                    }
                }
                log::debug!("pretrained_asset file={name} source=local available={exists}");
                Ok(exists.then_some(path))
            }
            #[cfg(feature = "hf-hub")]
            Location::Hub {
                hub,
                revision,
                subfolder,
                offline,
            } => {
                let filename = repo_file(subfolder, name);
                let started = Instant::now();
                if let Some(progress) = &self.progress {
                    progress.asset(&filename, false);
                }
                log::info!("pretrained_asset_loading file={name} offline={offline}");
                match hub
                    .download(filename.clone(), revision.clone(), *offline, self.progress.clone())
                    .await
                {
                    Ok(path) => {
                        if let Some(progress) = &self.progress {
                            progress.asset(&filename, true);
                        }
                        log::info!(
                            "pretrained_asset_ready file={name} elapsed_ms={}",
                            started.elapsed().as_millis()
                        );
                        Ok(Some(path))
                    }
                    Err(error)
                        if matches!(
                            error.downcast_ref::<hf_hub::HFError>(),
                            Some(hf_hub::HFError::EntryNotFound { .. })
                        ) =>
                    {
                        if let Some(progress) = &self.progress {
                            progress.asset_missing(&filename);
                        }
                        log::debug!("pretrained_asset file={name} revision={revision} available=false");
                        Ok(None)
                    }
                    // Cache-only absence permits an available monolithic checkpoint;
                    // an index that was found still requires every referenced shard.
                    Err(error)
                        if *offline
                            && matches!(
                                error.downcast_ref::<hf_hub::HFError>(),
                                Some(hf_hub::HFError::LocalEntryNotFound { .. })
                            ) =>
                    {
                        if let Some(progress) = &self.progress {
                            progress.asset_missing(&filename);
                        }
                        log::debug!("pretrained_asset file={name} revision={revision} available=false offline=true");
                        Ok(None)
                    }
                    Err(error) => {
                        Err(error).with_context(|| format!("fetch {name} from {} at {revision}", hub.repository()))
                    }
                }
            }
        }
    }
}
pub(crate) fn validate_relative(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && !name.contains('\\')
            && Path::new(name)
                .components()
                .all(|part| matches!(part, Component::Normal(_))),
        "pretrained filename must be relative without parent traversal: {name}"
    );
    Ok(())
}
#[cfg(feature = "hf-hub")]
pub(crate) fn repo_file(subfolder: &str, name: &str) -> String {
    if subfolder.is_empty() {
        name.to_owned()
    } else {
        format!("{subfolder}/{name}")
    }
}
#[cfg(feature = "hf-hub")]
fn snapshot_revision(path: &Path, filename: &str) -> Result<String> {
    ensure!(
        path.ends_with(filename),
        "Hub cache path does not match requested file {filename}"
    );
    let mut snapshot = path;
    for _ in Path::new(filename).components() {
        snapshot = snapshot.parent().context("invalid Hub snapshot path")?;
    }
    ensure!(
        snapshot
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "snapshots"),
        "expected a Hub cache snapshot"
    );
    let revision = snapshot
        .file_name()
        .and_then(|name| name.to_str())
        .context("invalid Hub revision")?;
    ensure!(hub::is_commit(revision), "invalid resolved Hub commit");
    Ok(revision.to_owned())
}

impl AutoTransformerModel {
    /// Load a registered transformer from a local HF directory or native checkpoint,
    /// or, with hf-hub, a Hub repository ID.
    /// Local HF snapshots may link their files to blobs outside the model directory.
    /// Hub downloads default to [`HubRuntime::Owned`]; tokenizers remain independently loadable.
    /// Each Linear selects compute from its supported weight representation:
    /// dense and S8/GGML retain their paths; native tensorwide FP8 uses automatic
    /// AbsMax where supported, otherwise weight-only matmul. Supported HF E4M3FN
    /// weight/scale pairs use DynamicGroups for 128x128 blocks or DynamicRows for
    /// tensorwide weight scales, selected from the imported configuration.
    /// No model-wide precision option is needed.
    pub async fn from_pretrained(identifier: impl AsRef<str>, device: Device, lanes: DecoderConfig) -> Result<Self> {
        Self::from_pretrained_with_options(
            identifier,
            device,
            ModelLoadOptions {
                lanes: Some(lanes),
                ..Default::default()
            },
            PretrainedOptions::default(),
        )
        .await
    }
    pub async fn from_pretrained_with_options(
        identifier: impl AsRef<str>,
        device: Device,
        load: ModelLoadOptions,
        download: PretrainedOptions,
    ) -> Result<Self> {
        PretrainedSource::resolve(identifier, download)
            .await?
            .load_model(device, load)
            .await
    }
}
