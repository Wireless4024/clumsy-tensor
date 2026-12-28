//! Keep Hub transport/runtime ownership separate from local model execution.
use super::{
    DownloadLog,
    HubCache,
    HubRuntime,
    PretrainedOptions,
    is_commit,
};
use crate::progress::LoadProgress;
use anyhow::{
    Context,
    Result,
    ensure,
};
use futures_util::future::{
    Either,
    select,
};
use hf_hub::{
    HFError,
    RepoType,
};
use std::{
    fs,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    path::{
        Path,
        PathBuf,
    },
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};
use tokio::sync::{
    mpsc,
    oneshot,
};

type Repository = hf_hub::HFRepository<hf_hub::RepoTypeAny>;

enum Transport {
    Owned(mpsc::Sender<Download>),
    CurrentTokio {
        repo: Repository,
        runtime: tokio::runtime::Id,
    },
}

struct Download {
    filename: Box<str>,
    progress_name: Box<str>,
    revision: Box<str>,
    offline: bool,
    progress: Option<LoadProgress>,
    reply: oneshot::Sender<Result<PathBuf>>,
    cancelled: oneshot::Receiver<()>,
}

pub(super) struct Hub {
    identifier: Box<str>,
    transport: Transport,
}
impl Hub {
    pub fn current(client: &hf_hub::HFClient, kind: hf_hub::RepoTypeAny, identifier: &str) -> Result<Self> {
        validate_repository(identifier)?;
        Ok(Self::attach(client, kind, identifier, current_runtime()?))
    }
    fn attach(
        client: &hf_hub::HFClient,
        kind: hf_hub::RepoTypeAny,
        identifier: &str,
        runtime: tokio::runtime::Id,
    ) -> Self {
        Self {
            identifier: identifier.into(),
            transport: Transport::CurrentTokio {
                repo: repository(client, kind, identifier),
                runtime,
            },
        }
    }
    pub async fn for_kind(kind: hf_hub::RepoTypeAny, identifier: &str, options: &PretrainedOptions) -> Result<Self> {
        validate_repository(identifier)?;
        if options.hub_runtime == HubRuntime::CurrentTokio {
            let runtime = current_runtime()?;
            let client = open_client(options.cache_dir.clone(), options.endpoint.clone())?;
            return Ok(Self::attach(&client, kind, identifier, runtime));
        }
        let (requests, mut incoming) = mpsc::channel::<Download>(1);
        let (ready, initialized) = oneshot::channel();
        let hub = Self {
            identifier: identifier.into(),
            transport: Transport::Owned(requests),
        };
        let identifier = identifier.to_owned();
        let cache_dir = options.cache_dir.clone();
        let endpoint = options.endpoint.clone();
        std::thread::Builder::new()
            .name("clumsy-hub".into())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = ready.send(Err(anyhow::Error::from(error)));
                        return;
                    }
                };
                let result = catch_unwind(AssertUnwindSafe(|| {
                    runtime.block_on(async move {
                        let repo = match open_client(cache_dir, endpoint)
                            .map(|client| repository(&client, kind, &identifier))
                        {
                            Ok(repo) => repo,
                            Err(error) => {
                                let _ = ready.send(Err(error));
                                return;
                            }
                        };
                        if ready.send(Ok(())).is_err() {
                            return;
                        }
                        while let Some(request) = incoming.recv().await {
                            let download = download_file(
                                &repo,
                                &request.filename,
                                &request.progress_name,
                                &request.revision,
                                request.offline,
                                request.progress,
                            );
                            // Cancellation abandons only this request. The source can
                            // retry with the same client, credentials and cache identity.
                            match select(Box::pin(request.cancelled), Box::pin(download)).await {
                                Either::Left(_) => {}
                                Either::Right((result, _)) => {
                                    let _ = request.reply.send(result);
                                }
                            }
                        }
                    })
                }));
                // HF cache locks use spawn_blocking and cannot be forcibly aborted.
                // Never wait for them on the model owner or during worker teardown.
                runtime.shutdown_background();
                if result.is_err() {
                    log::error!("hub_download_worker_panicked");
                }
            })
            .context("start Hub download thread")?;
        initialized
            .await
            .context("Hub download worker exited during startup")??;
        Ok(hub)
    }
    pub fn repository(&self) -> &str {
        &self.identifier
    }
    pub async fn download(
        &self,
        filename: &str,
        progress_name: &str,
        revision: &str,
        offline: bool,
        progress: Option<LoadProgress>,
    ) -> Result<PathBuf> {
        let requests = match &self.transport {
            Transport::CurrentTokio { repo, runtime } => {
                ensure!(
                    current_runtime()? == *runtime,
                    "HubRuntime::CurrentTokio source must use the same Tokio runtime for every download"
                );
                return download_file(repo, filename, progress_name, revision, offline, progress).await;
            }
            Transport::Owned(requests) => requests,
        };
        let (reply, result) = oneshot::channel();
        let (cancel, cancelled) = oneshot::channel();
        requests
            .send(Download {
                filename: filename.into(),
                progress_name: progress_name.into(),
                revision: revision.into(),
                offline,
                progress,
                reply,
                cancelled,
            })
            .await
            .context("Hub download worker is unavailable")?;
        let downloaded = result.await.context("Hub download worker exited during a download")?;
        // Dropping this future also drops cancel, waking the worker's receiver.
        drop(cancel);
        downloaded
    }
}

fn current_runtime() -> Result<tokio::runtime::Id> {
    Ok(tokio::runtime::Handle::try_current()
        .context("HubRuntime::CurrentTokio requires an actively driven Tokio runtime")?
        .id())
}

fn open_client(cache_dir: Option<PathBuf>, endpoint: Option<String>) -> Result<hf_hub::HFClient> {
    let mut builder = hf_hub::HFClient::builder();
    if let Some(cache_dir) = cache_dir {
        builder = builder.cache_dir(cache_dir);
    }
    if let Some(endpoint) = endpoint {
        builder = builder.endpoint(endpoint);
    }
    Ok(builder.build()?)
}

fn validate_repository(identifier: &str) -> Result<()> {
    ensure!(
        super::is_repo_component(identifier) || super::is_repository(identifier),
        "invalid Hub repository ID"
    );
    Ok(())
}

fn repository(client: &hf_hub::HFClient, kind: hf_hub::RepoTypeAny, identifier: &str) -> Repository {
    let (owner, name) = hf_hub::split_id(identifier);
    client.repository(kind, owner, name)
}

// Only the initial lookup can establish that an optional asset is absent.
// A 404 after resolution is a failed transfer, not permission to use defaults.
fn transfer_error(error: HFError) -> HFError {
    match error {
        HFError::EntryNotFound {
            context: Some(context), ..
        } => HFError::Http { context },
        HFError::EntryNotFound { .. } => HFError::Other(format!("resolved Hub file disappeared: {error}")),
        _ => error,
    }
}

async fn download_file(
    repo: &Repository,
    filename: &str,
    progress_name: &str,
    revision: &str,
    offline: bool,
    progress: Option<LoadProgress>,
) -> Result<PathBuf> {
    super::validate_relative(filename)?;
    super::hub_reference::validate_revision(revision)?;
    let download = repo.download_file().filename(filename);
    let pinned = is_commit(revision);
    if offline || pinned {
        let cached = download.clone().revision(revision).local_files_only(true).send().await;
        if offline || cached.is_ok() {
            return Ok(cached?);
        }
    }

    // The registry hf-hub 1.0.0 cache GET follows the requested branch, not
    // the commit returned by HEAD. Resolve once before requesting the body.
    let progress = DownloadLog::new(progress_name, progress);
    let metadata = repo
        .get_file_metadata()
        .filepath(filename)
        .revision(revision)
        .send()
        .await;
    // The public HEAD follows absolute redirects, so a 404 or missing headers
    // may come from a CDN. Let the SDK check the Hub response itself before
    // treating the file as absent. Never retry an access denial.
    let meta = match metadata {
        Ok(meta) => Some(meta),
        Err(HFError::EntryNotFound { .. } | HFError::MalformedResponse { .. } | HFError::Request { .. }) => None,
        Err(HFError::Http { context }) if context.status.is_server_error() => None,
        Err(error) => return Err(error.into()),
    };
    let Some(meta) = meta.filter(|meta| meta.xet_hash.is_none()) else {
        return Ok(download.revision(revision).progress(progress).send().await?);
    };
    let commit = meta.commit_hash.as_str();
    ensure!(
        is_commit(commit) && (!pinned || commit == revision),
        "invalid Hub commit for {filename}"
    );
    super::validate_relative(&meta.etag)?;
    ensure!(!meta.etag.contains('/'), "invalid Hub ETag for {filename}");
    let cache = HubCache::for_kind(repo.client().cache_dir(), repo.repo_type().plural(), &repo.repo_path());
    let blob = cache.blobs.join(&meta.etag);
    let download = download.revision(commit);
    if !blob.try_exists()? {
        // Unlike the cache GET, local_dir checks HTTP status. Keep the bytes
        // private until the transfer agrees with the Hub's advertised size.
        fs::create_dir_all(&cache.blobs)?;
        let stage = StagingDir::new(&cache.repository)?;
        let file = download
            .clone()
            .local_dir(stage.0.clone())
            .progress(progress)
            .send()
            .await
            .map_err(transfer_error)?;
        let received = fs::metadata(&file)?.len();
        // get_file_metadata also reports zero when the size is unknown.
        ensure!(
            meta.file_size == 0 || received == meta.file_size,
            "download size mismatch for {filename}: expected {} bytes, received {received}",
            meta.file_size
        );
        fs::rename(file, &blob)?;
    }

    // The SDK owns snapshot links (copies on Windows). A commit-only request
    // doesn't save the original branch or tag for offline lookups.
    let path = download.send().await.map_err(transfer_error)?;
    ensure!(
        super::snapshot_for_file(&path, filename)?.1 == commit,
        "Hub returned a different commit"
    );
    if !pinned {
        let reference = cache.repository.join("refs").join(revision);
        fs::create_dir_all(reference.parent().context("missing Hub ref parent")?)?;
        fs::write(reference, commit)?;
    }
    Ok(path)
}

/// A cancelled download drops its partial file, never a shared cache entry.
struct StagingDir(PathBuf);

impl StagingDir {
    fn new(root: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!(".clumsy-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        }
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
