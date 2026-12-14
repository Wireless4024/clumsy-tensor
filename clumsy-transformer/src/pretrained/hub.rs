//! Keep Hub transport/runtime ownership separate from local model execution.
use super::{
    DownloadLog,
    HubRuntime,
    PretrainedOptions,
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
use std::{
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    path::PathBuf,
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
    filename: String,
    progress_name: String,
    revision: String,
    offline: bool,
    progress: Option<LoadProgress>,
    reply: oneshot::Sender<Result<PathBuf>>,
    cancelled: oneshot::Receiver<()>,
}

pub(super) struct Hub {
    identifier: String,
    transport: Transport,
}
impl Hub {
    pub async fn new(identifier: &str, options: &PretrainedOptions) -> Result<Self> {
        Self::for_kind(hf_hub::RepoTypeAny::Model, identifier, options).await
    }
    pub async fn for_kind(kind: hf_hub::RepoTypeAny, identifier: &str, options: &PretrainedOptions) -> Result<Self> {
        if options.hub_runtime == HubRuntime::CurrentTokio {
            let runtime = current_runtime()?;
            return Ok(Self {
                identifier: identifier.into(),
                transport: Transport::CurrentTokio {
                    repo: open_repository(kind, identifier, options.cache_dir.clone(), options.endpoint.clone())?,
                    runtime,
                },
            });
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
                        let repo = match open_repository(kind, &identifier, cache_dir, endpoint) {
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
        filename: String,
        revision: String,
        offline: bool,
        progress: Option<LoadProgress>,
    ) -> Result<PathBuf> {
        self.download_named(filename.clone(), filename, revision, offline, progress)
            .await
    }
    pub async fn download_named(
        &self,
        filename: String,
        progress_name: String,
        revision: String,
        offline: bool,
        progress: Option<LoadProgress>,
    ) -> Result<PathBuf> {
        let requests = match &self.transport {
            Transport::CurrentTokio { repo, runtime } => {
                ensure!(
                    current_runtime()? == *runtime,
                    "HubRuntime::CurrentTokio source must use the same Tokio runtime for every download"
                );
                return download_file(repo, &filename, &progress_name, &revision, offline, progress).await;
            }
            Transport::Owned(requests) => requests,
        };
        let (reply, result) = oneshot::channel();
        let (cancel, cancelled) = oneshot::channel();
        requests
            .send(Download {
                filename,
                progress_name,
                revision,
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

fn open_repository(
    kind: hf_hub::RepoTypeAny,
    identifier: &str,
    cache_dir: Option<PathBuf>,
    endpoint: Option<String>,
) -> Result<Repository> {
    let mut builder = hf_hub::HFClient::builder();
    if let Some(cache_dir) = cache_dir {
        builder = builder.cache_dir(cache_dir);
    }
    if let Some(endpoint) = endpoint {
        builder = builder.endpoint(endpoint);
    }
    let client = builder.build()?;
    let (owner, name) = hf_hub::split_id(identifier);
    Ok(client.repository(kind, owner, name))
}

async fn download_file(
    repo: &Repository,
    filename: &str,
    progress_name: &str,
    revision: &str,
    offline: bool,
    progress: Option<LoadProgress>,
) -> Result<PathBuf> {
    Ok(repo
        .download_file()
        .filename(filename)
        .revision(revision)
        .local_files_only(offline)
        .progress(DownloadLog::new(progress_name, progress))
        .send()
        .await?)
}
