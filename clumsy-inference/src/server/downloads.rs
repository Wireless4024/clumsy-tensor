//! Downloads belong to the process, independently of model workers.
//! Each attempt owns its cancellation and freezes terminal observations so late
//! transfer callbacks cannot rewrite history or affect a fresh retry.
use super::*;
use attempts::{
    Attempt,
    Kind,
    Payload,
    State,
    Table,
};
use clumsy_transformer::PreparedSource;
use profiles::catalog::{
    Selection,
    SourceRequest,
};
use profiles::models::{
    AttemptUpdate,
    JobPhase as Phase,
    Preparation,
    Record,
    Registry,
    source_matches,
};
use std::cell::OnceCell;
use std::{
    future::Future,
    panic::AssertUnwindSafe,
};

#[derive(Clone, Serialize)]
#[serde(untagged)]
pub(super) enum Target {
    Text {
        #[serde(skip)]
        model: String,
        #[serde(flatten)]
        source: Box<Selection>,
    },
    Preset(Box<presets::Selection>),
    #[cfg(feature = "hf-hub")]
    Library {
        #[serde(skip)]
        alias: String,
        #[serde(flatten)]
        download: Box<library::LibraryDownload>,
    },
}
impl Target {
    pub fn text(model: Option<String>, source: Selection) -> Self {
        Self::Text {
            model: model.unwrap_or_else(|| source.default_id()),
            source: Box::new(source),
        }
    }
    fn model(&self) -> Option<&str> {
        match self {
            Self::Text { model, .. } => Some(model),
            #[cfg(feature = "hf-hub")]
            Self::Library { alias, .. } => Some(alias),
            Self::Preset(_) => None,
        }
    }
    fn source_mut(&mut self) -> Option<&mut Selection> {
        match self {
            Self::Text { source, .. } => Some(source),
            #[cfg(feature = "hf-hub")]
            Self::Library { download, .. } => Some(&mut download.source),
            Self::Preset(_) => None,
        }
    }
    fn reserve(&mut self, models: &mut Registry, id: &str) -> Result<Option<SourceRequest>, ApiError> {
        let invalid = |error| ApiError::invalid("source", format!("{error:#}"));
        let selected = match self {
            Self::Text { model, source } => {
                **source = models
                    .begin_acquisition(model, (**source).clone(), id)
                    .map_err(invalid)?;
                &**source
            }
            #[cfg(feature = "hf-hub")]
            Self::Library { alias, download } => {
                download.source = models
                    .begin_library(alias, download.source.clone(), id, download.library.clone(), true)
                    .map_err(invalid)?;
                &download.source
            }
            Self::Preset(_) => return Ok(None),
        };
        selected
            .request()
            .map(Some)
            .map_err(|error| ApiError::internal(format!("capture download source: {error:#}")))
    }
}
pub(super) struct Download {
    selection: Target,
    source: Option<SourceRequest>,
    owned_cache: bool,
    progress: LoadProgress,
    terminal: Rc<OnceCell<LoadStatus>>,
    cancel: Cell<Option<oneshot::Sender<()>>>,
}
impl Download {
    pub fn progress(&self) -> std::borrow::Cow<'_, LoadStatus> {
        self.terminal.get().map_or_else(
            || std::borrow::Cow::Owned(self.progress.snapshot()),
            std::borrow::Cow::Borrowed,
        )
    }
    pub fn wire_progress(&self, state: &State<Preparation>) -> Value {
        let status = self.progress();
        let mut wire = json!(&*status);
        match state.phase {
            Phase::Succeeded => {
                wire["stage"] = state
                    .result
                    .as_ref()
                    .and_then(|p| p.availability)
                    .map_or_else(|| json!("available"), |a| json!(a))
            }
            Phase::Cancelled => wire["stage"] = json!(Phase::Cancelled),
            Phase::Failed => {
                wire["stage"] = json!(LoadStage::Failed);
                wire["error"] = json!(state.error);
            }
            _ if status.stage == LoadStage::Pending => wire["stage"] = json!("starting"),
            _ => {}
        }
        wire
    }
}
impl Payload for Download {
    type Output = Preparation;
    const KIND: Kind = Kind::Download;
    fn model(&self) -> Option<&str> {
        self.selection.model()
    }
    fn snapshot(&self, id: &str, state: &State<Preparation>, _: bool) -> Value {
        json!({"id":id,"model":self.model(),"source":self.selection,"state":state.phase,
            "progress":self.wire_progress(state),"result":state.result,"error":state.error,"owned_cache":self.owned_cache})
    }
    fn cancel(&self) -> bool {
        if let Some(cancel) = self.cancel.take() {
            let _ = cancel.send(());
        }
        true
    }
}
impl Attempt<Download> {
    fn has_source(&self, current: &SourceRequest) -> bool {
        let Some(source) = &self.payload.source else {
            return false;
        };
        source_matches(
            source,
            current,
            self.revision().as_deref(),
            self.adapter_revision().as_deref(),
        )
    }
    fn adapter_revision(&self) -> Option<String> {
        self.state.borrow().result.as_ref()?.adapter_resolved_revision.clone()
    }
    fn revision(&self) -> Option<String> {
        self.state
            .borrow()
            .result
            .as_ref()
            .and_then(|p| p.resolved_revision.clone().flatten())
            .or_else(|| {
                self.payload
                    .terminal
                    .get()
                    .map_or_else(|| self.payload.progress.current_revision(), |p| p.revision.clone())
            })
    }
}

pub(super) type Downloads = Table<Download>;
#[cfg(test)]
impl Default for Downloads {
    fn default() -> Self {
        Self::new(
            Rc::new(RefCell::new(
                profiles::models::Registry::open(None).expect("ephemeral registry"),
            )),
            Rc::new(Cell::new(false)),
            Rc::new(Notify::new()),
        )
    }
}
impl Downloads {
    /// Superseded attempts remain cancellable through the native API but never
    /// describe the current binding of a provider model.
    pub fn model_job(&self, record: &Record) -> Option<Rc<Attempt<Download>>> {
        self.matching(record).filter(|job| job.has_source(&record.source))
    }
    pub fn model_jobs(&self) -> Vec<Rc<Attempt<Download>>> {
        self.models
            .borrow()
            .list()
            .iter()
            .filter_map(|record| self.model_job(record))
            .collect()
    }
    pub fn blocks_load(&self, source: &SourceRequest) -> bool {
        self.active().is_some_and(|job| {
            job.payload.source.as_ref().is_none_or(|active| {
                active.model == source.model || (source.cache_dir.is_some() && active.cache_dir == source.cache_dir)
            })
        })
    }
    pub fn start(&self, id: String, selection: Target) -> Result<Value, ApiError> {
        self.start_with(id, selection, |selection, progress| async move {
            prepare(&selection, progress).await.0
        })
    }
    fn start_with<F, Fut>(&self, id: String, mut selection: Target, prepare_text: F) -> Result<Value, ApiError>
    where
        F: FnOnce(Selection, LoadProgress) -> Fut + 'static,
        Fut: Future<Output = Result<Preparation>> + 'static,
    {
        self.admit()?;
        let id: Rc<str> = id.into();
        let source = selection.reserve(&mut self.models.borrow_mut(), &id)?;
        let model = selection.model();
        let progress = LoadProgress::default();
        let owned_cache = model
            .and_then(|id| self.models.borrow().get(id).map(|record| record.owned_cache.is_some()))
            .unwrap_or(false);
        let state = State::running();
        let terminal = Rc::new(OnceCell::new());
        let (cancel, cancelled) = oneshot::channel();
        let worker = {
            let progress = progress.clone();
            let state = state.clone();
            let terminal = terminal.clone();
            let changed = self.changed.clone();
            let models = self.models.clone();
            let source = source.clone();
            let model = model.map(str::to_owned);
            let attempt = id.clone();
            let selection = selection.clone();
            clumsy_runtime::spawn(async move {
                // Drop the acquisition future before publishing terminal state.
                // The job owns this selection even if its HTTP caller disappears.
                let outcome = {
                    let work = AssertUnwindSafe(async {
                        match selection {
                            Target::Text { source, .. } => prepare_text(*source, progress.clone()).await,
                            Target::Preset(selection) => presets::prepare(*selection, progress.clone()).await,
                            #[cfg(feature = "hf-hub")]
                            Target::Library { download, .. } => library::prepare(*download, progress.clone()).await,
                        }
                    })
                    .catch_unwind()
                    .fuse();
                    let cancelled = cancelled.fuse();
                    futures_util::pin_mut!(work, cancelled);
                    let mut observed_revision = None;
                    loop {
                        futures_util::select_biased! {
                            _ = cancelled => break None,
                            result = work => break Some(result),
                            _ = clumsy_runtime::time::sleep(Duration::from_millis(250)).fuse() => {
                                let revision = progress.current_revision();
                                if revision != observed_revision {
                                    if let (Some(source), Some(model)) = (&source, &model)
                                        && let Err(error) = models.borrow_mut().record_attempt(model, &attempt, Phase::Running, None,
                                            AttemptUpdate::Download {source, revision: revision.clone(), prepared: None})
                                    {
                                        break Some(Ok(Err(error.context("record acquisition revision"))));
                                    }
                                    observed_revision = revision;
                                }
                            }
                        }
                    }
                };
                let (phase, result, error) = match outcome {
                    None => (Phase::Cancelled, None, None),
                    Some(Ok(Ok(result))) => (Phase::Succeeded, Some(result), None),
                    Some(Ok(Err(error))) => (Phase::Failed, None, Some(format!("{error:#}").into_boxed_str())),
                    Some(Err(_)) => (Phase::Failed, None, Some("source preparation panicked".into())),
                };
                let status = progress.snapshot();
                let saved = if let (Some(source), Some(model)) = (&source, &model) {
                    let revision = result
                        .as_ref()
                        .and_then(|p| p.resolved_revision.clone().flatten())
                        .or_else(|| status.revision.clone());
                    models.borrow_mut().record_attempt(
                        model,
                        &attempt,
                        phase,
                        error.as_deref(),
                        AttemptUpdate::Download {
                            source,
                            revision,
                            prepared: result.as_ref(),
                        },
                    )
                } else {
                    Ok(())
                };
                terminal.set(status).expect("single terminal download observation");
                state.borrow_mut().finish(phase, result, error, saved, "acquisition");
                changed.notify_waiters();
            })
        };
        Ok(self.insert(
            id,
            Download {
                selection,
                source,
                owned_cache,
                progress,
                terminal,
                cancel: Cell::new(Some(cancel)),
            },
            state,
            worker,
        ))
    }
    pub fn retry(&self, id: &str, next_id: String) -> Result<Value, ApiError> {
        let selection = {
            let job = self.find(id)?;
            if job.phase().active() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "download_busy",
                    "an active download cannot be retried",
                ));
            }
            let mut selection = job.payload.selection.clone();
            if let Some(selected) = selection.source_mut() {
                let models = self.models.borrow();
                let current = job.payload.model().and_then(|id| models.get(id));
                if current.is_none_or(|record| !job.has_source(&record.source) || record.removal().is_some()) {
                    return Err(ApiError::new(
                        StatusCode::CONFLICT,
                        "download_source_changed",
                        "the model was removed or rebound; start an explicit acquisition instead",
                    ));
                }
                if let Some(revision) = job.revision() {
                    selected.model.pin(&revision).map_err(ApiError::internal)?;
                }
                if let Some(revision) = job.adapter_revision() {
                    selected
                        .adapter
                        .as_mut()
                        .context("missing registered adapter")
                        .map_err(ApiError::internal)?
                        .pin(&revision)
                        .map_err(ApiError::internal)?;
                }
            }
            selection
        };
        self.start(next_id, selection)
    }
}

async fn prepare(selection: &Selection, progress: LoadProgress) -> (Result<Preparation>, Option<Value>) {
    // An acquisition that names an adapter is complete only with its files.
    let adapter = match selection.acquire_adapter(progress.clone()).await {
        Ok(adapter) => adapter.and_then(|adapter| adapter.resolved_revision().map(str::to_owned)),
        Err(error) => return (Err(error), None),
    };
    let checkpoint = selection.checkpoint(progress);
    #[cfg(feature = "ggml")]
    if checkpoint.is_split() {
        let result = checkpoint.acquire_split().await.map(|split| Preparation {
            resolved_revision: Some(split.resolved_revision),
            adapter_resolved_revision: adapter,
            details: [
                ("files".into(), json!(split.files)),
                ("tensors".into(), json!(split.tensors)),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        });
        return (result, None);
    }
    let source = match PretrainedSource::from_source(checkpoint).await {
        Ok(source) => source,
        Err(error) => return (Err(error), None),
    };
    let capabilities = configuration::capabilities(source.config());
    let result = prepare_assets(selection, &source).await.map(|source| {
        let mut prepared = Preparation::from(source);
        prepared.adapter_resolved_revision = adapter;
        prepared
    });
    (result, Some(capabilities))
}
impl From<PreparedSource> for Preparation {
    fn from(source: PreparedSource) -> Self {
        Self {
            resolved_revision: Some(source.resolved_revision.map(String::from)),
            details: [
                ("architecture".into(), json!(source.architecture)),
                ("model_type".into(), json!(source.model_type)),
                ("weight_files".into(), json!(source.weight_files)),
                ("weight_bytes".into(), json!(source.weight_bytes)),
                ("tensors".into(), json!(source.tensors)),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        }
    }
}

async fn prepare_assets(selection: &Selection, source: &PretrainedSource) -> Result<PreparedSource> {
    match &selection.chat_assets {
        Some(directory) => {
            ChatTokenizer::load(directory).with_context(|| format!("load chat assets from {}", directory.display()))?;
        }
        None => {
            source
                .load_chat_tokenizer()
                .await
                .context("prepare chat assets; supply chat_assets for an explicit local override")?;
        }
    }
    source.prepare().await
}

pub(super) fn catalog(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    let profiles = profiles::catalog::discover(controller.profiles_root.as_deref())
        .map_err(|error| ApiError::internal(format!("discover profiles: {error:#}")))?;
    let selected = controller.selected();
    let image_profiles = image_profiles::Profile::discover(controller.profiles_root.as_deref())
        .map_err(|error| ApiError::internal(format!("discover image profiles: {error:#}")))?;
    Ok(json_response(
        StatusCode::OK,
        json!({"profiles":profiles,"image_profiles":image_profiles,"presets":presets::list(),"downloads":controller.downloads.list(),
        "selected":{"state":selected.state,"model":selected.model(),"instance_id":selected.instance_id()}}),
    ))
}
pub(super) async fn inspect(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let mut selection = read_selection(request, controller).await?;
    let source = controller
        .models
        .borrow()
        .validate_load(&selection.default_id(), &selection)
        .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
    selection.cache_dir = source.cache_dir;
    selection.offline = true;
    let progress = LoadProgress::default();
    let (result, capabilities) = prepare(&selection, progress.clone()).await;
    let (availability, result, error) = match result {
        Ok(result) => ("available", Some(result), None),
        Err(error) => {
            let error = format!("{error:#}");
            progress.failed(error.clone());
            ("unavailable", None, Some(error))
        }
    };
    let mut observation = json!(progress.snapshot());
    if result.is_some() {
        observation["stage"] = json!(availability);
    }
    Ok(json_response(
        StatusCode::OK,
        json!({"source":selection,"availability":availability,
        "result":result,"error":error,"progress":observation,"capabilities":capabilities}),
    ))
}
pub(super) async fn start(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let selection = read_selection(request, controller).await?;
    Ok(json_response(
        StatusCode::ACCEPTED,
        controller
            .downloads
            .start(controller.id("download"), Target::text(None, selection))?,
    ))
}
async fn read_selection(request: Request<Incoming>, controller: &Controller) -> Result<Selection, ApiError> {
    let bytes = body(request).await?;
    let mut request: SourceRequest =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    library::resolve_source_request(controller, &mut request).await?;
    Selection::resolve(controller.profiles_root.as_deref(), &request)
        .map_err(|error| ApiError::invalid("source", format!("{error:#}")))
}
pub(super) async fn action(
    request: Request<Incoming>,
    controller: &Controller,
    id: &str,
    retry: bool,
) -> Result<Response<ResponseBody>, ApiError> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Empty {}
    let _permit = controller.admit_transport()?;
    let bytes = body(request).await?;
    let _: Empty = serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let result = if retry {
        controller.downloads.retry(id, controller.id("download"))?
    } else {
        controller.downloads.cancel(id)?
    };
    Ok(json_response(
        if retry { StatusCode::ACCEPTED } else { StatusCode::OK },
        result,
    ))
}

#[cfg(test)]
mod tests;
