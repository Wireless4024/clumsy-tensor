//! Source preparation belongs to the process, independently of model workers.
//! Each attempt owns its cancellation and freezes terminal observations so late
//! transfer callbacks cannot rewrite history or affect a fresh retry.
use super::*;
use clumsy_transformer::{
    PreparedSource,
    progress::LoadStatus,
};
use profiles::catalog::{
    Selection,
    SourceRequest,
};
use profiles::models::{
    Acquisition as SavedAcquisition,
    AcquisitionPhase,
};
use std::{
    future::Future,
    panic::AssertUnwindSafe,
};

const ACTIVE_LIMIT: usize = 1;
const RETAINED_LIMIT: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Running,
    Cancelling,
    Succeeded,
    Failed,
    Cancelled,
}
impl Phase {
    fn active(self) -> bool {
        matches!(self, Self::Running | Self::Cancelling)
    }
}

struct State {
    phase: Phase,
    result: Option<Value>,
    error: Option<String>,
    terminal: Option<LoadStatus>,
}
#[derive(Clone, Serialize)]
#[serde(untagged)]
enum Acquisition {
    Text(Selection),
    Preset(Box<presets::Selection>),
    Library(Box<library::Acquisition>),
}
impl Acquisition {
    fn source_mut(&mut self) -> Option<&mut Selection> {
        match self {
            Self::Text(source) => Some(source),
            Self::Library(source) => Some(&mut source.source),
            Self::Preset(_) => None,
        }
    }
}
struct Job {
    id: String,
    model: Option<String>,
    selection: Acquisition,
    source: Option<SourceRequest>,
    owned_cache: bool,
    progress: LoadProgress,
    state: Rc<RefCell<State>>,
    cancel: Option<oneshot::Sender<()>>,
    worker: Option<clumsy_runtime::JoinHandle<()>>,
}
impl Job {
    fn has_source(&self, current: &SourceRequest) -> bool {
        let Some(source) = &self.source else {
            return false;
        };
        source_matches(
            source,
            current,
            self.revision().as_deref(),
            self.adapter_revision().as_deref(),
        )
    }
    /// Commit of the Hub adapter a finished download holds.
    fn adapter_revision(&self) -> Option<String> {
        self.state.borrow().result.as_ref().and_then(resolved_adapter)
    }
    fn revision(&self) -> Option<String> {
        let state = self.state.borrow();
        state
            .result
            .as_ref()
            .and_then(|result| result["resolved_revision"].as_str())
            .map(str::to_owned)
            .or_else(|| {
                state
                    .terminal
                    .clone()
                    .unwrap_or_else(|| self.progress.snapshot())
                    .revision
            })
    }
    fn snapshot(&self) -> Value {
        let state = self.state.borrow();
        let progress = state.terminal.clone().unwrap_or_else(|| self.progress.snapshot());
        json!({"id":self.id,"model":self.model,"source":self.selection,"state":state.phase,
            "progress":progress,"result":state.result,"error":state.error,"owned_cache":self.owned_cache})
    }
    fn cancel(&mut self) {
        if self.state.borrow().phase.active() {
            self.state.borrow_mut().phase = Phase::Cancelling;
            if let Some(cancel) = self.cancel.take() {
                let _ = cancel.send(());
            }
        }
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        if let Some(worker) = &self.worker {
            worker.abort();
        }
    }
}

pub(super) struct Downloads {
    jobs: RefCell<VecDeque<Job>>,
    closing: Cell<bool>,
    removing: Rc<Cell<bool>>,
    models: Rc<RefCell<profiles::models::Registry>>,
}
impl Default for Downloads {
    fn default() -> Self {
        Self::new(
            Rc::new(RefCell::new(
                profiles::models::Registry::open(None).expect("ephemeral registry"),
            )),
            Rc::new(Cell::new(false)),
        )
    }
}
impl Downloads {
    pub fn new(models: Rc<RefCell<profiles::models::Registry>>, removing: Rc<Cell<bool>>) -> Self {
        Self {
            jobs: RefCell::default(),
            closing: Cell::default(),
            removing,
            models,
        }
    }
    pub fn list(&self) -> Value {
        json!({"jobs":self.jobs.borrow().iter().map(Job::snapshot).collect::<Vec<_>>(),
            "active_limit":ACTIVE_LIMIT,"retained_limit":RETAINED_LIMIT})
    }
    /// Provider state belongs to the current ID-to-source binding. Superseded
    /// attempts remain observable and cancellable through the native job API.
    pub fn model_jobs(&self) -> Vec<Value> {
        let models = self.models.borrow();
        self.jobs
            .borrow()
            .iter()
            .filter(|job| {
                job.model
                    .as_deref()
                    .and_then(|id| models.get(id))
                    .is_some_and(|record| {
                        job.has_source(&record.source)
                            && record.acquisition.as_ref().is_some_and(|attempt| attempt.id == job.id)
                    })
            })
            .map(Job::snapshot)
            .collect()
    }
    /// Removal waits for every raw acquisition, including superseded aliases and
    /// composite presets that can share a caller-supplied cache.
    pub fn active(&self) -> bool {
        self.jobs.borrow().iter().any(|job| job.state.borrow().phase.active())
    }
    pub fn blocks_load(&self, source: &SourceRequest) -> bool {
        self.jobs.borrow().iter().any(|job| {
            job.state.borrow().phase.active()
                && job.source.as_ref().is_none_or(|active| {
                    active.model == source.model || (source.cache_dir.is_some() && active.cache_dir == source.cache_dir)
                })
        })
    }
    pub fn get(&self, id: &str) -> Result<Value, ApiError> {
        self.jobs
            .borrow()
            .iter()
            .find(|job| job.id == id)
            .map(Job::snapshot)
            .ok_or_else(not_found)
    }
    pub fn start(&self, id: String, selection: Selection) -> Result<Value, ApiError> {
        self.spawn(id, selection, |selection, progress| async move {
            prepare(&selection, progress).await.0
        })
    }
    pub fn start_as(&self, id: String, model: String, selection: Selection) -> Result<Value, ApiError> {
        self.spawn_text(id, model, selection, |selection, progress| async move {
            prepare(&selection, progress).await.0
        })
    }
    pub fn start_preset(&self, id: String, selection: presets::Selection) -> Result<Value, ApiError> {
        self.spawn_job(
            id,
            None,
            Acquisition::Preset(Box::new(selection.clone())),
            |selection, progress| async move {
                let Acquisition::Preset(selection) = selection else {
                    unreachable!()
                };
                presets::prepare(*selection, progress).await
            },
        )
    }
    #[cfg(feature = "hf-hub")]
    pub fn start_library(&self, id: String, alias: String, selection: library::Acquisition) -> Result<Value, ApiError> {
        self.spawn_job(
            id,
            Some(alias),
            Acquisition::Library(Box::new(selection)),
            |selection, progress| async move {
                let Acquisition::Library(selection) = selection else {
                    unreachable!()
                };
                library::prepare(*selection, progress).await
            },
        )
    }
    fn spawn<F, Fut>(&self, id: String, selection: Selection, prepare: F) -> Result<Value, ApiError>
    where
        F: FnOnce(Selection, LoadProgress) -> Fut + 'static,
        Fut: Future<Output = Result<Value>> + 'static,
    {
        self.spawn_text(id, selection.default_id(), selection, prepare)
    }
    fn spawn_text<F, Fut>(&self, id: String, model: String, selection: Selection, prepare: F) -> Result<Value, ApiError>
    where
        F: FnOnce(Selection, LoadProgress) -> Fut + 'static,
        Fut: Future<Output = Result<Value>> + 'static,
    {
        self.spawn_job(
            id,
            Some(model),
            Acquisition::Text(selection),
            move |selection, progress| {
                let Acquisition::Text(selection) = selection else {
                    unreachable!()
                };
                prepare(selection, progress)
            },
        )
    }
    fn spawn_job<F, Fut>(
        &self,
        id: String,
        model: Option<String>,
        mut selection: Acquisition,
        prepare: F,
    ) -> Result<Value, ApiError>
    where
        F: FnOnce(Acquisition, LoadProgress) -> Fut + 'static,
        Fut: Future<Output = Result<Value>> + 'static,
    {
        if self.closing.get() {
            return Err(ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_stopping",
                "server is stopping",
            ));
        }
        if self.removing.get() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_removal_busy",
                "wait for owned model removal to finish before acquiring files",
            ));
        }
        let mut jobs = self.jobs.borrow_mut();
        if jobs.iter().filter(|job| job.state.borrow().phase.active()).count() >= ACTIVE_LIMIT {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "download_busy",
                "wait for the active download or cancel it",
            ));
        }
        let library = match &selection {
            Acquisition::Library(selected) => Some(selected.library.clone()),
            _ => None,
        };
        let source = if let Some(selected) = selection.source_mut() {
            let mut models = self.models.borrow_mut();
            *selected = match library {
                Some(library) => models.begin_library(
                    model.as_deref().expect("library ID"),
                    selected.clone(),
                    &id,
                    library,
                    true,
                ),
                None => models.begin_acquisition(model.as_deref().expect("text model ID"), selected.clone(), &id),
            }
            .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
            Some(
                selected
                    .request()
                    .map_err(|error| ApiError::internal(format!("capture download source: {error:#}")))?,
            )
        } else {
            None
        };
        let progress = LoadProgress::default();
        let owned_cache = model
            .as_deref()
            .and_then(|id| self.models.borrow().get(id).map(|record| record.owned_cache.is_some()))
            .unwrap_or(false);
        progress.stage("starting");
        let state = Rc::new(RefCell::new(State {
            phase: Phase::Running,
            result: None,
            error: None,
            terminal: None,
        }));
        let (cancel, cancelled) = oneshot::channel();
        let worker = {
            let progress = progress.clone();
            let state = state.clone();
            let models = self.models.clone();
            let source = source.clone();
            let model = model.clone();
            let attempt = id.clone();
            let selection = selection.clone();
            clumsy_runtime::spawn(async move {
                // Drop the acquisition future before publishing terminal state.
                // The job owns this selection even if its HTTP caller disappears.
                let outcome = {
                    let work = AssertUnwindSafe(prepare(selection, progress.clone()))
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
                                let revision = progress.snapshot().revision;
                                if revision != observed_revision {
                                    if let (Some(source), Some(model)) = (&source, &model)
                                        && let Err(error) = record_attempt(&models, model, source,
                                            SavedAcquisition { id: attempt.clone(), phase: AcquisitionPhase::Running,
                                                resolved_revision: revision.clone(), error: None }, None)
                                    {
                                        break Some(Ok(Err(error.context("record acquisition revision"))));
                                    }
                                    observed_revision = revision;
                                }
                            }
                        }
                    }
                };
                let (mut phase, result, mut error) = match outcome {
                    None => (Phase::Cancelled, None, None),
                    Some(Ok(Ok(result))) => (Phase::Succeeded, Some(result), None),
                    Some(Ok(Err(error))) => (Phase::Failed, None, Some(format!("{error:#}"))),
                    Some(Err(_)) => (Phase::Failed, None, Some("source preparation panicked".into())),
                };
                if let (Some(source), Some(model)) = (&source, &model) {
                    let revision = result
                        .as_ref()
                        .and_then(|value| value["resolved_revision"].as_str())
                        .map(str::to_owned)
                        .or_else(|| progress.snapshot().revision);
                    let saved_phase = match phase {
                        Phase::Succeeded => AcquisitionPhase::Succeeded,
                        Phase::Cancelled => AcquisitionPhase::Cancelled,
                        _ => AcquisitionPhase::Failed,
                    };
                    if let Err(failure) = record_attempt(
                        &models,
                        model,
                        source,
                        SavedAcquisition {
                            id: attempt.clone(),
                            phase: saved_phase,
                            resolved_revision: revision,
                            error: error.clone(),
                        },
                        result.clone(),
                    ) {
                        phase = Phase::Failed;
                        error = Some(format!("record acquisition result: {failure:#}"));
                    }
                }
                if let Some(error) = &error {
                    progress.failed(error.clone());
                } else {
                    progress.stage(if phase == Phase::Succeeded {
                        result
                            .as_ref()
                            .and_then(|v| v["availability"].as_str())
                            .unwrap_or("available")
                    } else {
                        "cancelled"
                    });
                }
                *state.borrow_mut() = State {
                    phase,
                    result,
                    error,
                    terminal: Some(progress.snapshot()),
                };
            })
        };
        // Active records never leave the owner. At capacity the oldest completed
        // attempt is evicted; cached files and persistent source hints remain.
        while jobs.len() >= RETAINED_LIMIT {
            jobs.pop_front();
        }
        jobs.push_back(Job {
            id,
            model,
            selection,
            source,
            owned_cache,
            progress,
            state,
            cancel: Some(cancel),
            worker: Some(worker),
        });
        Ok(jobs.back().unwrap().snapshot())
    }
    pub fn cancel(&self, id: &str) -> Result<Value, ApiError> {
        let mut jobs = self.jobs.borrow_mut();
        let job = jobs.iter_mut().find(|job| job.id == id).ok_or_else(not_found)?;
        job.cancel();
        Ok(job.snapshot())
    }
    pub fn retry(&self, id: &str, next_id: String) -> Result<Value, ApiError> {
        let (selection, model) = {
            let jobs = self.jobs.borrow();
            let job = jobs.iter().find(|job| job.id == id).ok_or_else(not_found)?;
            if job.state.borrow().phase.active() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "download_busy",
                    "an active download cannot be retried",
                ));
            }
            let mut selection = job.selection.clone();
            if let Some(selected) = selection.source_mut() {
                let models = self.models.borrow();
                let current = job.model.as_deref().and_then(|id| models.get(id));
                if current.is_none_or(|record| {
                    !job.has_source(&record.source) || record.owned_cache.as_ref().is_some_and(|cache| cache.removing)
                }) {
                    return Err(ApiError::new(
                        StatusCode::CONFLICT,
                        "download_source_changed",
                        "the model was removed or rebound; start an explicit acquisition instead",
                    ));
                }
                if let Some(revision) = job.revision() {
                    selected.revision = revision;
                }
                if let Some(revision) = job.adapter_revision() {
                    selected.adapter_revision = Some(revision);
                }
            }
            (selection, job.model.clone())
        };
        match selection {
            Acquisition::Text(selection) => self.start_as(next_id, model.expect("text model ID"), selection),
            Acquisition::Preset(selection) => self.start_preset(next_id, *selection),
            #[cfg(feature = "hf-hub")]
            Acquisition::Library(selection) => self.start_library(next_id, model.expect("library ID"), *selection),
            #[cfg(not(feature = "hf-hub"))]
            Acquisition::Library(_) => Err(ApiError::invalid(
                "source",
                "Hub acquisition requires the hf-hub feature",
            )),
        }
    }
    pub async fn shutdown(&self) {
        self.closing.set(true);
        let mut jobs = std::mem::take(&mut *self.jobs.borrow_mut());
        for job in &mut jobs {
            job.cancel();
        }
        for mut job in jobs {
            if let Some(worker) = job.worker.take() {
                let _ = worker.await;
            }
        }
    }
}
/// Result field naming the commit a Hub adapter's revision resolved to, beside
/// the model's own `resolved_revision`.
const ADAPTER_REVISION: &str = "adapter_resolved_revision";
fn resolved_adapter(result: &Value) -> Option<String> {
    result[ADAPTER_REVISION].as_str().map(str::to_owned)
}
fn with_adapter_revision(result: Result<Value>, revision: Option<&str>) -> Result<Value> {
    let mut result = result?;
    if let (Some(revision), Some(fields)) = (revision, result.as_object_mut()) {
        fields.insert(ADAPTER_REVISION.into(), revision.into());
    }
    Ok(result)
}

/// A record holds an attempt's source when the two are equal up to pinning:
/// the model's revision and a Hub adapter's are each the one the attempt
/// requested or the commit it resolved, which a finished download records.
fn source_matches(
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

fn record_attempt(
    models: &RefCell<profiles::models::Registry>,
    model: &str,
    source: &SourceRequest,
    acquisition: SavedAcquisition,
    prepared: Option<Value>,
) -> Result<()> {
    let adapter_revision = prepared.as_ref().and_then(resolved_adapter);
    let current = models.borrow().get(model).cloned();
    let Some(mut record) = current.filter(|record| {
        record.acquisition.as_ref().is_some_and(|saved| {
            saved.id == acquisition.id
                && source_matches(
                    source,
                    &record.source,
                    saved.resolved_revision.as_deref(),
                    adapter_revision.as_deref(),
                )
        })
    }) else {
        return Ok(());
    };
    if let Some(revision) = &acquisition.resolved_revision {
        record.source.revision = Some(revision.clone());
    }
    if let Some(revision) = adapter_revision {
        record.source.adapter_revision = Some(revision);
    }
    record.prepared = prepared;
    record.acquisition = Some(acquisition);
    models.borrow_mut().upsert(record)
}
fn not_found() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "download_not_found",
        "download attempt is unknown or no longer retained",
    )
}

async fn prepare(selection: &Selection, progress: LoadProgress) -> (Result<Value>, Option<Value>) {
    // An acquisition that names an adapter is complete only with its files.
    let adapter = match &selection.adapter {
        Some(adapter) => {
            match resolve_adapter(
                adapter,
                selection.adapter_revision.as_deref(),
                selection.cache_dir.as_deref(),
                selection.offline,
                progress.clone(),
            )
            .await
            {
                Ok(adapter) => adapter.resolved_revision().map(str::to_owned),
                Err(error) => return (Err(error), None),
            }
        }
        None => None,
    };
    let options = PretrainedOptions {
        revision: selection.revision.clone(),
        subfolder: selection.subfolder.clone(),
        cache_dir: selection.cache_dir.clone(),
        local_files_only: selection.offline,
        progress: Some(progress),
        hub_runtime: HubRuntime::CurrentTokio,
        ..Default::default()
    };
    #[cfg(feature = "ggml")]
    if let Some(selected) = configuration::split_source(&selection.model, &selection.subfolder) {
        let result = async {
            let selected = if selection.is_local() {
                std::path::absolute(selected)?
            } else {
                selected
            };
            let mut options = options;
            if std::path::Path::new(&selection.model).is_dir() {
                options.subfolder.clear();
            }
            let split = clumsy_transformer::pretrained::GgufSplit::select(
                selected.to_str().context("GGUF split selector is not UTF-8")?,
            )
            .context("invalid GGUF split selector")?;
            Ok(serde_json::to_value(split.acquire(options).await?)?)
        }
        .await;
        return (with_adapter_revision(result, adapter.as_deref()), None);
    }
    let source = match PretrainedSource::resolve(&selection.model, options).await {
        Ok(source) => source,
        Err(error) => return (Err(error), None),
    };
    let capabilities = configuration::capabilities(source.config());
    let result = prepare_assets(selection, &source)
        .await
        .and_then(|value| Ok(serde_json::to_value(value)?));
    (with_adapter_revision(result, adapter.as_deref()), Some(capabilities))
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
    let status = controller.status();
    let image_profiles = image_profiles::discover(controller.profiles_root.as_deref())
        .map_err(|error| ApiError::internal(format!("discover image profiles: {error:#}")))?;
    Ok(json_response(
        StatusCode::OK,
        json!({"profiles":profiles,"image_profiles":image_profiles,"presets":presets::list(),"downloads":controller.downloads.list(),
        "selected":{"state":status["state"],"model":status["model"],"instance_id":status["instance_id"]}}),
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
        .validate_load(
            &selection.default_id(),
            &selection
                .request()
                .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?,
        )
        .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
    selection.cache_dir = source.cache_dir;
    selection.offline = true;
    let progress = LoadProgress::default();
    let (result, capabilities) = prepare(&selection, progress.clone()).await;
    let (availability, result, error) = match result {
        Ok(result) => {
            progress.stage("available");
            ("available", Some(result), None)
        }
        Err(error) => {
            let error = format!("{error:#}");
            progress.failed(error.clone());
            ("unavailable", None, Some(error))
        }
    };
    Ok(json_response(
        StatusCode::OK,
        json!({"source":selection,"availability":availability,
        "result":result,"error":error,"progress":progress.snapshot(),"capabilities":capabilities}),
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
        controller.downloads.start(controller.id("download"), selection)?,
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
