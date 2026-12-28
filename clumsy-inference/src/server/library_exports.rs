//! Library conversions own a dedicated thread and runtime. The server observes
//! detached metadata; model, tensor and encoder owners never cross that boundary.
use super::*;
use clumsy_nn::{
    ExportCancelled,
    ExportControl,
    ExportStage,
    ExportStatus,
};
use clumsy_transformer::{
    EncodingFormat,
    EncodingOptions,
    EncodingPreset,
};
use profiles::models::AcquisitionPhase;
use std::panic::{
    AssertUnwindSafe,
    catch_unwind,
};

const ACTIVE_LIMIT: usize = 1;
const RETAINED_LIMIT: usize = 32;
const COPY_BUFFER_BYTES: usize = 1 << 20;
const MEMORY_NOTE: &str = "Export loads the full source model into CPU RAM and needs additional scratch for the current tensor. The copy buffer is not a RAM limit. Cancellation takes effect between loading stages or tensors.";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    source: String,
    alias: String,
    encoding: EncodingOptions,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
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
    error: Option<Box<str>>,
}

struct Job {
    id: Box<str>,
    source: Box<str>,
    alias: Box<str>,
    encoding: EncodingOptions,
    control: ExportControl,
    state: Rc<RefCell<State>>,
    supervisor: Option<clumsy_runtime::JoinHandle<()>>,
}
impl Job {
    fn snapshot(&self, detailed: bool) -> Value {
        let state = self.state.borrow();
        json!({"id":self.id,"source":self.source,"alias":self.alias,"encoding":self.encoding,
            "state":state.phase,"progress":progress_value(self.control.snapshot(), detailed),
            "result":state.result,"error":state.error})
    }
    fn cancel(&self) {
        if self.state.borrow().phase.active() && self.control.snapshot().stage != ExportStage::Published {
            self.control.cancel();
            self.state.borrow_mut().phase = Phase::Cancelling;
        }
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        // Dropping a UI history entry cannot abandon a conversion. The supervisor
        // owns the thread and remains attached to the runtime until it has joined.
        self.cancel();
    }
}

fn progress_value(status: ExportStatus, detailed: bool) -> Value {
    let mut value = json!({"stage":status.stage,"current_tensor":status.current_tensor,
        "completed_tensors":status.completed_tensors,"completed_bytes":status.completed_bytes,
        "total_tensors":status.plan.as_ref().map_or(0, |plan| plan.tensors.len()),
        "payload_bytes":status.plan.as_ref().map_or(0, |plan| plan.payload_bytes),
        "quantized_tensors":status.plan.as_ref().map_or(0, |plan| plan.quantized_tensors)});
    if detailed {
        value["plan"] = json!(status.plan);
    }
    value
}

/// Normal retirement joins on a blocking worker after the result is delivered.
/// Unexpected runtime teardown cancels and joins in Drop rather than detaching a
/// still-running CPU model. That fallback is not used by ordinary HTTP actions.
struct OwnedThread {
    thread: Option<std::thread::JoinHandle<()>>,
    control: ExportControl,
}
impl OwnedThread {
    fn join(mut self) -> Result<()> {
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("export thread panicked during retirement"))?;
        }
        Ok(())
    }
}
impl Drop for OwnedThread {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.control.cancel();
            let _ = thread.join();
        }
    }
}

struct Failure {
    cancelled: bool,
    message: Box<str>,
}
impl Failure {
    fn from_error(error: anyhow::Error) -> Self {
        Self {
            cancelled: error.is::<ExportCancelled>(),
            message: format!("{error:#}").into(),
        }
    }
    fn message(message: impl Into<Box<str>>) -> Self {
        Self {
            cancelled: false,
            message: message.into(),
        }
    }
}

pub(super) struct Exports {
    jobs: RefCell<VecDeque<Job>>,
    closing: Cell<bool>,
    removing: Rc<Cell<bool>>,
    models: Rc<RefCell<profiles::models::Registry>>,
    changed: Rc<Notify>,
}
impl Exports {
    pub fn new(models: Rc<RefCell<profiles::models::Registry>>, removing: Rc<Cell<bool>>, changed: Rc<Notify>) -> Self {
        Self {
            jobs: RefCell::default(),
            closing: Cell::default(),
            removing,
            models,
            changed,
        }
    }
    pub fn active(&self) -> bool {
        self.jobs.borrow().iter().any(|job| job.state.borrow().phase.active())
    }
    pub fn list(&self) -> Value {
        json!({"jobs":self.jobs.borrow().iter().map(|job| job.snapshot(false)).collect::<Vec<_>>(),
            "active_limit":ACTIVE_LIMIT,"retained_limit":RETAINED_LIMIT})
    }
    pub fn get(&self, id: &str) -> Result<Value, ApiError> {
        self.jobs
            .borrow()
            .iter()
            .find(|job| job.id.as_ref() == id)
            .map(|job| job.snapshot(true))
            .ok_or_else(not_found)
    }
    pub fn cancel(&self, id: &str) -> Result<Value, ApiError> {
        let jobs = self.jobs.borrow();
        let job = jobs.iter().find(|job| job.id.as_ref() == id).ok_or_else(not_found)?;
        job.cancel();
        self.changed.notify_waiters();
        Ok(job.snapshot(false))
    }

    fn start(&self, id: String, request: Start, model: String) -> Result<Value, ApiError> {
        self.start_with(id, request, model, |request, control| {
            let mut runtime = clumsy_runtime::Runtime::new().context("create export runtime")?;
            runtime.block_on(async move {
                let report = crate::export::export_bundle(request, &control).await?;
                // ExportReport can contain Rc names. Serialize while they are
                // still owned by this thread, before returning any metadata.
                serde_json::to_value(report).context("serialize export report")
            })
        })
    }

    fn start_with<F>(&self, id: String, request: Start, model: String, work: F) -> Result<Value, ApiError>
    where
        F: FnOnce(crate::export::BundleExportRequest, ExportControl) -> Result<Value> + Send + 'static,
    {
        if self.closing.get() || self.removing.get() || self.active() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "export_busy",
                "wait for the active export or file removal to finish",
            ));
        }
        configuration::validate_model_id(&request.alias)
            .map_err(|error| ApiError::invalid("alias", error.to_string()))?;
        request
            .encoding
            .validate()
            .map_err(|error| ApiError::invalid("encoding", format!("{error:#}")))?;
        if request
            .encoding
            .layers
            .as_ref()
            .is_some_and(|layers| layers.is_empty() || layers.len() > 65536)
        {
            return Err(ApiError::invalid(
                "layers",
                "select between 1 and 65536 model layers, or use all layers",
            ));
        }
        let description = json!({"source":request.source,"encoding":request.encoding,
            "recipe":request.encoding.preset.description(),"label":request.encoding.label()});
        let output = self
            .models
            .borrow_mut()
            .begin_export(&request.alias, &id, description)
            .map_err(|error| ApiError::invalid("alias", format!("{error:#}")))?;
        let control = ExportControl::new();
        let worker_control = control.clone();
        let bundle = crate::export::BundleExportRequest {
            model,
            output: output.clone(),
            chat_assets: None,
            images: false,
            revision: "local".into(),
            subfolder: String::new(),
            cache_dir: None,
            offline: true,
            buffer_bytes: COPY_BUFFER_BYTES,
            encoding: Some(request.encoding.clone()),
        };
        let (reply, result) = oneshot::channel();
        let thread = std::thread::Builder::new()
            .name("library-export".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| work(bundle, worker_control)))
                    .map_err(|_| Failure::message("export worker panicked"))
                    .and_then(|result| result.map_err(Failure::from_error));
                let _ = reply.send(result);
            });
        let thread = match thread {
            Ok(thread) => OwnedThread {
                thread: Some(thread),
                control: control.clone(),
            },
            Err(error) => {
                let message = format!("start export worker: {error}");
                let saved = record_terminal(&self.models, &request.alias, &id, Phase::Failed, None, Some(&message));
                return Err(ApiError::internal(match saved {
                    Ok(()) => message,
                    Err(save) => format!("{message}; record failure: {save:#}"),
                }));
            }
        };
        let state = Rc::new(RefCell::new(State {
            phase: Phase::Running,
            result: None,
            error: None,
        }));
        let job_state = state.clone();
        let models = self.models.clone();
        let changed = self.changed.clone();
        let attempt: Box<str> = id.clone().into();
        let alias: Box<str> = request.alias.clone().into();
        let observation = control.clone();
        let supervisor = clumsy_runtime::spawn(async move {
            let outcome = result
                .await
                .unwrap_or_else(|_| Err(Failure::message("export worker stopped without a result")));
            let retirement = clumsy_runtime::run_blocking(move || thread.join())
                .await
                .map_err(anyhow::Error::from)
                .and_then(|result| result);
            let outcome = match retirement {
                Ok(()) => outcome,
                Err(error) => Err(Failure::from_error(error)),
            };
            let (mut phase, result, mut error) = terminal_outcome(outcome, observation.snapshot().stage, &output);
            if let Err(failure) = record_terminal(&models, &alias, &attempt, phase, result.clone(), error.as_deref()) {
                phase = Phase::Failed;
                error = Some(format!("record export result: {failure:#}").into());
            }
            *job_state.borrow_mut() = State { phase, result, error };
            changed.notify_waiters();
        });
        let job = Job {
            id: id.into(),
            source: request.source.into(),
            alias: request.alias.into(),
            encoding: request.encoding,
            control,
            state,
            supervisor: Some(supervisor),
        };
        let snapshot = job.snapshot(false);
        let mut jobs = self.jobs.borrow_mut();
        while jobs.len() >= RETAINED_LIMIT {
            let index = jobs
                .iter()
                .position(|job| !job.state.borrow().phase.active())
                .expect("one active export");
            jobs.remove(index);
        }
        jobs.push_back(job);
        self.changed.notify_waiters();
        Ok(snapshot)
    }

    pub async fn shutdown(&self) {
        self.closing.set(true);
        let mut jobs = std::mem::take(&mut *self.jobs.borrow_mut());
        for job in &jobs {
            job.cancel();
        }
        for job in &mut jobs {
            if let Some(supervisor) = job.supervisor.take() {
                let _ = supervisor.await;
            }
        }
    }
}

fn terminal_outcome(
    outcome: Result<Value, Failure>,
    stage: ExportStage,
    output: &Path,
) -> (Phase, Option<Value>, Option<Box<str>>) {
    match outcome {
        Ok(result) => (Phase::Succeeded, Some(result), None),
        Err(error) if stage == ExportStage::Published => (
            Phase::Succeeded,
            Some(json!({"index":output,"published":true,"warning":error.message})),
            None,
        ),
        Err(error) if error.cancelled => (Phase::Cancelled, None, None),
        Err(error) => (Phase::Failed, None, Some(error.message)),
    }
}

fn record_terminal(
    models: &RefCell<profiles::models::Registry>,
    alias: &str,
    attempt: &str,
    phase: Phase,
    result: Option<Value>,
    error: Option<&str>,
) -> Result<()> {
    let mut models = models.borrow_mut();
    let mut record = models.get(alias).context("export alias disappeared")?.clone();
    let acquisition = record.acquisition.as_mut().context("export reservation disappeared")?;
    ensure!(
        acquisition.id == attempt,
        "export alias was rebound to another operation"
    );
    acquisition.phase = match phase {
        Phase::Succeeded => AcquisitionPhase::Succeeded,
        Phase::Cancelled => AcquisitionPhase::Cancelled,
        _ => AcquisitionPhase::Failed,
    };
    acquisition.error = error.map(str::to_owned);
    if let Some(result) = result {
        let prepared = record.prepared.get_or_insert_with(|| json!({"operation":"export"}));
        prepared["local_path"] = json!(record.source.model);
        prepared["report"] = result;
    }
    models.upsert(record)
}

fn not_found() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "export_not_found",
        "export job was not found in retained history",
    )
}

pub(super) fn encoding(controller: &Controller) -> Response<ResponseBody> {
    let formats: Vec<_> = EncodingFormat::ALL
        .iter()
        .map(|format| {
            let mut description = json!(format.description());
            description["available"] = format.validate().is_ok().into();
            description
        })
        .collect();
    let available = formats.iter().any(|format| format["available"] == true);
    let persistent = controller.profiles_root.is_some();
    let reason = if !persistent {
        Some("Enable persistent profiles to create managed Library exports.")
    } else if !available {
        Some("This build has no direct export encoders; enable ggml.")
    } else {
        None
    };
    json_response(
        StatusCode::OK,
        json!({"formats":formats,
        "presets":EncodingPreset::ALL.iter().map(|preset| preset.description()).collect::<Vec<_>>(),
        "container":"safetensors","memory_note":MEMORY_NOTE,"enabled":persistent && available,"disabled_reason":reason}),
    )
}

pub(super) async fn start(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let mut request: Start =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    request.source = request.source.trim().to_owned();
    request.alias = request.alias.trim().to_owned();
    if !request.source.starts_with('@')
        || request.source.len() > pretrained::MAX_SOURCE_BYTES
        || request.source.chars().any(char::is_control)
    {
        return Err(ApiError::invalid(
            "source",
            "choose a downloaded Library @alias or @alias/path",
        ));
    }
    request
        .encoding
        .validate()
        .map_err(|error| ApiError::invalid("encoding", format!("{error:#}")))?;
    let model = library::resolve_reference(controller, &request.source).await?;
    let job = controller.exports.start(controller.id("export"), request, model)?;
    Ok(json_response(StatusCode::ACCEPTED, json!({"job":job})))
}

pub(super) async fn cancel(
    request: Request<Incoming>,
    controller: &Controller,
    id: &str,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let bytes = body(request).await?;
    if !bytes.is_empty() {
        let value: Value =
            serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
        if !value.as_object().is_some_and(|object| object.is_empty()) {
            return Err(ApiError::invalid("body", "cancellation accepts an empty object"));
        }
    }
    Ok(json_response(
        StatusCode::OK,
        json!({"job":controller.exports.cancel(id)?}),
    ))
}

#[cfg(test)]
mod tests;
