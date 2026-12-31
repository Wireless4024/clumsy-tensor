//! Explicit provider management over the ordinary acquisition and lifecycle owners.
//! Inference admission never selects another registered model. Automatic FIFO
//! suspension keeps its logical instance; explicit unload retires that instance.
use super::*;
use attempts::Payload;
use futures_util::{
    Stream,
    StreamExt,
};
use profiles::models::{
    AcquisitionPhase,
    JobPhase,
};
use std::{
    collections::BTreeMap,
    pin::Pin,
    task::{
        Context as TaskContext,
        Poll,
    },
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Operation {
    model: String,
    instance_id: Option<Value>,
}

fn unknown() -> ApiError {
    ApiError::new(
        StatusCode::NOT_FOUND,
        "model_not_found",
        "model is not registered; download or explicitly load its source first",
    )
}

pub(super) fn entries(controller: &Controller) -> Vec<Value> {
    let mut rows: BTreeMap<Box<str>, Value> = controller
        .models
        .borrow()
        .list()
        .iter()
        .filter(|record| record.library.is_none())
        .map(|record| {
            let removing = record.removal().is_some();
            let mut capabilities = record.capabilities.clone().unwrap_or_else(|| json!({}));
            if !capabilities.is_object() {
                capabilities = json!({});
            }
            capabilities["chat"] = true.into();
            let live = controller.downloads.model_job(record).filter(|_| !removing);
            let state = live.as_ref().map(|job| job.state.borrow());
            let phase = state
                .as_ref()
                .map(|s| AcquisitionPhase::from(s.phase))
                .or_else(|| record.acquisition.as_ref().map(|attempt| attempt.phase));
            let error = match &state {
                Some(state) => state.error.as_deref(),
                None => record.acquisition.as_ref().and_then(|attempt| attempt.error.as_deref()),
            };
            let download = record.acquisition.as_ref().map(|attempt| {
                let (phase, progress) = match (&live, &state) {
                    (Some(job), Some(s)) => (json!(s.phase), job.payload.wire_progress(s)),
                    _ => (json!(attempt.phase), Value::Null),
                };
                json!({"job_id":attempt.id,"state":phase,"resolved_revision":attempt.resolved_revision,
                    "error":error,"progress":progress})
            });
            let state = if removing {
                "removing"
            } else {
                match phase {
                    Some(AcquisitionPhase::Running) => "downloading",
                    Some(AcquisitionPhase::Interrupted | AcquisitionPhase::Failed | AcquisitionPhase::Cancelled) => {
                        "incomplete"
                    }
                    _ => "unloaded",
                }
            };
            let mut status = json!({"value":state});
            if live.is_none() || phase == Some(AcquisitionPhase::Failed) {
                status["failed"] = (phase == Some(AcquisitionPhase::Failed)).into();
                status["error"] = json!(error);
            }
            (
                record.id.clone(),
                json!({"id":record.id,"name":record.id,"object":"model","created":0,
            "owned_by":"clumsy","source":"preset","can_remove":record.owned_cache.is_some(),
            "can_load":!removing,"removal_pending":removing,
            "status":status,
            "capabilities":capabilities,"source_model":record.source.model,
            "source_adapter":record.source.adapter,"images":record.images,
            "last_prepared":record.prepared,"download":download,
            "availability":if record.prepared.is_some() { "prepared" } else { "unchecked" }}),
            )
        })
        .collect();
    let selected = controller.selected();
    if let Some(service) = &selected.service
        && (rows.contains_key(service.model.as_str())
            || !matches!(
                selected.state,
                ControllerState::Model(ModelState::Error | ModelState::Cancelled)
            ))
    {
        let id = &service.model;
        let row = rows.entry(id.as_str().into()).or_insert_with(|| {
            json!({"id":id,"name":id,
            "object":"model","created":0,"owned_by":"clumsy","source":"preset","can_remove":false})
        });
        // Released is still the selected logical model. Its next ordinary text
        // request restores the existing plan, rather than loading by catalogue ID.
        let state = match selected.state {
            ControllerState::Model(ModelState::Ready) => "loaded",
            ControllerState::Model(ModelState::Released) => "sleeping",
            ControllerState::Model(ModelState::Loading | ModelState::Reloading | ModelState::Releasing) => "loading",
            _ => "unloaded",
        };
        row["status"] = json!({"value":state,"phase":selected.state});
        row["instance_id"] = service.instance_id.into();
        if selected.state == ControllerState::Model(ModelState::Error) {
            row["status"]["failed"] = true.into();
            row["status"]["error"] = json!(service.progress.snapshot().error);
        }
        let mut capabilities = service.configuration.borrow()["capabilities"].clone();
        if !capabilities.is_object() {
            capabilities = json!({});
        }
        capabilities["chat"] = (row["can_load"] != false).into();
        row["capabilities"] = capabilities;
    }
    rows.into_values().collect()
}

pub(super) fn list(controller: &Controller) -> Response<ResponseBody> {
    json_response(StatusCode::OK, json!({"object":"list","data":entries(controller)}))
}

pub(super) async fn download(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let bytes = body(request).await?;
    let request: profiles::catalog::SourceRequest =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    // A request that names an adapter is a source, registered under its own ID.
    let id = configuration::default_model_id(&request.model, request.adapter.as_deref());
    let saved = controller.models.borrow().get(&id).cloned();
    let root = controller.profiles_root.as_deref();
    let selection = if let Some(saved) = saved {
        request
            .override_registered(saved.source)
            .and_then(|source| profiles::catalog::Selection::captured(root, &source))
    } else {
        profiles::catalog::Selection::resolve(root, &request)
    }
    .map_err(|error| ApiError::invalid("model", format!("{error:#}")))?;
    controller
        .downloads
        .start(controller.id("download"), downloads::Target::text(Some(id), selection))?;
    // llama.cpp acknowledges acceptance without a provider-specific polling ID.
    // Native /api/downloads retains attempt IDs and terminal/progress snapshots.
    Ok(json_response(StatusCode::OK, json!({"success":true})))
}

async fn operation(request: Request<Incoming>) -> Result<Operation, ApiError> {
    let bytes = body(request).await?;
    let operation: Operation =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    if operation.model.trim().is_empty() {
        return Err(ApiError::invalid("model", "model must not be empty"));
    }
    if operation
        .instance_id
        .as_ref()
        .is_some_and(|id| !id.is_string() && id.as_u64().is_none())
    {
        return Err(ApiError::invalid(
            "instance_id",
            "instance_id must be a model name or nonnegative instance number",
        ));
    }
    Ok(operation)
}

pub(super) async fn load(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let operation = operation(request).await?;
    let record = controller
        .models
        .borrow()
        .get(&operation.model)
        .cloned()
        .ok_or_else(unknown)?;
    if controller
        .downloads
        .model_job(&record)
        .is_some_and(|job| job.phase().active())
    {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "download_busy",
            "wait for model acquisition to finish before loading",
        ));
    }
    if record.removal().is_some() {
        return Err(ApiError::invalid("model", "model removal is pending"));
    }
    let source = record.source;
    let request = configuration::LoadRequest {
        registered: true,
        model: source.model,
        served_model_name: Some(record.id.into()),
        images: record.images,
        chat_assets: source.chat_assets,
        cache_dir: source.cache_dir,
        offline: source.offline,
        adapter: source.adapter,
        adapter_revision: source.adapter_revision,
        generation: None,
        overrides: configuration::Overrides {
            revision: source.revision,
            subfolder: source.subfolder,
            ..Default::default()
        },
    };
    let instance = controller.load(&request, false).await?;
    Ok(json_response(
        StatusCode::OK,
        json!({"success":true,"model":operation.model,"instance_id":instance}),
    ))
}

pub(super) async fn unload(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let operation = operation(request).await?;
    let job = controller
        .downloads
        .model_job(controller.models.borrow().get(&operation.model).ok_or_else(unknown)?);
    if let Some(job) = job.filter(|job| job.phase().active()) {
        controller.downloads.cancel(&job.id)?;
        return Ok(json_response(
            StatusCode::OK,
            json!({"success":true,"model":operation.model}),
        ));
    }
    let selected = controller.selected();
    if let Some(service) = selected.service.filter(|s| s.model == operation.model) {
        if let Some(instance) = &operation.instance_id
            && instance.as_str() != Some(operation.model.as_str())
            && instance.as_u64() != Some(service.instance_id)
            && instance.as_str() != Some(service.instance_id.to_string().as_str())
        {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "model_instance_changed",
                "the requested model instance is no longer selected",
            ));
        }
        controller
            .unload()?
            .await
            .map_err(|_| ApiError::internal("model controller stopped during unload"))?;
    } else {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "model_not_loaded",
            "the requested model is not selected",
        ));
    }
    controller.changed.notify_waiters();
    Ok(json_response(
        StatusCode::OK,
        json!({"success":true,"model":operation.model}),
    ))
}

pub(super) async fn remove(
    request: Request<Incoming>,
    controller: Rc<Controller>,
) -> Result<Response<ResponseBody>, ApiError> {
    let permit = controller.admit_transport()?;
    let operation = Operation {
        model: removal_model(request.uri().query())?,
        instance_id: None,
    };
    if !body(request).await?.is_empty() {
        return Err(ApiError::invalid(
            "body",
            "DELETE /models accepts its model in the URL query and no request body",
        ));
    }
    if controller.models.borrow().get(&operation.model).is_none() {
        return Err(unknown());
    }
    let cache = controller
        .models
        .borrow()
        .owned_cache_path(&operation.model)
        .map_err(|error| ApiError::internal(format!("resolve owned cache: {error:#}")))?
        .ok_or_else(|| {
            ApiError::new(
                StatusCode::CONFLICT,
                "model_removal_unsupported",
                "model files are externally managed; only Clumsy-owned downloads can be removed",
            )
        })?;
    controller.can_change()?;
    if controller.acquiring() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "download_busy",
            "wait for active acquisitions and exports to finish or cancel them before removal",
        ));
    }
    if controller.cache_in_use(&operation.model, &cache).map_err(|error| {
        ApiError::new(
            StatusCode::CONFLICT,
            "model_removal_rejected",
            format!("cannot check live model references: {error:#}"),
        )
    })? {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "model_in_use",
            "unload models and clear media configurations referencing this cache before removal",
        ));
    }
    let plan = controller
        .models
        .borrow_mut()
        .begin_remove(&operation.model)
        .map_err(|error| ApiError::new(StatusCode::CONFLICT, "model_removal_rejected", format!("{error:#}")))?;
    let profiles::models::RemovePlan::Cache(removal) = plan else {
        controller.changed.notify_waiters();
        return Ok(json_response(
            StatusCode::OK,
            json!({"success":true,"model":operation.model}),
        ));
    };
    library::remove_files(
        controller,
        permit,
        operation.model.clone(),
        library::Files::Owned(removal),
        true,
    )
    .await?;
    Ok(json_response(
        StatusCode::OK,
        json!({"success":true,"model":operation.model}),
    ))
}

fn removal_model(query: Option<&str>) -> Result<String, ApiError> {
    let invalid = || ApiError::invalid("model", "supply exactly one URL-encoded model query parameter");
    let raw = query
        .filter(|q| q.len() <= "model=".len() + configuration::MAX_MODEL_ID_BYTES * 3)
        .ok_or_else(invalid)?;
    let [model] = query::fields(raw, ["model"], invalid, invalid)?;
    let model = model.and_then(query::decode).ok_or_else(invalid)?;
    configuration::validate_model_id(&model).map_err(|error| ApiError::invalid("model", error.to_string()))?;
    Ok(model)
}

fn frame(model: &str, event: &str, data: Value) -> Bytes {
    let value = json!({"model":model,"event":event,"data":data});
    Bytes::from(transport::sse_frame(Vec::new(), None, &value))
}

struct Snapshot {
    controller: Rc<Controller>,
    peer: LocalSocket,
    rows: BTreeMap<String, Value>,
    jobs: BTreeMap<Rc<str>, (JobPhase, Value)>,
    pending: VecDeque<Bytes>,
    heartbeat: Instant,
}
impl Snapshot {
    fn capture(&mut self, initial: bool) {
        let rows: BTreeMap<_, _> = entries(&self.controller)
            .into_iter()
            .map(|row| (row["id"].as_str().expect("model ID").to_owned(), row))
            .collect();
        let inventory_changed = rows.keys().ne(self.rows.keys());
        for id in self.rows.keys().filter(|id| !rows.contains_key(*id)) {
            self.pending.push_back(frame(id, "model_remove", json!({})));
        }
        for (id, row) in &rows {
            if initial || self.rows.get(id).is_none_or(|old| old["status"] != row["status"]) {
                self.pending.push_back(frame(
                    id,
                    if initial { "model_status" } else { "status_change" },
                    json!({"status":row["status"]["value"],"failed":row["status"]["failed"],
                        "error":row["status"]["error"]}),
                ));
            }
        }
        self.rows = rows;
        let mut jobs = BTreeMap::new();
        for job in self.controller.downloads.model_jobs() {
            let model = job.payload.model().expect("bound download");
            let id = job.id.as_ref();
            let old = self.jobs.get(id);
            let state = job.state.borrow();
            let mut progress = Value::Null;
            if state.phase.active() {
                let assets = job.payload.progress();
                progress = Value::Object(
                    assets
                        .assets
                        .iter()
                        .map(|asset| {
                            (
                                asset.name.clone(),
                                json!({"done":asset.completed_bytes,"total":asset.total_bytes}),
                            )
                        })
                        .collect(),
                );
                if initial || old.is_none_or(|(_, prior)| *prior != progress) {
                    self.pending.push_back(frame(
                        model,
                        "download_progress",
                        json!({"job_id":id,"progress":progress}),
                    ));
                }
            } else if !initial && old.is_none_or(|(phase, _)| *phase != state.phase) {
                let event = if state.phase == JobPhase::Succeeded {
                    "download_finished"
                } else {
                    "download_failed"
                };
                self.pending.push_back(frame(
                    model,
                    event,
                    json!({"job_id":id,
                    "stopped":state.phase == JobPhase::Cancelled,"error":state.error}),
                ));
            }
            jobs.insert(job.id.clone(), (state.phase, progress));
        }
        self.jobs = jobs;
        if initial || inventory_changed {
            self.pending.push_back(frame("*", "models_reload", json!({})));
        }
    }
}

pub(super) struct Events {
    stream: Pin<Box<dyn Stream<Item = Bytes>>>,
    _permit: Rc<Admission>,
    pub ended: bool,
}
impl Events {
    pub fn poll(&mut self, cx: &mut TaskContext<'_>) -> Poll<Option<Bytes>> {
        let result = self.stream.poll_next_unpin(cx);
        if matches!(result, Poll::Ready(None)) {
            self.ended = true;
        }
        result
    }
}

pub(super) fn events(controller: Rc<Controller>, peer: LocalSocket) -> Result<Response<ResponseBody>, ApiError> {
    let permit = controller.admit_transport()?;
    let mut state = Snapshot {
        controller,
        peer,
        rows: BTreeMap::new(),
        jobs: BTreeMap::new(),
        pending: VecDeque::new(),
        heartbeat: Instant::now(),
    };
    state.capture(true);
    let stream = futures_util::stream::unfold(state, |mut state| async move {
        loop {
            if let Some(bytes) = state.pending.pop_front() {
                return Some((bytes, state));
            }
            if state.controller.state() == ControllerState::Stopping {
                return None;
            }
            // Progress callbacks run outside the serving thread. Coalesce their
            // snapshots at 4 Hz; the body itself owns observation/backpressure.
            futures_util::select_biased! {
                _ = state.peer.peer_read().fuse() => return None,
                _ = clumsy_runtime::time::sleep(Duration::from_millis(250)).fuse() => {},
            }
            state.capture(false);
            if state.pending.is_empty() && state.heartbeat.elapsed() >= Duration::from_secs(15) {
                state.pending.push_back(Bytes::from_static(b": keep-alive\n\n"));
                state.heartbeat = Instant::now();
            }
        }
    });
    Ok(transport::stream_headers("text/event-stream", "no-cache")
        .body(ResponseBody::models(Events {
            stream: Box::pin(stream),
            _permit: permit,
            ended: false,
        }))
        .expect("fixed model event headers"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removal_query_is_explicit_unambiguous_and_utf8() {
        assert_eq!(
            removal_model(Some("model=owner%2Frepo%2Fq%2B4.gguf")).unwrap(),
            "owner/repo/q+4.gguf"
        );
        assert_eq!(removal_model(Some("model=local+model")).unwrap(), "local model");
        assert_eq!(removal_model(Some("model=%E6%A8%A1%E5%9E%8B")).unwrap(), "模型");
        for query in [
            None,
            Some(""),
            Some("model="),
            Some("model=%"),
            Some("model=%GG"),
            Some("model=%FF"),
            Some("model=%0A"),
            Some("model=%20"),
            Some("model=a&model=b"),
            Some("model=a&sidecar=mtp"),
            Some("id=a"),
        ] {
            assert!(removal_model(query).is_err(), "{query:?}");
        }
    }
}
