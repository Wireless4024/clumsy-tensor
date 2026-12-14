//! Explicit provider management over the ordinary acquisition and lifecycle owners.
//! Inference admission never selects another registered model. Automatic FIFO
//! suspension keeps its logical instance; explicit unload retires that instance.
use super::*;
use futures_util::{
    Stream,
    StreamExt,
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
    let mut rows: BTreeMap<String, Value> = controller
        .models
        .borrow()
        .list()
        .iter()
        .filter(|record| record.library.is_none())
        .map(|record| {
            let removing = record.owned_cache.as_ref().is_some_and(|owned| owned.removing);
            let mut capabilities = record.capabilities.clone().unwrap_or_else(|| json!({}));
            if !capabilities.is_object() {
                capabilities = json!({});
            }
            capabilities["chat"] = true.into();
            let phase = record.acquisition.as_ref().map(|attempt| attempt.phase);
            use profiles::models::AcquisitionPhase;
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
            let download = record.acquisition.as_ref().map(|attempt| {
                json!({
                    "job_id":attempt.id,"state":attempt.phase,"resolved_revision":attempt.resolved_revision,
                    "error":attempt.error,"progress":null
                })
            });
            (
                record.id.clone(),
                json!({"id":record.id,"name":record.id,"object":"model","created":0,
            "owned_by":"clumsy","source":"preset","can_remove":record.owned_cache.is_some(),
            "can_load":!removing,"removal_pending":removing,
            "status":{"value":state,"failed":phase == Some(AcquisitionPhase::Failed),
                "error":record.acquisition.as_ref().and_then(|attempt| attempt.error.as_ref())},
            "capabilities":capabilities,"source_model":record.source.model,
            "source_adapter":record.source.adapter,"images":record.images,
            "last_prepared":record.prepared,"download":download,
            "availability":if record.prepared.is_some() { "prepared" } else { "unchecked" }}),
            )
        })
        .collect();
    for job in controller.downloads.model_jobs() {
        let Some(model) = job["model"].as_str() else {
            continue;
        };
        let Some(row) = rows.get_mut(model) else {
            continue;
        };
        if row["removal_pending"] == true {
            continue;
        }
        let state = match job["state"].as_str() {
            Some("running" | "cancelling") => "downloading",
            Some("cancelled" | "failed") => "incomplete",
            _ => "unloaded",
        };
        row["status"] = json!({"value":state});
        if job["state"] == "failed" {
            row["status"]["failed"] = true.into();
            row["status"]["error"] = job["error"].clone();
        }
        let resolved_revision = row["download"]["resolved_revision"].clone();
        row["download"] = json!({"job_id":job["id"],"state":job["state"],
            "error":job["error"],"progress":job["progress"],
            "resolved_revision":resolved_revision});
    }
    let selected = controller.status();
    if let Some(id) = selected["model"].as_str()
        && (rows.contains_key(id) || selected["state"] != "error")
    {
        let row = rows.entry(id.to_owned()).or_insert_with(|| {
            json!({"id":id,"name":id,
            "object":"model","created":0,"owned_by":"clumsy","source":"preset","can_remove":false})
        });
        // Released is still the selected logical model. Its next ordinary text
        // request restores the existing plan, rather than loading by catalogue ID.
        let state = match selected["state"].as_str() {
            Some("ready") => "loaded",
            Some("released") => "sleeping",
            Some("loading" | "reloading" | "releasing") => "loading",
            _ => "unloaded",
        };
        row["status"] = json!({"value":state,"phase":selected["state"]});
        row["instance_id"] = selected["instance_id"].clone();
        if selected["state"] == "error" {
            row["status"]["failed"] = true.into();
            row["status"]["error"] = selected["load"]["error"].clone();
        }
        let mut capabilities = selected["configuration"]["capabilities"].clone();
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
    let source = if let Some(saved) = saved {
        profiles::catalog::SourceRequest {
            model: saved.source.model,
            revision: request.revision.or(saved.source.revision),
            subfolder: request.subfolder.or(saved.source.subfolder),
            chat_assets: request.chat_assets.or(saved.source.chat_assets),
            cache_dir: request.cache_dir.or(saved.source.cache_dir),
            offline: request.offline || saved.source.offline,
            adapter: saved.source.adapter,
            adapter_revision: request.adapter_revision.or(saved.source.adapter_revision),
        }
    } else {
        request
    };
    let selection = profiles::catalog::Selection::resolve(controller.profiles_root.as_deref(), &source)
        .map_err(|error| ApiError::invalid("model", format!("{error:#}")))?;
    controller
        .downloads
        .start_as(controller.id("download"), id, selection)?;
    controller.changed.notify_waiters();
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
        .model_jobs()
        .iter()
        .any(|job| job["model"] == operation.model && matches!(job["state"].as_str(), Some("running" | "cancelling")))
    {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "download_busy",
            "wait for model acquisition to finish before loading",
        ));
    }
    let source = controller
        .models
        .borrow()
        .selection(&operation.model)
        .map_err(|error| ApiError::invalid("model", format!("{error:#}")))?;
    let request: configuration::LoadRequest = serde_json::from_value(json!({
        "model":source.model,"served_model_name":record.id,"images":record.images,
        "chat_assets":source.chat_assets,"cache_dir":source.cache_dir,"offline":source.offline,
        "adapter":source.adapter,"adapter_revision":source.adapter_revision,
        "overrides":{"revision":source.revision,"subfolder":source.subfolder}
    }))
    .map_err(|error| ApiError::internal(format!("registered load intent: {error}")))?;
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
    if controller.models.borrow().get(&operation.model).is_none() {
        return Err(unknown());
    }
    let mut paused = false;
    for job in controller.downloads.model_jobs() {
        if job["model"] == operation.model && matches!(job["state"].as_str(), Some("running" | "cancelling")) {
            controller.downloads.cancel(job["id"].as_str().expect("download ID"))?;
            paused = true;
        }
    }
    if paused {
        controller.changed.notify_waiters();
        return Ok(json_response(
            StatusCode::OK,
            json!({"success":true,"model":operation.model}),
        ));
    }
    let selected = controller.status();
    if selected["model"] == operation.model {
        if let Some(instance) = &operation.instance_id
            && instance != &Value::String(operation.model.clone())
            && instance != &selected["instance_id"]
            && selected["instance_id"]
                .as_u64()
                .is_none_or(|id| instance.as_str() != Some(id.to_string().as_str()))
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
    if controller.downloads.active() || controller.exports.active() {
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
    controller.removing.set(true);
    controller.changed.notify_waiters();
    let (reply, result) = oneshot::channel();
    // The accepted operation owns cleanup even when its HTTP observer goes away.
    // A restart or filesystem failure leaves the persisted tombstone retryable.
    clumsy_runtime::spawn(async move {
        let _permit = permit;
        let removed = clumsy_runtime::run_blocking(move || removal.remove_files())
            .await
            .map_err(anyhow::Error::from)
            .and_then(|result| result)
            .and_then(|()| controller.models.borrow_mut().finish_remove(&operation.model));
        controller.removing.set(false);
        controller.changed.notify_waiters();
        let response = removed
            .map(|()| json_response(StatusCode::OK, json!({"success":true,"model":operation.model})))
            .map_err(|error| ApiError::internal(format!("owned removal is pending; retry DELETE /models: {error:#}")));
        let _ = reply.send(response);
    });
    result
        .await
        .map_err(|_| ApiError::internal("server stopped during owned removal; retry after restart"))?
}

fn removal_model(query: Option<&str>) -> Result<String, ApiError> {
    let invalid = || ApiError::invalid("model", "supply exactly one URL-encoded model query parameter");
    let value = query
        .and_then(|query| query.strip_prefix("model="))
        .filter(|value| !value.contains('&') && value.len() <= configuration::MAX_MODEL_ID_BYTES * 3)
        .ok_or_else(invalid)?;
    let mut decoded = Vec::with_capacity(value.len());
    let mut bytes = value.bytes();
    while let Some(byte) = bytes.next() {
        decoded.push(match byte {
            b'+' => b' ',
            b'%' => {
                let high = bytes
                    .next()
                    .and_then(|byte| (byte as char).to_digit(16))
                    .ok_or_else(invalid)?;
                let low = bytes
                    .next()
                    .and_then(|byte| (byte as char).to_digit(16))
                    .ok_or_else(invalid)?;
                (high * 16 + low) as u8
            }
            byte => byte,
        });
    }
    let model = String::from_utf8(decoded).map_err(|_| invalid())?;
    configuration::validate_model_id(&model).map_err(|error| ApiError::invalid("model", error.to_string()))?;
    Ok(model)
}

fn frame(model: &str, event: &str, data: Value) -> Bytes {
    Bytes::from(format!(
        "data: {}\n\n",
        json!({"model":model,"event":event,"data":data})
    ))
}

struct Snapshot {
    controller: Rc<Controller>,
    peer: LocalSocket,
    rows: BTreeMap<String, Value>,
    jobs: BTreeMap<String, Value>,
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
            let Some(model) = job["model"].as_str() else {
                continue;
            };
            let id = job["id"].as_str().expect("download ID");
            let old = self.jobs.get(id);
            if matches!(job["state"].as_str(), Some("running" | "cancelling")) {
                if initial || old.is_none_or(|old| old["progress"] != job["progress"]) {
                    let mut progress = serde_json::Map::new();
                    for asset in job["progress"]["assets"].as_array().into_iter().flatten() {
                        if let Some(name) = asset["name"].as_str() {
                            progress.insert(
                                name.to_owned(),
                                json!({"done":asset["completed_bytes"],"total":asset["total_bytes"]}),
                            );
                        }
                    }
                    self.pending.push_back(frame(
                        model,
                        "download_progress",
                        json!({"job_id":id,"progress":progress}),
                    ));
                }
            } else if !initial && old.is_none_or(|old| old["state"] != job["state"]) {
                let event = if job["state"] == "succeeded" {
                    "download_finished"
                } else {
                    "download_failed"
                };
                self.pending.push_back(frame(
                    model,
                    event,
                    json!({"job_id":id,
                    "stopped":job["state"] == "cancelled","error":job["error"]}),
                ));
            }
            jobs.insert(id.to_owned(), job.clone());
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
            if state.controller.state() == "stopping" {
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
    Ok(Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("x-accel-buffering", "no")
        .header("connection", "close")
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
