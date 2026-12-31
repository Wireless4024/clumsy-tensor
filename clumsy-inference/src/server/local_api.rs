//! Dashboard and named-session HTTP handlers.
use super::*;

/// Resolve preferences without source acquisition, numerical allocation or writes.
/// The same request and resolver feed CLI startup; model/device admission belongs
/// to loading, so an accepted preview does not promise that the model will load.
pub(super) async fn resolve_model(
    request: Request<Incoming>,
    service: &Controller,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    let _permit = service.admit_transport()?;
    let bytes = body(request).await?;
    let mut request: configuration::LoadRequest =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    library::resolve_load_request(service, &mut request).await?;
    let profile = service.resolve(&request)?;
    Ok(json_response(StatusCode::OK, profile.snapshot()))
}

/// Inspect local/cache-resident components, never download or retire a model.
pub(super) async fn preview_model(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let mut request: configuration::LoadRequest =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    library::resolve_load_request(controller, &mut request).await?;
    let mut profile = controller.resolve(&request)?;
    profile.selection.offline = true;
    let result = async {
        let progress = LoadProgress::default();
        let adapter = profile.selection.acquire_adapter(progress.clone()).await?;
        let adapter_info = profile.adapter_info(adapter.as_ref());
        let source = PretrainedSource::from_source(profile.selection.checkpoint(progress)).await?;
        let policy = text_policy(&profile, source.config(), adapter)?;
        let visual = source.config().capabilities().resident_placement
            && policy.weight_streaming.is_none()
            && profile.placement.fully_resident();
        let plan = source.model_load_plan(policy).await?;
        let result = plan.preview(profile.options.device.open()?).await?;
        let denial = result.memory_admission.as_ref().and_then(|r| r.require().err());
        let mut preview = json!(result);
        preview["memory_error"] = json!(denial.map(|error| error.to_string()));
        preview["profile"] = json!(profile.placement);
        preview["visual"] = json!(visual);
        preview["eligible_devices"] = if visual {
            controller
                .discovery
                .selectors()
                .iter()
                .map(|d| json!(d.to_string()))
                .collect()
        } else {
            json!([profile.options.device.to_string()])
        };
        preview["adapter"] = json!(adapter_info);
        Ok::<_, anyhow::Error>(preview)
    }
    .await
    .map_err(|error| ApiError::invalid("preview", format!("{error:#}")))?;
    Ok(json_response(StatusCode::OK, result))
}

pub(super) async fn load_model(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    controller.can_change()?;
    let _permit = controller.admit_transport()?;
    let bytes = body(request).await?;
    let mut request: configuration::LoadRequest =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    library::resolve_load_request(controller, &mut request).await?;
    controller.load(&request, false).await?;
    Ok(json_response(StatusCode::ACCEPTED, controller.status()))
}

/// Explicitly save future load intent; the admitted instance keeps its snapshot.
pub(super) async fn save_defaults(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let bytes = body(request).await?;
    let mut request: configuration::LoadRequest =
        serde_json::from_slice(&bytes).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    library::resolve_load_request(controller, &mut request).await?;
    let profile = controller.resolve(&request)?;
    if profile.directory().is_none() || request.generation.is_none() {
        return Err(ApiError::invalid(
            "profile",
            "saving requires profiles enabled and complete generation defaults",
        ));
    }
    let snapshot = profile
        .save_defaults()
        .map_err(|error| ApiError::internal(format!("save defaults: {error:#}")))?;
    Ok(json_response(StatusCode::OK, snapshot))
}

async fn empty_body(request: Request<Incoming>) -> Result<(), ApiError> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Empty {}
    let _: Empty =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    Ok(())
}

pub(super) async fn cancel_load(
    request: Request<Incoming>,
    controller: &Controller,
    id: &str,
) -> Result<Response<ResponseBody>, ApiError> {
    empty_body(request).await?;
    controller.cancel_load(id)?;
    Ok(json_response(StatusCode::ACCEPTED, controller.status()))
}

pub(super) async fn unload_model(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    controller.can_change()?;
    let _permit = controller.admit_transport()?;
    empty_body(request).await?;
    let status = controller
        .unload()?
        .await
        .map_err(|_| ApiError::internal("model controller stopped during unload"))?;
    Ok(json_response(StatusCode::OK, status))
}

pub(super) fn health(service: &Controller) -> Response<ResponseBody> {
    let selected = service.selected();
    let state = selected.state;
    let ready = state == ControllerState::Model(ModelState::Ready);
    json_response(
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        json!({"status":if ready { json!("ok") } else { json!(state) }, "state":state,
            "model":selected.model(),"instance_id":selected.instance_id(),"stage":selected.wire_stage()}),
    )
}
pub(super) fn list_sessions(service: &Controller) -> Response<ResponseBody> {
    json_response(StatusCode::OK, json!({"sessions":service.sessions.borrow().list()}))
}
pub(super) fn get_session(service: &Controller, id: &str) -> std::result::Result<Response<ResponseBody>, ApiError> {
    Ok(json_response(StatusCode::OK, session_value(service, id)?))
}
pub(super) fn cancel_session(service: &Controller, id: &str) -> std::result::Result<Response<ResponseBody>, ApiError> {
    service.cancel_session(id)?;
    Ok(json_response(StatusCode::OK, json!({"cancelled":true})))
}
pub(super) async fn delete_session(
    service: &Controller,
    id: &str,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    service.delete_session(id).await?;
    Ok(json_response(StatusCode::OK, json!({"deleted":true})))
}
pub(super) async fn create_session(
    request: Request<Incoming>,
    service: &Controller,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    let _permit = service.admit_transport()?;
    let bytes = body(request).await?;
    let settings: SessionSettings = if bytes.is_empty() {
        SessionSettings::default()
    } else {
        serde_json::from_slice(&bytes).map_err(|e| ApiError::invalid("body", e.to_string()))?
    };
    let id = service.create_session(settings)?;
    Ok(json_response(StatusCode::CREATED, session_value(service, &id)?))
}
fn session_value(service: &Controller, id: &str) -> Result<Value, ApiError> {
    let mut value = service.sessions.borrow().get(id)?.value();
    let artifacts = service.artifacts.borrow();
    value["artifacts"] = artifacts.list(Some(id)).into();
    value["artifacts_revision"] = artifacts.revision.into();
    Ok(value)
}
pub(super) async fn session_response(
    request: Request<Incoming>,
    service: &Rc<Service>,
    peer: LocalSocket,
    id: &str,
    compact: bool,
) -> std::result::Result<Response<ResponseBody>, ApiError> {
    let permit = service.admit()?;
    let bytes = body_limit(
        request,
        if compact {
            BODY_LIMIT
        } else {
            service.generation_body_limit()
        },
    )
    .await?;
    let turn: Turn = if bytes.is_empty() {
        Turn::default()
    } else {
        serde_json::from_slice(&bytes).map_err(|e| ApiError::invalid("body", e.to_string()))?
    };
    let streaming = turn.stream && !compact;
    let waiting = residency::CancelOnDrop::default();
    waiting
        .enter(Some(&peer), service.enter_session(id, &turn, &permit, &waiting.0))
        .await?;
    let output = service.start_session(id, turn, compact, permit.clone())?;
    transport::respond(output, streaming, peer, transport::View::Local).await
}
