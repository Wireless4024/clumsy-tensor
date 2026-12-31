//! Named local sources and explicit Hub acquisitions share the model registry.
//! Generic assets use the shared Hub cache and never imply text-loader support.
use super::*;
use attempts::Payload;
use profiles::catalog::{
    Selection,
    SourceRequest,
};
use profiles::models::{
    Availability,
    LibraryKind,
    LibrarySource,
    Preparation,
    Record,
    RemovalIntent,
};
pub(super) mod cache_cleanup;
pub(super) mod inspection;

#[cfg(feature = "hf-hub")]
#[derive(Clone, Serialize)]
pub(super) struct LibraryDownload {
    #[serde(flatten)]
    pub source: Selection,
    pub library: LibrarySource,
    #[serde(skip)]
    pub client: hf_hub::HFClient,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Add {
    alias: String,
    source: String,
    revision: Option<String>,
    subfolder: Option<String>,
    file: Option<String>,
    files: Option<Vec<String>>,
    entrypoint: Option<String>,
    #[serde(default = "download_by_default")]
    download: bool,
    kind: Option<LibraryKind>,
}

impl Add {
    fn inspection(&self) -> inspection::Request {
        inspection::Request {
            source: self.source.clone(),
            revision: self.revision.clone(),
            subfolder: self.subfolder.clone(),
            file: self.file.clone(),
        }
    }
}

fn download_by_default() -> bool {
    true
}

pub(super) async fn inspect(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let request: inspection::Request =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let source = inspection::Source::parse(&request)?;
    #[cfg(feature = "hf-hub")]
    return Ok(match controller.hub_search.inspect_library(&source).await {
        Ok(value) => json_response(StatusCode::OK, json!(value)),
        Err(error) => error.response(),
    });
    #[cfg(not(feature = "hf-hub"))]
    {
        let _ = source;
        Err(ApiError::invalid(
            "source",
            "Hub inspection requires the hf-hub feature",
        ))
    }
}

/// Canonicalize copied Hub locations without querying or downloading a model.
pub(super) async fn normalize(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let request: inspection::Request =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let source = inspection::Source::parse(&request)?;
    Ok(json_response(
        StatusCode::OK,
        json!({"source":source_completion::repository_source(&source.repository, source.from_url),
        "revision":source.revision(),"subfolder":source.subfolder,"file":source.file}),
    ))
}

pub(super) fn relative(value: &str) -> Result<(), ApiError> {
    if !profiles::models::valid_library_path(value) {
        return Err(ApiError::invalid(
            "path",
            "use a relative repository path without traversal or wildcards",
        ));
    }
    Ok(())
}

/// Split an explicitly Hub-shaped source. A trailing path belongs to that repo.
pub(super) fn hub_parts(value: &str) -> Result<(&str, &str), ApiError> {
    let (repository, suffix) = pretrained::split_repository(value)
        .ok_or_else(|| ApiError::invalid("source", "use a Hub source in owner/repository form"))?;
    if !suffix.is_empty() {
        relative(suffix.strip_suffix('/').unwrap_or(suffix))?;
    }
    Ok((repository, suffix))
}

fn path_of(record: &Record) -> Option<PathBuf> {
    if let Some(path) = record.local_path() {
        return Some(path.into());
    }
    let path = Path::new(&record.source.model);
    record
        .source
        .is_local()
        .then(|| descendant(path, record.source.subfolder.as_deref().unwrap_or_default()))
}

fn descendant(root: &Path, relative: &str) -> PathBuf {
    if relative.is_empty() {
        root.to_path_buf()
    } else {
        root.join(relative)
    }
}

/// A snapshot directory can contain only a few cached files. Readiness requires
/// every captured acquisition member, even after a restart or cache eviction.
pub(super) fn complete_path(record: &Record) -> Option<PathBuf> {
    if record.removal().is_some() {
        return None;
    }
    let path = path_of(record)?;
    if let Some(library) = &record.library
        && !record.source.is_local()
    {
        if library.files.is_empty() {
            return None;
        }
        let root = record.snapshot_path()?;
        for file in library.files.iter() {
            let metadata = std::fs::metadata(root.join(file.path.as_ref())).ok()?;
            if !metadata.is_file() || metadata.len() != file.bytes {
                return None;
            }
        }
    }
    (path.is_file() || path.is_dir()).then_some(path)
}

#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Scope {
    Local,
    File,
    Directory,
    Repository,
}
fn scope(record: &Record) -> Scope {
    if record.source.is_local() {
        Scope::Local
    } else if record.library.as_ref().is_some_and(|source| source.file.is_some()) {
        Scope::File
    } else if record
        .source
        .subfolder
        .as_ref()
        .is_some_and(|folder| !folder.is_empty())
    {
        Scope::Directory
    } else {
        Scope::Repository
    }
}

fn deletion_policy(record: &Record, shared: bool) -> (bool, &'static str) {
    if shared {
        (
            false,
            "Other aliases still use these managed files. Remove this alias to keep them available.",
        )
    } else if record.owned_cache.is_some() {
        (
            true,
            "Only this alias's managed files are eligible. Live model and operation references are checked again before removal.",
        )
    } else if record.source.is_local() {
        (
            false,
            "These files were registered from a server path. Removing the alias keeps the original files.",
        )
    } else {
        (
            record.library.as_ref().is_some_and(|library| !library.files.is_empty()),
            "Review the selected cached files. Other aliases and cached snapshots keep their shared files.",
        )
    }
}

pub(super) async fn entries(controller: &Controller) -> Result<Vec<Value>, ApiError> {
    let records: Vec<_> = controller
        .models
        .borrow()
        .list()
        .iter()
        .filter(|record| record.library.is_some())
        .map(|record| {
            let download = controller
                .downloads
                .matching(record)
                .map(|job| (job.phase().active(), job.snapshot(false)));
            let conversion = controller
                .exports
                .matching(record)
                .map(|job| (job.phase().active(), job.snapshot(false)));
            (record.clone(), download, conversion)
        })
        .collect();
    let owned_counts: HashMap<Box<str>, usize> = controller
        .models
        .borrow()
        .list()
        .iter()
        .filter_map(|record| record.owned_cache.as_ref().map(|owned| owned.key.clone()))
        .fold(HashMap::new(), |mut counts, key| {
            *counts.entry(key).or_default() += 1;
            counts
        });
    clumsy_runtime::run_blocking(move || {
        records
            .into_iter()
            .map(|(record, job, conversion)| {
                let local_path = complete_path(&record);
                let exporting = conversion.as_ref().is_some_and(|(active,_)| *active);
                let downloading = job.as_ref().is_some_and(|(active,_)| *active);
                let job = job.map(|(_,wire)|wire);
                let conversion = conversion.map(|(_,wire)|wire);
                let exported = record.exported();
                let scope = scope(&record);
                let availability = if exporting {
                    "converting"
                } else if downloading {
                    "downloading"
                } else if local_path.is_some() {
                    if scope == Scope::Local {
                        "local"
                    } else {
                        "downloaded"
                    }
                } else if record.acquisition.is_some() {
                    "incomplete"
                } else {
                    "registered"
                };
                let description = if exported { "Native safetensors bundle created by Library export" } else { match scope {
                    Scope::File => "Selected file in the shared Hugging Face cache",
                    Scope::Directory => "Explicit selected files in the shared Hugging Face cache",
                    Scope::Local => "Existing files on this server",
                    _ => "Explicit selected files in the shared Hugging Face cache",
                }};
                let shared = record.owned_cache.as_ref().is_some_and(|owned| owned_counts.get(&owned.key).copied().unwrap_or_default() > 1);
                let (can_delete_files, removal_reason) = deletion_policy(&record, shared);
                let asset_type = if local_path.as_ref().is_some_and(|path| path.is_file()) || record.library.as_ref().is_some_and(|value| value.file.is_some()) { "asset" } else { "assets" };
                json!({"id":record.id,"source":record.source.model,
            "revision":record.source.revision,"subfolder":record.source.subfolder,
            "file":record.library.as_ref().and_then(|source| source.file.as_ref()),
            "files":record.library.as_ref().map(|source| source.files.iter().map(|file| &file.path).collect::<Vec<_>>()),
            "entrypoint":record.library.as_ref().map(|source| &source.entrypoint),
            "requested_revision":record.library.as_ref().map(|source| &source.requested_revision),
            "kind":record.library.as_ref().map(|source| source.kind).unwrap_or_default(),
            "scope":scope,"local_path":local_path,"availability":availability,
            "download":job.or_else(|| record.acquisition.as_ref().map(|attempt| json!({
                "id":attempt.id,"state":attempt.phase,"error":attempt.error,"progress":null}))),
            "conversion":conversion,"exported":exported,"asset_type":asset_type,
            "description":description,"storage":if record.owned_cache.is_some() { "clumsy_owned" }
                else if scope == Scope::Local { "local" } else { "shared_hf_cache" },
            "can_delete_files":can_delete_files,"removal_reason":removal_reason})
            })
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|error| ApiError::internal(format!("read source availability: {error}")))
}

pub(super) async fn list(controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    // Only a Library view asks for donor hints. Don't open checkpoint headers
    // on path completion, download progress or individual alias lookup.
    let mut items = entries(controller).await?;
    for item in &mut items {
        if item["kind"] != "adapter"
            && let Some(path) = item["local_path"].as_str().map(Path::new)
            && (path.is_dir()
                || path
                    .extension()
                    .is_some_and(|ext| ext == "safetensors" || ext == "json"))
            && let Ok(Some(candidate)) = clumsy_transformer::DraftCandidate::inspect(path).await
        {
            item["drafter"] = json!(candidate);
        }
    }
    let retained = controller
        .models
        .borrow()
        .retained()
        .iter()
        .map(|record| {
            json!({
        "key":record.owned_cache.as_ref().map(|owned| &owned.key), "alias":record.id,
        "source":record.source.model,"local_path":path_of(record)})
        })
        .collect::<Vec<_>>();
    Ok(json_response(
        StatusCode::OK,
        json!({"items":items,"retained":retained}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Remove {
    alias: String,
    #[serde(default)]
    remove_files: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AliasRequest {
    alias: String,
}

async fn cache_plan(controller: &Controller, record: Record) -> Result<cache_cleanup::Plan, ApiError> {
    if let Some(RemovalIntent::Shared(pending)) = record.removal() {
        return Ok(pending.clone());
    }
    let records = controller.models.borrow().list().to_vec();
    clumsy_runtime::run_blocking(move || cache_cleanup::Plan::new(&record, &records))
        .await
        .map_err(|error| ApiError::internal(error.to_string()))?
        .map_err(|error| {
            ApiError::new(
                StatusCode::CONFLICT,
                "library_cache_removal_rejected",
                format!("{error:#}"),
            )
        })
}

pub(super) async fn removal_plan(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    let request: AliasRequest =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let record = controller
        .models
        .borrow()
        .get(&request.alias)
        .filter(|record| record.library.is_some())
        .cloned()
        .ok_or_else(|| ApiError::invalid("alias", "unknown library alias"))?;
    let mut summary = if record.shared_cache() {
        let plan = cache_plan(controller, record.clone()).await?;
        if matches!(record.removal(), Some(RemovalIntent::Shared(_))) {
            let records = controller.models.borrow().list().to_vec();
            clumsy_runtime::run_blocking(move || plan.refreshed_summary(&records))
                .await
                .map_err(|error| ApiError::internal(error.to_string()))?
                .map_err(|error| {
                    ApiError::new(
                        StatusCode::CONFLICT,
                        "library_cache_removal_rejected",
                        format!("{error:#}"),
                    )
                })?
        } else {
            plan.summary()
        }
    } else {
        let shared = record.owned_cache.as_ref().is_some_and(|cache| {
            controller.models.borrow().list().iter().any(|other| {
                other.id != record.id && other.owned_cache.as_ref().is_some_and(|other| other.key == cache.key)
            })
        });
        let (allowed, reason) = deletion_policy(&record, shared);
        let local_path = path_of(&record);
        let bytes = if let Some(path) = local_path.clone() {
            clumsy_runtime::run_blocking(move || {
                std::fs::metadata(path)
                    .ok()
                    .filter(|metadata| metadata.is_file())
                    .map_or(0, |metadata| metadata.len())
            })
            .await
            .map_err(|error| ApiError::internal(error.to_string()))?
        } else {
            0
        };
        json!({"can_delete_files":allowed,"removal_reason":reason,
            "files":[{"path":local_path,"bytes":bytes,"action":if allowed {"remove"} else {"keep"},"reason":reason}],
            "reclaimable_bytes":if allowed {bytes} else {0},"shared_files":if allowed {0} else {1}})
    };
    if controller.removing.get() || controller.acquiring() {
        summary["can_delete_files"] = false.into();
        summary["removal_reason"] =
            "Wait for active downloads, exports or removal to finish before deleting files.".into();
    }
    Ok(json_response(StatusCode::OK, summary))
}

pub(super) async fn remove(
    request: Request<Incoming>,
    controller: Rc<Controller>,
) -> Result<Response<ResponseBody>, ApiError> {
    let permit = controller.admit_transport()?;
    let request: Remove =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let record = controller
        .models
        .borrow()
        .get(&request.alias)
        .filter(|record| record.library.is_some())
        .cloned()
        .ok_or_else(|| ApiError::invalid("alias", "unknown library alias"))?;
    if controller.removing.get() || controller.acquiring() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "library_busy",
            "wait for active downloads, exports or removal to finish",
        ));
    }
    if !request.remove_files {
        let retained_path = path_of(&record);
        controller
            .models
            .borrow_mut()
            .forget_library(&request.alias)
            .map_err(|error| ApiError::new(StatusCode::CONFLICT, "library_removal_rejected", format!("{error:#}")))?;
        controller.changed.notify_waiters();
        return Ok(json_response(
            StatusCode::OK,
            json!({"success":true,"alias":request.alias,
            "files_removed":false,"retained_path":retained_path}),
        ));
    }
    let work = if record.shared_cache() {
        prepare_cached(&controller, record).await?
    } else {
        controller.can_change()?;
        let cache = controller
            .models
            .borrow()
            .owned_cache_path(&request.alias)
            .map_err(|error| ApiError::internal(format!("resolve managed storage: {error:#}")))?
            .ok_or_else(|| {
                ApiError::new(
                    StatusCode::CONFLICT,
                    "library_files_external",
                    "registered server files support alias-only removal",
                )
            })?;
        if controller.cache_in_use(&request.alias, &cache).map_err(|error| {
            ApiError::new(
                StatusCode::CONFLICT,
                "library_removal_rejected",
                format!("check active references: {error:#}"),
            )
        })? {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "library_files_in_use",
                "unload models and clear media configurations using these files before removing them",
            ));
        }
        let plan = controller
            .models
            .borrow_mut()
            .begin_remove(&request.alias)
            .map_err(|error| ApiError::new(StatusCode::CONFLICT, "library_removal_rejected", format!("{error:#}")))?;
        let profiles::models::RemovePlan::Cache(removal) = plan else {
            controller.changed.notify_waiters();
            return Ok(json_response(
                StatusCode::OK,
                json!({"success":true,"alias":request.alias,"files_removed":false}),
            ));
        };
        Files::Owned(removal)
    };
    let outcome = remove_files(controller, permit, request.alias.clone(), work, false).await?;
    let response = match outcome {
        None => json!({"success":true,"alias":request.alias,"files_removed":true}),
        Some(outcome) => json!({"success":true,"alias":request.alias,"files_removed":outcome.removed_files > 0,
            "removed_files":outcome.removed_files,"reclaimed_bytes":outcome.reclaimed_bytes,"shared_files":outcome.shared_files}),
    };
    Ok(json_response(StatusCode::OK, response))
}

async fn prepare_cached(controller: &Controller, record: Record) -> Result<Files, ApiError> {
    let plan = cache_plan(controller, record.clone()).await?;
    controller.can_change()?;
    if controller.models.borrow().get(&record.id) != Some(&record) {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "library_alias_changed",
            "this alias changed while checking its files; review removal again",
        ));
    }
    if controller.acquiring() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "library_busy",
            "wait for active downloads and exports to finish",
        ));
    }
    for path in plan.affected_paths() {
        if controller.storage_in_use(&path).map_err(|error| {
            ApiError::new(
                StatusCode::CONFLICT,
                "library_cache_removal_rejected",
                format!("check active cached-file references: {error:#}"),
            )
        })? {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "library_files_in_use",
                "unload models and clear media configurations using these cached files before removing them",
            ));
        }
    }
    controller
        .models
        .borrow_mut()
        .begin_cache_remove(record, &plan)
        .map_err(|error| ApiError::internal(format!("record cache removal intent: {error:#}")))?;
    let records = controller.models.borrow().list().to_vec();
    Ok(Files::Shared(plan, records))
}

pub(super) enum Files {
    Owned(profiles::models::Removal),
    Shared(cache_cleanup::Plan, Vec<Record>),
}

/// The operation outlives its HTTP observer. Keep the persisted intent until
/// unlinking and the matching registry transaction have both succeeded.
pub(super) async fn remove_files(
    controller: Rc<Controller>,
    permit: Rc<Admission>,
    id: String,
    files: Files,
    provider: bool,
) -> Result<Option<cache_cleanup::Outcome>, ApiError> {
    let (failure, stopped) = match &files {
        Files::Shared(..) => (
            "cache removal remains pending; retry removal",
            "server stopped during cache removal; retry after restart",
        ),
        Files::Owned(_) if provider => (
            "owned removal is pending; retry DELETE /models",
            "server stopped during owned removal; retry after restart",
        ),
        Files::Owned(_) => (
            "file removal remains pending; retry removal",
            "server stopped during removal; retry after restart",
        ),
    };
    controller.removing.set(true);
    controller.changed.notify_waiters();
    let (reply, result) = oneshot::channel();
    clumsy_runtime::spawn(async move {
        let _permit = permit;
        let removed = clumsy_runtime::run_blocking(move || match files {
            Files::Owned(removal) => removal.remove_files().map(|()| None),
            Files::Shared(plan, records) => plan.execute(&records).map(Some),
        })
        .await
        .map_err(anyhow::Error::from)
        .and_then(|result| result)
        .and_then(|outcome| {
            controller.models.borrow_mut().finish_remove(&id)?;
            Ok(outcome)
        });
        controller.removing.set(false);
        controller.changed.notify_waiters();
        let _ = reply.send(removed.map_err(|error| ApiError::internal(format!("{failure}: {error:#}"))));
    })
    .detach();
    result.await.map_err(|_| ApiError::internal(stopped))?
}

pub(super) async fn restore(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Restore {
        key: String,
        alias: String,
    }
    let _permit = controller.admit_transport()?;
    let request: Restore =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    if controller.removing.get() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "library_busy",
            "wait for file removal to finish",
        ));
    }
    controller
        .models
        .borrow_mut()
        .restore_library(&request.key, &request.alias)
        .map_err(|error| ApiError::invalid("alias", format!("{error:#}")))?;
    controller.changed.notify_waiters();
    Ok(json_response(
        StatusCode::OK,
        json!({"success":true,"alias":request.alias}),
    ))
}

async fn response(
    controller: &Controller,
    alias: &str,
    job: Option<Value>,
) -> Result<Response<ResponseBody>, ApiError> {
    let entry = entries(controller)
        .await?
        .into_iter()
        .find(|entry| entry["id"] == alias)
        .ok_or_else(|| ApiError::internal("registered source disappeared"))?;
    Ok(json_response(
        if job.is_some() {
            StatusCode::ACCEPTED
        } else {
            StatusCode::OK
        },
        json!({"entry":entry,"job":job}),
    ))
}

fn conflict() -> ApiError {
    ApiError::new(
        StatusCode::CONFLICT,
        "library_alias_exists",
        "this alias already captures another source or file selection; choose another alias",
    )
}

async fn matches_request(request: &Add, record: &Record) -> Result<bool, ApiError> {
    let Some(library) = &record.library else {
        return Ok(false);
    };
    let input = request.inspection();
    let (revision, subfolder) = if record.source.is_local() {
        if inspection::Source::url(&input)?.is_some() {
            return Ok(false);
        }
        let source = input.source.trim().to_owned();
        let absolute = clumsy_runtime::run_blocking(move || std::path::absolute(source))
            .await
            .map_err(|error| ApiError::internal(error.to_string()))?
            .map_err(|error| ApiError::invalid("source", error.to_string()))?;
        if absolute != Path::new(&record.source.model) {
            return Ok(false);
        }
        (input.revision, input.subfolder)
    } else {
        let parsed = inspection::Source::parse(&input)?;
        if parsed.repository != record.source.model {
            return Ok(false);
        }
        if parsed
            .file
            .as_ref()
            .is_some_and(|file| library.file.as_deref() != Some(file.as_str()))
        {
            return Ok(false);
        }
        (parsed.revision, parsed.subfolder)
    };
    if revision.as_ref().is_some_and(|revision| {
        record.source.revision.as_ref() != Some(revision) && library.requested_revision.as_ref() != revision
    }) || request.kind.is_some_and(|kind| library.kind != kind)
        || request
            .entrypoint
            .as_ref()
            .is_some_and(|entrypoint| library.entrypoint.as_ref() != entrypoint)
        || subfolder
            .as_ref()
            .is_some_and(|folder| record.source.subfolder.as_ref() != Some(folder))
    {
        return Ok(false);
    }
    if let Some(files) = &request.files {
        let mut files: Vec<_> = files.iter().map(String::as_str).collect();
        files.sort_unstable();
        if files
            .into_iter()
            .ne(library.files.iter().map(|file| file.path.as_ref()))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

async fn local_source(source: &str, subfolder: &str) -> Result<Option<PathBuf>, ApiError> {
    if !subfolder.is_empty() {
        relative(subfolder)?;
    }
    let source = source.to_owned();
    let folder = subfolder.to_owned();
    clumsy_runtime::run_blocking(move || {
        let path = Path::new(&source);
        if !(path.is_file() || path.is_dir()) {
            return Ok(None);
        }
        if !folder.is_empty() && !path.is_dir() {
            return Err(ApiError::invalid("subfolder", "a local file cannot have a subfolder"));
        }
        let selected = descendant(path, &folder);
        if !(selected.is_file() || selected.is_dir()) {
            return Err(ApiError::invalid("subfolder", "this server subfolder does not exist"));
        }
        std::path::absolute(path)
            .map(Some)
            .map_err(|error| ApiError::invalid("source", error.to_string()))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
}

pub(super) async fn add(
    request: Request<Incoming>,
    controller: &Controller,
) -> Result<Response<ResponseBody>, ApiError> {
    let _permit = controller.admit_transport()?;
    if controller.removing.get() {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "library_busy",
            "wait for file removal to finish",
        ));
    }
    let request: Add =
        serde_json::from_slice(&body(request).await?).map_err(|error| ApiError::invalid("body", error.to_string()))?;
    let alias = request.alias.trim().to_owned();
    configuration::validate_model_id(&alias).map_err(|error| ApiError::invalid("alias", error.to_string()))?;
    if alias.starts_with('@') {
        return Err(ApiError::invalid("alias", "alias names must not start with @"));
    }
    if request.source.trim().is_empty()
        || request.source.len() > pretrained::MAX_SOURCE_BYTES
        || request.source.chars().any(char::is_control)
    {
        return Err(ApiError::invalid("source", "enter a source path or Hub repository"));
    }
    let previous = controller.models.borrow().get(&alias).cloned();
    if let Some(record) = &previous {
        if matches!(record.removal(), Some(RemovalIntent::Shared(_))) {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "library_removal_pending",
                "cache removal is pending; retry removal before downloading this alias",
            ));
        }
        if record.exported() {
            return Err(ApiError::invalid(
                "alias",
                "this alias is an export output; use a new output alias to run another export",
            ));
        }
        if !matches_request(&request, record).await? {
            return Err(conflict());
        }
        let active = controller
            .downloads
            .active()
            .filter(|job| job.payload.model() == Some(&alias))
            .map(|job| job.snapshot(false));
        if let Some(job) = active {
            return response(controller, &alias, Some(job)).await;
        }
        let current = record.clone();
        let exporting = controller
            .exports
            .matching(&current)
            .is_some_and(|job| job.phase().active());
        let available = !exporting
            && current.library.is_some()
            && clumsy_runtime::run_blocking(move || complete_path(&current).is_some())
                .await
                .map_err(|e| ApiError::internal(e.to_string()))?;
        if available {
            return response(controller, &alias, None).await;
        }
    }
    let (selection, library) = if let Some(record) = previous {
        let library = record
            .library
            .ok_or_else(|| ApiError::invalid("alias", "use the existing text model's download controls"))?;
        let selection = Selection::captured(controller.profiles_root.as_deref(), &record.source)
            .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
        (selection, library)
    } else {
        let folder = request.subfolder.as_deref().unwrap_or_default();
        let input = request.inspection();
        let url = inspection::Source::url(&input)?;
        if url.is_none()
            && let Some(local) = local_source(request.source.trim(), folder).await?
        {
            if request.file.is_some() || request.files.is_some() || request.entrypoint.is_some() {
                return Err(ApiError::invalid(
                    "files",
                    "repository file selections do not apply to a server path",
                ));
            }
            let selected_path = descendant(&local, folder);
            if matches!(request.kind, Some(LibraryKind::File)) && !selected_path.is_file() {
                return Err(ApiError::invalid("kind", "an Asset alias must select a file"));
            }
            if matches!(request.kind, Some(LibraryKind::Directory)) && !selected_path.is_dir() {
                return Err(ApiError::invalid(
                    "kind",
                    "an Asset collection alias must select a directory",
                ));
            }
            let model = local
                .into_os_string()
                .into_string()
                .map_err(|_| ApiError::invalid("source", "source path is not UTF-8"))?;
            let revision = request.revision.clone().unwrap_or_else(|| "main".into());
            let selection = Selection::resolve(
                controller.profiles_root.as_deref(),
                &SourceRequest {
                    model,
                    revision: Some(revision.clone()),
                    subfolder: Some(folder.into()),
                    chat_assets: None,
                    cache_dir: None,
                    offline: false,
                    adapter: None,
                    adapter_revision: None,
                },
            )
            .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
            (
                selection,
                LibrarySource {
                    kind: request.kind.unwrap_or_default(),
                    file: None,
                    files: Box::default(),
                    entrypoint: Box::default(),
                    requested_revision: revision.into(),
                },
            )
        } else {
            #[cfg(feature = "hf-hub")]
            {
                let source = match url {
                    Some(source) => source,
                    None => inspection::Source::bare(&input)?,
                };
                let inspected = match controller.hub_search.inspect_library(&source).await {
                    Ok(inspected) => inspected,
                    Err(error) => return Ok(error.response()),
                };
                let library =
                    inspected.selection(request.files.as_deref(), request.entrypoint.as_deref(), request.kind)?;
                let selection = Selection::captured(
                    controller.profiles_root.as_deref(),
                    &SourceRequest {
                        model: source.repository,
                        revision: Some(inspected.revision.clone()),
                        subfolder: Some(source.subfolder.unwrap_or_default()),
                        chat_assets: None,
                        cache_dir: Some(controller.hub_search.download_client()?.cache_dir().to_path_buf()),
                        offline: false,
                        adapter: None,
                        adapter_revision: None,
                    },
                )
                .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
                (selection, library)
            }
            #[cfg(not(feature = "hf-hub"))]
            return Err(ApiError::invalid(
                "source",
                "Hub acquisition requires the hf-hub feature",
            ));
        }
    };
    let model = selection.model.identifier();
    if selection.is_local() && local_source(&model, selection.subfolder()).await?.is_none() {
        return Err(ApiError::invalid("source", "this server source no longer exists"));
    }
    let prepared = selection.is_local().then(|| Preparation {
        local_path: Some(descendant(Path::new(model.as_ref()), selection.subfolder())),
        availability: Some(Availability::Local),
        ..Default::default()
    });
    #[cfg(feature = "hf-hub")]
    let prepared = {
        let mut prepared = prepared;
        if !selection.is_local()
            && let Ok(cached) = controller
                .hub_search
                .cached_files(
                    &model,
                    selection.revision(),
                    library.files.iter().map(|file| file.path.to_string()).collect(),
                )
                .await
            && let Some(paths) = cached.into_iter().collect::<Option<Vec<_>>>()
        {
            let paths = library.files.iter().map(|file| file.path.clone()).zip(paths).collect();
            let library = library.clone();
            let revision = selection.revision().to_owned();
            prepared = clumsy_runtime::run_blocking(move || prepared_files(library, revision, paths).ok())
                .await
                .map_err(|error| ApiError::internal(error.to_string()))?;
        }
        prepared
    };
    if prepared.is_some() || !request.download {
        if controller.removing.get() {
            return Err(ApiError::new(
                StatusCode::CONFLICT,
                "library_busy",
                "wait for file removal to finish",
            ));
        }
        controller
            .models
            .borrow_mut()
            .begin_library(&alias, selection, &controller.id("registration"), library, false)
            .map_err(|error| ApiError::invalid("source", format!("{error:#}")))?;
        if let Some(prepared) = prepared {
            let mut record = controller.models.borrow().get(&alias).unwrap().clone();
            record.prepared = Some(prepared);
            controller
                .models
                .borrow_mut()
                .upsert(record)
                .map_err(|error| ApiError::internal(format!("register available source: {error:#}")))?;
        }
        return response(controller, &alias, None).await;
    }
    #[cfg(feature = "hf-hub")]
    {
        let acquisition = LibraryDownload {
            source: selection,
            library,
            client: controller.hub_search.download_client()?,
        };
        let job = controller.downloads.start(
            controller.id("download"),
            downloads::Target::Library {
                alias: alias.clone(),
                download: Box::new(acquisition),
            },
        )?;
        response(controller, &alias, Some(job)).await
    }
    #[cfg(not(feature = "hf-hub"))]
    Err(ApiError::invalid(
        "source",
        "Hub acquisition requires the hf-hub feature",
    ))
}

fn reference_record<'a>(controller: &Controller, reference: &'a str) -> Result<(Record, &'a str), ApiError> {
    let records = controller.models.borrow();
    records
        .get(reference)
        .filter(|record| record.library.is_some())
        .or_else(|| {
            records
                .list()
                .iter()
                .filter(|record| {
                    record.library.is_some()
                        && reference
                            .strip_prefix(record.id.as_ref())
                            .is_some_and(|tail| tail.starts_with('/'))
                })
                .max_by_key(|record| record.id.len())
        })
        .map(|record| (record.clone(), &reference[record.id.len()..]))
        .ok_or_else(|| ApiError::invalid("source", "unknown library alias"))
}

/// A Hub collection exposes its captured members, even when its shared snapshot
/// also contains files acquired by a different alias. Directory prefixes remain
/// navigable so completion can reach a selected child.
pub(super) fn reference_selected(controller: &Controller, value: &str) -> bool {
    let Some(reference) = value.strip_prefix('@') else {
        return true;
    };
    let Ok((record, tail)) = reference_record(controller, reference) else {
        return false;
    };
    let Some(library) = &record.library else {
        return false;
    };
    let tail = tail.trim_end_matches('/');
    if tail.is_empty() || record.source.is_local() {
        return true;
    }
    let suffix = tail.strip_prefix('/').unwrap_or_default();
    if relative(suffix).is_err() || library.file.is_some() {
        return false;
    }
    let path = if library.entrypoint.is_empty() {
        suffix.to_owned()
    } else {
        format!("{}/{suffix}", library.entrypoint)
    };
    library
        .files
        .iter()
        .any(|file| file.path.as_ref() == path || file.path.starts_with(&format!("{path}/")))
}

/// Complete a captured Hub collection from its manifest, not from unrelated
/// entries in the shared cache. The manifest bound also bounds this enumeration.
pub(super) async fn collection_hints(
    controller: &Controller,
    typed: &str,
    limit: usize,
) -> Result<Option<(Vec<Value>, bool)>, ApiError> {
    let Some(reference) = typed.strip_prefix('@') else {
        return Ok(None);
    };
    let Ok((record, tail)) = reference_record(controller, reference) else {
        return Ok(None);
    };
    let Some(library) = &record.library else {
        return Ok(None);
    };
    if record.source.is_local() || library.file.is_some() {
        return Ok(None);
    }
    let tail = tail.to_owned();
    clumsy_runtime::run_blocking(move || {
        let Some(root) = complete_path(&record) else {
            return Ok(Some((Vec::new(), false)));
        };
        let library = record.library.as_ref().unwrap();
        let suffix = tail.strip_prefix('/').unwrap_or_default().trim_end_matches('/');
        if !suffix.is_empty() {
            relative(suffix)?;
        }
        let root_prefix = (!library.entrypoint.is_empty()).then(|| format!("{}/", library.entrypoint));
        let files = library
            .files
            .iter()
            .filter_map(|file| {
                let relative = if let Some(prefix) = &root_prefix {
                    file.path.strip_prefix(prefix)?
                } else {
                    &file.path
                };
                Some((relative, file.bytes))
            })
            .collect::<Vec<_>>();
        let directory = tail.is_empty()
            || tail.ends_with('/')
            || files.iter().any(|(path, _)| path.starts_with(&format!("{suffix}/")));
        let (parent, prefix) = if directory {
            (suffix, "")
        } else {
            suffix.rsplit_once('/').unwrap_or(("", suffix))
        };
        let parent_prefix = if parent.is_empty() {
            String::new()
        } else {
            format!("{parent}/")
        };
        let matches = source_completion::child_prefix(prefix);
        let mut children = std::collections::BTreeMap::new();
        for (path, bytes) in files {
            let Some(child) = path.strip_prefix(&parent_prefix) else {
                continue;
            };
            let (name, is_directory) = child.split_once('/').map_or((child, false), |(name, _)| (name, true));
            if !matches(name) {
                continue;
            }
            let relative = format!("{parent_prefix}{name}{}", if is_directory { "/" } else { "" });
            let value = format!("@{}/{relative}", record.id);
            children.entry((!is_directory, name.to_owned())).or_insert_with(|| {
                json!({
                "value":value,"label":name,"local_path":root.join(relative.trim_end_matches('/')),
                "kind":if is_directory {"directory"} else {"file"},"cached":true,
                "bytes":(!is_directory).then_some(bytes),"description":"Selected asset in this collection"})
            });
        }
        let truncated = children.len() > limit;
        Ok(Some((children.into_values().take(limit).collect(), truncated)))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
}

/// Expand only the explicit @ namespace. Raw paths and repository IDs retain their meaning.
pub(super) async fn expand_reference(controller: &Controller, value: &str) -> Result<Option<PathBuf>, ApiError> {
    let Some(reference) = value.strip_prefix('@') else {
        return Ok(None);
    };
    let (record, tail) = reference_record(controller, reference)?;
    let directory_navigation = tail.ends_with('/');
    let suffix = tail.strip_prefix('/').unwrap_or_default();
    // Completion marks directories with one terminal slash. Remove that marker
    // before validating the relative path, without accepting empty interiors.
    let suffix = if suffix.is_empty() {
        suffix
    } else {
        let suffix = suffix.strip_suffix('/').unwrap_or(suffix);
        relative(suffix)?;
        suffix
    };
    let suffix = suffix.to_owned();
    clumsy_runtime::run_blocking(move || {
        let root = complete_path(&record).ok_or_else(|| {
            ApiError::invalid(
                "source",
                "library files are missing or incomplete; download this source before selecting it",
            )
        })?;
        if !suffix.is_empty() && !root.is_dir() {
            return Err(ApiError::invalid("source", "a file alias has no child paths"));
        }
        let path = descendant(&root, &suffix);
        if directory_navigation && !path.is_dir() {
            return Err(ApiError::invalid(
                "source",
                "a trailing slash must name an existing library directory",
            ));
        }
        Ok(Some(path))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
}

pub(super) async fn resolve_reference(controller: &Controller, value: &str) -> Result<String, ApiError> {
    let Some(path) = expand_reference(controller, value).await? else {
        return Ok(value.to_owned());
    };
    if !reference_selected(controller, value) {
        return Err(ApiError::invalid(
            "source",
            "this file is not part of the alias's captured asset collection",
        ));
    }
    clumsy_runtime::run_blocking(move || {
        if !(path.is_file() || path.is_dir()) {
            return Err(ApiError::invalid(
                "source",
                "library files are missing; download the source again",
            ));
        }
        path.into_os_string()
            .into_string()
            .map_err(|_| ApiError::invalid("source", "source path is not UTF-8"))
    })
    .await
    .map_err(|error| ApiError::internal(error.to_string()))?
}

pub(super) async fn resolve_source_request(
    controller: &Controller,
    request: &mut SourceRequest,
) -> Result<(), ApiError> {
    inherit_owned_cache(controller, &request.model, &mut request.cache_dir)?;
    request.model = resolve_reference(controller, &request.model).await?;
    if let Some(adapter) = &request.adapter {
        request.adapter = Some(resolve_reference(controller, adapter).await?);
    }
    if let Some(path) = &mut request.chat_assets {
        resolve_path(controller, path).await?;
    }
    Ok(())
}

pub(super) async fn resolve_load_request(
    controller: &Controller,
    request: &mut configuration::LoadRequest,
) -> Result<(), ApiError> {
    inherit_owned_cache(controller, &request.model, &mut request.cache_dir)?;
    let identity = (request.model.starts_with('@')
        || request.adapter.as_ref().is_some_and(|value| value.starts_with('@')))
    .then(|| configuration::default_model_id(&request.model, request.adapter.as_deref()));
    request.model = resolve_reference(controller, &request.model).await?;
    if let Some(adapter) = &request.adapter {
        request.adapter = Some(resolve_reference(controller, adapter).await?);
    }
    if request.served_model_name.is_none() {
        request.served_model_name = identity;
    }
    if let Some(path) = &mut request.chat_assets {
        resolve_path(controller, path).await?;
    }
    if let Some(Some(path)) = &mut request.overrides.spec_draft_model {
        resolve_path(controller, path).await?;
    }
    Ok(())
}

/// The registry's removal owner travels with a managed file alias. Otherwise a
/// new served name would look like an unrelated caller adopting managed storage.
fn inherit_owned_cache(controller: &Controller, value: &str, cache_dir: &mut Option<PathBuf>) -> Result<(), ApiError> {
    let Some(reference) = value.strip_prefix('@') else {
        return Ok(());
    };
    let (record, _) = reference_record(controller, reference)?;
    if record.owned_cache.is_some() {
        if cache_dir.is_some() && cache_dir != &record.source.cache_dir {
            return Err(ApiError::invalid(
                "cache_dir",
                "a managed Library alias keeps its registered storage location",
            ));
        }
        *cache_dir = record.source.cache_dir;
    }
    Ok(())
}

pub(super) async fn resolve_path(controller: &Controller, path: &mut PathBuf) -> Result<(), ApiError> {
    if let Some(value) = path.to_str().filter(|value| value.starts_with('@')) {
        *path = resolve_reference(controller, value).await?.into();
    }
    Ok(())
}

#[cfg(feature = "hf-hub")]
pub(super) async fn prepare(acquisition: LibraryDownload, progress: LoadProgress) -> Result<Preparation> {
    use futures_util::{
        StreamExt,
        TryStreamExt,
    };
    let pretrained::Origin::Hub { repository, .. } = acquisition.source.model.origin() else {
        anyhow::bail!("expected a Hub library source");
    };
    let revision = acquisition.source.revision().to_owned();
    let hub = pretrained::HubFiles::from_client(&acquisition.client, repository, &revision, progress.clone())?;
    ensure!(
        !acquisition.library.files.is_empty(),
        "select files before starting an acquisition"
    );
    ensure!(
        acquisition.library.files.len() <= inspection::FILE_LIMIT,
        "selected file set exceeds the acquisition bound"
    );
    progress.stage(clumsy_transformer::progress::LoadStage::Downloading);
    progress.revision(Some(&revision));
    for file in acquisition.library.files.iter() {
        progress.asset(&file.path, false);
    }
    let paths = futures_util::stream::iter(acquisition.library.files.iter().map(|file| {
        let hub = &hub;
        async move {
            let path = hub.file(&file.path).await?;
            Ok::<_, anyhow::Error>((file.path.clone(), path))
        }
    }))
    .buffer_unordered(2)
    .try_collect::<Vec<_>>()
    .await?;
    clumsy_runtime::run_blocking(move || prepared_files(acquisition.library, revision, paths)).await?
}

/// SDK cache paths retain the repository-relative tree beneath one snapshot.
/// This check is shared by completed downloads and cache-only registrations.
#[cfg(feature = "hf-hub")]
fn prepared_files(library: LibrarySource, revision: String, paths: Vec<(Box<str>, PathBuf)>) -> Result<Preparation> {
    let (first, downloaded) = paths.first().context("no selected files were acquired")?;
    let (root, commit) = pretrained::snapshot_for_file(downloaded, first)?;
    ensure!(commit == revision, "Hub returned a different asset revision");
    for (file, path) in &paths {
        ensure!(
            path == &root.join(file.as_ref()),
            "selected files resolved to different snapshots"
        );
    }
    for file in library.files.iter() {
        let metadata = std::fs::metadata(root.join(file.path.as_ref()))
            .with_context(|| format!("missing acquired file {}", file.path))?;
        ensure!(
            metadata.is_file() && metadata.len() == file.bytes,
            "acquired file size differs from inspected metadata: {}",
            file.path
        );
    }
    let local_path = descendant(root, &library.entrypoint);
    ensure!(
        local_path.is_file() || local_path.is_dir(),
        "alias entrypoint was not acquired"
    );
    Ok(Preparation {
        availability: Some(Availability::Downloaded),
        local_path: Some(local_path),
        snapshot_path: Some(root.to_owned()),
        resolved_revision: Some(Some(revision)),
        details: [
            ("files".into(), json!(library.files.len())),
            ("entrypoint".into(), json!(library.entrypoint)),
            (
                "scope".into(),
                json!(if library.file.is_some() { "file" } else { "selection" }),
            ),
        ]
        .into_iter()
        .collect(),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target")
                .join(format!(
                    "library-source-{}-{}",
                    std::process::id(),
                    time::OffsetDateTime::now_utc().unix_timestamp_nanos()
                ));
            std::fs::create_dir_all(&root).unwrap();
            Self(root)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn remote_record(alias: &str, root: &Path, entrypoint: &str, paths: &[(&str, u64)]) -> Record {
        Record {
            id: alias.into(),
            source: SourceRequest {
                model: "org/repo".into(),
                revision: Some("commit".into()),
                subfolder: Some(String::new()),
                chat_assets: None,
                cache_dir: Some(root.join("hf")),
                offline: false,
                adapter: None,
                adapter_revision: None,
            },
            images: false,
            prepared: Some(Preparation {
                local_path: Some(descendant(root, entrypoint)),
                snapshot_path: Some(root.to_path_buf()),
                ..Default::default()
            }),
            capabilities: None,
            owned_cache: None,
            acquisition: None,
            library: Some(LibrarySource {
                kind: LibraryKind::Model,
                file: paths
                    .iter()
                    .any(|(path, _)| *path == entrypoint)
                    .then(|| entrypoint.into()),
                files: paths
                    .iter()
                    .map(|(path, bytes)| profiles::models::LibraryFile {
                        path: (*path).into(),
                        bytes: *bytes,
                    })
                    .collect(),
                entrypoint: entrypoint.into(),
                requested_revision: "main".into(),
            }),
        }
    }
    #[test]
    fn source_parts_keep_files_separate_from_repository_identity() {
        assert_eq!(
            hub_parts("org/repo/weights/a.safetensors").unwrap(),
            ("org/repo", "weights/a.safetensors")
        );
        assert!(hub_parts("https://example/repo").is_err());
        assert!(hub_parts("/mnt/model").is_err());
        for suffix in ["/file", "/", "folder//"] {
            assert!(hub_parts(&format!("org/repo/{suffix}")).is_err());
        }
        for suffix in ["", "folder/", "folder/pre"] {
            assert_eq!(hub_parts(&format!("org/repo/{suffix}")).unwrap().1, suffix);
        }
        for path in ["../weights", "/weights", "weights//a", "weights/*", "weights/../a"] {
            assert!(relative(path).is_err());
        }
        assert!(relative("weights/model-00001-of-00003.safetensors").is_ok());
    }

    #[test]
    fn cached_directory_requires_every_selected_file_and_size() {
        let directory = Directory::new();
        std::fs::write(directory.0.join("config.json"), b"{}").unwrap();
        let record = remote_record(
            "model",
            &directory.0,
            "",
            &[("config.json", 2), ("model.safetensors", 4)],
        );
        assert!(complete_path(&record).is_none());
        std::fs::write(directory.0.join("model.safetensors"), b"tiny").unwrap();
        assert_eq!(complete_path(&record), Some(directory.0.clone()));
        std::fs::write(directory.0.join("model.safetensors"), b"short").unwrap();
        assert!(complete_path(&record).is_none());
        std::fs::remove_file(directory.0.join("model.safetensors")).unwrap();
        assert!(complete_path(&record).is_none());
    }

    #[clumsy_compute_macros::test]
    async fn alias_retries_preserve_pinned_files_and_raw_revision_intent() -> Result<()> {
        let directory = Directory::new();
        let record = remote_record("small", &directory.0, "weights/a.gguf", &[("weights/a.gguf", 12)]);
        for body in [
            json!({"alias":"small","source":"org/repo","download":true}),
            json!({"alias":"small","source":"org/repo/weights/a.gguf","revision":"main","download":true}),
            json!({"alias":"small","source":"https://huggingface.co/org/repo/blob/main/weights/a.gguf?download=true"}),
            json!({"alias":"small","source":"org/repo","file":"weights/a.gguf","revision":"commit","files":["weights/a.gguf"],"entrypoint":"weights/a.gguf"}),
        ] {
            assert!(matches_request(&serde_json::from_value(body)?, &record).await?);
        }
        for body in [
            json!({"alias":"small","source":"org/repo/weights/b.gguf"}),
            json!({"alias":"small","source":"org/repo","revision":"different"}),
            json!({"alias":"small","source":"org/repo","files":["weights/b.gguf"]}),
            json!({"alias":"small","source":"https://huggingface.co/org/repo/blob/different/weights/a.gguf"}),
            json!({"alias":"small","source":"https://huggingface.co/org/repo/tree/main/another-folder"}),
        ] {
            assert!(!matches_request(&serde_json::from_value(body)?, &record).await?);
        }
        let mut folder = remote_record("parts", &directory.0, "weights", &[("weights/a.gguf", 12)]);
        folder.source.subfolder = Some("weights".into());
        for (source, expected) in [
            ("https://hf.co/org/repo", true),
            ("https://hf.co/org/repo?view=/", true),
            ("https://hf.co/org/repo/", false),
            ("https://hf.co/org/repo/?view=files", false),
            ("org/repo/", false),
            ("https://hf.co/org/repo/tree/main/weights", true),
        ] {
            let request = serde_json::from_value(json!({"alias":"parts","source":source}))?;
            assert_eq!(matches_request(&request, &folder).await?, expected, "{source}");
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn base_and_adapter_aliases_resolve_without_rebinding_library_records() -> Result<()> {
        let directory = Directory::new();
        let base = directory.0.join("base");
        let adapter = directory.0.join("adapter");
        std::fs::create_dir_all(&base)?;
        std::fs::create_dir_all(&adapter)?;
        std::fs::write(base.join("model.safetensors"), b"base")?;
        std::fs::write(adapter.join("adapter_model.safetensors"), b"lora")?;
        let shared = Shared::new(None, 2, None, oneshot::channel().0);
        let (controller, _changes) = Controller::new(shared)?;
        controller
            .models
            .borrow_mut()
            .upsert(remote_record("base", &base, "", &[("model.safetensors", 4)]))?;
        controller.models.borrow_mut().upsert(remote_record(
            "adapter",
            &adapter,
            "",
            &[("adapter_model.safetensors", 4)],
        ))?;
        let mut request: configuration::LoadRequest =
            serde_json::from_value(json!({"model":"@base","adapter":"@adapter","chat_assets":"@base"}))?;
        resolve_load_request(&controller, &mut request).await?;
        assert_eq!(request.model, base.to_str().unwrap());
        assert_eq!(request.adapter.as_deref(), adapter.to_str());
        assert_eq!(request.served_model_name.as_deref(), Some("@base+@adapter"));
        assert_eq!(request.chat_assets, Some(base.clone()));
        let source = controller.resolve(&request)?.selection;
        controller.models.borrow().validate_load("@base+@adapter", &source)?;
        controller.models.borrow_mut().record_loaded(
            "@base+@adapter",
            &source,
            None,
            None,
            false,
            json!({"chat":true}),
        )?;
        assert_eq!(controller.models.borrow().get("base").unwrap().source.model, "org/repo");
        assert!(controller.models.borrow().get("base").unwrap().library.is_some());
        assert!(resolve_reference(&controller, "@base/../adapter").await.is_err());
        assert_eq!(
            resolve_reference(&controller, "@base/model.safetensors").await?,
            base.join("model.safetensors").to_str().unwrap()
        );
        std::fs::remove_file(adapter.join("adapter_model.safetensors"))?;
        assert!(resolve_reference(&controller, "@adapter").await.is_err());
        assert_eq!(resolve_reference(&controller, "raw/org").await?, "raw/org");
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn alias_directory_navigation_accepts_one_terminal_slash() -> Result<()> {
        let directory = Directory::new();
        let component = directory.0.join("component");
        std::fs::create_dir_all(component.join("nested"))?;
        std::fs::write(component.join("model.safetensors"), b"base")?;
        let (controller, _changes) = Controller::new(Shared::new(None, 2, None, oneshot::channel().0))?;
        for alias in ["assets", "group/assets"] {
            controller.models.borrow_mut().upsert(remote_record(
                alias,
                &directory.0,
                "",
                &[("component/model.safetensors", 4)],
            ))?;
            assert_eq!(
                resolve_reference(&controller, &format!("@{alias}/component/")).await?,
                component.to_str().unwrap()
            );
            assert!(
                resolve_reference(&controller, &format!("@{alias}/component/nested/"))
                    .await
                    .is_err(),
                "unselected directories in a shared snapshot are outside the captured collection"
            );
            for suffix in ["//", "/component//nested/", "/component/../", "/./", "/../"] {
                assert!(
                    resolve_reference(&controller, &format!("@{alias}{suffix}"))
                        .await
                        .is_err(),
                    "accepted {alias}{suffix}"
                );
            }
        }
        controller.models.borrow_mut().upsert(remote_record(
            "weights",
            &directory.0,
            "component/model.safetensors",
            &[("component/model.safetensors", 4)],
        ))?;
        for reference in ["@weights/", "@weights/child", "@assets/component/model.safetensors/"] {
            assert!(
                resolve_reference(&controller, reference).await.is_err(),
                "accepted file navigation {reference}"
            );
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn asset_collection_completion_uses_selected_members_not_shared_cache_contents() -> Result<()> {
        let directory = Directory::new();
        let component = directory.0.join("components");
        std::fs::create_dir_all(&component)?;
        for index in 0..30 {
            std::fs::write(directory.0.join(format!("unselected-{index}.safetensors")), b"other")?;
        }
        std::fs::write(component.join("vae.safetensors"), b"vae")?;
        std::fs::write(component.join("text.safetensors"), b"text")?;
        let (controller, _changes) = Controller::new(Shared::new(None, 2, None, oneshot::channel().0))?;
        let mut collection = remote_record("assets", &directory.0, "", &[("components/vae.safetensors", 3)]);
        collection.library.as_mut().unwrap().kind = LibraryKind::Directory;
        controller.models.borrow_mut().upsert(collection)?;
        let (items, truncated) = collection_hints(&controller, "@assets", 12).await?.unwrap();
        assert!(!truncated);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["value"], "@assets/components/");
        let (items, _) = collection_hints(&controller, "@assets/components/", 12).await?.unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["value"], "@assets/components/vae.safetensors");
        let (items, _) = collection_hints(&controller, "@assets/components/VA", 12)
            .await?
            .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["value"], "@assets/components/vae.safetensors");
        assert_eq!(items[0]["label"], "vae.safetensors");
        assert_eq!(
            resolve_reference(&controller, "@assets/components/vae.safetensors").await?,
            component.join("vae.safetensors").to_str().unwrap()
        );
        assert!(
            resolve_reference(&controller, "@assets/components/text.safetensors")
                .await
                .is_err()
        );
        assert!(
            resolve_reference(&controller, "@assets/unselected-0.safetensors")
                .await
                .is_err()
        );
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn generated_file_alias_preserves_managed_ownership_for_new_served_names() -> Result<()> {
        let directory = Directory::new();
        let profiles = directory.0.join("profiles");
        let (controller, _changes) = Controller::new(Shared::new(Some(profiles), 2, None, oneshot::channel().0))?;
        let output = controller
            .models
            .borrow_mut()
            .begin_export("encoded", "attempt", json!({}))?;
        std::fs::write(&output, b"native output fixture")?;
        let mut record = controller.models.borrow().get("encoded").unwrap().clone();
        record.acquisition.as_mut().unwrap().phase = profiles::models::AcquisitionPhase::Succeeded;
        controller.models.borrow_mut().upsert(record.clone())?;
        let mut request: configuration::LoadRequest = serde_json::from_value(json!({"model":"@encoded"}))?;
        resolve_load_request(&controller, &mut request).await?;
        assert_eq!(request.model, output.to_str().unwrap());
        assert_eq!(request.cache_dir, record.source.cache_dir);
        assert_eq!(request.served_model_name.as_deref(), Some("@encoded"));
        controller.resolve(&request)?;
        let mut inspect: SourceRequest = serde_json::from_value(json!({"model":"@encoded"}))?;
        resolve_source_request(&controller, &mut inspect).await?;
        controller.models.borrow().validate_load(
            "encoded-inspection",
            &Selection::resolve(controller.profiles_root.as_deref(), &inspect)?,
        )?;
        let mut conflict: configuration::LoadRequest =
            serde_json::from_value(json!({"model":"@encoded","cache_dir":directory.0.join("elsewhere")}))?;
        assert!(resolve_load_request(&controller, &mut conflict).await.is_err());
        Ok(())
    }
}
