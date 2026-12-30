//! Bounded source hints; filesystem work stays on the runtime's owned workers.
use super::*;
use std::fs;

const LIMIT: usize = 12;
const SCAN_LIMIT: usize = 1024;

pub(super) struct Query {
    value: String,
    scope: String,
    #[cfg(feature = "hf-hub")]
    normalized: Option<Box<str>>,
    #[cfg(feature = "hf-hub")]
    pub(super) revision: Box<str>,
}
impl Query {
    #[cfg(feature = "hf-hub")]
    pub(super) fn hub_value(&self) -> &str {
        self.normalized.as_deref().unwrap_or_else(|| self.value.trim())
    }

    #[cfg(feature = "hf-hub")]
    pub(super) fn location(&self, repository: &str, path: &str, directory: bool) -> (String, String) {
        let from_url = self.normalized.is_some();
        let source = repository_source(repository, from_url);
        // A directory value becomes the next query. Keep the URL and escape
        // its delimiters, including slashes inside the revision component.
        let value = if from_url {
            let escape = |part: &str| {
                part.replace('%', "%25")
                    .replace('#', "%23")
                    .replace('?', "%3F")
                    .replace(' ', "%20")
            };
            let revision = escape(&self.revision).replace('/', "%2F");
            let path = escape(path);
            if directory {
                format!("{source}/tree/{revision}/{path}/")
            } else {
                format!("{source}/blob/{revision}/{path}")
            }
        } else {
            format!("{source}/{path}{}", if directory { "/" } else { "" })
        };
        (source, value)
    }

    pub(super) fn parse(raw: Option<&str>) -> Result<Self, ApiError> {
        let raw = raw
            .filter(|raw| raw.len() <= 16384)
            .ok_or_else(|| ApiError::invalid("query", "provide a source query"))?;
        let [value, scope, revision, prefix] = query::fields(
            raw,
            ["q", "scope", "revision", "prefix"],
            || ApiError::invalid("query", "use URL-encoded query parameters"),
            || ApiError::invalid("query", "use one q, scope and optional revision and prefix"),
        )?;
        let value = query::text(value.ok_or_else(|| ApiError::invalid("q", "provide a source query"))?)?;
        let scope = scope.map(query::text).transpose()?.unwrap_or_else(|| "all".into());
        let revision = revision.map(query::text).transpose()?;
        let reference = pretrained::HubReference::resolve_url(value.trim(), revision.as_deref(), None)
            .map_err(|error| ApiError::source_field("q", error))?;
        let prefix = prefix.map(query::text).transpose()?.unwrap_or_default();
        if !prefix.is_empty()
            && (!matches!(scope.as_str(), "all" | "hub")
                || !reference
                    .as_ref()
                    .is_some_and(|url| url.subfolder.is_some() && url.file.is_none()))
        {
            return Err(ApiError::invalid("prefix", "a child prefix needs a Hub folder URL"));
        }
        #[cfg(feature = "hf-hub")]
        let normalized = reference.as_ref().map(|url| {
            let mut path = url.completion_query().into_string();
            path.push_str(&prefix);
            path.into_boxed_str()
        });
        let revision = reference
            .and_then(|url| url.revision)
            .or_else(|| revision.map(String::into_boxed_str))
            .unwrap_or_else(|| "main".into());
        if value.len() + prefix.len() > pretrained::MAX_SOURCE_BYTES || value.chars().any(char::is_control) {
            return Err(ApiError::invalid(
                "q",
                "source query must be at most 4096 bytes without control characters",
            ));
        }
        if !matches!(scope.as_str(), "all" | "hub" | "local" | "library" | "filesystem") {
            return Err(ApiError::invalid(
                "scope",
                "choose all, hub, local, library or filesystem",
            ));
        }
        if !pretrained::is_revision(&revision) {
            return Err(ApiError::invalid(
                "revision",
                "use a nonempty revision of at most 256 bytes",
            ));
        }
        Ok(Self {
            value,
            scope,
            #[cfg(feature = "hf-hub")]
            normalized,
            #[cfg(feature = "hf-hub")]
            revision,
        })
    }
}

/// Accept a separate revision (including an inspected pin) without losing
/// a copied URL's precedence over a same-named server directory.
pub(super) fn repository_source(repository: &str, from_url: bool) -> String {
    if from_url {
        // The explicit model namespace also permits owners like `docs`.
        format!("https://hf.co/models/{repository}")
    } else {
        repository.to_owned()
    }
}

pub(super) async fn handle(
    query: Option<&str>,
    controller: &Controller,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    let query = Query::parse(query)?;
    let work = complete(&query, controller).fuse();
    let disconnected = peer.peer_read().fuse();
    futures_util::pin_mut!(work, disconnected);
    futures_util::select_biased! {
        read = disconnected => Err(transport::peer_error(read)),
        result = work => result,
    }
}

async fn complete(query: &Query, controller: &Controller) -> Result<Response<ResponseBody>, ApiError> {
    let mut items = Vec::new();
    let mut truncated = false;
    if matches!(query.scope.as_str(), "all" | "library" | "local") {
        let needle = query.value.trim_start_matches('@').to_lowercase();
        for entry in library::entries(controller).await? {
            let alias = entry["id"].as_str().unwrap_or_default();
            let source = entry["source"].as_str().unwrap_or_default();
            if (alias.to_lowercase().contains(&needle) || source.to_lowercase().contains(&needle))
                && (query.scope != "local" || entry["local_path"].is_string())
            {
                items.push(
                    json!({"value":format!("@{alias}"),"label":alias,"alias":alias,"kind":"alias",
                    "source":source,"revision":entry["revision"],"subfolder":entry["subfolder"],"file":entry["file"],
                    "local_path":entry["local_path"],"cached":entry["local_path"].is_string(),
                    "description":format!("{} · {}",entry["availability"].as_str().unwrap_or("registered"), source)}),
                );
            }
        }
        truncated = items.len() > LIMIT;
        items.truncate(LIMIT);
    }
    let path_query = query.value.starts_with(['/', '.', '~', '@']);
    if matches!(query.scope.as_str(), "local" | "filesystem") || query.scope == "all" && path_query {
        let captured = if query.scope != "filesystem" {
            library::collection_hints(controller, &query.value, LIMIT).await?
        } else {
            None
        };
        if let Some((mut local, limited)) = captured {
            items.append(&mut local);
            truncated |= limited;
        } else {
            let expanded = if query.value.starts_with('@') {
                if query.scope == "filesystem" {
                    None
                } else {
                    library::expand_reference(controller, &query.value).await.ok().flatten()
                }
            } else {
                Some(PathBuf::from(&query.value))
            };
            if let Some(path) = expanded {
                let value = query.value.clone();
                let alias = value.starts_with('@');
                let (mut local, limited) = clumsy_runtime::run_blocking(move || local_entries(path, &value, alias))
                    .await
                    .map_err(|error| ApiError::internal(error.to_string()))??;
                if query.value.starts_with('@') {
                    local.retain(|item| {
                        item["value"]
                            .as_str()
                            .is_some_and(|value| library::reference_selected(controller, value))
                    });
                }
                items.append(&mut local);
                truncated |= limited;
            }
        }
    }
    #[cfg(feature = "hf-hub")]
    if (query.scope == "hub" || query.scope == "all" && !path_query) && query.value.chars().count() >= 2 {
        match controller.hub_search.complete(query).await {
            Ok((mut hub, limited)) => {
                items.append(&mut hub);
                truncated |= limited;
            }
            Err(error) if items.is_empty() => return Ok(error.response()),
            Err(_) => truncated = true,
        }
    }
    #[cfg(not(feature = "hf-hub"))]
    if query.scope == "hub" {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "hub_search_unavailable",
            "Hub search is not included in this build",
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    items.retain(|item| seen.insert(item["value"].as_str().unwrap_or_default().to_owned()));
    truncated |= items.len() > LIMIT;
    items.truncate(LIMIT);
    Ok(json_response(
        StatusCode::OK,
        json!({"query":query.value,"items":items,"truncated":truncated}),
    ))
}

/// Fold only the child being completed. Keep the parent and suggested path exact.
pub(super) fn child_prefix(prefix: &str) -> impl Fn(&str) -> bool {
    let prefix = prefix.to_lowercase();
    move |name| prefix.is_empty() || name.to_lowercase().starts_with(&prefix)
}

fn local_entries(mut path: PathBuf, typed: &str, alias: bool) -> Result<(Vec<Value>, bool), ApiError> {
    if !alias && (typed == "~" || typed.starts_with("~/")) {
        let home =
            std::env::var_os("HOME").ok_or_else(|| ApiError::invalid("q", "server home directory is unavailable"))?;
        path = PathBuf::from(home).join(typed.trim_start_matches('~').trim_start_matches('/'));
    }
    let alias_metadata = alias.then(|| fs::metadata(&path).ok()).flatten();
    let directory_alias = alias_metadata.as_ref().is_some_and(|metadata| metadata.is_dir());
    if let Some(metadata) = alias_metadata.filter(|metadata| metadata.is_file()) {
        let label = path.file_name().and_then(|name| name.to_str()).unwrap_or(typed);
        return Ok((
            vec![json!({"value":typed,"label":label,"local_path":path,"source":path,
            "kind":"file","cached":true,"bytes":metadata.len(),"description":"File on this server"})],
            false,
        ));
    }
    // An exact alias need not resemble its snapshot basename. Browse its
    // children using the typed namespace instead of searching the cache parent.
    let trailing = directory_alias || typed.ends_with('/') || typed.is_empty() || typed == "~";
    let (parent, prefix) = if trailing {
        (path, String::new())
    } else {
        (
            path.parent().unwrap_or_else(|| Path::new("")).to_path_buf(),
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_owned(),
        )
    };
    let parent = if parent.as_os_str().is_empty() {
        std::env::current_dir().map_err(|error| ApiError::internal(error.to_string()))?
    } else {
        parent
    };
    let directory = fs::read_dir(&parent)
        .map_err(|error| ApiError::invalid("q", format!("cannot read this server directory: {error}")))?;
    let display_parent = if directory_alias && !typed.ends_with('/') {
        format!("{typed}/")
    } else if trailing {
        typed.to_owned()
    } else {
        typed
            .rsplit_once('/')
            .map_or(String::new(), |(parent, _)| format!("{parent}/"))
    };
    let mut items = Vec::new();
    let mut truncated = false;
    let matches = child_prefix(&prefix);
    for (index, entry) in directory.enumerate() {
        if index >= SCAN_LIMIT {
            truncated = true;
            break;
        }
        let Ok(entry) = entry else { continue };
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !matches(&name) {
            continue;
        }
        let Ok(metadata) = fs::metadata(entry.path()) else {
            continue;
        };
        if !metadata.is_dir() && !metadata.is_file() {
            continue;
        }
        let directory = metadata.is_dir();
        let path = entry.path();
        let value = if alias {
            format!("{display_parent}{name}{}", if directory { "/" } else { "" })
        } else {
            format!("{}{}", path.to_string_lossy(), if directory { "/" } else { "" })
        };
        items.push(json!({"value":value,"label":name,"local_path":path,"source":path,
            "kind":if directory { "directory" } else { "file" },"cached":true,
            "bytes":(!directory).then_some(metadata.len()),"description":if directory { "Server directory" } else { "File on this server" }}));
    }
    items.sort_by(|a, b| {
        (b["kind"] == "directory")
            .cmp(&(a["kind"] == "directory"))
            .then_with(|| a["label"].as_str().cmp(&b["label"].as_str()))
    });
    truncated |= items.len() > LIMIT;
    items.truncate(LIMIT);
    Ok((items, truncated))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Result<Self> {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target")
                .join(format!(
                    "source-alias-completion-{}-{}",
                    std::process::id(),
                    time::OffsetDateTime::now_utc().unix_timestamp_nanos()
                ));
            fs::create_dir_all(&path)?;
            Ok(Self(path))
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[clumsy_compute_macros::test]
    async fn exact_alias_completion_preserves_namespace_and_directory_roundtrip() -> Result<()> {
        let directory = Directory::new()?;
        let snapshot = directory.0.join("snapshot-a1b2c3");
        fs::create_dir_all(snapshot.join("component/nested"))?;
        fs::write(snapshot.join("component/nested/config.json"), b"{}")?;
        let weights = directory.0.join("opaque-weight-file.gguf");
        fs::write(&weights, b"data")?;
        let (controller, _changes) = Controller::new(Shared::new(None, 2, None, oneshot::channel().0))?;
        for (alias, path, kind) in [
            ("encoder", &snapshot, profiles::models::LibraryKind::Directory),
            ("folder/encoder", &snapshot, profiles::models::LibraryKind::Directory),
            ("weights", &weights, profiles::models::LibraryKind::File),
            ("folder/weights", &weights, profiles::models::LibraryKind::File),
        ] {
            let source = serde_json::from_value(json!({"model":path,"revision":"main","subfolder":""}))?;
            let selection = profiles::catalog::Selection::resolve(None, &source)?;
            controller.models.borrow_mut().begin_library(
                alias,
                selection,
                "registration",
                profiles::models::LibrarySource {
                    kind,
                    file: None,
                    files: Box::default(),
                    entrypoint: Box::default(),
                    requested_revision: "main".into(),
                },
                false,
            )?;
        }
        for scope in ["all", "local"] {
            for alias in ["encoder", "folder/encoder", "weights", "folder/weights"] {
                let value = format!("@{alias}");
                let query = Query::parse(Some(&format!("q={value}&scope={scope}")))?;
                let response = complete(&query, &controller).await?;
                let body: Value = serde_json::from_slice(&response.into_body().collect().await?.to_bytes())?;
                let items = body["items"].as_array().unwrap();
                assert!(!items.is_empty());
                for item in items {
                    let selected = item["value"].as_str().unwrap();
                    assert!(
                        selected.starts_with('@'),
                        "{scope} {value} emitted unbound source {selected}"
                    );
                    library::resolve_reference(&controller, selected).await?;
                    if item["kind"] == "directory" {
                        let query = Query::parse(Some(&format!("q={selected}&scope={scope}")))?;
                        let next = complete(&query, &controller).await?;
                        let next: Value = serde_json::from_slice(&next.into_body().collect().await?.to_bytes())?;
                        assert!(
                            next["items"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .any(|child| child["value"].as_str().is_some_and(|child| child.starts_with(selected))),
                            "directory suggestion did not round-trip: {selected}"
                        );
                    }
                }
                if alias.ends_with("encoder") {
                    assert!(
                        items.iter().any(|item| item["value"] == format!("{value}/component/")),
                        "exact directory alias did not offer its child directory"
                    );
                }
            }
        }
        Ok(())
    }
    #[cfg(feature = "hf-hub")]
    #[test]
    fn selected_url_files_round_trip_with_slash_refs_and_literal_delimiters() {
        let query = Query::parse(Some("q=https://hf.co/models/docs/repo&scope=hub&revision=refs/pr/7")).unwrap();
        let file = "weights/3%23 #1.gguf";
        let (source, value) = query.location("docs/repo", file, false);
        let selected = pretrained::HubReference::parse_url(&value).unwrap().unwrap();
        assert_eq!(selected.file.as_deref(), Some(file));
        assert_eq!(selected.revision.as_deref(), Some("refs/pr/7"));
        let pinned = pretrained::HubReference::resolve_url(&source, Some("pin"), None)
            .unwrap()
            .unwrap();
        assert_eq!(pinned.repository, selected.repository);
        assert!(pinned.file.is_none());
    }

    #[test]
    fn completion_query_is_bounded_and_has_explicit_scope() {
        let query = Query::parse(Some("q=org%2Frepo%2F&scope=hub&revision=main")).unwrap();
        assert_eq!(query.value, "org/repo/");
        let query = Query::parse(Some(
            "q=https%3A%2F%2Fhuggingface.co%2Forg%2Frepo%2Ftree%2Frelease%2Fweights&scope=hub",
        ))
        .unwrap();
        assert_eq!(query.scope, "hub");
        #[cfg(feature = "hf-hub")]
        assert_eq!(&*query.revision, "release");
        assert!(
            Query::parse(Some(
                "q=https%3A%2F%2Fhuggingface.co%2Forg%2Frepo%2Ftree%2Frelease&scope=hub&revision=main"
            ))
            .is_err()
        );
        for query in ["q=%00", "q=x&q=y", "q=x&scope=unknown", "q=x&revision="] {
            assert!(Query::parse(Some(query)).is_err());
        }
    }
    #[test]
    fn local_completion_only_reads_typed_parent_and_preserves_directory_navigation() -> Result<()> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!("source-completion-{}", std::process::id()));
        fs::create_dir_all(root.join("models"))?;
        fs::write(root.join("model.safetensors"), b"test")?;
        let (items, truncated) = local_entries(root.join("mod"), &format!("{}/mod", root.display()), false).unwrap();
        assert!(!truncated);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["kind"], "directory");
        assert!(items[0]["value"].as_str().unwrap().ends_with("/models/"));
        assert_eq!(items[1]["bytes"], 4);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
