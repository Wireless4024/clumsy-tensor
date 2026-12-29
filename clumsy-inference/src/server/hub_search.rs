//! Bounded, read-only discovery. A search never resolves files or loads a model.
use super::*;

#[cfg(any(feature = "hf-hub", test))]
const RESULT_LIMIT: usize = 8;

#[cfg(any(feature = "hf-hub", test))]
struct SearchRequest {
    query: Box<str>,
    limit: usize,
}

#[cfg(any(feature = "hf-hub", test))]
impl SearchRequest {
    fn invalid() -> ApiError {
        ApiError::invalid("q", "enter 2 to 200 characters of a Hub model name")
    }

    fn parse(raw: Option<&str>) -> Result<Self, ApiError> {
        let raw = raw.filter(|raw| raw.len() <= 2432).ok_or_else(Self::invalid)?;
        let [query, limit] = query::fields(raw, ["q", "limit"], Self::invalid, || {
            ApiError::invalid("query", "use one q and an optional limit parameter")
        })?;
        let query = query::text(query.ok_or_else(Self::invalid)?)?;
        let limit = limit
            .map(|value| {
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|limit| (1..=RESULT_LIMIT).contains(limit))
                    .ok_or_else(|| ApiError::invalid("limit", "choose 1 to 8 search results"))
            })
            .transpose()?;
        Self::new(&query, limit.unwrap_or(RESULT_LIMIT))
    }

    fn new(query: &str, limit: usize) -> Result<Self, ApiError> {
        if query.chars().any(char::is_control) {
            return Err(Self::invalid());
        }
        let query = query.trim();
        if !(2..=200).contains(&query.chars().count()) {
            return Err(Self::invalid());
        }
        if query.starts_with(['/', '.', '~'])
            || query.contains(['\\', ':'])
            || query.bytes().filter(|byte| *byte == b'/').count() > 1
        {
            return Err(ApiError::invalid(
                "q",
                "enter a model name or owner/name; use Server path for local files",
            ));
        }
        Ok(Self {
            query: query.into(),
            limit,
        })
    }
}

pub(super) struct Manager {
    #[cfg(feature = "hf-hub")]
    state: RefCell<State>,
    #[cfg(feature = "hf-hub")]
    search_client: Result<hf_hub::HFClient, SearchError>,
    #[cfg(feature = "hf-hub")]
    download_client: Result<hf_hub::HFClient, SearchError>,
}

impl Manager {
    // Shared constructs this before binding HTTP or starting model workers.
    // The SDK may read a token file, so snapshot its configuration here rather
    // than performing credential I/O on an already-serving request thread.
    pub(super) fn new() -> Self {
        #[cfg(not(feature = "hf-hub"))]
        {
            Self {}
        }
        #[cfg(feature = "hf-hub")]
        {
            Self::with_clients(hf_hub::HFClient::builder)
        }
    }

    #[cfg(feature = "hf-hub")]
    fn with_clients(builder: impl Fn() -> hf_hub::HFClientBuilder) -> Self {
        // Discovery reports rate limits immediately. A selected file transfer
        // uses the SDK's ordinary transient retries, like model preparation.
        Self {
            state: RefCell::new(State::default()),
            search_client: builder()
                .retry_max_attempts(0)
                .build()
                .map_err(SearchError::initialization),
            download_client: builder().build().map_err(SearchError::initialization),
        }
    }
    #[cfg(feature = "hf-hub")]
    pub(super) fn download_client(&self) -> Result<hf_hub::HFClient, ApiError> {
        self.download_client
            .as_ref()
            .cloned()
            .map_err(|error| error.error.clone())
    }
}

pub(super) async fn handle(
    query: Option<&str>,
    manager: &Manager,
    peer: LocalSocket,
) -> Result<Response<ResponseBody>, ApiError> {
    #[cfg(not(feature = "hf-hub"))]
    {
        let _ = (query, manager, peer);
        Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "hub_search_unavailable",
            "Hub search is not included in this build. Enter a repository ID or server path directly.",
        ))
    }
    #[cfg(feature = "hf-hub")]
    {
        let request = SearchRequest::parse(query)?;
        let search = manager.search(&request).fuse();
        let disconnected = peer.peer_read().fuse();
        futures_util::pin_mut!(search, disconnected);
        futures_util::select_biased! {
            read = disconnected => Err(transport::peer_error(read)),
            result = search => Ok(match result {
                Ok((models, cached)) => json_response(StatusCode::OK, json!({
                    "query": request.query,
                    "models": models.iter().take(request.limit).collect::<Vec<_>>(),
                    "cached": cached,
                })),
                Err(error) => error.response(),
            }),
        }
    }
}

#[cfg(feature = "hf-hub")]
const CACHE_LIFETIME: Duration = Duration::from_secs(120);
#[cfg(feature = "hf-hub")]
const CACHE_LIMIT: usize = 32;
#[cfg(feature = "hf-hub")]
const REQUEST_SPACING: Duration = Duration::from_millis(300);
#[cfg(feature = "hf-hub")]
const REQUEST_TIMEOUT: Duration = Duration::from_secs(8);
#[cfg(feature = "hf-hub")]
const RATE_LIMIT_COOLDOWN: Duration = Duration::from_secs(60);

#[cfg(feature = "hf-hub")]
#[derive(Debug, Serialize)]
struct Suggestion {
    id: Box<str>,
    pipeline_tag: Option<Box<str>>,
    library_name: Option<Box<str>>,
    gated: Option<bool>,
    downloads: Option<u64>,
}

#[cfg(feature = "hf-hub")]
struct Cached<T> {
    key: Box<str>,
    pinned_key: Option<Box<str>>,
    value: T,
    expires: Instant,
}

#[cfg(feature = "hf-hub")]
struct Cache<T, const LIMIT: usize = CACHE_LIMIT>(VecDeque<Cached<T>>);

#[cfg(feature = "hf-hub")]
impl<T, const LIMIT: usize> Default for Cache<T, LIMIT> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

#[cfg(feature = "hf-hub")]
impl<T: Clone, const LIMIT: usize> Cache<T, LIMIT> {
    fn get(&mut self, key: &str, now: Instant) -> Option<T> {
        self.0.retain(|entry| entry.expires > now);
        self.0
            .iter()
            .find(|entry| entry.key.as_ref() == key || entry.pinned_key.as_deref() == Some(key))
            .map(|entry| entry.value.clone())
    }

    fn remember(&mut self, key: Box<str>, pinned_key: Option<Box<str>>, value: T, now: Instant) {
        self.0.retain(|entry| entry.expires > now && entry.key != key);
        if self.0.len() == LIMIT {
            self.0.pop_front();
        }
        self.0.push_back(Cached {
            key,
            pinned_key,
            value,
            expires: now + CACHE_LIFETIME,
        });
    }
}

#[cfg(feature = "hf-hub")]
#[derive(Clone)]
struct TreeEntry {
    path: Box<str>,
    directory: bool,
    bytes: Option<u64>,
}

#[cfg(feature = "hf-hub")]
#[derive(Default)]
struct State {
    searches: Cache<Rc<[Suggestion]>>,
    trees: Cache<(Rc<[TreeEntry]>, bool)>,
    inspections: Cache<Rc<library::inspection::Inspection>, 8>,
    busy: bool,
    next_request: Option<Instant>,
    cooldown: Option<Instant>,
}

#[cfg(feature = "hf-hub")]
impl State {
    fn start(&mut self, now: Instant) -> Result<(), SearchError> {
        if let Some(until) = self.cooldown.filter(|until| *until > now) {
            return Err(SearchError::limited(
                "Hub search is paused after a rate limit. Try again shortly.",
                until.duration_since(now),
            ));
        }
        if self.busy {
            return Err(SearchError {
                error: ApiError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "hub_search_busy",
                    "A model search is already running. Try again shortly.",
                ),
                retry_after: Some(1),
            });
        }
        if let Some(until) = self.next_request.filter(|until| *until > now) {
            return Err(SearchError::limited(
                "Pause briefly before searching again.",
                until.duration_since(now),
            ));
        }
        self.busy = true;
        self.next_request = Some(now + REQUEST_SPACING);
        Ok(())
    }
}

#[cfg(feature = "hf-hub")]
struct Active<'a>(&'a RefCell<State>);
#[cfg(feature = "hf-hub")]
impl Active<'_> {
    async fn run<T>(
        &self,
        request: impl Future<Output = Result<T, SearchError>>,
        timeout: Duration,
        code: &'static str,
        message: &'static str,
    ) -> Result<T, SearchError> {
        let result = tokio::time::timeout(timeout, request)
            .await
            .map_err(|_| SearchError::failed(code, StatusCode::GATEWAY_TIMEOUT, message))?;
        if let Err(SearchError {
            retry_after: Some(seconds),
            ..
        }) = &result
        {
            self.0.borrow_mut().cooldown = Some(Instant::now() + Duration::from_secs(*seconds));
        }
        result
    }
}

#[cfg(feature = "hf-hub")]
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.borrow_mut().busy = false;
    }
}

#[cfg(feature = "hf-hub")]
#[derive(Clone, Debug)]
pub(super) struct SearchError {
    error: ApiError,
    retry_after: Option<u64>,
}

#[cfg(feature = "hf-hub")]
impl SearchError {
    fn initialization(_error: hf_hub::HFError) -> Self {
        // Store only a sanitized failure; bad Hub configuration must not stop
        // local serving or be retried from a search request.
        Self::failed(
            "hub_search_unavailable",
            StatusCode::SERVICE_UNAVAILABLE,
            "Hub search could not initialize. Check the server's Hugging Face configuration and restart, or enter a source directly.",
        )
    }

    fn failed(code: &'static str, status: StatusCode, message: &str) -> Self {
        Self {
            error: ApiError::new(status, code, message),
            retry_after: None,
        }
    }

    fn limited(message: &str, delay: Duration) -> Self {
        Self {
            error: ApiError::new(StatusCode::TOO_MANY_REQUESTS, "hub_search_rate_limited", message),
            retry_after: Some((delay.as_secs() + u64::from(delay.subsec_nanos() != 0)).max(1)),
        }
    }

    pub(super) fn upstream(error: hf_hub::HFError) -> Self {
        // The list API currently drops Retry-After/RateLimit headers and returns
        // generic HTTP errors. Apply a conservative cooldown without retrying.
        // Do not forward SDK error text: it can contain credentials or raw bodies
        // supplied by a configured Hub mirror.
        let status = match &error {
            hf_hub::HFError::Http { context }
            | hf_hub::HFError::AuthRequired { context }
            | hf_hub::HFError::Forbidden { context }
            | hf_hub::HFError::RateLimited { context, .. } => Some(context.status.as_u16()),
            _ => None,
        };
        if status == Some(429) {
            return Self::limited(
                "Hugging Face has limited model searches. Search is paused for 60 seconds.",
                RATE_LIMIT_COOLDOWN,
            );
        }
        let message = if matches!(status, Some(401 | 403)) {
            "Hub search could not authenticate. Check the server's Hugging Face access, or enter a source directly."
        } else {
            "Hub search is unavailable. Retry later, or enter a repository ID or server path directly."
        };
        Self::failed("hub_search_failed", StatusCode::BAD_GATEWAY, message)
    }

    pub(super) fn from_api(error: ApiError) -> Self {
        Self {
            error,
            retry_after: None,
        }
    }

    pub(super) fn response(self) -> Response<ResponseBody> {
        let mut value = self.error.value();
        if let Some(seconds) = self.retry_after {
            value["error"]["retry_after_seconds"] = json!(seconds);
        }
        let mut response = json_response(self.error.status, value);
        if let Some(seconds) = self.retry_after {
            response.headers_mut().insert(
                hyper::header::RETRY_AFTER,
                seconds.to_string().parse().expect("integer retry delay"),
            );
        }
        response
    }
}

#[cfg(feature = "hf-hub")]
impl Manager {
    fn admit(&self) -> Result<Active<'_>, SearchError> {
        // The inference entry point drives Tokio around the local Clumsy
        // executor. Network I/O and the deadline stay on that existing runtime.
        tokio::runtime::Handle::try_current().map_err(|_| {
            SearchError::failed(
                "hub_search_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
                "Hub search requires the server's network runtime. Enter a source directly.",
            )
        })?;
        self.state.borrow_mut().start(Instant::now())?;
        Ok(Active(&self.state))
    }

    /// Repository inspection shares search admission, cooldown and the startup client.
    pub(super) async fn inspect_library(
        &self,
        source: &library::inspection::Source,
    ) -> Result<Rc<library::inspection::Inspection>, SearchError> {
        let key = source.key(source.revision());
        let client = self.search_client.as_ref().map_err(Clone::clone)?;
        let cached = self.state.borrow_mut().inspections.get(&key, Instant::now());
        if let Some(cached) = cached {
            // A branch and its pin share metadata, not the caller's alias replay selector.
            let mut inspected = (*cached).clone();
            source.revision().clone_into(&mut inspected.requested_revision);
            return self.refresh_inspection_cache(inspected).await.map(Rc::new);
        }
        let active = self.admit()?;
        let inspected = active
            .run(
                library::inspection::fetch(client, source),
                Duration::from_secs(20),
                "hub_inspection_timeout",
                "Repository inspection took too long; choose a smaller folder or retry",
            )
            .await?;
        let inspected = self.refresh_inspection_cache(inspected).await?;
        let value = Rc::new(inspected);
        self.state.borrow_mut().inspections.remember(
            key,
            Some(source.key(&value.revision)),
            value.clone(),
            Instant::now(),
        );
        Ok(value)
    }

    async fn refresh_inspection_cache(
        &self,
        mut inspected: library::inspection::Inspection,
    ) -> Result<library::inspection::Inspection, SearchError> {
        let paths = self
            .cached_files(
                &inspected.source,
                &inspected.revision,
                inspected.files.iter().map(|file| file.path.clone()).collect(),
            )
            .await?;
        let sizes: Vec<_> = inspected.files.iter().map(|file| file.bytes).collect();
        let cached = clumsy_runtime::run_blocking(move || {
            paths
                .into_iter()
                .zip(sizes)
                .map(|(path, bytes)| {
                    path.and_then(|path| std::fs::metadata(path).ok())
                        .is_some_and(|metadata| metadata.is_file() && metadata.len() == bytes)
                })
                .collect::<Vec<_>>()
        })
        .await
        .map_err(|_| {
            SearchError::failed(
                "hub_search_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
                "Cache lookup is temporarily unavailable",
            )
        })?;
        for (file, cached) in inspected.files.iter_mut().zip(cached) {
            file.cached = cached;
        }
        Ok(inspected)
    }

    pub(super) async fn complete(&self, input: &source_completion::Query) -> Result<(Vec<Value>, bool), SearchError> {
        let query = input.hub_value();
        let revision = &*input.revision;
        if query.split('/').count() < 3 {
            let request = SearchRequest::new(query, RESULT_LIMIT).map_err(SearchError::from_api)?;
            let (models, _) = self.search(&request).await?;
            let mut items = Vec::new();
            for model in models.iter() {
                let cached = self
                    .cached_files(&model.id, revision, vec!["config.json".into()])
                    .await?
                    .first()
                    .is_some_and(Option::is_some);
                items.push(json!({"value":model.id,"label":model.id,"source":model.id,
                    "revision":revision,"kind":"repository","cached":cached,
                    "cache_status":if cached { "metadata" } else { "unknown" },
                    "description":if cached { "Cached configuration; model files may still be missing" }
                        else { model.pipeline_tag.as_deref().unwrap_or("Hugging Face repository") }}));
            }
            return Ok((items, false));
        }
        let (repository, path) = library::hub_parts(query).map_err(SearchError::from_api)?;
        let (parent, prefix) = path.rsplit_once('/').unwrap_or(("", path));
        let (entries, truncated) = self.tree(repository, revision, parent).await?;
        let matches = source_completion::child_prefix(prefix);
        let mut matching: Vec<_> = entries
            .iter()
            .filter(|entry| entry.path.rsplit('/').next().is_some_and(&matches))
            .cloned()
            .collect();
        matching.sort_by(|a, b| b.directory.cmp(&a.directory).then_with(|| a.path.cmp(&b.path)));
        let truncated = truncated || matching.len() > RESULT_LIMIT;
        matching.truncate(RESULT_LIMIT);
        let files: Vec<_> = matching
            .iter()
            .filter(|entry| !entry.directory)
            .map(|entry| entry.path.to_string())
            .collect();
        let cached = self.cached_files(repository, revision, files.clone()).await?;
        let items = matching.into_iter().map(|entry| {
            let cached = files.iter().position(|file| file == entry.path.as_ref()).is_some_and(|index| cached[index].is_some());
            let (source, value) = input.location(repository, &entry.path, entry.directory);
            json!({"value":value,"label":entry.path,"source":source,"revision":revision,
                "kind":if entry.directory { "directory" } else { "file" },"bytes":entry.bytes,"cached":cached,
                "cache_status":if cached { "file" } else { "unknown" },
                "subfolder":entry.directory.then(|| entry.path.clone()),"file":(!entry.directory).then(|| entry.path.clone()),
                "description":if entry.directory { "Repository folder; inspect and select its files" }
                    else if cached { "File is cached on this server" } else { "Repository file" }})
        }).collect();
        Ok((items, truncated))
    }

    pub(super) async fn cached_files(
        &self,
        repository: &str,
        revision: &str,
        paths: Vec<String>,
    ) -> Result<Vec<Option<PathBuf>>, SearchError> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.search_client.as_ref().map_err(Clone::clone)?.clone();
        let (owner, name) = repository.split_once('/').ok_or_else(|| {
            SearchError::failed(
                "hub_search_failed",
                StatusCode::BAD_GATEWAY,
                "Hub returned an invalid repository name",
            )
        })?;
        let repo = client.model(owner, name);
        let revision = revision.to_owned();
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| {
            SearchError::failed(
                "hub_search_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
                "Hub cache lookup requires the server runtime",
            )
        })?;
        clumsy_runtime::run_blocking(move || {
            runtime.block_on(async move {
                let mut results = Vec::with_capacity(paths.len());
                for path in paths {
                    let cached = repo
                        .download_file()
                        .filename(path)
                        .revision(revision.clone())
                        .local_files_only(true)
                        .send()
                        .await
                        .ok()
                        .filter(|path| path.is_file());
                    results.push(cached);
                }
                results
            })
        })
        .await
        .map_err(|_| {
            SearchError::failed(
                "hub_search_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
                "Cache lookup is temporarily unavailable",
            )
        })
    }

    async fn tree(
        &self,
        repository: &str,
        revision: &str,
        parent: &str,
    ) -> Result<(Rc<[TreeEntry]>, bool), SearchError> {
        let key = serde_json::to_string(&(repository, revision, parent))
            .expect("string tuple")
            .into_boxed_str();
        let client = self.search_client.as_ref().map_err(Clone::clone)?;
        if let Some(cached) = self.state.borrow_mut().trees.get(&key, Instant::now()) {
            return Ok(cached);
        }
        let active = self.admit()?;
        let tree = active
            .run(
                fetch_tree(client, repository, revision, parent),
                REQUEST_TIMEOUT,
                "hub_search_timeout",
                "Repository listing took too long",
            )
            .await?;
        self.state
            .borrow_mut()
            .trees
            .remember(key, None, tree.clone(), Instant::now());
        Ok(tree)
    }

    async fn search(&self, request: &SearchRequest) -> Result<(Rc<[Suggestion]>, bool), SearchError> {
        let client = self.search_client.as_ref().map_err(Clone::clone)?;
        if let Some(models) = self.state.borrow_mut().searches.get(&request.query, Instant::now()) {
            return Ok((models, true));
        }
        let active = self.admit()?;
        let models = active
            .run(
                fetch(client, &request.query),
                REQUEST_TIMEOUT,
                "hub_search_timeout",
                "Hub search took too long. Retry, or enter a source directly.",
            )
            .await?;
        self.state
            .borrow_mut()
            .searches
            .remember(request.query.clone(), None, models.clone(), Instant::now());
        Ok((models, false))
    }
}

#[cfg(feature = "hf-hub")]
async fn fetch_tree(
    client: &hf_hub::HFClient,
    repository: &str,
    revision: &str,
    parent: &str,
) -> Result<(Rc<[TreeEntry]>, bool), SearchError> {
    use futures_util::TryStreamExt;
    const ENTRIES: usize = 256;
    let (owner, name) = repository.split_once('/').expect("validated repository");
    let repo = client.model(owner, name);
    let listing = repo
        .list_tree()
        .revision(revision.to_owned())
        .maybe_path_in_repo((!parent.is_empty()).then(|| parent.to_owned()))
        .recursive(false)
        .limit(ENTRIES + 1)
        .send()
        .map_err(SearchError::upstream)?;
    futures_util::pin_mut!(listing);
    let mut entries = Vec::new();
    let mut truncated = false;
    while let Some(entry) = listing.try_next().await.map_err(SearchError::upstream)? {
        if entries.len() == ENTRIES {
            truncated = true;
            break;
        }
        let (path, directory, bytes) = match entry {
            hf_hub::repository::RepoTreeEntry::File { path, size, .. } => (path, false, Some(size)),
            hf_hub::repository::RepoTreeEntry::Directory { path, .. } => (path, true, None),
        };
        library::relative(&path).map_err(|_| {
            SearchError::failed(
                "hub_search_failed",
                StatusCode::BAD_GATEWAY,
                "Hub returned an invalid file path",
            )
        })?;
        if path.rsplit_once('/').map_or("", |(parent, _)| parent) != parent {
            return Err(SearchError::failed(
                "hub_search_failed",
                StatusCode::BAD_GATEWAY,
                "Hub returned a file outside the requested folder",
            ));
        }
        entries.push(TreeEntry {
            path: path.into_boxed_str(),
            directory,
            bytes,
        });
    }
    Ok((entries.into(), truncated))
}

#[cfg(feature = "hf-hub")]
async fn fetch(client: &hf_hub::HFClient, query: &str) -> Result<Rc<[Suggestion]>, SearchError> {
    use futures_util::TryStreamExt;
    let models = client
        .list_models()
        .search(query)
        .sort("downloads")
        .limit(RESULT_LIMIT)
        .send()
        .map_err(SearchError::upstream)?;
    futures_util::pin_mut!(models);
    let mut suggestions = Vec::with_capacity(RESULT_LIMIT);
    while let Some(model) = models.try_next().await.map_err(SearchError::upstream)? {
        if model.id.len() > 512 || model.id.is_empty() || model.id.chars().any(char::is_control) {
            return Err(SearchError::failed(
                "hub_search_failed",
                StatusCode::BAD_GATEWAY,
                "Hub search returned an invalid repository name. Enter a source directly.",
            ));
        }
        let metadata = |value: Option<String>| {
            value
                .filter(|text| text.len() <= 128 && !text.chars().any(char::is_control))
                .map(String::into_boxed_str)
        };
        suggestions.push(Suggestion {
            id: model.id.into_boxed_str(),
            pipeline_tag: metadata(model.pipeline_tag),
            library_name: metadata(model.library_name),
            gated: model.gated.as_ref().and_then(|value| match value {
                Value::Bool(gated) => Some(*gated),
                Value::String(mode) if matches!(mode.as_str(), "auto" | "manual") => Some(true),
                _ => None,
            }),
            downloads: model.downloads,
        });
    }
    Ok(suggestions.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_is_decoded_trimmed_and_bounded_before_network_access() {
        let request = SearchRequest::parse(Some("q=++Qwen%2FQwen3.5++&limit=3")).unwrap();
        assert_eq!(&*request.query, "Qwen/Qwen3.5");
        assert_eq!(request.limit, 3);
        for query in [
            "q=q",
            "q=%00qwen",
            "q=%0Aqwen%0A",
            "q=%09qwen%0D",
            "q=%FFqwen",
            "q=%2",
            "q=%2Fmodels%2Fqwen",
            "q=.%2Fqwen",
            "q=~%2Fqwen",
            "q=C%3A%5Cmodels",
            "q=https%3A%2F%2Fhuggingface.co",
            "q=org%2Frepo%2Ffile",
            "q=qwen&limit=0",
            "q=qwen&limit=9",
            "q=qwen&q=other",
            "q=qwen&limit=8&limit=8",
            "q=qwen&unknown=1",
        ] {
            assert!(SearchRequest::parse(Some(query)).is_err(), "accepted {query}");
        }
        assert!(SearchRequest::parse(Some(&format!("q={}", "x".repeat(201)))).is_err());
        assert!(SearchRequest::parse(Some(&format!("q={}", "x".repeat(200)))).is_ok());
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn cache_expires_and_retains_only_a_bounded_number_of_queries() {
        let now = Instant::now();
        let mut cache = Cache::<usize>::default();
        for index in 0..=CACHE_LIMIT {
            cache.remember(
                index.to_string().into(),
                Some(format!("pinned-{index}").into()),
                index,
                now,
            );
        }
        assert_eq!(cache.0.len(), CACHE_LIMIT);
        assert!(cache.get("0", now).is_none());
        assert!(cache.get("pinned-0", now).is_none());
        assert_eq!(
            cache.get("pinned-1", now + CACHE_LIFETIME - Duration::from_millis(1)),
            Some(1)
        );
        assert!(cache.get("1", now + CACHE_LIFETIME).is_none());
        assert!(cache.0.is_empty());
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn cancelled_search_releases_its_slot_but_preserves_request_spacing() {
        let now = Instant::now();
        let state = RefCell::new(State::default());
        state.borrow_mut().start(now).unwrap();
        let active = Active(&state);
        assert_eq!(state.borrow_mut().start(now).unwrap_err().error.code, "hub_search_busy");
        drop(active);
        assert!(!state.borrow().busy);
        assert!(
            state
                .borrow_mut()
                .start(now + REQUEST_SPACING - Duration::from_millis(1))
                .is_err()
        );
        assert!(state.borrow_mut().start(now + REQUEST_SPACING).is_ok());
    }

    #[cfg(feature = "hf-hub")]
    fn mock_hub(status: &str, body: String) -> (Manager, std::thread::JoinHandle<String>) {
        use std::io::{
            Read,
            Write,
        };
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let status = status.to_owned();
        let server = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            let mut stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(Instant::now() < deadline, "mock Hub never received a request");
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("mock Hub accept failed: {error}"),
                }
            };
            stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut request = Vec::new();
            let mut buffer = [0; 512];
            while !request.windows(4).any(|part| part == b"\r\n\r\n") {
                let read = stream.read(&mut buffer).unwrap();
                assert!(read > 0 && request.len() + read < 16 * 1024);
                request.extend_from_slice(&buffer[..read]);
            }
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nRetry-After: 3\r\n\r\n{body}",
                body.len(),
            ).unwrap();
            String::from_utf8(request).unwrap()
        });
        let manager = Manager::with_clients(|| {
            hf_hub::HFClient::builder()
                .endpoint(&endpoint)
                .token("test-token")
                .cache_enabled(false)
        });
        (manager, server)
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn initialization_failure_is_cached_sanitized_and_never_admits_a_search() {
        let manager = Manager::with_clients(|| {
            hf_hub::HFClient::builder()
                .endpoint("not a URL containing private-init-data")
                .token("test-token")
        });
        assert!(manager.download_client().is_err());
        for query in ["q=qwen", "q=other"] {
            let request = SearchRequest::parse(Some(query)).unwrap();
            let error = manager
                .search(&request)
                .now_or_never()
                .expect("failed initialization must resolve without a network runtime")
                .unwrap_err();
            assert_eq!(error.error.code, "hub_search_unavailable");
            assert_eq!(error.error.status, StatusCode::SERVICE_UNAVAILABLE);
            assert!(!error.error.value().to_string().contains("private-init-data"));
            assert!(error.retry_after.is_none());
        }
        let state = manager.state.borrow();
        assert!(!state.busy);
        assert!(state.next_request.is_none());
        assert!(state.searches.0.is_empty());
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn network_search_caps_results_and_reuses_cache_without_another_request() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let models: Vec<_> = (0..12)
                .map(|index| {
                    json!({
                        "id": format!("owner/model-{index}"),
                        "pipeline_tag": "text-generation",
                        "library_name": "transformers",
                        "gated": "manual",
                        "downloads": 123,
                    })
                })
                .collect();
            // Deliberately return more than requested; the stream must still cap it.
            let (manager, server) = mock_hub("200 OK", serde_json::to_string(&models).unwrap());
            let request = SearchRequest::parse(Some("q=model&limit=3")).unwrap();
            let (models, cached) = manager.search(&request).await.unwrap();
            assert!(!cached);
            assert_eq!(models.len(), RESULT_LIMIT);
            assert_eq!(&*models[0].id, "owner/model-0");
            assert_eq!(models[0].gated, Some(true));
            let request = SearchRequest::parse(Some("q=model&limit=8")).unwrap();
            let (same_models, cached) = manager.search(&request).await.unwrap();
            assert!(cached);
            assert!(Rc::ptr_eq(&models, &same_models));
            let sent = server.join().unwrap();
            let target = sent.lines().next().unwrap();
            assert!(target.starts_with("GET /api/models?"));
            assert!(target.contains("search=model"));
            assert!(target.contains("limit=8"));
            assert!(!target.contains("config=") || target.contains("config=false"));
            assert!(!manager.state.borrow().busy);
        });
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn repository_tree_is_shallow_bounded_and_cached() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let entries:Vec<_>=(0..260).map(|index|json!({"type":"file","oid":"blob","path":format!("weights/part-{index}.safetensors"),"size":123,"lfs":null})).collect();
            let (manager,server)=mock_hub("200 OK",serde_json::to_string(&entries).unwrap());
            let (first,truncated)=manager.tree("owner/model","commit","weights").await.unwrap();
            assert_eq!(first.len(),256);assert!(truncated);
            let (same,again)=manager.tree("owner/model","commit","weights").await.unwrap();
            assert!(again);assert!(Rc::ptr_eq(&first,&same));
            let request=server.join().unwrap();
            let target=request.lines().next().unwrap();
            assert!(target.contains("/api/models/owner/model/tree/commit/weights"));
            assert!(!target.contains("recursive=true"));
            assert!(!manager.state.borrow().busy);
        });
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn copied_hub_urls_browse_through_the_configured_client_and_keep_revision() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            for (url, revision, folder, target) in [
                (
                    "https://huggingface.co/owner/model/",
                    "main",
                    "weights",
                    "/api/models/owner/model/tree/main",
                ),
                (
                    "https://huggingface.co/owner/model/tree/release/weights/?view=files",
                    "release",
                    "weights/nested",
                    "/api/models/owner/model/tree/release/weights",
                ),
            ] {
                let entries = json!([{"type":"directory", "oid":"tree", "path":folder}]);
                let (manager, server) = mock_hub("200 OK", entries.to_string());
                let input = source_completion::Query::parse(Some(&format!("q={url}&scope=hub"))).unwrap();
                let (items, truncated) = manager.complete(&input).await.unwrap();
                assert!(!truncated);
                assert_eq!(items.len(), 1);
                assert_eq!(items[0]["source"], "https://hf.co/models/owner/model");
                assert_eq!(items[0]["revision"], revision);
                assert_eq!(items[0]["subfolder"], folder);
                assert_eq!(
                    items[0]["value"],
                    format!("https://hf.co/models/owner/model/tree/{revision}/{folder}/")
                );
                let request = server.join().unwrap();
                assert!(request.lines().next().unwrap().contains(target));
            }
        });
    }

    #[cfg(feature = "hf-hub")]
    #[test]
    fn upstream_rate_limit_is_redacted_and_pauses_new_queries_without_retrying() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let (manager, server) = mock_hub("429 Too Many Requests", "private-upstream-body".into());
            let request = SearchRequest::parse(Some("q=qwen")).unwrap();
            let error = manager.search(&request).await.unwrap_err();
            assert_eq!(error.error.code, "hub_search_rate_limited");
            assert_eq!(error.retry_after, Some(60));
            let response = error.response();
            assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(response.headers()[hyper::header::RETRY_AFTER], "60");
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["retry_after_seconds"], 60);
            assert!(!String::from_utf8_lossy(&bytes).contains("private-upstream-body"));
            let request = SearchRequest::parse(Some("q=other")).unwrap();
            let error = manager.search(&request).await.unwrap_err();
            assert_eq!(error.error.code, "hub_search_rate_limited");
            assert!(!manager.state.borrow().busy);
            server.join().unwrap();
        });
    }
}
