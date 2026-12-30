//! A metadata-only acquisition plan. No tensor file is fetched during inspection.
use super::*;
#[cfg(any(feature = "hf-hub", test))]
use std::collections::{
    BTreeMap,
    BTreeSet,
};

#[cfg(any(feature = "hf-hub", test))]
pub(super) use profiles::models::LIBRARY_FILE_LIMIT as FILE_LIMIT;
#[cfg(any(feature = "hf-hub", test))]
const ADAPTER_INDEX: &str = "adapter_model.safetensors.index.json";
#[cfg(feature = "hf-hub")]
const JSON_LIMIT: usize = 4 * 1024 * 1024;
#[cfg(feature = "hf-hub")]
const JSON_TOTAL_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    pub source: String,
    pub revision: Option<String>,
    pub subfolder: Option<String>,
    pub file: Option<String>,
}

/// Retain selector presence until alias matching. An omitted revision can
/// replay a pin; an explicit `main` must match the requested or pinned ref.
pub(crate) struct Source {
    pub(super) from_url: bool,
    pub repository: String,
    pub revision: Option<String>,
    pub subfolder: Option<String>,
    pub file: Option<String>,
}
impl Source {
    pub fn parse(request: &Request) -> Result<Self, ApiError> {
        match Self::url(request)? {
            Some(source) => Ok(source),
            None => Self::bare(request),
        }
    }

    pub(super) fn url(request: &Request) -> Result<Option<Self>, ApiError> {
        let source = request.source.trim();
        if source.len() > pretrained::MAX_SOURCE_BYTES || source.chars().any(char::is_control) {
            return Err(ApiError::invalid(
                "source",
                "use a repository source of at most 4096 bytes",
            ));
        }
        let Some(url) =
            pretrained::HubReference::resolve_url(source, request.revision.as_deref(), request.subfolder.as_deref())
                .map_err(|error| ApiError::source_field("source", error))?
        else {
            return Ok(None);
        };
        Self {
            from_url: true,
            repository: url.repository.into(),
            revision: url.revision.map(Into::into),
            subfolder: url
                .subfolder
                .map(Into::into)
                .or_else(|| source.split(['?', '#']).next()?.ends_with('/').then(String::new)),
            file: url.file.map(Into::into),
        }
        .select(request.file.as_deref())
        .map(Some)
    }

    pub(super) fn bare(request: &Request) -> Result<Self, ApiError> {
        let source = request.source.trim();
        let (repository, suffix) = hub_parts(source)?;
        let folder = source.ends_with('/');
        Self {
            from_url: false,
            repository: repository.into(),
            revision: request.revision.clone(),
            subfolder: request
                .subfolder
                .clone()
                .or_else(|| folder.then(|| suffix.strip_suffix('/').unwrap_or_default().into())),
            file: (!suffix.is_empty() && !folder).then(|| suffix.into()),
        }
        .select(request.file.as_deref())
    }

    fn select(mut self, explicit: Option<&str>) -> Result<Self, ApiError> {
        let folder = self.subfolder();
        if !folder.is_empty() {
            relative(folder)?;
        }
        if let Some(file) = explicit.or(self.file.as_deref()) {
            relative(file)?;
            if !folder.is_empty() {
                return Err(ApiError::invalid("source", "choose a repository file or a folder"));
            }
            if self.file.as_deref().is_some_and(|embedded| file != embedded) {
                return Err(ApiError::invalid(
                    "file",
                    "file selection conflicts with the source path",
                ));
            }
        }
        if self.file.is_none() {
            self.file = explicit.map(Into::into);
        }
        if !pretrained::is_revision(self.revision()) {
            return Err(ApiError::invalid(
                "revision",
                "use a revision of 1 to 256 bytes without control characters",
            ));
        }
        Ok(self)
    }
    pub fn revision(&self) -> &str {
        self.revision.as_deref().unwrap_or("main")
    }
    pub fn subfolder(&self) -> &str {
        self.subfolder.as_deref().unwrap_or_default()
    }
    #[cfg(feature = "hf-hub")]
    pub fn key(&self, revision: &str) -> Box<str> {
        serde_json::to_string(&(&self.repository, revision, self.subfolder(), &self.file))
            .expect("source strings")
            .into()
    }
}

#[cfg(any(feature = "hf-hub", test))]
#[derive(Clone, Serialize)]
pub(crate) struct File {
    pub path: String,
    pub bytes: u64,
    pub kind: &'static str,
    pub group: String,
    pub cached: bool,
    pub selected: bool,
}

#[cfg(any(feature = "hf-hub", test))]
#[derive(Clone, Serialize)]
pub(crate) struct Group {
    pub id: String,
    pub label: String,
    pub files: Box<[String]>,
    pub entrypoint: String,
    pub entrypoint_kind: &'static str,
    pub suggested: bool,
}

#[cfg(any(feature = "hf-hub", test))]
#[derive(Clone, Serialize)]
pub(crate) struct Inspection {
    pub source: String,
    pub revision: String,
    pub requested_revision: String,
    pub subfolder: String,
    pub files: Box<[File]>,
    pub groups: Box<[Group]>,
    pub selected_files: Box<[String]>,
    pub entrypoint: Option<String>,
    pub entrypoint_kind: Option<&'static str>,
    pub requires_selection: bool,
    pub reason: String,
    pub total_bytes: u64,
    pub truncated: bool,
}

#[cfg(any(feature = "hf-hub", test))]
impl Inspection {
    /// Explicit selections never widen into a whole-repository acquisition.
    pub fn selection(
        &self,
        files: Option<&[String]>,
        entrypoint: Option<&str>,
        kind: Option<LibraryKind>,
    ) -> Result<LibrarySource, ApiError> {
        let collection = kind == Some(LibraryKind::Directory);
        let chosen = match files {
            Some(files) if !files.is_empty() && files.len() <= FILE_LIMIT => files,
            Some(_) => return Err(ApiError::invalid("files", "select between 1 and 4096 repository files")),
            None if !self.requires_selection => &self.selected_files,
            None => {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    "library_selection_required",
                    self.reason.clone(),
                ));
            }
        };
        let mut unique = BTreeSet::new();
        let mut required = Vec::with_capacity(chosen.len());
        for path in chosen {
            relative(path)?;
            if !unique.insert(path.as_str()) {
                return Err(ApiError::invalid("files", "select each file once"));
            }
            let file =
                self.files.iter().find(|file| file.path == *path).ok_or_else(|| {
                    ApiError::invalid("files", format!("file was not found in this inspection: {path}"))
                })?;
            required.push(profiles::models::LibraryFile {
                path: path.as_str().into(),
                bytes: file.bytes,
            });
        }
        required.sort_by(|left, right| left.path.cmp(&right.path));
        let inferred = (files.is_none())
            .then_some(self.entrypoint.as_deref())
            .flatten()
            .or_else(|| (chosen.len() == 1).then(|| chosen[0].as_str()));
        let entrypoint = entrypoint
            .or(collection.then_some(self.subfolder.as_str()))
            .or(inferred)
            .ok_or_else(|| ApiError::invalid("entrypoint", "choose the file or directory this alias should open"))?;
        if !entrypoint.is_empty() {
            relative(entrypoint)?;
        }
        let is_file = unique.contains(entrypoint);
        let kind = kind.unwrap_or(if is_file { LibraryKind::File } else { LibraryKind::Model });
        if matches!(kind, LibraryKind::Model | LibraryKind::Adapter) {
            let sharded = if is_file {
                filename(entrypoint) == ADAPTER_INDEX
            } else {
                let index = join(entrypoint, ADAPTER_INDEX);
                !unique.contains(join(entrypoint, clumsy_nn::peft::WEIGHTS).as_str())
                    && (unique.contains(index.as_str())
                        || kind == LibraryKind::Adapter && self.files.iter().any(|file| file.path == index))
            };
            if sharded {
                return Err(ApiError::invalid(
                    "files",
                    "sharded adapters cannot be loaded; select adapter_model.safetensors or use an asset collection",
                ));
            }
        }
        if collection && is_file {
            return Err(ApiError::invalid("entrypoint", "an asset collection opens a directory"));
        }
        if kind == LibraryKind::File && !is_file {
            return Err(ApiError::invalid(
                "entrypoint",
                "choose the file this asset alias should open",
            ));
        }
        if collection
            && !entrypoint.is_empty()
            && chosen.iter().any(|path| !path.starts_with(&format!("{entrypoint}/")))
        {
            return Err(ApiError::invalid(
                "entrypoint",
                "the asset collection directory must contain every selected file",
            ));
        }
        if !is_file {
            if !entrypoint.is_empty() && !chosen.iter().any(|path| path.starts_with(&format!("{entrypoint}/"))) {
                return Err(ApiError::invalid(
                    "entrypoint",
                    "the alias directory must contain selected files",
                ));
            }
            if !collection && chosen.iter().any(|path| path.ends_with(".gguf")) {
                return Err(ApiError::invalid(
                    "entrypoint",
                    "choose the GGUF file this alias should open",
                ));
            }
        }
        for path in chosen.iter().filter(|path| !collection && path.ends_with(".gguf")) {
            for sibling in gguf_files(path)? {
                if !unique.contains(sibling.as_str()) {
                    return Err(ApiError::invalid(
                        "files",
                        format!("the selected GGUF split also needs {sibling}"),
                    ));
                }
            }
        }
        Ok(LibrarySource {
            kind,
            file: is_file.then(|| entrypoint.into()),
            files: required.into_boxed_slice(),
            entrypoint: entrypoint.into(),
            requested_revision: self.requested_revision.as_str().into(),
        })
    }
}

#[cfg(any(feature = "hf-hub", test))]
fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(parent, _)| parent)
}
#[cfg(any(feature = "hf-hub", test))]
fn filename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}
#[cfg(feature = "hf-hub")]
fn within(path: &str, folder: &str) -> bool {
    folder.is_empty() || path.starts_with(&format!("{folder}/"))
}
#[cfg(any(feature = "hf-hub", test))]
fn join(folder: &str, name: &str) -> String {
    if folder.is_empty() {
        name.into()
    } else {
        format!("{folder}/{name}")
    }
}
#[cfg(any(feature = "hf-hub", test))]
fn kind(path: &str) -> &'static str {
    let name = filename(path);
    if name.ends_with(".index.json") {
        "index"
    } else if name.ends_with(".safetensors")
        || name.ends_with(".gguf")
        || name.ends_with(".bin")
        || name.ends_with(".pt")
        || name.ends_with(".pth")
    {
        "weights"
    } else if name.contains("tokenizer")
        || matches!(
            name,
            "vocab.json"
                | "merges.txt"
                | "spiece.model"
                | "sentencepiece.bpe.model"
                | "added_tokens.json"
                | "special_tokens_map.json"
                | "chat_template.jinja"
        )
    {
        "tokenizer"
    } else if name.ends_with("config.json") || name == "model_index.json" {
        "config"
    } else {
        "other"
    }
}
#[cfg(any(feature = "hf-hub", test))]
fn auxiliary(path: &str) -> bool {
    let name = filename(path);
    matches!(kind(path), "config" | "tokenizer") || name.ends_with(".jinja")
}

#[cfg(any(feature = "hf-hub", test))]
fn gguf_files(path: &str) -> Result<Vec<String>, ApiError> {
    if let Some(split) = clumsy_transformer::pretrained::GgufSplit::select(path) {
        let paths = split
            .filenames()
            .map_err(|error| ApiError::invalid("file", error.to_string()))?;
        if paths.len() > FILE_LIMIT {
            return Err(ApiError::invalid(
                "file",
                "GGUF split exceeds the 4096-file selection limit",
            ));
        }
        paths
            .map(|path| {
                path.into_os_string()
                    .into_string()
                    .map_err(|_| ApiError::invalid("file", "GGUF paths must be UTF-8"))
            })
            .collect()
    } else {
        Ok(vec![path.into()])
    }
}
/// Classify declared checkpoint inventories, keeping unrelated components visible.
#[cfg(any(feature = "hf-hub", test))]
fn classify(
    source: &Source,
    revision: String,
    mut files: Vec<File>,
    indexes: BTreeMap<String, Box<[Box<str>]>>,
    truncated: bool,
) -> Result<Inspection, ApiError> {
    files.sort_by(|left, right| left.path.cmp(&right.path));
    let paths: BTreeSet<_> = files.iter().map(|file| file.path.as_str()).collect();
    let mut groups = Vec::new();
    let mut grouped = BTreeSet::new();
    for file in &files {
        let name = filename(&file.path);
        if !matches!(name, "config.json" | clumsy_nn::peft::CONFIG) {
            continue;
        }
        let folder = parent(&file.path);
        let bases: &[&str] = if name == clumsy_nn::peft::CONFIG {
            &["adapter_model"]
        } else {
            &["model", "diffusion_pytorch_model"]
        };
        for base in bases {
            let index = join(folder, &format!("{base}.safetensors.index.json"));
            let weights = join(folder, &format!("{base}.safetensors"));
            let mut selected = BTreeSet::new();
            if let Some(shards) = indexes.get(&index) {
                selected.insert(index.clone());
                for shard in shards.iter() {
                    selected.insert(join(folder, shard));
                }
            } else if paths.contains(weights.as_str()) {
                selected.insert(weights);
            } else {
                continue;
            }
            if !selected.iter().all(|path| paths.contains(path.as_str())) {
                continue;
            }
            for sibling in files
                .iter()
                .filter(|sibling| parent(&sibling.path) == folder && auxiliary(&sibling.path))
            {
                selected.insert(sibling.path.clone());
            }
            for path in &selected {
                grouped.insert(path.clone());
            }
            groups.push(Group {
                id: format!("checkpoint:{folder}:{base}"),
                label: if folder.is_empty() {
                    "Root checkpoint".into()
                } else {
                    format!("{folder} checkpoint")
                },
                files: selected.into_iter().collect(),
                entrypoint: folder.into(),
                entrypoint_kind: "directory",
                suggested: false,
            });
        }
    }
    for file in files.iter().filter(|file| file.path.ends_with(".gguf")) {
        if grouped.contains(&file.path) {
            continue;
        }
        // Grouping is a suggestion. A custom companion layout remains an
        // explicit asset collection even when it is not a standard GGUF set.
        let Ok(selected) = gguf_files(&file.path) else {
            continue;
        };
        if !selected.iter().all(|path| paths.contains(path.as_str())) {
            continue;
        }
        for path in &selected {
            grouped.insert(path.clone());
        }
        groups.push(Group {
            id: format!("gguf:{}", file.path),
            label: filename(&file.path).into(),
            files: selected.into_boxed_slice(),
            entrypoint: file.path.clone(),
            entrypoint_kind: "file",
            suggested: false,
        });
    }
    let independent_weights = files
        .iter()
        .any(|file| file.kind == "weights" && !grouped.contains(&file.path));
    let automatic = !truncated && groups.len() == 1 && !independent_weights && groups[0].entrypoint_kind == "directory";
    let exact = source.file.as_ref().map(|file| {
        groups
            .iter()
            .position(|group| group.files.iter().any(|path| path == file))
    });
    let (selected_files, entrypoint, entrypoint_kind, requires_selection, reason) = if let Some(file) = &source.file {
        if !paths.contains(file.as_str()) {
            return Err(ApiError::invalid(
                "file",
                "selected file does not exist in this revision",
            ));
        }
        let selected = if file.ends_with(".gguf") {
            let members = gguf_files(file)?;
            if !members.iter().all(|member| paths.contains(member.as_str())) {
                return Err(ApiError::invalid(
                    "file",
                    "one or more numbered GGUF parts are missing from the repository",
                ));
            }
            members
        } else {
            vec![file.clone()]
        };
        if let Some(Some(index)) = exact {
            groups[index].suggested = true;
        }
        (
            selected,
            Some(file.clone()),
            Some("file"),
            false,
            "The alias opens this exact file; numbered GGUF parts are acquired together.".into(),
        )
    } else if automatic {
        groups[0].suggested = true;
        (groups[0].files.to_vec(),Some(groups[0].entrypoint.clone()),Some("directory"),false,
            "A conventional checkpoint was found. Only its declared weights, configuration and tokenizer assets are selected.".into())
    } else {
        let reason = if truncated {
            "The metadata listing reached 4096 entries. Choose a smaller repository folder or explicitly select visible files."
        } else if groups.len() > 1 || independent_weights {
            "This repository contains multiple components or weight choices. Select the files to acquire and the file or directory this alias should open."
        } else {
            "Choose the files to acquire and the file or directory this alias should open."
        };
        (Vec::new(), None, None, true, reason.into())
    };
    let selected: BTreeSet<_> = selected_files.iter().map(String::as_str).collect();
    let mut total_bytes = 0u64;
    for file in &mut files {
        file.selected = selected.contains(file.path.as_str());
        if file.selected {
            total_bytes = total_bytes
                .checked_add(file.bytes)
                .ok_or_else(|| ApiError::invalid("files", "selected byte count overflow"))?;
        }
    }
    Ok(Inspection {
        source: source.repository.clone(),
        revision,
        requested_revision: source.revision().into(),
        subfolder: source.subfolder().into(),
        files: files.into_boxed_slice(),
        groups: groups.into_boxed_slice(),
        selected_files: selected_files.into_boxed_slice(),
        entrypoint,
        entrypoint_kind,
        requires_selection,
        reason,
        total_bytes,
        truncated,
    })
}

#[cfg(feature = "hf-hub")]
pub(crate) async fn fetch(client: &hf_hub::HFClient, source: &Source) -> Result<Inspection, hub_search::SearchError> {
    use futures_util::TryStreamExt;
    use hub_search::SearchError;
    let (owner, name) = source.repository.split_once('/').expect("validated repository");
    let repo = client.model(owner, name);
    let revision = repo
        .info()
        .revision(source.revision().to_owned())
        .send()
        .await
        .map_err(SearchError::upstream)?
        .sha
        .ok_or_else(|| {
            SearchError::from_api(ApiError::invalid(
                "revision",
                "repository metadata did not include a commit",
            ))
        })?;
    let mut files = Vec::new();
    let mut truncated = false;
    let mut accept = |entry| -> Result<(), SearchError> {
        if let hf_hub::repository::RepoTreeEntry::File { path, size, .. } = entry {
            relative(&path).map_err(SearchError::from_api)?;
            if !within(&path, source.subfolder()) {
                return Err(SearchError::from_api(ApiError::invalid(
                    "source",
                    "Hub returned a path outside the requested folder",
                )));
            }
            files.push(File {
                kind: kind(&path),
                group: parent(&path).into(),
                path,
                bytes: size,
                cached: false,
                selected: false,
            });
        }
        Ok(())
    };
    if let Some(file) = &source.file {
        let selected = if file.ends_with(".gguf") {
            gguf_files(file).map_err(SearchError::from_api)?
        } else {
            vec![file.clone()]
        };
        let entries = repo
            .get_paths_info()
            .paths(selected)
            .revision(revision.clone())
            .send()
            .await
            .map_err(SearchError::upstream)?;
        for entry in entries {
            accept(entry)?;
        }
    } else {
        let listing = repo
            .list_tree()
            .revision(revision.clone())
            .maybe_path_in_repo(source.subfolder.clone().filter(|folder| !folder.is_empty()))
            .recursive(true)
            .limit(FILE_LIMIT + 1)
            .send()
            .map_err(SearchError::upstream)?;
        futures_util::pin_mut!(listing);
        let mut count = 0usize;
        while let Some(entry) = listing.try_next().await.map_err(SearchError::upstream)? {
            if count == FILE_LIMIT {
                truncated = true;
                break;
            }
            count += 1;
            accept(entry)?;
        }
    }
    drop(accept);
    let mut indexes = BTreeMap::new();
    let mut json_bytes = 0usize;
    if source.file.is_none() {
        for file in &files {
            let name = filename(&file.path);
            // Only read indexes understood by a loader. PEFT opens the single
            // weights file; an adapter index and its shards are raw assets.
            if !matches!(
                name,
                "model.safetensors.index.json"
                    | "diffusion_pytorch_model.safetensors.index.json"
                    | "config.json"
                    | clumsy_nn::peft::CONFIG
            ) {
                continue;
            }
            if file.bytes > JSON_LIMIT as u64 || json_bytes.saturating_add(file.bytes as usize) > JSON_TOTAL_LIMIT {
                truncated = true;
                continue;
            }
            let (length, mut stream) = repo
                .download_file_stream()
                .filename(file.path.clone())
                .revision(revision.clone())
                .send()
                .await
                .map_err(SearchError::upstream)?;
            if length.is_some_and(|length| length > JSON_LIMIT as u64) {
                return Err(SearchError::from_api(ApiError::invalid(
                    "source",
                    "repository JSON exceeds the 4 MiB inspection bound",
                )));
            }
            let mut bytes = Vec::new();
            while let Some(chunk) = stream.try_next().await.map_err(SearchError::upstream)? {
                if bytes.len().saturating_add(chunk.len()) > JSON_LIMIT
                    || json_bytes.saturating_add(chunk.len()) > JSON_TOTAL_LIMIT
                {
                    return Err(SearchError::from_api(ApiError::invalid(
                        "source",
                        "repository JSON exceeds the inspection byte bound",
                    )));
                }
                json_bytes += chunk.len();
                bytes.extend_from_slice(&chunk);
            }
            if name.ends_with(".index.json") {
                let shards = clumsy_nn::SourceArchive::shard_filenames(&bytes).map_err(|error| {
                    SearchError::from_api(ApiError::invalid("source", format!("invalid shard index: {error}")))
                })?;
                indexes.insert(file.path.clone(), shards);
            } else {
                let value: Value = serde_json::from_slice(&bytes).map_err(|_| {
                    SearchError::from_api(ApiError::invalid(
                        "source",
                        "repository configuration is not valid JSON",
                    ))
                })?;
                if !value.is_object() {
                    return Err(SearchError::from_api(ApiError::invalid(
                        "source",
                        "repository configuration must be an object",
                    )));
                }
            }
        }
    }
    classify(source, revision, files, indexes, truncated).map_err(SearchError::from_api)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_urls_normalize_before_inspection_and_keep_explicit_selectors_honest() {
        for (url, revision, folder, file) in [
            (
                "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                "main",
                "",
                None,
            ),
            (
                "https://huggingface.co/org/repo/tree/release/vae/",
                "release",
                "vae",
                None,
            ),
            (
                "https://huggingface.co/org/repo/blob/feature%2Fgguf/Q4.gguf?download=true",
                "feature/gguf",
                "",
                Some("Q4.gguf"),
            ),
        ] {
            let request = Request {
                source: url.into(),
                revision: None,
                subfolder: None,
                file: None,
            };
            let source = Source::parse(&request).unwrap();
            assert!(!source.repository.contains("://"));
            assert_eq!(source.revision(), revision);
            assert_eq!(source.subfolder(), folder);
            assert_eq!(source.file.as_deref(), file);
        }
        let mut request = Request {
            source: "https://huggingface.co/org/repo/resolve/release/Q4.gguf".into(),
            revision: Some("main".into()),
            subfolder: None,
            file: None,
        };
        assert!(
            Source::parse(&request).is_err(),
            "an explicit revision must not redirect a URL"
        );
        request.revision = Some("release".into());
        assert_eq!(Source::parse(&request).unwrap().file.as_deref(), Some("Q4.gguf"));
        request.file = Some("Q8.gguf".into());
        assert!(Source::parse(&request).is_err());
        request.file = None;
        request.subfolder = Some("other".into());
        assert!(Source::parse(&request).is_err());
        request.source = "https://example.com/org/repo".into();
        assert!(Source::parse(&request).is_err());
    }

    fn source() -> Source {
        Source {
            from_url: false,
            repository: "org/model".into(),
            revision: None,
            subfolder: None,
            file: None,
        }
    }
    fn files(paths: &[&str]) -> Vec<File> {
        paths
            .iter()
            .map(|path| File {
                path: (*path).into(),
                bytes: 10,
                kind: kind(path),
                group: parent(path).into(),
                cached: false,
                selected: false,
            })
            .collect()
    }
    #[test]
    fn canonical_checkpoint_selects_declared_shards_and_assets() {
        let index = BTreeMap::from([(
            "model.safetensors.index.json".into(),
            vec![Box::from("part-a.safetensors"), Box::from("part-b.safetensors")].into_boxed_slice(),
        )]);
        let inspection = classify(
            &source(),
            "commit".into(),
            files(&[
                "README.md",
                "config.json",
                "tokenizer.json",
                "model.safetensors.index.json",
                "part-a.safetensors",
                "part-b.safetensors",
            ]),
            index,
            false,
        )
        .unwrap();
        assert!(!inspection.requires_selection);
        assert_eq!(inspection.total_bytes, 50);
        assert!(!inspection.selected_files.iter().any(|path| path == "README.md"));
        assert_eq!(inspection.selection(None, None, None).unwrap().entrypoint.as_ref(), "");
    }
    #[test]
    fn nested_speech_component_requires_explicit_multi_selection() {
        let inspection = classify(
            &source(),
            "commit".into(),
            files(&[
                "config.json",
                "model.safetensors",
                "speech_tokenizer/config.json",
                "speech_tokenizer/model.safetensors",
            ]),
            BTreeMap::new(),
            false,
        )
        .unwrap();
        assert!(inspection.requires_selection);
        assert_eq!(inspection.groups.len(), 2);
        assert!(inspection.selection(None, None, None).is_err());
        let selected = inspection
            .files
            .iter()
            .map(|file| file.path.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            inspection
                .selection(Some(&selected), Some(""), None)
                .unwrap()
                .files
                .len(),
            4
        );
    }
    #[test]
    fn variants_require_an_explicit_file_binding_and_keep_exact_selection() {
        let inspection = classify(
            &source(),
            "commit".into(),
            files(&["a.gguf", "b.gguf"]),
            BTreeMap::new(),
            false,
        )
        .unwrap();
        assert!(inspection.requires_selection);
        let selected = vec!["a.gguf".into(), "b.gguf".into()];
        assert!(inspection.selection(Some(&selected), Some(""), None).is_err());
        let selection = inspection.selection(Some(&selected), Some("b.gguf"), None).unwrap();
        assert_eq!(selection.file.as_deref(), Some("b.gguf"));
        assert_eq!(selection.files.len(), 2);
    }

    #[test]
    fn asset_collections_keep_custom_companions_without_claiming_a_gguf_loader() {
        let names = ["Qwen-00001-of-00002.gguf", "ngram/Qwen-ngram-Q8_0.gguf"];
        let inspection = classify(&source(), "commit".into(), files(&names), BTreeMap::new(), false).unwrap();
        let selected: Vec<_> = names.iter().map(|path| (*path).to_owned()).collect();
        let collection = inspection
            .selection(Some(&selected), None, Some(LibraryKind::Directory))
            .unwrap();
        assert_eq!(collection.kind, LibraryKind::Directory);
        assert_eq!(collection.entrypoint.as_ref(), "");
        assert!(collection.file.is_none());
        assert_eq!(collection.files.len(), 2);
        for kind in [LibraryKind::File, LibraryKind::Model, LibraryKind::Adapter] {
            assert!(
                inspection
                    .selection(Some(&selected), Some(names[0]), Some(kind))
                    .is_err(),
                "{kind:?} must retain standard split closure"
            );
        }
        assert!(
            inspection
                .selection(Some(&selected), Some(names[0]), Some(LibraryKind::Directory))
                .is_err()
        );
        assert!(
            inspection
                .selection(Some(&selected), Some("ngram"), Some(LibraryKind::Directory))
                .is_err()
        );
        let mut exact = source();
        exact.file = Some(names[0].into());
        assert!(classify(&exact, "commit".into(), files(&names), BTreeMap::new(), false).is_err());
    }

    #[test]
    fn asset_collection_defaults_to_the_inspected_folder_and_preserves_adapter_kind() {
        let mut folder = source();
        folder.subfolder = Some("parts".into());
        let inspection = classify(
            &folder,
            "commit".into(),
            files(&["parts/a.safetensors", "parts/b.safetensors"]),
            BTreeMap::new(),
            false,
        )
        .unwrap();
        let selected = vec!["parts/a.safetensors".into(), "parts/b.safetensors".into()];
        let collection = inspection
            .selection(Some(&selected), None, Some(LibraryKind::Directory))
            .unwrap();
        assert_eq!(collection.entrypoint.as_ref(), "parts");
        assert!(
            inspection
                .selection(Some(&selected), Some("parts"), Some(LibraryKind::File))
                .is_err()
        );
        let adapter = inspection
            .selection(Some(&selected), Some("parts"), Some(LibraryKind::Adapter))
            .unwrap();
        assert_eq!(adapter.kind, LibraryKind::Adapter);
        assert_eq!(adapter.entrypoint.as_ref(), "parts");
    }

    #[test]
    fn numbered_gguf_selection_keeps_siblings_without_requiring_a_decoder() {
        let names = [
            "weights/model-00001-of-00003.gguf",
            "weights/model-00002-of-00003.gguf",
            "weights/model-00003-of-00003.gguf",
        ];
        let mut source = source();
        source.file = Some(names[1].into());
        let inspection = classify(&source, "commit".into(), files(&names), BTreeMap::new(), false).unwrap();
        assert_eq!(inspection.selected_files.as_ref(), names);
        assert_eq!(inspection.selection(None, None, None).unwrap().files.len(), 3);
        assert!(
            inspection
                .selection(Some(&[names[1].into()]), Some(names[1]), None)
                .is_err()
        );
    }
}
