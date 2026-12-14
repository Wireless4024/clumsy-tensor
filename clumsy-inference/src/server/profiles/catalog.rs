//! Discovery hints are independent of deployment preferences and load admission.
//! A recorded location never redirects an explicit acquisition or load request.
use super::*;

const CATALOG_FORMAT: &str = "clumsy.inference.catalog.v1";
const CATALOG_FILE: &str = "catalog.json";
const MAX_LOCATIONS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SourceRequest {
    pub model: String,
    pub revision: Option<String>,
    pub subfolder: Option<String>,
    pub chat_assets: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    #[serde(default)]
    pub offline: bool,
    /// PEFT LoRA adapter applied to the model, named like a model source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// Hub revision of the adapter: the one a request names, or the commit a
    /// registered source was pinned to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_revision: Option<String>,
}

/// Adapter requests carry no separate subfolder selector. A copied folder URL
/// selects the ordinary PEFT factor file within that folder.
pub(super) fn normalize_adapter(
    identifier: Option<&str>,
    revision: Option<&str>,
) -> Result<(Option<String>, Option<String>)> {
    let Some(identifier) = identifier else {
        return Ok((None, revision.map(str::to_owned)));
    };
    let Some(reference) = clumsy_transformer::pretrained::HubReference::parse_url(identifier)? else {
        return Ok((Some(identifier.to_owned()), revision.map(str::to_owned)));
    };
    ensure!(
        reference
            .file
            .as_deref()
            .is_none_or(|file| file.ends_with(".safetensors")),
        "an adapter file URL must select safetensors factors"
    );
    let source = match reference.subfolder.as_deref().filter(|folder| !folder.is_empty()) {
        Some(folder) => format!("{}/{folder}/{}", reference.repository, clumsy_nn::peft::WEIGHTS),
        None => reference.source().into_string(),
    };
    Ok((Some(source), reference.resolve_revision(revision)?.map(str::to_owned)))
}

/// Acquisition intent is resolved once. Retry keeps this snapshot rather than
/// re-reading preferences that may have changed since the original request.
#[derive(Clone, Serialize)]
pub(crate) struct Selection {
    pub model: String,
    pub revision: String,
    pub subfolder: String,
    pub chat_assets: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// Present exactly when an adapter is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_revision: Option<String>,
    pub profile_directory: Option<PathBuf>,
    #[serde(skip)]
    kind: SourceKind,
    #[serde(skip)]
    local_adapter: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    format: String,
    sources: Vec<Source>,
}
impl Catalog {
    fn read(directory: &Path) -> Result<Self> {
        let Some(json) = read_optional(&directory.join(CATALOG_FILE))? else {
            return Ok(Self {
                format: CATALOG_FORMAT.into(),
                sources: Vec::new(),
            });
        };
        let catalog: Self = serde_json::from_str(&json).context("parse source catalog")?;
        ensure!(catalog.format == CATALOG_FORMAT, "unsupported source catalog format");
        ensure!(
            catalog.sources.len() <= MAX_LOCATIONS,
            "source catalog exceeds {MAX_LOCATIONS} locations"
        );
        Ok(catalog)
    }
}

impl Selection {
    pub fn is_local(&self) -> bool {
        matches!(self.kind, SourceKind::Local)
    }

    /// The ID this source registers under when its request names none.
    pub fn default_id(&self) -> String {
        super::super::configuration::default_model_id(&self.model, self.adapter.as_deref())
    }

    pub fn resolve(root: Option<&Path>, request: &SourceRequest) -> Result<Self> {
        // Deployment selectors validate during deserialization. Read only the
        // source projection here so invalid device/KV/numerical preferences do
        // not prevent acquiring files that can be loaded with corrected settings.
        #[derive(Deserialize)]
        struct SourcePreferences {
            format: String,
            source: Option<Source>,
        }
        let reference = clumsy_transformer::pretrained::HubReference::parse_url(&request.model)?;
        let normalized = reference
            .as_ref()
            .map(clumsy_transformer::pretrained::HubReference::source);
        let identifier = normalized.as_deref().unwrap_or(&request.model);
        let key = profile_key(identifier)?;
        let directory = root.map(|root| root.join(key));
        let model = Path::new(identifier);
        let saved = if let Some(directory) = &directory {
            ensure_separate_profile(directory, model)?;
            let path = directory.join("settings.json");
            if let Some(json) = read_optional(&path)? {
                let saved: SourcePreferences = serde_json::from_str(&json)
                    .with_context(|| format!("parse source preferences {}", path.display()))?;
                ensure!(
                    saved.format == FORMAT,
                    "unsupported settings format {:?} in {}",
                    saved.format,
                    path.display()
                );
                saved.source
            } else {
                None
            }
        } else {
            None
        };
        let explicit_revision = match &reference {
            Some(reference) => reference.resolve_revision(request.revision.as_deref())?,
            None => request.revision.as_deref(),
        };
        let explicit_subfolder = match &reference {
            Some(reference) => reference.resolve_subfolder(request.subfolder.as_deref())?,
            None => request.subfolder.as_deref(),
        };
        let revision = explicit_revision
            .map(str::to_owned)
            .or_else(|| saved.as_ref().and_then(|source| source.revision.clone()))
            .unwrap_or_else(|| "main".into());
        let subfolder = explicit_subfolder
            .map(str::to_owned)
            .or_else(|| saved.as_ref().and_then(|source| source.subfolder.clone()))
            .unwrap_or_default();
        ensure!(!revision.is_empty(), "revision must not be empty");
        ensure!(
            subfolder.is_empty()
                || (!subfolder.contains('\\')
                    && Path::new(&subfolder)
                        .components()
                        .all(|part| matches!(part, Component::Normal(_)))),
            "subfolder must be relative without parent traversal"
        );
        let checkpoint_file =
            model.is_file() || (!model.is_dir() && identifier.ends_with(".gguf") && identifier.split('/').count() > 2);
        ensure!(
            !checkpoint_file || subfolder.is_empty(),
            "a checkpoint file cannot have a subfolder"
        );
        if let Some(directory) = &directory
            && model.is_dir()
            && !subfolder.is_empty()
        {
            ensure_separate_profile(directory, &model.join(&subfolder))?;
        }
        ensure!(
            request
                .adapter
                .as_ref()
                .is_none_or(|adapter| !adapter.trim().is_empty()),
            "adapter source must not be empty"
        );
        ensure!(
            request.adapter.is_some() || request.adapter_revision.is_none(),
            "an adapter revision requires an adapter"
        );
        let (adapter, adapter_revision) =
            normalize_adapter(request.adapter.as_deref(), request.adapter_revision.as_deref())?;
        let adapter_revision = adapter
            .as_ref()
            .map(|_| adapter_revision.unwrap_or_else(|| "main".into()));
        ensure!(
            adapter_revision.as_ref().is_none_or(|revision| !revision.is_empty()),
            "adapter revision must not be empty"
        );
        Ok(Self {
            model: identifier.to_owned(),
            revision,
            subfolder,
            chat_assets: request.chat_assets.clone(),
            cache_dir: request.cache_dir.clone(),
            offline: request.offline,
            local_adapter: adapter.as_ref().is_some_and(|adapter| Path::new(adapter).exists()),
            adapter,
            adapter_revision,
            profile_directory: directory,
            kind: if model.is_dir() || model.is_file() {
                SourceKind::Local
            } else {
                SourceKind::Hub
            },
        })
    }

    /// Capture acquisition intent without derived profile paths or source kinds.
    /// Explicit revision and subfolder keep later profile edits out of retries.
    /// An adapter keeps the revision this selection names, `main` when it names none.
    /// Local paths retain their meaning after a restart from another directory;
    /// prefixing the current directory preserves symlinks and parent components.
    pub fn request(&self) -> Result<SourceRequest> {
        fn absolute(path: &Path) -> Result<PathBuf> {
            if path.is_absolute() {
                Ok(path.to_path_buf())
            } else {
                Ok(std::env::current_dir()
                    .context("capture acquisition directory")?
                    .join(path))
            }
        }
        let model = if matches!(&self.kind, SourceKind::Local) {
            absolute(Path::new(&self.model))?
                .into_os_string()
                .into_string()
                .map_err(|_| anyhow::anyhow!("local model source is not UTF-8"))?
        } else {
            self.model.clone()
        };
        let adapter = match &self.adapter {
            Some(adapter) if self.local_adapter => Some(
                absolute(Path::new(adapter))?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("local adapter source is not UTF-8"))?,
            ),
            adapter => adapter.clone(),
        };
        Ok(SourceRequest {
            model,
            revision: Some(self.revision.clone()),
            subfolder: Some(self.subfolder.clone()),
            chat_assets: self.chat_assets.as_deref().map(absolute).transpose()?,
            cache_dir: self.cache_dir.as_deref().map(absolute).transpose()?,
            offline: self.offline,
            adapter,
            adapter_revision: self.adapter_revision.clone(),
        })
    }

    /// Only source hints are persisted. Device/placement/sampling preferences,
    /// cache directories and invocation-only chat overrides remain untouched.
    pub fn remember(&self) -> Result<()> {
        let Some(directory) = &self.profile_directory else {
            return Ok(());
        };
        // Recheck the write boundary even for a retry after filesystem changes.
        let model = Path::new(&self.model);
        ensure_separate_profile(directory, model)?;
        if model.is_dir() && !self.subfolder.is_empty() {
            ensure_separate_profile(directory, &model.join(&self.subfolder))?;
        }
        let mut catalog = Catalog::read(directory)?;
        let source = Source {
            kind: self.kind.clone(),
            id: self.model.clone(),
            revision: Some(self.revision.clone()),
            subfolder: Some(self.subfolder.clone()),
        };
        if catalog.sources.contains(&source) {
            return Ok(());
        }
        ensure!(
            catalog.sources.len() < MAX_LOCATIONS,
            "source catalog has {MAX_LOCATIONS} locations"
        );
        catalog.sources.push(source);
        fs::create_dir_all(directory).context("create source catalog directory")?;
        write_atomic(
            &directory.join(CATALOG_FILE),
            &(serde_json::to_string_pretty(&catalog)? + "\n"),
        )
    }
}

/// Local basenames, Hub repositories and named GGUF files have distinct profile
/// keys. Visit real directories up to the same depth accepted by `profile_key`,
/// retaining parent profiles; directory symlinks are never traversed.
pub(crate) fn discover(root: Option<&Path>) -> Result<Vec<Value>> {
    fn directories(root: &Path) -> Result<Vec<PathBuf>> {
        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error).with_context(|| format!("list profiles {}", root.display())),
        };
        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                paths.push(entry.path());
            }
        }
        paths.sort();
        Ok(paths)
    }
    let Some(root) = root else {
        return Ok(Vec::new());
    };
    let mut result = Vec::new();
    let mut pending: Vec<_> = directories(root)?
        .into_iter()
        .filter(|path| path.file_name().is_none_or(|name| name != models::MANAGED_DIRECTORY))
        .rev()
        .map(|path| (path, 1))
        .collect();
    while let Some((directory, depth)) = pending.pop() {
        if depth < MAX_PROFILE_DEPTH {
            match directories(&directory) {
                Ok(children) => pending.extend(children.into_iter().rev().map(|path| (path, depth + 1))),
                Err(error) => result.push(json!({"profile_directory":directory,"error":format!("{error:#}")})),
            }
        }
        let names = ["settings.json", "placement.json", GENERATION, CATALOG_FILE];
        if !names.iter().any(|name| directory.join(name).exists()) {
            continue;
        }
        let mut errors = Vec::new();
        let saved = match SavedProfile::read(&directory) {
            Ok(saved) => Some(saved),
            Err(error) => {
                errors.push(format!("{error:#}"));
                None
            }
        };
        let mut sources = match Catalog::read(&directory) {
            Ok(catalog) => catalog.sources,
            Err(error) => {
                errors.push(format!("{error:#}"));
                Vec::new()
            }
        };
        if let Some(source) = saved
            .as_ref()
            .and_then(|saved| saved.settings.as_ref())
            .and_then(|settings| settings.source.as_ref())
            && !sources.contains(source)
        {
            sources.push(source.clone());
        }
        let sources: Vec<_> = sources
            .into_iter()
            .map(|source| {
                let location_available = match source.kind {
                    SourceKind::Local => Some(Path::new(&source.id).exists()),
                    SourceKind::Hub => None,
                };
                json!({"source":source,"location_available":location_available,"availability":"unchecked"})
            })
            .collect();
        result.push(
            json!({"profile_key":directory.strip_prefix(root)?,"profile_directory":directory,
            "sources":sources,"saved":saved,"errors":errors}),
        );
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
