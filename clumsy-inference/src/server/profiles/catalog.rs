//! Discovery hints are independent of deployment preferences and load admission.
//! A recorded location never redirects an explicit acquisition or load request.
use super::*;
use clumsy_transformer::{
    AdapterSource,
    HubRuntime,
    PretrainedOptions,
    pretrained::{
        HubReference,
        Origin,
        Source as Location,
    },
    progress::LoadProgress,
};
use std::borrow::Cow;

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

impl SourceRequest {
    /// A registered name refers to its captured origins; explicit acquisition
    /// selectors still override the recorded ones.
    pub fn override_registered(self, mut saved: Self) -> Result<Self> {
        // The registered ID can itself be the original URL. Check overrides
        // before losing that spelling, but never replace a pin with the URL's
        // symbolic revision when replaying the ID without an override.
        // Without a separate adapter field, an adapted registration is named
        // by one opaque ID. A model+adapter ID is not itself a model URL.
        let by_adapter_id = saved.adapter.is_some() && self.adapter.is_none();
        if !by_adapter_id && (self.revision.is_some() || self.subfolder.is_some()) {
            HubReference::resolve_url(&self.model, self.revision.as_deref(), self.subfolder.as_deref())?;
        }
        if let (Some(adapter), Some(revision)) = (&self.adapter, &self.adapter_revision) {
            HubReference::resolve_url(adapter, Some(revision), None)?;
        }
        saved.revision = self.revision.or(saved.revision);
        saved.subfolder = self.subfolder.or(saved.subfolder);
        saved.chat_assets = self.chat_assets.or(saved.chat_assets);
        saved.cache_dir = self.cache_dir.or(saved.cache_dir);
        saved.offline |= self.offline;
        saved.adapter_revision = self.adapter_revision.or(saved.adapter_revision);
        Ok(saved)
    }
}

/// Acquisition intent is resolved once. Retry keeps this snapshot rather than
/// re-reading preferences that may have changed since the original request.
#[derive(Clone, Debug)]
pub(crate) struct Selection {
    pub model: Location,
    pub adapter: Option<Location>,
    pub chat_assets: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
    pub profile_directory: Option<PathBuf>,
}

impl Serialize for Selection {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct View<'a> {
            #[serde(flatten)]
            source: SourceRequest,
            profile_directory: Option<&'a Path>,
        }
        View {
            source: self.intent(),
            profile_directory: self.profile_directory.as_deref(),
        }
        .serialize(serializer)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    format: Box<str>,
    sources: Vec<Source>,
}
impl Catalog {
    fn read(directory: &Path) -> Result<Self> {
        let Some(catalog) = read_versioned::<Self>(
            &directory.join(CATALOG_FILE),
            CATALOG_FORMAT,
            |c| &c.format,
            None,
            |e| anyhow::Error::from(e).context("parse source catalog"),
            |_| "unsupported source catalog format".into(),
        )?
        else {
            return Ok(Self {
                format: CATALOG_FORMAT.into(),
                sources: Vec::new(),
            });
        };
        ensure!(
            catalog.sources.len() <= MAX_LOCATIONS,
            "source catalog exceeds {MAX_LOCATIONS} locations"
        );
        Ok(catalog)
    }
}

impl Selection {
    pub fn is_local(&self) -> bool {
        !matches!(self.model.origin(), Origin::Hub { .. })
    }

    pub fn revision(&self) -> &str {
        self.model.options().revision()
    }
    pub fn subfolder(&self) -> &str {
        self.model.options().subfolder()
    }

    /// The wire format has no separate adapter subfolder selector.
    pub fn adapter_id(&self) -> Option<Cow<'_, str>> {
        self.adapter.as_ref().map(|adapter| {
            let folder = adapter.options().subfolder();
            if folder.is_empty() {
                adapter.identifier()
            } else {
                Cow::Owned(format!(
                    "{}/{folder}/{}",
                    adapter.identifier(),
                    clumsy_nn::peft::WEIGHTS
                ))
            }
        })
    }

    pub fn adapter_revision(&self) -> Option<&str> {
        self.adapter.as_ref().map(|adapter| adapter.options().revision())
    }

    /// The ID this source registers under when its request names none.
    pub fn default_id(&self) -> String {
        super::super::configuration::default_model_id(&self.model.identifier(), self.adapter_id().as_deref())
    }

    pub fn resolve(root: Option<&Path>, request: &SourceRequest) -> Result<Self> {
        Self::select(root, request, false, Self::preferences)
    }

    /// Captured local paths are absolute. A relative registration is always a
    /// Hub source, even if a local namesake has appeared since registration.
    pub fn captured(root: Option<&Path>, request: &SourceRequest) -> Result<Self> {
        Self::select(root, request, true, |_| Ok(None))
    }

    fn preferences(path: &Path) -> Result<Option<Source>> {
        // Deployment selectors validate during deserialization. Read only the
        // source projection here so invalid device/KV/numerical preferences do
        // not prevent acquiring files that can be loaded with corrected settings.
        #[derive(Deserialize)]
        struct SourcePreferences {
            format: Box<str>,
            source: Option<Source>,
        }
        let saved = read_settings::<SourcePreferences>(path, |s| &s.format)?;
        Ok(saved.and_then(|s| s.source))
    }

    pub(super) fn for_load(root: Option<&Path>, request: &LoadRequest) -> Result<(Self, Option<Settings>)> {
        let source = SourceRequest {
            model: request.model.clone(),
            revision: request.overrides.revision.clone(),
            subfolder: request.overrides.subfolder.clone(),
            chat_assets: request.chat_assets.clone(),
            cache_dir: request.cache_dir.clone(),
            offline: request.offline,
            adapter: request.adapter.clone(),
            adapter_revision: request.adapter_revision.clone(),
        };
        let mut settings = None;
        let selection = Self::select(root, &source, request.registered, |path| {
            settings = Settings::read(path)?;
            Ok(settings.as_ref().and_then(|s| s.source.clone()))
        })?;
        Ok((selection, settings))
    }

    fn select(
        root: Option<&Path>,
        request: &SourceRequest,
        captured: bool,
        preferences: impl FnOnce(&Path) -> Result<Option<Source>>,
    ) -> Result<Self> {
        let parse = |id: &str, options, adapter| {
            if captured && !Path::new(id).is_absolute() {
                Location::hub(id, options)
            } else if adapter {
                Location::adapter(id, options)
            } else {
                Location::parse(id, options)
            }
        };
        let mut model = parse(
            &request.model,
            PretrainedOptions {
                revision: request.revision.as_deref().map(Into::into),
                subfolder: request.subfolder.as_deref().map(Into::into),
                ..Default::default()
            },
            false,
        )?;
        // Disposable loads need no profile lookup. As before, report invalid
        // deployment settings before enforcing server naming at admission.
        let directory = root
            .map(|root| profile_key(&model).map(|key| root.join(key)))
            .transpose()?;
        if let Some(directory) = &directory {
            if let Origin::Directory(path) = model.origin() {
                ensure_separate_profile(directory, path)?;
            }
            if let Some(saved) = preferences(&directory.join("settings.json"))? {
                model = model.with_defaults(saved.revision.as_deref(), saved.subfolder.as_deref())?;
            }
            if let Origin::Directory(path) = model.origin()
                && !model.options().subfolder().is_empty()
            {
                ensure_separate_profile(directory, &path.join(model.options().subfolder()))?;
            }
        }
        ensure!(!model.options().revision().is_empty(), "revision must not be empty");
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
        let adapter = request
            .adapter
            .as_deref()
            .map(|id| {
                parse(
                    id,
                    PretrainedOptions {
                        revision: request.adapter_revision.as_deref().map(Into::into),
                        ..Default::default()
                    },
                    true,
                )
            })
            .transpose()?;
        if let Some(adapter) = &adapter {
            ensure!(
                !adapter.options().revision().is_empty(),
                "adapter revision must not be empty"
            );
            if let Origin::Hub { file: Some(file), .. } = adapter.origin() {
                ensure!(
                    file.ends_with(".safetensors"),
                    "an adapter file URL must select safetensors factors"
                );
            }
        }
        Ok(Self {
            model,
            adapter,
            chat_assets: request.chat_assets.clone(),
            cache_dir: request.cache_dir.clone(),
            offline: request.offline,
            profile_directory: directory,
        })
    }

    fn intent(&self) -> SourceRequest {
        SourceRequest {
            model: self.model.identifier().into_owned(),
            revision: Some(self.revision().into()),
            subfolder: Some(self.subfolder().into()),
            cache_dir: self.cache_dir.clone(),
            chat_assets: self.chat_assets.clone(),
            offline: self.offline,
            adapter: self.adapter_id().map(Cow::into_owned),
            adapter_revision: self.adapter_revision().map(Into::into),
        }
    }

    pub(super) fn hint(&self) -> Source {
        Source {
            kind: if self.is_local() {
                SourceKind::Local
            } else {
                SourceKind::Hub
            },
            id: self.model.identifier().into(),
            revision: Some(self.revision().into()),
            subfolder: Some(self.subfolder().into()),
        }
    }

    pub fn recheck(&self) -> Result<()> {
        if self.profile_directory.is_none() {
            profile_key(&self.model)?;
        }
        for source in std::iter::once(&self.model).chain(&self.adapter) {
            match source.origin() {
                Origin::File(path) => ensure!(path.is_file(), "local file unavailable: {}", path.display()),
                Origin::Directory(path) => ensure!(path.is_dir(), "local directory unavailable: {}", path.display()),
                Origin::Hub { .. } => (),
            }
        }
        if let (Some(directory), Origin::Directory(path)) = (&self.profile_directory, self.model.origin()) {
            ensure_separate_profile(directory, path)?;
            if !self.subfolder().is_empty() {
                ensure_separate_profile(directory, &path.join(self.subfolder()))?;
            }
        }
        Ok(())
    }

    fn transfer(&self, location: &Location, progress: LoadProgress) -> Location {
        location
            .clone()
            .with_transfer(self.cache_dir.clone(), self.offline, HubRuntime::CurrentTokio, progress)
    }

    pub fn checkpoint(&self, progress: LoadProgress) -> Location {
        self.transfer(&self.model, progress)
    }

    pub async fn acquire_adapter(&self, progress: LoadProgress) -> Result<Option<AdapterSource>> {
        let Some(adapter) = &self.adapter else { return Ok(None) };
        progress.stage(clumsy_transformer::progress::LoadStage::ResolvingAdapter);
        AdapterSource::from_source(self.transfer(adapter, progress))
            .await
            .map(Some)
            .with_context(|| format!("resolve adapter {}", adapter.identifier()))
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
        let mut source = self.intent();
        for (location, id) in
            std::iter::once((&self.model, &mut source.model)).chain(self.adapter.iter().zip(&mut source.adapter))
        {
            if let Origin::File(path) | Origin::Directory(path) = location.origin() {
                *id = absolute(path)?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("local source is not UTF-8"))?;
            }
        }
        source.chat_assets = self.chat_assets.as_deref().map(absolute).transpose()?;
        source.cache_dir = self.cache_dir.as_deref().map(absolute).transpose()?;
        Ok(source)
    }

    /// Only source hints are persisted. Device/placement/sampling preferences,
    /// cache directories and invocation-only chat overrides remain untouched.
    pub fn remember(&self) -> Result<()> {
        let Some(directory) = &self.profile_directory else {
            return Ok(());
        };
        // Recheck the write boundary even for a retry after filesystem changes.
        self.recheck()?;
        let mut catalog = Catalog::read(directory)?;
        let source = self.hint();
        if catalog.sources.contains(&source) {
            return Ok(());
        }
        if catalog.sources.len() == MAX_LOCATIONS {
            catalog.sources.remove(0);
        }
        catalog.sources.push(source);
        fs::create_dir_all(directory).context("create source catalog directory")?;
        write_atomic(&directory.join(CATALOG_FILE), &pretty(&catalog)?)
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
        .filter(|path| path.file_name().is_none_or(|name| name != MANAGED_DIRECTORY))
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
                    SourceKind::Local => Some(Path::new(source.id.as_ref()).exists()),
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
