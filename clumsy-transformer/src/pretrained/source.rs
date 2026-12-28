//! Decide local versus Hub before normalizing a URL. A normalized Hub name
//! can also be a perfectly good relative path on the machine doing the load.
use super::{
    HubReference,
    PretrainedOptions,
    is_repo_component,
    split_repository,
    validate_relative,
};
use anyhow::{
    Result,
    anyhow,
    ensure,
};
use std::{
    borrow::Cow,
    fmt,
    path::{
        Path,
        PathBuf,
    },
};

/// Origin chosen at request admission, before any Hub transfer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Origin {
    Directory(PathBuf),
    File(PathBuf),
    Hub {
        repository: Box<str>,
        file: Option<Box<str>>,
    },
}

/// A checkpoint or adapter request with URL and explicit selectors reconciled.
/// Keep this value, rather than reinterpreting its display name on each use.
#[derive(Clone, Debug)]
pub struct Source {
    pub(crate) origin: Origin,
    pub(crate) options: PretrainedOptions,
}

/// The field responsible for a rejected source, independent of the caller's
/// spelling for that field (e.g. `model` versus `adapter`).
#[derive(Debug)]
pub enum SourceError {
    Identifier(anyhow::Error),
    Revision(anyhow::Error),
    Subfolder(anyhow::Error),
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identifier(e) | Self::Revision(e) | Self::Subfolder(e) => fmt::Display::fmt(e, f),
        }
    }
}
impl std::error::Error for SourceError {}

pub(super) enum Lookup {
    Model,
    Peft,
    HubOnly,
    /// Narrow APIs that accept paths or repository IDs but not URLs.
    PathOrId(&'static str),
}

impl Source {
    /// Existing local paths win over bare IDs. A copied Hub URL never probes
    /// a same-named directory or file. No network access is required.
    pub fn parse(identifier: &str, options: PretrainedOptions) -> Result<Self, SourceError> {
        Self::parse_as(identifier, options, Lookup::Model)
    }

    /// Apply the same local-first lookup to a PEFT adapter, not a model shard.
    pub fn adapter(identifier: &str, options: PretrainedOptions) -> Result<Self, SourceError> {
        Self::parse_as(identifier, options, Lookup::Peft)
    }

    /// Interpret a repository selector already known to be remote, e.g. a
    /// saved Hub registration or a repository browser request.
    pub fn hub(identifier: &str, options: PretrainedOptions) -> Result<Self, SourceError> {
        Self::parse_as(identifier, options, Lookup::HubOnly)
    }

    pub(super) fn parse_as(
        identifier: &str,
        mut options: PretrainedOptions,
        lookup: Lookup,
    ) -> Result<Self, SourceError> {
        use SourceError::{
            Identifier,
            Revision,
            Subfolder,
        };
        let label = match lookup {
            Lookup::Model | Lookup::HubOnly => "model",
            Lookup::Peft => "adapter",
            Lookup::PathOrId(label) => label,
        };
        let origin = if !matches!(lookup, Lookup::PathOrId(_))
            && let Some(reference) = HubReference::parse_url(identifier).map_err(Identifier)?
        {
            options.revision = reference
                .resolve_revision(options.revision.as_deref())
                .map_err(Revision)?
                .map(Into::into);
            options.subfolder = reference
                .resolve_subfolder(options.subfolder.as_deref())
                .map_err(Subfolder)?
                .map(Into::into);
            Origin::Hub {
                repository: reference.repository,
                file: reference.file,
            }
        } else {
            origin(identifier, label, lookup).map_err(Identifier)?
        };
        Self::checked(origin, options, label)
    }

    fn checked(origin: Origin, options: PretrainedOptions, label: &str) -> Result<Self, SourceError> {
        use SourceError::{
            Revision,
            Subfolder,
        };
        if !options.subfolder().is_empty() {
            validate_relative(options.subfolder()).map_err(Subfolder)?;
        }
        if matches!(origin, Origin::Hub { .. })
            && let Some(revision) = &options.revision
        {
            super::hub_reference::validate_revision(revision).map_err(Revision)?;
        }
        if !options.subfolder().is_empty() && matches!(origin, Origin::File(_) | Origin::Hub { file: Some(_), .. }) {
            return Err(Subfolder(anyhow!("a {label} file cannot have a subfolder")));
        }
        Ok(Self { origin, options })
    }

    pub fn origin(&self) -> &Origin {
        &self.origin
    }
    pub fn options(&self) -> &PretrainedOptions {
        &self.options
    }

    /// Local spelling or canonical repository[/file], without URL selectors.
    pub fn identifier(&self) -> Cow<'_, str> {
        match &self.origin {
            Origin::Directory(path) | Origin::File(path) => path.to_string_lossy(),
            Origin::Hub { repository, file: None } => Cow::Borrowed(repository),
            Origin::Hub {
                repository,
                file: Some(file),
            } => Cow::Owned(format!("{repository}/{file}")),
        }
    }

    /// Apply saved model preferences *after* looking up the canonical identity.
    /// An explicit root (including a file URL) wins over a saved subfolder.
    pub fn with_defaults(mut self, revision: Option<&str>, subfolder: Option<&str>) -> Result<Self, SourceError> {
        if self.options.revision.is_none() {
            self.options.revision = revision.map(Into::into);
        }
        if self.options.subfolder.is_none() {
            self.options.subfolder = subfolder.map(Into::into);
        }
        Self::checked(self.origin, self.options, "model")
    }

    /// Attach the cache allocation and execution context of this attempt
    /// without changing the location, selectors or endpoint.
    pub fn with_transfer(
        mut self,
        cache: Option<PathBuf>,
        offline: bool,
        runtime: super::HubRuntime,
        progress: crate::progress::LoadProgress,
    ) -> Self {
        self.options.cache_dir = cache;
        self.options.local_files_only = offline;
        self.options.hub_runtime = runtime;
        self.options.progress = Some(progress);
        self
    }

    /// Reopen a comparison or retry at the commit reported by the initial
    /// load. Do not resolve the symbolic URL or probe a local namesake again.
    pub fn pin(&mut self, commit: &str) -> Result<()> {
        ensure!(
            matches!(self.origin, Origin::Hub { .. }) && super::is_commit(commit),
            "expected a resolved Hub commit"
        );
        self.options.revision = Some(commit.into());
        Ok(())
    }
}

fn origin(identifier: &str, label: &str, lookup: Lookup) -> Result<Origin> {
    ensure!(!identifier.is_empty(), "{label} source must not be empty");
    if !matches!(lookup, Lookup::HubOnly) {
        let path = Path::new(identifier);
        match path.metadata() {
            Ok(meta) if meta.is_dir() => return Ok(Origin::Directory(path.to_owned())),
            Ok(meta) if meta.is_file() => return Ok(Origin::File(path.to_owned())),
            Ok(_) => anyhow::bail!("{label} source must be a directory or a regular file"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error.into()),
        }
        ensure!(
            !path.is_absolute() && !identifier.starts_with('.'),
            "local {label} path does not exist: {identifier}"
        );
    }
    let (repository, file) = if is_repo_component(identifier) {
        (identifier, None)
    } else {
        let (repository, suffix) = split_repository(identifier).ok_or_else(|| anyhow!("invalid Hub repository ID"))?;
        let file = if repository == identifier {
            None
        } else {
            validate_relative(suffix)?;
            Some(suffix.into())
        };
        (repository, file)
    };
    // A numbered part needs owner/repo *and* a filename to select a Hub
    // split. Never fetch config.json from a missing local part's namesake.
    #[cfg(feature = "ggml")]
    if matches!(lookup, Lookup::Model) && file.is_none() && super::GgufSplit::select(identifier).is_some() {
        anyhow::bail!("local model path does not exist: {identifier}");
    }
    Ok(Origin::Hub {
        repository: repository.into(),
        file,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hub_location_cannot_be_shadowed_by_a_local_path() -> Result<()> {
        let parse = |id| Source::parse(id, PretrainedOptions::default());
        assert!(matches!(parse("src/qwen")?.origin, Origin::Directory(_)));
        let copied = parse("https://hf.co/src/qwen/tree/release/vae")?;
        let registered = Source::hub("src/qwen", Default::default())?;
        assert_eq!(copied.origin, registered.origin);
        assert!(matches!(copied.origin, Origin::Hub { .. }));
        assert_eq!(copied.options.revision(), "release");
        assert_eq!(copied.options.subfolder(), "vae");
        assert!(matches!(parse("src/qwen/mod.rs")?.origin, Origin::File(_)));
        assert!(matches!(
            parse("https://hf.co/src/qwen/blob/main/mod.rs")?.origin,
            Origin::Hub { file: Some(_), .. }
        ));
        for id in ["./missing", "owner/repo/", "owner/repo/a//b", "owner/repo/../file"] {
            assert!(matches!(parse(id), Err(SourceError::Identifier(_))), "{id}");
        }
        Ok(())
    }
}
