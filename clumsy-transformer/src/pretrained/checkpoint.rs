//! Config-first loaders with an external config at the checkpoint root.
use super::{
    Origin,
    PretrainedOptions,
    Source,
    archive,
    source::Lookup,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use std::path::PathBuf;

/// The external configuration and its original local weights or pinned Hub
/// snapshot. Inspect `model_type` before handing this to a transcriber; neither
/// the selection nor the configuration needs to be read a second time.
pub struct RootCheckpoint {
    pub(crate) config: serde_json::Value,
    pub(crate) directory: PathBuf,
    pub(crate) files: RootFiles,
}

pub(crate) enum LocalRoot {
    Directory,
    DirectoryOrFile,
    /// A prepared voice's identity is based on the canonical bundle or file.
    Canonical,
}

pub(crate) enum RootFiles {
    Local(PathBuf),
    #[cfg(feature = "hf-hub")]
    Hub(super::HubFiles),
}

impl RootCheckpoint {
    /// Accept a local directory, a local weight file/index with an adjacent
    /// `config.json`, or a Hub repository ID. No URLs or subfolders.
    pub fn resolve(identifier: &str, options: PretrainedOptions) -> impl Future<Output = Result<Self>> {
        Self::open(identifier, options, LocalRoot::DirectoryOrFile)
    }

    pub fn model_type(&self) -> Option<&str> {
        self.config.get("model_type")?.as_str()
    }

    pub(crate) async fn open(identifier: &str, options: PretrainedOptions, local: LocalRoot) -> Result<Self> {
        ensure!(
            options.subfolder().is_empty(),
            "expected a checkpoint root without a subfolder"
        );
        let source = Source::parse_as(identifier, options, Lookup::PathOrId("checkpoint"))?;
        let (directory, files) = match source.origin {
            Origin::Directory(path) => {
                let path = local.path(path)?;
                (path.clone(), RootFiles::Local(path))
            }
            Origin::File(path) => {
                ensure!(
                    !matches!(local, LocalRoot::Directory),
                    "expected a checkpoint directory"
                );
                let path = local.path(path)?;
                let directory = path.parent().context("checkpoint has no parent directory")?.to_owned();
                (directory, RootFiles::Local(path))
            }
            Origin::Hub { file: Some(_), .. } => anyhow::bail!("expected a Hub repository root, not a filename"),
            #[cfg(feature = "hf-hub")]
            Origin::Hub { repository, file: None } => {
                let (hub, config) = super::HubFiles::resolve(&repository, source.options, "config.json").await?;
                let directory = config.parent().context("Hub config has no directory")?.to_owned();
                (directory, RootFiles::Hub(hub))
            }
            #[cfg(not(feature = "hf-hub"))]
            Origin::Hub { file: None, .. } => {
                anyhow::bail!("Hub checkpoints require hf-hub; a local checkpoint also works")
            }
        };
        Ok(Self {
            config: archive::sidecar(&directory)?,
            directory,
            files,
        })
    }
}

impl LocalRoot {
    fn path(self, path: PathBuf) -> Result<PathBuf> {
        Ok(match self {
            Self::Canonical => path.canonicalize()?,
            _ => path,
        })
    }
}

impl RootFiles {
    pub(crate) fn revision(&self) -> Option<&str> {
        match self {
            Self::Local(_) => None,
            #[cfg(feature = "hf-hub")]
            Self::Hub(hub) => Some(hub.revision()),
        }
    }

    /// Materialize only the files this family will read from the snapshot.
    pub(crate) async fn fetch(&self, _names: &[&str]) -> Result<()> {
        #[cfg(feature = "hf-hub")]
        if let Self::Hub(hub) = self {
            for name in _names {
                hub.file(name).await?;
            }
        }
        Ok(())
    }

    /// Local archive selection may include an index or an explicit override.
    /// The remote families here require one monolithic safetensors file.
    pub(crate) async fn weights(self) -> Result<PathBuf> {
        match self {
            Self::Local(path) => Ok(path),
            #[cfg(feature = "hf-hub")]
            Self::Hub(hub) => hub.file("model.safetensors").await,
        }
    }
}
