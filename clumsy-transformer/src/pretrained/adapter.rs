//! Resolve a model's adapter from a local path or immutable Hub snapshot.
use super::{
    Origin,
    PretrainedOptions,
    Source,
    source::Lookup,
};
#[cfg(feature = "hf-hub")]
use anyhow::Context;
use anyhow::ensure;
#[cfg(feature = "hf-hub")]
use clumsy_nn::peft::{
    CONFIG,
    WEIGHTS,
};
use clumsy_nn::{
    Result,
    peft::AdapterFile,
};

enum Format<'a> {
    Peft,
    Component { name: &'a str, weights: &'a str },
}

fn relative_layer_path(relative: &str) -> Option<&str> {
    relative
        .strip_prefix("language_model.")
        .unwrap_or(relative)
        .strip_prefix("layers.")
}

/// Exported projection paths require the HF task head, unlike incoming PEFT modules.
pub(crate) fn text_layer_path(scope: &str) -> Option<&str> {
    relative_layer_path(scope.strip_prefix("model.")?)
}

/// Map a model-relative PEFT layer path to the loaded decoder, not its physical
/// GGUF key. The family decides whether a task head's `model.` prefix is required.
pub(crate) fn text_decoder_target(decoder: &str, relative: &str) -> Option<String> {
    relative_layer_path(relative).map(|layer| format!("{decoder}.layers.{layer}"))
}

#[derive(Debug, Clone)]
pub struct AdapterSource {
    file: AdapterFile,
    revision: Option<Box<str>>,
}
impl AdapterSource {
    pub fn file(&self) -> &AdapterFile {
        &self.file
    }
    pub fn resolved_revision(&self) -> Option<&str> {
        self.revision.as_deref()
    }
    /// Resolve an adapter the way [`super::PretrainedSource::resolve`] resolves a
    /// model: a local directory (with `options.subfolder`), a local
    /// `.safetensors` file whose directory holds `adapter_config.json`, or with
    /// hf-hub a repository ID, optionally followed by the path of the factor file
    /// (`owner/repo/checkpoint-500/adapter_model.safetensors`), or a copied
    /// repository, tree or safetensors URL. Hub files come
    /// from one immutable revision and stay in the shared Hub cache.
    /// `options.progress` reports the adapter's files and never its revision,
    /// so a model load can share the handle and report its own commit.
    ///
    /// The configuration and the factor names, dtypes and shapes are checked
    /// here, before any base model is acquired. An adapter resolves when it holds
    /// plain LoRA factors of Linear modules with one rank and one alpha, stored
    /// as F32, F16 or BF16; rsLoRA scaling is applied. Refused by name: another
    /// `peft_type`, a `bias` other than `none`, an initializer that rewrites the
    /// base weights or selects a variant, any other option that is set and not
    /// known to leave the forward unchanged, and any tensor that is not such a
    /// factor.
    pub async fn resolve(identifier: impl AsRef<str>, options: PretrainedOptions) -> Result<Self> {
        Self::from_source(Source::adapter(identifier.as_ref(), options)?).await
    }

    /// Acquire PEFT factors without reconsidering a previously chosen origin.
    pub fn from_source(source: Source) -> impl Future<Output = Result<Self>> {
        Self::acquire(source, Format::Peft)
    }

    pub(crate) async fn resolve_component(
        identifier: &str,
        options: PretrainedOptions,
        name: &str,
        weights: &str,
    ) -> Result<Self> {
        let source = Source::parse_as(identifier, options, Lookup::PathOrId("adapter"))?;
        Self::acquire(source, Format::Component { name, weights }).await
    }

    async fn acquire(Source { origin, options }: Source, format: Format<'_>) -> Result<Self> {
        let (file, revision) = match &origin {
            Origin::Directory(path) => {
                let directory = path.join(options.subfolder());
                let file = match format {
                    Format::Peft => AdapterFile::open_directory(directory).await?,
                    Format::Component { name, weights } => {
                        AdapterFile::open_component(directory.join(weights), name).await?
                    }
                };
                (file, None)
            }
            Origin::File(path) => {
                let file = match format {
                    Format::Peft => AdapterFile::open(path).await?,
                    Format::Component { name, .. } => {
                        ensure!(
                            path.extension().is_some_and(|s| s == "safetensors"),
                            "expected a safetensors adapter"
                        );
                        AdapterFile::open_component(path, name).await?
                    }
                };
                (file, None)
            }
            #[cfg(not(feature = "hf-hub"))]
            Origin::Hub { .. } => {
                anyhow::bail!("Hub adapter IDs require the hf-hub feature; a local adapter path also works")
            }
            #[cfg(feature = "hf-hub")]
            Origin::Hub { repository, file } => {
                let (file, revision) = format.hub(repository, file.as_deref(), options).await?;
                (file, Some(revision))
            }
        };
        log::info!(
            "adapter_resolved source={origin:?} revision={} modules={} rank={} alpha={}",
            revision.as_deref().unwrap_or("local"),
            file.modules().len(),
            file.rank(),
            file.alpha()
        );
        Ok(Self { file, revision })
    }
}
#[cfg(feature = "hf-hub")]
impl Format<'_> {
    async fn hub(
        self,
        repository: &str,
        file: Option<&str>,
        mut options: PretrainedOptions,
    ) -> Result<(AdapterFile, Box<str>)> {
        let folder = options.subfolder.take().unwrap_or_default();
        let (directory, filename) = match file {
            Some(path) => {
                ensure!(
                    path.ends_with(".safetensors"),
                    "an adapter file must select safetensors factors"
                );
                path.rsplit_once('/').unwrap_or(("", path))
            }
            None => (
                folder.as_ref(),
                match self {
                    Self::Peft => WEIGHTS,
                    Self::Component { weights, .. } => weights,
                },
            ),
        };
        let name = super::repo_file(directory, filename);
        // Only PEFT has a sibling config. Whichever file we need first pins the snapshot.
        let config = match self {
            Self::Peft => Some(super::repo_file(directory, CONFIG)),
            Self::Component { .. } => {
                ensure!(super::is_repository(repository), "expected owner/repository");
                None
            }
        };
        let anchor = config.as_deref().unwrap_or(&name);
        let (hub, path) = super::HubFiles::resolve_beside_model(repository, options, anchor)
            .await
            .with_context(|| format!("resolve {anchor} of adapter {repository}"))?;
        let adapter = match self {
            Self::Component { name, .. } => AdapterFile::open_component(path, name).await?,
            Self::Peft => {
                let weights = hub.file(&name).await.map_err(|error| {
                    // Only a file the Hub reports absent says the repository holds no safetensors factors.
                    if matches!(
                        error.downcast_ref::<hf_hub::HFError>(),
                        Some(hf_hub::HFError::EntryNotFound { .. })
                    ) {
                        error.context(format!(
                            "adapter {repository} has no {name}: factors are read from safetensors, not adapter_model.bin"
                        ))
                    } else {
                        error.context(format!("fetch {name} of adapter {repository}"))
                    }
                })?;
                AdapterFile::open_peft_files(path, weights).await?
            }
        };
        Ok((adapter, hub.revision().into()))
    }
}
