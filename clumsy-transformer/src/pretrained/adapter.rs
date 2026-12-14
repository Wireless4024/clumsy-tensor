//! Resolve a model's adapter from a local path or immutable Hub snapshot.
use super::PretrainedOptions;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Result,
    peft::{
        AdapterFile,
        CONFIG,
        WEIGHTS,
    },
};
use std::path::{
    Path,
    PathBuf,
};

/// Map a model-relative PEFT layer path to the loaded decoder, not its physical
/// GGUF key. The family decides whether a task head's `model.` prefix is required.
pub(crate) fn text_decoder_target(decoder: &str, relative: &str) -> Option<String> {
    let path = relative.strip_prefix("language_model.").unwrap_or(relative);
    path.strip_prefix("layers.")
        .map(|layer| format!("{decoder}.layers.{layer}"))
}

#[derive(Debug, Clone)]
pub struct AdapterSource {
    file: AdapterFile,
    revision: Option<String>,
}
impl AdapterSource {
    pub(crate) fn new(file: AdapterFile, revision: Option<String>) -> Self {
        Self { file, revision }
    }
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
    /// (`owner/repo/checkpoint-500/adapter_model.safetensors`). Hub files come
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
    pub async fn resolve(identifier: impl AsRef<str>, mut options: PretrainedOptions) -> Result<Self> {
        let identifier = identifier.as_ref();
        let reference = super::HubReference::parse_url(identifier)?;
        let normalized = reference.as_ref().map(super::HubReference::source);
        if let Some(reference) = &reference {
            ensure!(
                reference
                    .file
                    .as_deref()
                    .is_none_or(|file| file.ends_with(".safetensors")),
                "an adapter file URL must select safetensors factors"
            );
            reference.apply_options(&mut options)?;
        }
        let identifier = normalized.as_deref().unwrap_or(identifier);
        ensure!(!identifier.is_empty(), "adapter source must not be empty");
        if !options.subfolder.is_empty() {
            super::validate_relative(&options.subfolder)?;
        }
        let path = Path::new(identifier);
        let (config, weights, revision) = if path.is_dir() {
            let directory = path.join(&options.subfolder);
            (directory.join(CONFIG), directory.join(WEIGHTS), None)
        } else if path.is_file() {
            ensure!(
                path.extension().is_some_and(|extension| extension == "safetensors"),
                "adapter factors are read from safetensors and {identifier} is not a .safetensors file; a pickled \
                 adapter_model.bin is not read"
            );
            ensure!(options.subfolder.is_empty(), "an adapter file cannot have a subfolder");
            let directory = path.parent().context("adapter file has no parent directory")?;
            (directory.join(CONFIG), path.to_owned(), None)
        } else {
            ensure!(
                !path.is_absolute() && !identifier.starts_with('.'),
                "local adapter path does not exist: {identifier}"
            );
            hub(identifier, options).await?
        };
        let file = AdapterFile::open_peft_files(config, weights).await?;
        log::info!(
            "adapter_resolved source={identifier} revision={} modules={} rank={} alpha={}",
            revision.as_deref().unwrap_or("local"),
            file.modules().len(),
            file.rank(),
            file.alpha()
        );
        Ok(Self::new(file, revision))
    }
}
#[cfg(feature = "hf-hub")]
async fn hub(identifier: &str, mut options: PretrainedOptions) -> Result<(PathBuf, PathBuf, Option<String>)> {
    let mut parts = identifier.splitn(3, '/');
    let (repository, directory, file) = match (parts.next(), parts.next(), parts.next()) {
        (Some(owner), Some(repo), Some(file)) if file.ends_with(".safetensors") => {
            ensure!(options.subfolder.is_empty(), "an adapter file cannot have a subfolder");
            let (directory, name) = file.rsplit_once('/').unwrap_or(("", file));
            (format!("{owner}/{repo}"), directory.to_owned(), name.to_owned())
        }
        _ => (
            identifier.to_owned(),
            std::mem::take(&mut options.subfolder),
            WEIGHTS.to_owned(),
        ),
    };
    // A progress handle shared with a model load reports that model's revision;
    // the adapter's own is `resolved_revision`.
    let (hub, config) =
        super::HubFiles::resolve_beside_model(&repository, options, &super::repo_file(&directory, CONFIG))
            .await
            .with_context(|| format!("resolve {CONFIG} of adapter {identifier}"))?;
    let name = super::repo_file(&directory, &file);
    let weights = hub.file(&name).await.map_err(|error| {
        // Only a file the Hub reports absent says the repository holds no safetensors factors.
        if matches!(
            error.downcast_ref::<hf_hub::HFError>(),
            Some(hf_hub::HFError::EntryNotFound { .. })
        ) {
            error.context(format!(
                "adapter {identifier} has no {name}: factors are read from safetensors, not adapter_model.bin"
            ))
        } else {
            error.context(format!("fetch {name} of adapter {identifier}"))
        }
    })?;
    Ok((config, weights, Some(hub.revision().to_owned())))
}
#[cfg(not(feature = "hf-hub"))]
async fn hub(_: &str, _: PretrainedOptions) -> Result<(PathBuf, PathBuf, Option<String>)> {
    anyhow::bail!("Hub adapter IDs require the hf-hub feature; a local adapter path also works")
}
