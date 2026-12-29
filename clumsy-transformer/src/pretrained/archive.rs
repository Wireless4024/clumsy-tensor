//! Local archive selection. Pretrained resolution keeps HF weights lazy; the
//! typed opener asks for the weights as well as the config.
use super::PretrainedSource;
use crate::{
    ArchiveConfig,
    TransformerConfig,
    progress::LoadProgress,
};
use anyhow::{
    Context,
    Result,
};
use clumsy_nn::SourceArchive;
use std::path::Path;

enum LocalInput<'a> {
    Sidecar(&'a Path),
    Native(&'a Path),
    #[cfg(feature = "ggml")]
    Gguf {
        anchor: std::path::PathBuf,
        archive: Box<clumsy_nn::GgufArchive<'static>>,
    },
}

impl<'a> LocalInput<'a> {
    async fn resolve(path: &'a Path, _progress: Option<&LoadProgress>) -> Result<Self> {
        if path.is_dir() && path.join("config.json").try_exists()? {
            return Ok(Self::Sidecar(path));
        }
        if !path.is_dir() && path.extension().is_some_and(|ext| ext == "gguf") {
            #[cfg(not(feature = "ggml"))]
            anyhow::bail!("local GGUF files require the ggml feature");
            #[cfg(feature = "ggml")]
            {
                // Absolute without canonicalizing: keep local split siblings in
                // the selected snapshot, not beside the underlying cache blob.
                let absolute = std::path::absolute(path)?;
                let (anchor, archive) = if let Some(split) = super::GgufSplit::from_path(&absolute) {
                    let set = split
                        .acquire_at(
                            None,
                            super::PretrainedOptions {
                                progress: _progress.cloned(),
                                ..Default::default()
                            },
                        )
                        .await?;
                    let archive = clumsy_nn::GgufArchive::open_split(&set.files).await?;
                    (set.files.into_iter().next().context("empty GGUF set")?, archive)
                } else {
                    if let Some(progress) = _progress {
                        progress.asset(&path.to_string_lossy(), false);
                    }
                    (path.to_owned(), clumsy_nn::GgufArchive::open(path).await?)
                };
                return Ok(Self::Gguf {
                    anchor,
                    archive: Box::new(archive),
                });
            }
        }
        Ok(Self::Native(path))
    }
}

pub(super) fn sidecar(directory: &Path) -> Result<serde_json::Value> {
    clumsy_nn::Sidecar::Config.json(directory.join("config.json"))
}

/// Read the external config for a directory or a caller-selected weight file/index.
/// Only config lookup uses the parent; the weight source remains the original path.
pub(crate) fn checkpoint_sidecar(path: &Path) -> Result<serde_json::Value> {
    sidecar(if path.is_dir() {
        path
    } else {
        path.parent().context("checkpoint has no parent directory")?
    })
}

/// Open a component directory only after its owner accepts the external config
/// and any required processor. Unlike `open_archive`, the directory's weights
/// do not supply or augment the config.
pub(crate) async fn open_sidecar_directory<C>(
    directory: &Path,
    admit: impl FnOnce(serde_json::Value) -> Result<C>,
) -> Result<(C, SourceArchive<'static>)> {
    let config = admit(sidecar(directory)?)?;
    Ok((config, SourceArchive::open(directory).await?))
}

/// Open local weights and construct `C` from the same headers, without loading
/// tensors or resolving Hub identifiers. An HF directory attaches its `config.json`;
/// an explicit safetensors file/index selects embedded metadata. For GGUF the
/// constructor sees the original inventory before conversion to a frozen weight source.
/// Generation policy, tokenizer assets and device admission belong to [`PretrainedSource`].
pub async fn open_archive<C: ArchiveConfig>(path: impl AsRef<Path>) -> Result<(C, SourceArchive<'static>)> {
    let source = match LocalInput::resolve(path.as_ref(), None).await? {
        LocalInput::Sidecar(directory) => {
            let json = sidecar(directory)?;
            let mut source = SourceArchive::open(directory).await?;
            // Concrete config types need not retain HF storage hints. Pair the
            // same physical tensors with their scale metadata in the returned source.
            let fp8 = clumsy_nn::HfFp8Config::from_model_json(&json)?;
            source.attach_metadata(TransformerConfig::MODEL_CONFIG, json)?;
            if let Some(fp8) = fp8 {
                source.with_hf_fp8(&fp8)?
            } else {
                source
            }
        }
        LocalInput::Native(path) => SourceArchive::open(path).await?,
        #[cfg(feature = "ggml")]
        LocalInput::Gguf { archive, .. } => {
            let config = C::from_gguf_archive(&archive)?;
            return Ok((config, archive.into_inference_weight_source()?));
        }
    };
    Ok((C::from_archive(&source)?, source))
}

impl PretrainedSource {
    pub(crate) async fn resolve_local(path: &Path, progress: Option<LoadProgress>) -> Result<Self> {
        match LocalInput::resolve(path, progress.as_ref()).await? {
            LocalInput::Sidecar(directory) => {
                Self::from_location(directory.to_owned(), super::Location::Local, progress)
            }
            LocalInput::Native(path) => Self::native(path, progress).await,
            #[cfg(feature = "ggml")]
            LocalInput::Gguf { anchor, archive } => Self::from_gguf_archive(&anchor, *archive, None, progress),
        }
    }
}
