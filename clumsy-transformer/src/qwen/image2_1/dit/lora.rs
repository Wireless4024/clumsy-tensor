use crate::{
    AdapterSource,
    ModelLoadOptions,
    PretrainedOptions,
};
#[cfg(feature = "hf-hub")]
use anyhow::Context;
use anyhow::{
    Result,
    ensure,
};
use std::path::Path;

/// A frozen denoiser adapter in Diffusers embedded-metadata or plain ComfyUI
/// model-only A/B format. Other components and unpaired factors are refused.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    source: AdapterSource,
    strength: f64,
}

impl LoraAdapter {
    /// Weight file opened inside a Diffusers adapter directory.
    pub const DIRECTORY_WEIGHTS: &str = "pytorch_lora_weights.safetensors";

    /// Open a local safetensors file, a directory containing `pytorch_lora_weights.safetensors`,
    /// or a Hub repository ID optionally followed by a safetensors path.
    pub async fn resolve(identifier: &str, options: PretrainedOptions) -> Result<Self> {
        let path = Path::new(identifier);
        let subfolder = &options.subfolder;
        if !subfolder.is_empty() {
            crate::pretrained::validate_relative(subfolder)?;
        }
        let (file, revision) = if path.is_dir() {
            (path.join(subfolder).join(Self::DIRECTORY_WEIGHTS), None)
        } else if path.is_file() {
            ensure!(subfolder.is_empty(), "an adapter file cannot have a subfolder");
            ensure!(
                path.extension().is_some_and(|s| s == "safetensors"),
                "expected a safetensors adapter"
            );
            (path.to_owned(), None)
        } else {
            ensure!(
                !identifier.is_empty() && !path.is_absolute() && !identifier.starts_with('.'),
                "invalid or missing adapter: {identifier}"
            );
            #[cfg(not(feature = "hf-hub"))]
            anyhow::bail!("Hub adapter IDs require the hf-hub feature");
            #[cfg(feature = "hf-hub")]
            {
                let (owner, rest) = identifier.split_once('/').context("expected owner/repository")?;
                let (repo, file) = match rest.split_once('/') {
                    Some((repo, file)) => {
                        ensure!(
                            subfolder.is_empty() && file.ends_with(".safetensors"),
                            "expected a repository-relative safetensors file, without a subfolder override"
                        );
                        (repo, file.to_owned())
                    }
                    None => (rest, crate::pretrained::repo_file(subfolder, Self::DIRECTORY_WEIGHTS)),
                };
                let mut options = options;
                options.subfolder.clear();
                let (hub, path) =
                    crate::pretrained::HubFiles::resolve_beside_model(&format!("{owner}/{repo}"), options, &file)
                        .await?;
                (path, Some(hub.revision().to_owned()))
            }
        };
        let file = clumsy_nn::peft::AdapterFile::open_component(file, "transformer").await?;
        let source = AdapterSource::new(file, revision);
        Ok(Self { source, strength: 1. })
    }

    /// Multiply the configured alpha/rank when applying this adapter. Defaults
    /// to 1. Zero still validates all targets; negative strengths are allowed.
    pub fn with_strength(mut self, strength: f64) -> Result<Self> {
        ensure!(strength.is_finite(), "LoRA model strength must be finite");
        self.strength = strength;
        Ok(self)
    }

    /// Validated factor headers and the immutable revision for a Hub source.
    pub fn source(&self) -> &AdapterSource {
        &self.source
    }

    pub(in crate::qwen::image2_1) async fn inference(&self) -> Result<ModelLoadOptions> {
        let (mut lora, factors) = self.source.file().read().await?;
        lora.alpha *= self.strength;
        lora.check()?;
        Ok(ModelLoadOptions {
            lora: Some(lora),
            lora_factors: Some(factors),
            ..Default::default()
        })
    }
}
