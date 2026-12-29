use crate::{
    AdapterSource,
    PretrainedOptions,
    model::ComponentWeights,
};
use anyhow::{
    Result,
    ensure,
};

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
        let source =
            AdapterSource::resolve_component(identifier, options, "transformer", Self::DIRECTORY_WEIGHTS).await?;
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

    pub(in crate::qwen::image2_1) async fn inference(&self) -> Result<ComponentWeights> {
        let (mut lora, factors) = self.source.file().read().await?;
        lora.alpha *= self.strength;
        lora.check()?;
        Ok(ComponentWeights {
            lora: Some(lora),
            lora_factors: Some(factors),
            ..Default::default()
        })
    }
}
