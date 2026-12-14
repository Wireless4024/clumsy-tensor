use anyhow::{
    Context,
    Result,
};
use std::{
    borrow::Cow,
    path::Path,
};

/// A component's configuration location and optional independent weight file.
/// An override uses external JSON; without one, each component interprets its
/// own directory or prepared artifact.
#[derive(Clone, Copy)]
pub struct ComponentSource<'a> {
    pub config: &'a Path,
    pub weights: Option<&'a Path>,
}
impl<'a> ComponentSource<'a> {
    pub fn new(config: &'a Path) -> Self {
        Self { config, weights: None }
    }
    pub(super) fn read_config(self) -> Result<serde_json::Value> {
        let path = if self.config.is_dir() {
            self.config.join("config.json")
        } else {
            self.config.to_owned()
        };
        serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("reading component config {}", path.display()))?,
        )
        .with_context(|| format!("parsing component config {}", path.display()))
    }
    /// An explicit override never probes stock weights. Otherwise Diffusers
    /// safetensors take priority, then standard safetensors, then any additional
    /// filenames the component can load (in their declared order).
    pub(super) fn weight_path(self, additional: &[&str]) -> Result<Cow<'a, Path>> {
        if let Some(path) = self.weights {
            return Ok(Cow::Borrowed(path));
        }
        for name in [
            "diffusion_pytorch_model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors",
            "model.safetensors.index.json",
            "model.safetensors",
        ]
        .iter()
        .chain(additional)
        {
            let path = self.config.join(name);
            if path.try_exists()? {
                return Ok(Cow::Owned(path));
            }
        }
        anyhow::bail!("Image 2.1 component weights not found in {}", self.config.display());
    }
}
