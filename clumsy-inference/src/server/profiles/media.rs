//! Validate the common fields without flattening strict public request types.
use super::*;
use crate::server::{
    ApiError,
    compiled_device,
    parse_device,
    pretrained,
};
use clumsy_nn::resource::MemoryPolicy;
use std::borrow::Cow;

#[cfg(feature = "audio-io")]
pub const DEFAULT_REVISION: &str = "main";
pub const MAX_ALIAS_BYTES: usize = 128;

pub fn nonblank(value: &str, maximum: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum
}

pub fn source(value: &str) -> bool {
    nonblank(value, pretrained::MAX_SOURCE_BYTES)
}

pub fn alias(value: &str, name: &str) -> Result<(), ApiError> {
    if !nonblank(value, MAX_ALIAS_BYTES) {
        return Err(ApiError::invalid(
            "model",
            format!("{name} alias must contain 1–{MAX_ALIAS_BYTES} bytes"),
        ));
    }
    Ok(())
}

pub fn limits(
    workspace_bytes: u64,
    policy: &MemoryPolicy,
    valid: bool,
    message: impl FnOnce() -> String,
) -> Result<(), ApiError> {
    if !valid || workspace_bytes > isize::MAX as u64 {
        return Err(ApiError::invalid("configuration", message()));
    }
    policy
        .validate()
        .map_err(|e| ApiError::invalid("phase_memory", e.to_string()))?;
    Ok(())
}

pub fn parse_compiled_device(device: &str) -> Result<DeviceSelector, ApiError> {
    parse_device(device).and_then(compiled_device)
}

/// Retain the lookup paths, not their canonical targets. In particular an
/// adapter's directory and its component links can use different allocations.
#[derive(Default)]
pub struct Paths<'a> {
    checkpoints: Vec<&'a Path>,
    files: Vec<Cow<'a, Path>>,
}
impl<'a> Paths<'a> {
    pub fn add(&mut self, path: impl Into<Cow<'a, Path>>) {
        self.files.push(path.into());
    }
    pub fn source(&mut self, source: &'a str, cache: Option<&'a Path>) {
        let path = Path::new(source);
        let local = path.is_absolute() || path.exists();
        if local {
            self.checkpoints.push(path);
        }
        if let Some(cache) = cache {
            self.add(cache);
        } else if let Some(cache) = models::cache_for(!local && !source.is_empty(), None) {
            self.add(cache);
        }
    }
    pub fn adapter(&mut self, directory: Option<&'a Path>) {
        if let Some(directory) = directory {
            self.add(directory);
            self.files.extend(adapter_files(directory).map(Cow::Owned));
        }
    }
    pub fn guard(&self, directory: &Path) -> Result<()> {
        for &path in &self.checkpoints {
            // A checkpoint can be a single file in a model directory.
            let root = if path.is_file() {
                path.parent().unwrap_or(path)
            } else {
                path
            };
            ensure_separate_profile(directory, root)?;
        }
        for path in &self.files {
            if !path.as_os_str().is_empty() {
                ensure_separate_profile(directory, path)?;
            }
        }
        Ok(())
    }
    pub fn references(&self, storage: &Path) -> Result<bool> {
        models::paths_reference_storage(
            storage,
            self.checkpoints
                .iter()
                .copied()
                .chain(self.files.iter().map(AsRef::as_ref)),
        )
    }
}
