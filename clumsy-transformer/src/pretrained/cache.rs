//! Mirror the SDK's private `hf_hub::cache::storage` layout for both
//! acquisition and selected-file removal. Keep snapshot symlinks intact.
use anyhow::{
    Context,
    Result,
    ensure,
};
use std::path::{
    Path,
    PathBuf,
};

pub fn is_commit(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Paths only. Callers validate repository identity and filesystem ownership
/// before creating or removing entries.
pub struct HubCache {
    pub repository: PathBuf,
    pub snapshots: PathBuf,
    pub blobs: PathBuf,
    pub locks: PathBuf,
}

impl HubCache {
    pub fn model(cache: &Path, repository: &str) -> Self {
        Self::for_kind(cache, "models", repository)
    }

    pub(super) fn for_kind(cache: &Path, plural: &str, repository: &str) -> Self {
        let folder = format!("{plural}--{}", repository.replace('/', "--"));
        let repository = cache.join(&folder);
        Self {
            snapshots: repository.join("snapshots"),
            blobs: repository.join("blobs"),
            locks: cache.join(".locks").join(folder),
            repository,
        }
    }

    pub fn blob_lock(&self, name: &str) -> PathBuf {
        self.locks.join(format!("{name}.lock"))
    }
}

/// Recover a snapshot directory and its commit from a cached member path.
pub fn snapshot_for_file<'a>(path: &'a Path, filename: &str) -> Result<(&'a Path, &'a str)> {
    ensure!(
        clumsy_nn::is_asset_path(filename) && path.ends_with(filename),
        "Hub cache path does not match requested file {filename}"
    );
    let snapshot = path
        .ancestors()
        .nth(filename.split('/').count())
        .context("invalid Hub snapshot path")?;
    ensure!(
        snapshot
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "snapshots"),
        "expected a Hub cache snapshot"
    );
    let revision = snapshot
        .file_name()
        .and_then(|name| name.to_str())
        .context("invalid Hub revision")?;
    ensure!(is_commit(revision), "invalid resolved Hub commit");
    Ok((snapshot, revision))
}
