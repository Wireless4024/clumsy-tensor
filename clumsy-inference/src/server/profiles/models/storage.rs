//! Generated whole-cache allocations are the only filesystem removal authority.
use super::*;

const OWNER_FORMAT: &str = "clumsy.inference.owned-cache.v1";
const OWNER_FILE: &str = "owner.json";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Marker {
    format: String,
    key: String,
}

pub(super) fn validate_key(key: &str) -> Result<()> {
    ensure!(
        !key.is_empty()
            && key.len() <= 128
            && key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte)),
        "invalid managed cache key"
    );
    Ok(())
}

/// Resolve existing ancestors for boundary checks, without changing public
/// source identities. Missing descendants cannot hide an existing symlink.
pub(super) fn projected(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    for ancestor in absolute.ancestors() {
        match ancestor.canonicalize() {
            Ok(mut existing) => {
                let suffix = absolute.strip_prefix(ancestor)?;
                ensure!(
                    suffix.as_os_str().is_empty() || existing.is_dir(),
                    "storage ancestor is not a directory"
                );
                for part in suffix.components() {
                    match part {
                        Component::Normal(name) => existing.push(name),
                        Component::CurDir => (),
                        Component::ParentDir => {
                            existing.pop();
                        }
                        _ => anyhow::bail!("invalid storage descendant"),
                    }
                }
                return Ok(existing);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(error) => return Err(error).with_context(|| format!("resolve storage boundary {}", path.display())),
        }
    }
    anyhow::bail!("storage path has no existing ancestor")
}

pub(super) fn within(path: &Path, root: &Path) -> Result<bool> {
    Ok(projected(path)?.starts_with(projected(root)?))
}

pub(crate) fn effective_cache_dir(source: &str, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_path_buf());
    }
    #[cfg(feature = "hf-hub")]
    if !Path::new(source).is_absolute() && !Path::new(source).exists() {
        return Some(clumsy_transformer::pretrained::default_hub_cache_dir());
    }
    #[cfg(not(feature = "hf-hub"))]
    let _ = source;
    None
}

/// A configured path needs each symlink used to open it, not only its final
/// target. Removing the allocation containing any of those links breaks lookup.
fn lookup_uses_owned_link(storage: &Path, path: &Path) -> Result<bool> {
    let mut pending = vec![std::path::absolute(path)?];
    let mut visited = std::collections::HashSet::new();
    while let Some(path) = pending.pop() {
        // Inspect the entry itself: a trailing slash would make lstat follow
        // a directory link. Components preserve `..` and do not resolve links.
        let path: PathBuf = path.components().collect();
        for link in path.ancestors().filter(|p| p.is_symlink()) {
            if let (Some(parent), Some(name)) = (link.parent(), link.file_name()) {
                let entry = parent.canonicalize()?.join(name);
                if entry.starts_with(storage) {
                    return Ok(true);
                }
                if visited.insert(entry.clone()) {
                    pending.push(entry.with_file_name(fs::read_link(&entry)?));
                }
            }
        }
    }
    Ok(false)
}

/// Typed file consumers may name a component or its containing cache. Protect
/// both containment directions and any owned links on the lookup path.
pub(crate) fn paths_reference_storage<'a>(storage: &Path, paths: impl IntoIterator<Item = &'a Path>) -> Result<bool> {
    // A snapshot pointer and its blob are different lookup dependencies. Keep
    // the pointer's directory relationship before resolving its final symlink.
    let location = match (storage.parent(), storage.file_name()) {
        (Some(parent), Some(name)) => projected(parent)?.join(name),
        _ => projected(storage)?,
    };
    let storage = projected(storage)?;
    for path in paths {
        if !path.as_os_str().is_empty() {
            let absolute = std::path::absolute(path)?;
            let target = projected(path)?;
            if absolute.starts_with(&location)
                || location.starts_with(&absolute)
                || target.starts_with(&location)
                || location.starts_with(&target)
                || target.starts_with(&storage)
                || storage.starts_with(&target)
                || lookup_uses_owned_link(&storage, path)?
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn real_directory(path: &Path, missing: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            ensure!(
                metadata.file_type().is_dir(),
                "managed path is not a real directory: {}",
                path.display()
            );
            Ok(true)
        }
        Err(error) if missing && error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("inspect managed directory {}", path.display())),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Removal {
    root: PathBuf,
    key: String,
    directory: PathBuf,
    cache: PathBuf,
    allow_missing: bool,
}

impl Removal {
    pub(super) fn new(root: &Path, key: &str) -> Result<Self> {
        validate_key(key)?;
        ensure!(root.is_absolute(), "managed storage root must be absolute");
        let root = root.to_path_buf();
        let directory = root.join(MANAGED_DIRECTORY).join(key);
        Ok(Self {
            root,
            key: key.into(),
            cache: directory.join("hub"),
            directory,
            allow_missing: false,
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }
    pub fn cache_dir(&self) -> &Path {
        &self.cache
    }
    pub(super) fn key(&self) -> &str {
        &self.key
    }

    pub(super) fn after_tombstone(mut self) -> Self {
        self.allow_missing = true;
        self
    }

    /// True means a marked allocation exists. Missing allocations are accepted
    /// only after the registry has durably published removal intent.
    pub(super) fn validate(&self, missing: bool) -> Result<bool> {
        ensure!(self.root.canonicalize()? == self.root, "managed storage root changed");
        real_directory(&self.root, false)?;
        if !real_directory(&self.root.join(MANAGED_DIRECTORY), missing)? || !real_directory(&self.directory, missing)? {
            return Ok(false);
        }
        let owner = self.directory.join(OWNER_FILE);
        let metadata = match fs::symlink_metadata(&owner) {
            Ok(metadata) => metadata,
            Err(error)
                if missing
                    && error.kind() == std::io::ErrorKind::NotFound
                    && fs::read_dir(&self.directory)?.next().is_none() =>
            {
                return Ok(true);
            }
            Err(error) => return Err(error).context("inspect managed cache marker"),
        };
        ensure!(
            metadata.file_type().is_file() && metadata.len() <= 4096,
            "managed cache marker must be a bounded regular file"
        );
        let marker: Marker = serde_json::from_slice(&fs::read(owner)?).context("read managed cache marker")?;
        ensure!(
            marker.format == OWNER_FORMAT && marker.key == self.key,
            "managed cache marker does not match"
        );
        // HF snapshot pointers may be symlinks, but its cache root must not be.
        real_directory(&self.cache, true)?;
        Ok(true)
    }

    /// Run on the caller's blocking worker. std::fs removes child symlinks rather
    /// than traversing their targets; the allocation and its parents are real dirs.
    pub fn remove_files(&self) -> Result<()> {
        if self.validate(self.allow_missing)? {
            // Keep the marker through every payload operation, so an interrupted
            // directory removal can retry. After the marker is removed, only an
            // empty leaf may be finished using persisted removal intent.
            for entry in fs::read_dir(&self.directory)? {
                let entry = entry?;
                if entry.file_name() == OWNER_FILE {
                    continue;
                }
                if entry.file_type()?.is_dir() {
                    fs::remove_dir_all(entry.path())?;
                } else {
                    fs::remove_file(entry.path())?;
                }
            }
            match fs::remove_file(self.directory.join(OWNER_FILE)) {
                Ok(()) => (),
                Err(error) if self.allow_missing && error.kind() == std::io::ErrorKind::NotFound => (),
                Err(error) => return Err(error).context("remove managed cache marker"),
            }
            fs::remove_dir(&self.directory).context("remove managed model cache")?;
        }
        Ok(())
    }
}

pub(super) fn allocate(root: &Path, key: &str) -> Result<Removal> {
    let removal = Removal::new(root, key)?;
    ensure!(
        projected(&removal.root)? == removal.root,
        "managed storage root changed"
    );
    fs::create_dir_all(&removal.root).context("create profiles root")?;
    real_directory(&removal.root, false)?;
    let managed = removal.root.join(MANAGED_DIRECTORY);
    match fs::create_dir(&managed) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            real_directory(&managed, false)?;
        }
        Err(error) => return Err(error).context("create managed storage root"),
    }
    fs::create_dir(&removal.directory).context("create fresh managed cache allocation")?;
    let result = (|| {
        let marker = Marker {
            format: OWNER_FORMAT.into(),
            key: key.into(),
        };
        let mut owner = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(removal.directory.join(OWNER_FILE))?;
        owner.write_all(&(serde_json::to_string(&marker)? + "\n").into_bytes())?;
        fs::create_dir(&removal.cache)?;
        Ok::<_, anyhow::Error>(())
    })();
    if let Err(error) = result {
        // No network work has begun and create_dir proved this leaf was new.
        fs::remove_dir_all(&removal.directory).context("rollback incomplete cache allocation")?;
        return Err(error);
    }
    Ok(removal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_references_resolve_relative_paths_symlinks_and_missing_descendants() -> Result<()> {
        struct Directory(PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = Directory(std::env::current_dir()?.join("target").join(format!(
            "storage-references-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos())));
        let storage = root.0.join("owned");
        let outside = root.0.join("outside");
        fs::create_dir_all(storage.join("hub"))?;
        fs::create_dir(&outside)?;
        let child = storage.join("hub/missing.safetensors");
        let relative = child.strip_prefix(std::env::current_dir()?)?;
        assert!(paths_reference_storage(&storage, [relative])?);
        assert!(paths_reference_storage(&storage, [root.0.as_path()])?);
        assert!(!paths_reference_storage(&storage, [outside.as_path(), Path::new("")])?);
        #[cfg(unix)]
        {
            let linked = outside.join("codec");
            std::os::unix::fs::symlink(storage.join("hub"), &linked)?;
            assert!(paths_reference_storage(
                &storage,
                [linked.join("weights.bin").as_path()]
            )?);
        }
        let invalid = outside.join("regular-file");
        fs::write(&invalid, b"file")?;
        assert!(paths_reference_storage(&storage, [invalid.join("not-a-directory").as_path()]).is_err());
        assert_eq!(effective_cache_dir("owner/repo", Some(&outside)), Some(outside));
        assert!(effective_cache_dir(storage.to_str().unwrap(), None).is_none());
        Ok(())
    }
}
