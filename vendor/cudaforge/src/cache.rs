//! Global content-addressed library cache.

use crate::compute_cap::GpuArch;
use crate::error::{Error, Result};
use crate::hash::{finalize_hex, hash_file};
use crate::toolkit::{resolve_ccbin, resolve_executable, CudaToolkit};
use fs2::FileExt;
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use walkdir::WalkDir;

const BUILD_CACHE_SCHEMA: &str = "2";
const COMPLETE_MARKER: &str = ".cudaforge-complete";

/// Immutable static library produced by the global build cache.
#[derive(Debug, Clone)]
pub struct CachedLibrary {
    archive_path: PathBuf,
    link_name: String,
}

impl CachedLibrary {
    /// Full path to the cached static archive.
    pub fn archive_path(&self) -> &Path {
        &self.archive_path
    }

    /// Directory to pass to `cargo::rustc-link-search`.
    pub fn link_dir(&self) -> &Path {
        self.archive_path
            .parent()
            .expect("cached library always has a parent directory")
    }

    /// Library name to pass to `cargo::rustc-link-lib`.
    pub fn link_name(&self) -> &str {
        &self.link_name
    }
}

fn shared_cache_root(
    cudaforge_home: Option<&OsStr>,
    cargo_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    if let Some(path) = cudaforge_home {
        panic!(
            "CUDAFORGE_HOME is forbidden (set to {path:?}); unset it so all builds use the shared Cudaforge cache"
        );
    }

    let cargo_home = if let Some(cargo_home) = cargo_home {
        PathBuf::from(cargo_home)
    } else if let Some(home) = home {
        PathBuf::from(home).join(".cargo")
    } else {
        return Err(Error::InvalidConfig(
            "shared cache requires CARGO_HOME or HOME".to_string(),
        ));
    };
    Ok(cargo_home.join("cudaforge"))
}

/// Resolve the one shared cache root used by libraries and Git dependencies.
///
/// Per-command `CUDAFORGE_HOME` overrides are rejected because they fragment
/// compiled artifacts across cache roots and cause avoidable full rebuilds.
pub(crate) fn global_cache_root() -> Result<PathBuf> {
    let cudaforge_home = std::env::var_os("CUDAFORGE_HOME");
    let cargo_home = std::env::var_os("CARGO_HOME");
    let home = std::env::var_os("HOME");
    let root = shared_cache_root(
        cudaforge_home.as_deref(),
        cargo_home.as_deref(),
        home.as_deref(),
    )?;
    fs::create_dir_all(&root)?;
    Ok(root)
}

pub(crate) struct BuildInput {
    pub path: PathBuf,
    pub gpu_arch: GpuArch,
    pub arguments: Vec<String>,
}

pub(crate) struct BuildIdentity<'a> {
    pub namespace: &'a str,
    pub library_name: &'a str,
    pub toolkit: &'a CudaToolkit,
    pub ccbin: Option<&'a str>,
    pub target: &'a str,
    pub dependency_identity: &'a [String],
    pub inputs: &'a [BuildInput],
    pub watch_paths: &'a [PathBuf],
}

impl BuildIdentity<'_> {
    pub fn key(&self) -> Result<String> {
        let mut hasher = Sha256::new();
        hash_component(&mut hasher, b"schema", BUILD_CACHE_SCHEMA.as_bytes());
        hash_component(
            &mut hasher,
            b"cudaforge-version",
            env!("CARGO_PKG_VERSION").as_bytes(),
        );
        hash_component(&mut hasher, b"namespace", self.namespace.as_bytes());
        hash_component(&mut hasher, b"library", self.library_name.as_bytes());
        hash_component(&mut hasher, b"target", self.target.as_bytes());

        hash_compiler_identity(&mut hasher, self.toolkit, self.ccbin)?;

        for component in self.dependency_identity {
            hash_component(&mut hasher, b"dependency", component.as_bytes());
        }

        for input in self.inputs {
            hash_component(
                &mut hasher,
                b"source-path",
                input.path.to_string_lossy().as_bytes(),
            );
            hash_component(
                &mut hasher,
                b"source-content",
                hash_file(&input.path)?.as_bytes(),
            );
            hash_component(
                &mut hasher,
                b"gpu-architecture",
                input.gpu_arch.to_nvcc_arch().as_bytes(),
            );
            for argument in &input.arguments {
                hash_component(&mut hasher, b"source-argument", argument.as_bytes());
            }
        }

        hash_watch_paths(&mut hasher, self.watch_paths)?;
        Ok(finalize_hex(hasher))
    }
}

pub(crate) fn compiler_fingerprint(
    toolkit: &CudaToolkit,
    ccbin: Option<&str>,
) -> Result<String> {
    let mut hasher = Sha256::new();
    hash_nvcc_identity(&mut hasher, toolkit)?;
    if let Some(ccbin) = ccbin {
        let path = Path::new(ccbin);
        let resolved = resolve_ccbin(path).ok_or_else(|| {
            Error::InvalidConfig(format!(
                "ccbin must resolve to a host compiler executable or directory: {}",
                path.display()
            ))
        })?;
        hash_resolved_tool(&mut hasher, b"ccbin", &resolved)?;
    }
    Ok(finalize_hex(hasher))
}

fn hash_compiler_identity(
    hasher: &mut Sha256,
    toolkit: &CudaToolkit,
    ccbin: Option<&str>,
) -> Result<()> {
    hash_nvcc_identity(hasher, toolkit)?;

    if let Some(ccbin) = ccbin {
        hash_tool(hasher, b"ccbin", Path::new(ccbin))?;
    }
    Ok(())
}

fn hash_nvcc_identity(hasher: &mut Sha256, toolkit: &CudaToolkit) -> Result<()> {
    let nvcc_path = toolkit
        .nvcc_path
        .canonicalize()
        .unwrap_or_else(|_| toolkit.nvcc_path.clone());
    hash_component(
        hasher,
        b"nvcc-version",
        toolkit.version.as_deref().unwrap_or("").as_bytes(),
    );
    hash_tool(hasher, b"nvcc", &nvcc_path)?;
    Ok(())
}

fn hash_tool(hasher: &mut Sha256, kind: &[u8], path: &Path) -> Result<()> {
    let resolved = resolve_executable(path).ok_or_else(|| {
        Error::InvalidConfig(format!(
            "{} must resolve to a regular executable file for cached builds: {}",
            String::from_utf8_lossy(kind),
            path.display()
        ))
    })?;
    hash_resolved_tool(hasher, kind, &resolved)
}

fn hash_resolved_tool(hasher: &mut Sha256, kind: &[u8], resolved: &Path) -> Result<()> {
    hash_component(hasher, b"tool-kind", kind);
    hash_component(
        hasher,
        b"tool-path",
        resolved.to_string_lossy().as_bytes(),
    );
    hash_component(
        hasher,
        b"tool-content",
        hash_file(&resolved)?.as_bytes(),
    );
    Ok(())
}

fn hash_watch_paths(hasher: &mut Sha256, paths: &[PathBuf]) -> Result<()> {
    let mut roots = paths.to_vec();
    roots.sort();

    for root in roots {
        hash_component(hasher, b"watch-root", root.to_string_lossy().as_bytes());
        if root.is_file() {
            hash_component(hasher, b"watch-kind", b"file");
            hash_component(hasher, b"watch-content", hash_file(&root)?.as_bytes());
        } else if root.is_dir() {
            hash_component(hasher, b"watch-kind", b"directory");
            for file in collect_files(&root, "watched path")? {
                hash_component(
                    hasher,
                    b"watched-path",
                    file.to_string_lossy().as_bytes(),
                );
                hash_component(
                    hasher,
                    b"watched-content",
                    hash_file(&file)?.as_bytes(),
                );
            }
        } else {
            hash_component(hasher, b"watch-kind", b"missing");
        }
    }
    Ok(())
}

fn collect_files(root: &Path, kind: &str) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in WalkDir::new(root).follow_links(true) {
        let entry = entry.map_err(|error| {
            Error::CacheError(format!(
                "failed to traverse {kind} {}: {error}",
                root.display()
            ))
        })?;
        if entry.path().is_file() {
            files.push(entry.into_path());
        }
    }
    files.sort();
    Ok(files)
}

fn hash_component(hasher: &mut Sha256, name: &[u8], value: &[u8]) {
    hasher.update((name.len() as u64).to_le_bytes());
    hasher.update(name);
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

pub(crate) struct CacheEntry {
    namespace_dir: PathBuf,
    final_dir: PathBuf,
    key: String,
    archive_filename: String,
    link_name: String,
}

impl CacheEntry {
    pub fn new(
        cache_root: &Path,
        namespace: &str,
        key: String,
        library_name: &str,
        target: &str,
    ) -> Result<Self> {
        validate_name("cache namespace", namespace)?;
        validate_name("library name", library_name)?;
        let namespace_dir = cache_root.join("build").join(namespace);
        fs::create_dir_all(&namespace_dir)?;
        let final_dir = namespace_dir.join(&key);
        let archive_filename = if target.contains("msvc") {
            format!("{library_name}.lib")
        } else {
            format!("lib{library_name}.a")
        };
        Ok(Self {
            namespace_dir,
            final_dir,
            key,
            archive_filename,
            link_name: library_name.to_string(),
        })
    }

    pub fn lock(&self) -> Result<CacheLock> {
        let lock_path = self.namespace_dir.join(format!("{}.lock", self.key));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        file.lock_exclusive()
            .map_err(|error| Error::CacheError(format!("failed to lock {}: {error}", lock_path.display())))?;
        Ok(CacheLock { file })
    }

    pub fn completed_library(&self) -> Result<Option<CachedLibrary>> {
        let marker = self.final_dir.join(COMPLETE_MARKER);
        let archive_path = self.final_dir.join(&self.archive_filename);
        if marker.is_file()
            && archive_path.is_file()
            && fs::read_to_string(&marker)?.trim() == self.key
        {
            return Ok(Some(CachedLibrary {
                archive_path,
                link_name: self.link_name.clone(),
            }));
        }
        if self.final_dir.exists() {
            fs::remove_dir_all(&self.final_dir)?;
        }
        Ok(None)
    }

    pub fn staging(&self) -> Result<StagingDirectory> {
        self.remove_stale_staging()?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = self.namespace_dir.join(format!(
            "{}.tmp-{}-{nonce}",
            self.key,
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(StagingDirectory {
            path,
            published: false,
        })
    }

    pub fn archive_path_in(&self, directory: &Path) -> PathBuf {
        directory.join(&self.archive_filename)
    }

    pub fn publish(&self, mut staging: StagingDirectory) -> Result<CachedLibrary> {
        let archive_path = self.archive_path_in(&staging.path);
        if !archive_path.is_file() {
            return Err(Error::CacheError(format!(
                "cached build did not produce {}",
                archive_path.display()
            )));
        }
        fs::write(staging.path.join(COMPLETE_MARKER), format!("{}\n", self.key))?;
        fs::rename(&staging.path, &self.final_dir)?;
        staging.published = true;
        Ok(CachedLibrary {
            archive_path: self.final_dir.join(&self.archive_filename),
            link_name: self.link_name.clone(),
        })
    }

    fn remove_stale_staging(&self) -> Result<()> {
        let prefix = format!("{}.tmp-", self.key);
        for entry in fs::read_dir(&self.namespace_dir)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                let path = entry.path();
                if path.is_dir() {
                    fs::remove_dir_all(path)?;
                } else {
                    fs::remove_file(path)?;
                }
            }
        }
        Ok(())
    }
}

fn validate_name(kind: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        || matches!(value, "." | "..")
    {
        return Err(Error::InvalidConfig(format!(
            "invalid {kind} {value:?}, expected ASCII letters, digits, '.', '-' or '_'"
        )));
    }
    Ok(())
}

pub(crate) struct CacheLock {
    file: File,
}

impl Drop for CacheLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

pub(crate) struct StagingDirectory {
    path: PathBuf,
    published: bool,
}

impl StagingDirectory {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[test]
    #[should_panic(expected = "CUDAFORGE_HOME is forbidden")]
    fn custom_cache_root_is_rejected() {
        let _ = shared_cache_root(
            Some(OsStr::new("isolated-cache")),
            Some(OsStr::new("cargo-home")),
            Some(OsStr::new("home")),
        );
    }

    #[test]
    fn shared_cache_root_uses_cargo_home() {
        let root = shared_cache_root(
            None,
            Some(OsStr::new("cargo-home")),
            Some(OsStr::new("isolated-home")),
        )
        .unwrap();
        assert_eq!(root, PathBuf::from("cargo-home").join("cudaforge"));

        let root = shared_cache_root(None, None, Some(OsStr::new("home"))).unwrap();
        assert_eq!(root, PathBuf::from("home").join(".cargo").join("cudaforge"));
    }

    #[cfg(unix)]
    fn write_executable(path: &Path, contents: &str) {
        fs::write(path, contents).unwrap();
        let mut permissions = fs::metadata(path).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn incremental_fingerprint_accepts_ccbin_directory() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-ccbin-directory-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ccbin = root.join("host");
        fs::create_dir_all(&ccbin).unwrap();
        let nvcc = root.join("nvcc");
        write_executable(&nvcc, "nvcc");
        write_executable(&ccbin.join("gcc"), "first");
        let toolkit = CudaToolkit {
            nvcc_path: nvcc,
            include_dir: root.join("include"),
            lib_dir: root.join("lib"),
            version: Some("13.3".to_string()),
        };

        let first =
            compiler_fingerprint(&toolkit, Some(ccbin.to_str().unwrap())).unwrap();
        write_executable(&ccbin.join("gcc"), "second");
        let second =
            compiler_fingerprint(&toolkit, Some(ccbin.to_str().unwrap())).unwrap();
        assert_ne!(first, second);

        let compiler = ccbin.join("gcc");
        let incremental =
            compiler_fingerprint(&toolkit, Some(compiler.to_str().unwrap())).unwrap();
        let mut cached_hasher = Sha256::new();
        hash_compiler_identity(
            &mut cached_hasher,
            &toolkit,
            Some(compiler.to_str().unwrap()),
        )
        .unwrap();
        assert_eq!(incremental, finalize_hex(cached_hasher));

        let mut cached_hasher = Sha256::new();
        assert!(
            hash_compiler_identity(
                &mut cached_hasher,
                &toolkit,
                Some(ccbin.to_str().unwrap())
            )
            .is_err()
        );

        fs::remove_dir_all(root).unwrap();
    }
}
