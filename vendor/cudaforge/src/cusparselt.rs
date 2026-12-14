//! Pinned cuSPARSELt package resolution for build scripts.

use crate::cache::global_cache_root;
use crate::error::{Error, Result};
use crate::hash::hash_file;
use fs2::FileExt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const CACHE_SCHEMA: &str = "1";
const COMPLETE_MARKER: &str = ".cudaforge-cusparselt-complete";
const PACKAGE_VERSION: &str = "0.9.1.1";
const EXPECTED_HEADER_DEFINES: &[&str] = &[
    "#define CUSPARSELT_VER_MAJOR 0",
    "#define CUSPARSELT_VER_MINOR 9",
    "#define CUSPARSELT_VER_PATCH 1",
    "#define CUSPARSELT_VER_BUILD 1",
];

#[derive(Clone, Copy)]
struct PackageSpec<'a> {
    archive_name: &'a str,
    archive_root: &'a str,
    archive_url: &'a str,
    archive_sha256: &'a str,
}

const CUSPARSELT_PACKAGE: PackageSpec<'static> = PackageSpec {
    archive_name: "libcusparse_lt-linux-x86_64-0.9.1.1_cuda13-archive.tar.xz",
    archive_root: "libcusparse_lt-linux-x86_64-0.9.1.1_cuda13-archive",
    archive_url: "https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-x86_64/libcusparse_lt-linux-x86_64-0.9.1.1_cuda13-archive.tar.xz",
    archive_sha256: "e77c16595ce572fbd5d98c5a4959bb955055b5f8c339f5695430358e177360ff",
};

/// A validated cuSPARSELt 0.9.1.1 package for Linux x86_64 and CUDA 13.
///
/// Resolution first honors an extracted `CUSPARSELT_PATH`. Otherwise it reuses
/// the shared `$CARGO_HOME/cudaforge` cache, provisions from a
/// checksum-verified `CUSPARSELT_ARCHIVE` when supplied, or downloads the pinned
/// NVIDIA archive. Enabling the Cargo feature alone performs no I/O; provisioning
/// occurs only when [`CuSparseLt::resolve`] is called.
#[derive(Debug, Clone)]
pub struct CuSparseLt {
    root: PathBuf,
    lib_dir: PathBuf,
}

impl CuSparseLt {
    /// Resolve the pinned cuSPARSELt package.
    ///
    /// Cached publication is protected by an exclusive lock and an atomic rename,
    /// so interrupted or concurrent builds cannot observe a partial package.
    pub fn resolve() -> Result<Self> {
        emit_cargo_rerun_directives();
        ensure_supported_target()?;

        if let Some(root) = std::env::var_os("CUSPARSELT_PATH") {
            let root = PathBuf::from(root);
            let package = package_from_root(&root)?;
            println!(
                "cargo:warning=Using cuSPARSELt from CUSPARSELT_PATH={}",
                package.root.display()
            );
            return Ok(package);
        }

        let cache_root = global_cache_root()?;
        let archive = std::env::var_os("CUSPARSELT_ARCHIVE").map(PathBuf::from);
        resolve_cached(
            &CUSPARSELT_PACKAGE,
            &cache_root,
            archive.as_deref(),
        )
    }

    /// Emit Cargo metadata for statically linking cuSPARSELt and its native dependencies.
    pub fn emit_cargo_link_directives(&self) {
        println!("cargo:rustc-link-search=native={}", self.lib_dir.display());
        println!("cargo:rustc-link-lib=static=cusparseLt_static");
        println!("cargo:rustc-link-lib=dylib=cusparse");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
    }
}

fn emit_cargo_rerun_directives() {
    for variable in [
        "CUSPARSELT_PATH",
        "CUSPARSELT_ARCHIVE",
        "CUDAFORGE_HOME",
        "CARGO_HOME",
        "HOME",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
}

fn ensure_supported_target() -> Result<()> {
    let target_os =
        std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| std::env::consts::OS.to_string());
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH")
        .unwrap_or_else(|_| std::env::consts::ARCH.to_string());
    if target_os != "linux" || target_arch != "x86_64" {
        return Err(Error::InvalidConfig(format!(
            "the pinned cuSPARSELt package supports only Linux x86_64, not {target_os} {target_arch}"
        )));
    }
    Ok(())
}

fn resolve_cached(
    spec: &PackageSpec<'_>,
    cache_root: &Path,
    archive_override: Option<&Path>,
) -> Result<CuSparseLt> {
    let cache_dir = cache_root.join("packages").join("cusparselt");
    fs::create_dir_all(&cache_dir)?;
    let key = format!(
        "{PACKAGE_VERSION}-cuda13-linux-x86_64-{}",
        spec.archive_sha256
    );
    let final_dir = cache_dir.join(&key);
    let _lock = ArtifactLock::acquire(&cache_dir.join(format!("{key}.lock")))?;

    if let Some(package) = completed_package(spec, &final_dir)? {
        println!(
            "cargo:warning=Using cached cuSPARSELt at {}",
            package.root.display()
        );
        return Ok(package);
    }

    remove_path(&final_dir)?;
    remove_stale_staging(&cache_dir, &key)?;
    let staging = StagingDirectory::new(&cache_dir, &key)?;
    let archive = staging.path().join(spec.archive_name);

    if let Some(source) = archive_override {
        copy_local_archive(source, &archive)?;
    } else {
        download_archive(spec, &archive)?;
    }
    verify_archive(spec, &archive)?;
    extract_archive(spec, &archive, staging.path())?;
    fs::remove_file(&archive)?;
    package_from_root(staging.path())?;
    fs::write(staging.path().join(COMPLETE_MARKER), marker_contents(spec))?;
    staging.publish(&final_dir)?;

    let package = package_from_root(&final_dir)?;
    println!(
        "cargo:warning=Cached cuSPARSELt at {}",
        package.root.display()
    );
    Ok(package)
}

fn completed_package(spec: &PackageSpec<'_>, root: &Path) -> Result<Option<CuSparseLt>> {
    if !root.is_dir() {
        return Ok(None);
    }
    let marker = match fs::read_to_string(root.join(COMPLETE_MARKER)) {
        Ok(marker) => marker,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if marker != marker_contents(spec) {
        return Ok(None);
    }
    match package_from_root(root) {
        Ok(package) => Ok(Some(package)),
        Err(Error::InvalidConfig(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

fn package_from_root(root: &Path) -> Result<CuSparseLt> {
    if !root.is_dir() {
        return Err(Error::InvalidConfig(format!(
            "cuSPARSELt package root does not exist: {}",
            root.display()
        )));
    }

    let header = root.join("include").join("cusparseLt.h");
    if !header.is_file() {
        return Err(Error::InvalidConfig(format!(
            "cuSPARSELt package is missing {}",
            header.display()
        )));
    }
    let header_text = fs::read_to_string(&header).map_err(|error| {
        Error::InvalidConfig(format!("failed to read {}: {error}", header.display()))
    })?;
    if EXPECTED_HEADER_DEFINES
        .iter()
        .any(|expected| !header_text.contains(expected))
        || header_text.matches("uint8_t data[512]").count() != 5
    {
        return Err(Error::InvalidConfig(format!(
            "{} does not match the cuSPARSELt {PACKAGE_VERSION} ABI",
            header.display()
        )));
    }

    let static_library = root.join("lib").join("libcusparseLt_static.a");
    let metadata = fs::metadata(&static_library).map_err(|error| {
        Error::InvalidConfig(format!(
            "cuSPARSELt package is missing {}: {error}",
            static_library.display()
        ))
    })?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(Error::InvalidConfig(format!(
            "{} is not a non-empty static library",
            static_library.display()
        )));
    }

    let root = root.canonicalize().map_err(|error| {
        Error::InvalidConfig(format!(
            "failed to canonicalize cuSPARSELt package root {}: {error}",
            root.display()
        ))
    })?;
    Ok(CuSparseLt {
        lib_dir: root.join("lib"),
        root,
    })
}

fn marker_contents(spec: &PackageSpec<'_>) -> String {
    format!(
        "schema={CACHE_SCHEMA}\narchive={}\nsha256={}\n",
        spec.archive_name, spec.archive_sha256
    )
}

fn copy_local_archive(source: &Path, destination: &Path) -> Result<()> {
    let metadata = fs::metadata(source).map_err(|error| {
        Error::InvalidConfig(format!(
            "CUSPARSELT_ARCHIVE does not name a readable file at {}: {error}",
            source.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(Error::InvalidConfig(format!(
            "CUSPARSELT_ARCHIVE must name a file, got {}",
            source.display()
        )));
    }
    println!(
        "cargo:warning=Provisioning cuSPARSELt from CUSPARSELT_ARCHIVE={}",
        source.display()
    );
    fs::copy(source, destination)?;
    Ok(())
}

fn download_archive(spec: &PackageSpec<'_>, destination: &Path) -> Result<()> {
    println!(
        "cargo:warning=Downloading pinned cuSPARSELt archive {}",
        spec.archive_url
    );
    let status = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--retry",
            "3",
            "--silent",
            "--show-error",
            "--output",
        ])
        .arg(destination)
        .arg(spec.archive_url)
        .status()
        .map_err(|error| command_error("curl", error))?;
    if !status.success() {
        return Err(Error::CacheError(format!(
            "curl failed to download {} with status {status}",
            spec.archive_url
        )));
    }
    Ok(())
}

fn verify_archive(spec: &PackageSpec<'_>, archive: &Path) -> Result<()> {
    let actual = hash_file(archive)?;
    if actual != spec.archive_sha256 {
        return Err(Error::CacheError(format!(
            "cuSPARSELt archive checksum mismatch for {}: expected {}, got {actual}",
            archive.display(),
            spec.archive_sha256
        )));
    }
    Ok(())
}

fn extract_archive(spec: &PackageSpec<'_>, archive: &Path, destination: &Path) -> Result<()> {
    let entries = [
        format!("{}/include/cusparseLt.h", spec.archive_root),
        format!("{}/lib/libcusparseLt_static.a", spec.archive_root),
        format!("{}/LICENSE", spec.archive_root),
    ];
    let mut command = Command::new("tar");
    command
        .arg("-xJf")
        .arg(archive)
        .arg("-C")
        .arg(destination)
        .arg("--strip-components=1")
        .arg("--no-same-owner");
    command.args(&entries);
    let status = command
        .status()
        .map_err(|error| command_error("tar", error))?;
    if !status.success() {
        return Err(Error::CacheError(format!(
            "tar failed to extract {} with status {status}",
            archive.display()
        )));
    }
    Ok(())
}

fn command_error(command: &str, error: io::Error) -> Error {
    let hint = if error.kind() == io::ErrorKind::NotFound {
        format!(
            "; install {command}, set CUSPARSELT_ARCHIVE for offline provisioning, or set CUSPARSELT_PATH to an extracted package"
        )
    } else {
        String::new()
    };
    Error::CacheError(format!("failed to run {command}: {error}{hint}"))
}

struct ArtifactLock {
    file: File,
}

impl ArtifactLock {
    fn acquire(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)?;
        file.lock_exclusive().map_err(|error| {
            Error::CacheError(format!("failed to lock {}: {error}", path.display()))
        })?;
        Ok(Self { file })
    }
}

impl Drop for ArtifactLock {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
    }
}

struct StagingDirectory {
    path: PathBuf,
    published: bool,
}

impl StagingDirectory {
    fn new(cache_dir: &Path, key: &str) -> Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = cache_dir.join(format!(
            "{key}.tmp-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self {
            path,
            published: false,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn publish(mut self, final_dir: &Path) -> Result<()> {
        fs::rename(&self.path, final_dir)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn remove_stale_staging(cache_dir: &Path, key: &str) -> Result<()> {
    let prefix = format!("{key}.tmp-");
    for entry in fs::read_dir(cache_dir)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            remove_path(&entry.path())?;
        }
    }
    Ok(())
}

fn remove_path(path: &Path) -> Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if metadata.is_dir() && !metadata.file_type().is_symlink() {
        fs::remove_dir_all(path)?;
    } else {
        fs::remove_file(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ARCHIVE_ROOT: &str = "cusparselt-test-archive";
    const TEST_HEADER: &str = "\
#define CUSPARSELT_VER_MAJOR 0
#define CUSPARSELT_VER_MINOR 9
#define CUSPARSELT_VER_PATCH 1
#define CUSPARSELT_VER_BUILD 1
typedef struct { uint8_t data[512]; } Handle;
typedef struct { uint8_t data[512]; } Mat;
typedef struct { uint8_t data[512]; } Matmul;
typedef struct { uint8_t data[512]; } Selection;
typedef struct { uint8_t data[512]; } Plan;
";

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new(name: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "cudaforge-{name}-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_package(root: &Path) {
        fs::create_dir_all(root.join("include")).unwrap();
        fs::create_dir_all(root.join("lib")).unwrap();
        fs::write(root.join("include/cusparseLt.h"), TEST_HEADER).unwrap();
        fs::write(root.join("lib/libcusparseLt_static.a"), b"static archive").unwrap();
        fs::write(root.join("LICENSE"), b"test license").unwrap();
    }

    fn create_archive(test_dir: &Path) -> PathBuf {
        let source = test_dir.join("source");
        let package_root = source.join(TEST_ARCHIVE_ROOT);
        write_package(&package_root);
        let archive = test_dir.join("cusparselt-test.tar.xz");
        let status = Command::new("tar")
            .arg("-cJf")
            .arg(&archive)
            .arg("-C")
            .arg(&source)
            .arg(TEST_ARCHIVE_ROOT)
            .status()
            .unwrap();
        assert!(status.success());
        archive
    }

    #[test]
    fn validates_the_pinned_abi() {
        let test_dir = TestDirectory::new("cusparselt-abi");
        write_package(test_dir.path());
        package_from_root(test_dir.path()).unwrap();

        fs::write(
            test_dir.path().join("include/cusparseLt.h"),
            TEST_HEADER.replace("CUSPARSELT_VER_BUILD 1", "CUSPARSELT_VER_BUILD 2"),
        )
        .unwrap();
        let error = package_from_root(test_dir.path()).unwrap_err();
        assert!(error.to_string().contains("does not match"));
    }

    #[test]
    fn provisions_then_reuses_the_verified_cache() {
        let test_dir = TestDirectory::new("cusparselt-cache");
        let archive = create_archive(test_dir.path());
        let checksum = hash_file(&archive).unwrap();
        let spec = PackageSpec {
            archive_name: "cusparselt-test.tar.xz",
            archive_root: TEST_ARCHIVE_ROOT,
            archive_url: "https://invalid.example/cusparselt-test.tar.xz",
            archive_sha256: &checksum,
        };
        let cache_root = test_dir.path().join("cache");

        let first = resolve_cached(&spec, &cache_root, Some(&archive)).unwrap();
        assert!(first.root.join("include/cusparseLt.h").is_file());
        assert!(first.lib_dir.join("libcusparseLt_static.a").is_file());

        fs::remove_file(&archive).unwrap();
        let second = resolve_cached(&spec, &cache_root, Some(&archive)).unwrap();
        assert_eq!(first.root, second.root);
    }

    #[test]
    fn rejects_an_archive_with_the_wrong_checksum() {
        let test_dir = TestDirectory::new("cusparselt-checksum");
        let archive = create_archive(test_dir.path());
        let spec = PackageSpec {
            archive_name: "cusparselt-test.tar.xz",
            archive_root: TEST_ARCHIVE_ROOT,
            archive_url: "https://invalid.example/cusparselt-test.tar.xz",
            archive_sha256: "0000000000000000000000000000000000000000000000000000000000000000",
        };
        let error =
            resolve_cached(&spec, &test_dir.path().join("cache"), Some(&archive)).unwrap_err();
        assert!(error.to_string().contains("checksum mismatch"));
    }
}
