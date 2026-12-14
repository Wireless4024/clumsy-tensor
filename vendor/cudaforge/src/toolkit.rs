//! CUDA toolkit auto-detection

use crate::error::{Error, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Standard CUDA installation paths to search
const CUDA_SEARCH_PATHS: &[&str] = &[
    "/usr/local/cuda",
    "/opt/cuda",
    "/usr/lib/cuda",
    "/usr",
    "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA",
    "C:/CUDA",
];

const MAX_SYMLINK_DEPTH: usize = 64;

/// Original executable selector, platform-validated path, and canonical target.
#[derive(Debug, Clone)]
pub(crate) struct SelectedExecutable {
    pub selector_path: PathBuf,
    pub selector_parent_path: Option<PathBuf>,
    pub selected_path: PathBuf,
    pub resolved_path: PathBuf,
    pub symlink_parent_paths: Vec<PathBuf>,
}

impl SelectedExecutable {
    /// Cargo inputs whose changes can alter executable selection or identity.
    pub(crate) fn rerun_paths(&self) -> Vec<&Path> {
        let mut paths = Vec::new();
        if self.selector_path.components().count() > 1
            && self.selector_path != self.selected_path
        {
            paths.push(self.selector_path.as_path());
            if let Some(parent) = &self.selector_parent_path {
                paths.push(parent.as_path());
            }
        }
        paths.push(self.selected_path.as_path());
        paths.extend(self.symlink_parent_paths.iter().map(PathBuf::as_path));
        if self.resolved_path != self.selected_path {
            paths.push(self.resolved_path.as_path());
        }
        paths
    }
}

/// CUDA toolkit information
#[derive(Debug, Clone)]
pub struct CudaToolkit {
    /// Path to nvcc binary
    pub nvcc_path: PathBuf,
    /// CUDA include directory
    pub include_dir: PathBuf,
    /// CUDA lib directory
    pub lib_dir: PathBuf,
    /// CUDA version (if detected)
    pub version: Option<String>,
}

impl CudaToolkit {
    /// Auto-detect CUDA toolkit installation
    ///
    /// Search order:
    /// 1. NVCC environment variable
    /// 2. which nvcc (PATH lookup)
    /// 3. CUDA_HOME/bin/nvcc
    /// 4. Common installation paths
    pub fn detect() -> Result<Self> {
        let (toolkit, _) = Self::detect_with_selector()?;
        Ok(toolkit)
    }

    pub(crate) fn detect_with_selector() -> Result<(Self, SelectedExecutable)> {
        let nvcc = find_nvcc()?;
        let toolkit = Self::from_resolved_nvcc_path(nvcc.resolved_path.clone())?;
        Ok((toolkit, nvcc))
    }

    /// Create toolkit from explicit nvcc path
    pub fn from_nvcc_path(nvcc_path: PathBuf) -> Result<Self> {
        let (toolkit, _) = Self::from_nvcc_path_with_selector(nvcc_path)?;
        Ok(toolkit)
    }

    pub(crate) fn from_nvcc_path_with_selector(
        nvcc_path: PathBuf,
    ) -> Result<(Self, SelectedExecutable)> {
        let nvcc = select_executable(&nvcc_path)
            .ok_or_else(|| Error::NvccNotFound(nvcc_path.display().to_string()))?;
        let toolkit = Self::from_resolved_nvcc_path(nvcc.resolved_path.clone())?;
        Ok((toolkit, nvcc))
    }

    fn from_resolved_nvcc_path(nvcc_path: PathBuf) -> Result<Self> {
        let cuda_root = nvcc_path
            .parent()
            .and_then(|p| p.parent())
            .ok_or_else(|| Error::CudaToolkitNotFound(nvcc_path.clone()))?;

        let include_dir = cuda_root.join("include");
        let lib_dir = if cfg!(target_os = "windows") {
            cuda_root.join("lib").join("x64")
        } else {
            cuda_root.join("lib64")
        };

        let version = detect_cuda_version(&nvcc_path);

        Ok(Self {
            nvcc_path,
            include_dir,
            lib_dir,
            version,
        })
    }

    /// Get supported GPU architectures from nvcc
    pub fn supported_architectures(&self) -> Vec<usize> {
        let output = Command::new(&self.nvcc_path)
            .arg("--list-gpu-code")
            .output();

        if let Ok(output) = output {
            let stdout = String::from_utf8_lossy(&output.stdout);
            parse_gpu_codes(&stdout)
        } else {
            Vec::new()
        }
    }
}

/// Find nvcc binary following search order
fn find_nvcc() -> Result<SelectedExecutable> {
    // 1. Check NVCC environment variable
    if let Ok(nvcc) = std::env::var("NVCC") {
        let path = PathBuf::from(&nvcc);
        return select_executable(&path)
            .ok_or_else(|| Error::NvccNotFound(path.display().to_string()));
    }

    // 2. Try which::which for PATH lookup
    if let Some(path) = select_executable(Path::new("nvcc")) {
        return Ok(path);
    }

    // 3. Check CUDA_HOME
    if let Ok(cuda_home) = std::env::var("CUDA_HOME") {
        let nvcc = PathBuf::from(&cuda_home).join("bin").join(if cfg!(target_os = "windows") {
            "nvcc.exe"
        } else {
            "nvcc"
        });
        if let Some(nvcc) = select_executable(&nvcc) {
            return Ok(nvcc);
        }
    }

    // 4. Check CUDA_PATH (Windows)
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let nvcc = PathBuf::from(&cuda_path).join("bin").join("nvcc.exe");
        if let Some(nvcc) = select_executable(&nvcc) {
            return Ok(nvcc);
        }
    }

    // 5. Search common installation paths
    for base_path in CUDA_SEARCH_PATHS {
        let base = PathBuf::from(base_path);

        // Try direct path
        let nvcc = base.join("bin").join(if cfg!(target_os = "windows") {
            "nvcc.exe"
        } else {
            "nvcc"
        });
        if let Some(nvcc) = select_executable(&nvcc) {
            return Ok(nvcc);
        }

        // On Windows, search versioned subdirectories
        if cfg!(target_os = "windows") && base.exists() {
            if let Ok(entries) = std::fs::read_dir(&base) {
                for entry in entries.flatten() {
                    let nvcc = entry.path().join("bin").join("nvcc.exe");
                    if let Some(nvcc) = select_executable(&nvcc) {
                        return Ok(nvcc);
                    }
                }
            }
        }
    }

    Err(Error::NvccNotFound(
        "No nvcc found in PATH or standard locations".to_string(),
    ))
}

pub(crate) fn select_executable(path: &Path) -> Option<SelectedExecutable> {
    select_executable_with(path, |path| which::which(path).ok())
}

fn select_executable_with(
    path: &Path,
    resolve: impl FnOnce(&Path) -> Option<PathBuf>,
) -> Option<SelectedExecutable> {
    let selected_path = resolve(path)?;
    let selector_parent_path = if path.components().count() > 1 && path != selected_path {
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
    } else {
        None
    };
    let symlink_parent_paths = symlink_parent_paths(&selected_path)?;
    let resolved_path = selected_path.canonicalize().ok()?;
    resolved_path.is_file().then_some(SelectedExecutable {
        selector_path: path.to_path_buf(),
        selector_parent_path,
        symlink_parent_paths,
        selected_path,
        resolved_path,
    })
}

/// Resolve an NVCC `-ccbin` executable selector or the platform-default
/// compiler inside a selected compiler directory.
pub(crate) fn select_ccbin(path: &Path) -> Option<SelectedExecutable> {
    let is_directory = path.is_dir();
    let compiler_path = if is_directory {
        path.join(if cfg!(target_os = "windows") {
            "cl.exe"
        } else {
            "gcc"
        })
    } else {
        path.to_path_buf()
    };
    let mut selected = select_executable(&compiler_path)?;
    selected.selector_path = path.to_path_buf();
    if is_directory {
        selected.selector_parent_path = None;
    }
    Some(selected)
}

/// Cargo follows symlink file watches to their current targets. Watching the
/// containing directory records the symlink entry itself, so retargeting it
/// invalidates the build script even when the selector string is unchanged.
fn symlink_parent_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut seen_paths = HashSet::new();
    let mut parents = Vec::new();
    collect_symlink_parent_paths(&path, &mut parents, &mut seen_paths, 0)?;
    Some(parents)
}

fn collect_symlink_parent_paths(
    path: &Path,
    parents: &mut Vec<PathBuf>,
    seen_paths: &mut HashSet<PathBuf>,
    depth: usize,
) -> Option<()> {
    if depth > MAX_SYMLINK_DEPTH || !seen_paths.insert(path.to_path_buf()) {
        return None;
    }

    let mut current = PathBuf::new();
    let mut components = path.components();
    while let Some(component) = components.next() {
        current.push(component.as_os_str());
        if std::fs::symlink_metadata(&current)
            .is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            let link_parent = current.parent()?;
            let watched_parent = link_parent
                .canonicalize()
                .unwrap_or_else(|_| link_parent.to_path_buf());
            if !parents.contains(&watched_parent) {
                parents.push(watched_parent);
            }
            let target = std::fs::read_link(&current).ok()?;
            let mut target = if target.is_absolute() {
                target
            } else {
                link_parent.join(target)
            };
            for component in components {
                target.push(component.as_os_str());
            }
            return collect_symlink_parent_paths(&target, parents, seen_paths, depth + 1);
        }
    }
    Some(())
}

pub(crate) fn resolve_executable(path: &Path) -> Option<PathBuf> {
    select_executable(path).map(|executable| executable.resolved_path)
}

pub(crate) fn resolve_ccbin(path: &Path) -> Option<PathBuf> {
    select_ccbin(path).map(|executable| executable.resolved_path)
}

/// Parse GPU codes from nvcc --list-gpu-code output
fn parse_gpu_codes(output: &str) -> Vec<usize> {
    let mut codes = Vec::new();
    for line in output.lines() {
        let parts: Vec<&str> = line.split('_').collect();
        if parts.len() >= 2 && parts.contains(&"sm") {
            if let Ok(code) = parts[1].parse::<usize>() {
                codes.push(code);
            }
        }
    }
    codes.sort();
    codes.dedup();
    codes
}

/// Detect CUDA version from nvcc
fn detect_cuda_version(nvcc_path: &PathBuf) -> Option<String> {
    let output = Command::new(nvcc_path).arg("--version").output().ok()?;

    let stdout = String::from_utf8_lossy(&output.stdout);

    // Parse version from output like "release 12.1, V12.1.105"
    for line in stdout.lines() {
        if line.contains("release") {
            if let Some(version_part) = line.split("release").nth(1) {
                let version = version_part.trim().split(',').next()?;
                return Some(version.trim().to_string());
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::{symlink, PermissionsExt};

    #[cfg(unix)]
    fn write_executable(path: &Path, contents: &str) {
        std::fs::write(path, contents).unwrap();
        let mut permissions = std::fs::metadata(path).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(path, permissions).unwrap();
    }

    #[test]
    fn test_parse_gpu_codes() {
        let output = "sm_52\nsm_60\nsm_70\nsm_75\nsm_80\nsm_86\nsm_89\nsm_90";
        let codes = parse_gpu_codes(output);
        assert!(codes.contains(&80));
        assert!(codes.contains(&90));
    }

    #[test]
    fn selected_executable_uses_validated_resolver_path() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-validated-path-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let selector = root.join("compiler");
        let checked = root.join("compiler.exe");
        std::fs::write(&selector, "wrong compiler").unwrap();
        std::fs::write(&checked, "checked compiler").unwrap();

        let selected =
            select_executable_with(&selector, |_| Some(checked.clone())).unwrap();
        assert_eq!(selected.selector_path, selector);
        assert_eq!(selected.selector_parent_path, Some(root.clone()));
        assert_eq!(selected.selected_path, checked);
        assert_eq!(selected.resolved_path, checked.canonicalize().unwrap());
        assert_eq!(
            selected.rerun_paths(),
            vec![selector.as_path(), root.as_path(), checked.as_path()]
        );

        std::fs::remove_file(&selector).unwrap();
        std::fs::create_dir(&selector).unwrap();
        let selected =
            select_executable_with(&selector, |_| Some(checked.clone())).unwrap();
        assert_eq!(selected.selector_parent_path, Some(root.clone()));
        assert_eq!(
            selected.rerun_paths(),
            vec![selector.as_path(), root.as_path(), checked.as_path()]
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn selected_explicit_path_uses_pathext_candidate() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-pathext-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let selector = root.join("compiler");
        let compiler = root.join("compiler.exe");
        std::fs::write(&compiler, "compiler").unwrap();

        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.selected_path, which::which(&selector).unwrap());
        assert_eq!(selected.resolved_path, compiler.canonicalize().unwrap());

        std::fs::write(&selector, "not an executable").unwrap();
        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.selected_path, which::which(&selector).unwrap());
        assert_eq!(selected.resolved_path, compiler.canonicalize().unwrap());

        std::fs::remove_file(&selector).unwrap();
        std::fs::create_dir(&selector).unwrap();
        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.selected_path, which::which(&selector).unwrap());
        assert_eq!(
            selected.rerun_paths(),
            vec![selector.as_path(), root.as_path(), compiler.as_path()]
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_executable_preserves_symlink_selector() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-selector-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let first = root.join("first");
        let second = root.join("second");
        let selector = root.join("selected");
        write_executable(&first, "first");
        write_executable(&second, "second");
        symlink(&first, &selector).unwrap();

        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.selected_path, selector);
        assert_eq!(selected.resolved_path, first.canonicalize().unwrap());
        assert_eq!(selected.symlink_parent_paths, vec![root.clone()]);

        std::fs::remove_file(&selector).unwrap();
        symlink(&second, &selector).unwrap();
        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.selected_path, selector);
        assert_eq!(selected.resolved_path, second.canonicalize().unwrap());
        assert_eq!(selected.symlink_parent_paths, vec![root.clone()]);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_explicit_path_must_be_executable() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-executable-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let compiler = root.join("compiler");
        std::fs::write(&compiler, "compiler").unwrap();
        assert!(select_executable(&compiler).is_none());

        let mut permissions = std::fs::metadata(&compiler).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&compiler, permissions).unwrap();
        assert!(select_executable(&compiler).is_some());

        let mut permissions = std::fs::metadata(&compiler).unwrap().permissions();
        permissions.set_mode(0o644);
        std::fs::set_permissions(&compiler, permissions).unwrap();
        assert!(select_executable(&compiler).is_none());

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_ccbin_directory_uses_default_compiler() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-ccbin-directory-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ccbin = root.join("host");
        std::fs::create_dir_all(&ccbin).unwrap();
        let compiler = ccbin.join("gcc");
        write_executable(&compiler, "compiler");

        let selected = select_ccbin(&ccbin).unwrap();
        assert_eq!(selected.selector_path, ccbin);
        assert_eq!(selected.selector_parent_path, None);
        assert_eq!(selected.selected_path, compiler);
        assert_eq!(selected.resolved_path, compiler.canonicalize().unwrap());
        assert_eq!(
            selected.rerun_paths(),
            vec![ccbin.as_path(), compiler.as_path()]
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn selected_executable_watches_chained_relative_symlinks() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-chain-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let selector_dir = root.join("selector").join("bin");
        let alternatives_dir = root.join("alternatives");
        let first_dir = root.join("first").join("bin");
        let second_dir = root.join("second").join("bin");
        std::fs::create_dir_all(&selector_dir).unwrap();
        std::fs::create_dir_all(&alternatives_dir).unwrap();
        std::fs::create_dir_all(&first_dir).unwrap();
        std::fs::create_dir_all(&second_dir).unwrap();
        let first = first_dir.join("compiler");
        let second = second_dir.join("compiler");
        let alternative = alternatives_dir.join("compiler");
        let selector = selector_dir.join("compiler");
        write_executable(&first, "first");
        write_executable(&second, "second");
        symlink("../first/bin/compiler", &alternative).unwrap();
        symlink("../../alternatives/compiler", &selector).unwrap();

        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.selected_path, selector);
        assert_eq!(selected.resolved_path, first.canonicalize().unwrap());
        assert_eq!(
            selected.symlink_parent_paths,
            vec![
                selector_dir.canonicalize().unwrap(),
                alternatives_dir.canonicalize().unwrap()
            ]
        );

        std::fs::remove_file(&alternative).unwrap();
        symlink("../second/bin/compiler", &alternative).unwrap();
        let selected = select_executable(&selector).unwrap();
        assert_eq!(selected.resolved_path, second.canonicalize().unwrap());
        assert_eq!(
            selected.symlink_parent_paths,
            vec![
                selector_dir.canonicalize().unwrap(),
                alternatives_dir.canonicalize().unwrap()
            ]
        );

        let toolkit_alternative = alternatives_dir.join("toolkit");
        let toolkit_selector = root.join("toolkit");
        let selected_path = toolkit_selector.join("bin").join("compiler");
        symlink("../first", &toolkit_alternative).unwrap();
        symlink("alternatives/toolkit", &toolkit_selector).unwrap();

        let selected = select_executable(&selected_path).unwrap();
        assert_eq!(selected.selected_path, selected_path);
        assert_eq!(selected.resolved_path, first.canonicalize().unwrap());
        assert_eq!(
            selected.symlink_parent_paths,
            vec![
                root.canonicalize().unwrap(),
                alternatives_dir.canonicalize().unwrap()
            ]
        );

        std::fs::remove_file(&toolkit_alternative).unwrap();
        symlink("../second", &toolkit_alternative).unwrap();
        let selected = select_executable(&selected_path).unwrap();
        assert_eq!(selected.resolved_path, second.canonicalize().unwrap());
        assert_eq!(
            selected.symlink_parent_paths,
            vec![
                root.canonicalize().unwrap(),
                alternatives_dir.canonicalize().unwrap()
            ]
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlink_cycle_is_rejected() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-cycle-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let first = root.join("first");
        let second = root.join("second");
        symlink("second", &first).unwrap();
        symlink("first", &second).unwrap();

        assert!(symlink_parent_paths(&first).is_none());

        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn excessive_symlink_depth_is_rejected() {
        let root = std::env::temp_dir().join(format!(
            "cudaforge-tool-depth-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("target"), "target").unwrap();
        for index in (0..=MAX_SYMLINK_DEPTH).rev() {
            let target = if index == MAX_SYMLINK_DEPTH {
                PathBuf::from("target")
            } else {
                PathBuf::from(format!("link-{}", index + 1))
            };
            symlink(target, root.join(format!("link-{index}"))).unwrap();
        }

        assert!(symlink_parent_paths(&root.join("link-0")).is_none());

        std::fs::remove_dir_all(root).unwrap();
    }
}
