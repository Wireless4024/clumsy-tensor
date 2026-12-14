//! SDK location conventions shared by header generation, tools and runtime lookup.
//! No process environment mutation, device visibility filtering, or GPU probing.
//! PyTorch: <https://github.com/pytorch/pytorch/blob/0849859f46843d5b076266b71f3ca4c3359522b8/torch/utils/cpp_extension.py>
use std::{
    env,
    ffi::OsString,
    path::{
        Path,
        PathBuf,
    },
};

/// First nonempty value wins, matching CUDA_HOME's PyTorch precedence.
pub const CUDA_ROOTS: &[&str] = &["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"];
/// ROCM_HOME/ROCM_PATH follow PyTorch; HIP_PATH remains a supported SDK root.
pub const HIP_ROOTS: &[&str] = &["ROCM_HOME", "ROCM_PATH", "HIP_PATH"];
fn selected(variables: &[&str], mut read: impl FnMut(&str) -> Option<OsString>) -> Option<PathBuf> {
    variables
        .iter()
        .find_map(|name| read(name).filter(|value| !value.is_empty()).map(PathBuf::from))
}

/// Install conventions of one vendor SDK. Header lookup walks them when no
/// root variable chooses an installation; tools and runtime libraries do not.
pub struct Sdk {
    /// Root variables. The first nonempty value is the user's explicit choice.
    pub variables: &'static [&'static str],
    /// Root the vendor's Linux installer points at its current version.
    pub fallback: &'static str,
    /// Tools whose directory sits directly under an SDK root when `PATH` holds them.
    pub tools: &'static [&'static str],
    /// Directory and name prefix of versioned Linux installs such as `/usr/local/cuda-13.3`.
    pub versioned: (&'static str, &'static str),
    /// Other roots that Linux packages install to.
    pub packaged: &'static [&'static str],
    /// Directory under `%ProgramFiles%` and name prefix of versioned Windows installs.
    pub windows: (&'static str, &'static str),
}
pub const CUDA: Sdk = Sdk {
    variables: CUDA_ROOTS,
    fallback: "/usr/local/cuda",
    tools: &["nvcc"],
    versioned: ("/usr/local", "cuda-"),
    packaged: &["/opt/cuda", "/usr"],
    windows: ("NVIDIA GPU Computing Toolkit/CUDA", "v"),
};
pub const ROCM: Sdk = Sdk {
    variables: HIP_ROOTS,
    fallback: "/opt/rocm",
    tools: &["hipcc", "hipconfig"],
    versioned: ("/opt", "rocm-"),
    packaged: &["/usr"],
    windows: ("AMD/ROCm", ""),
};
/// Include directories of one root: the plain layout, then the per-target one
/// that some CUDA packages use without an `include` link beside it.
const INCLUDES: &[&str] = &["include", "targets/x86_64-linux/include"];

/// The entry of `directory` whose name is `prefix` plus the highest dotted
/// version. `cuda-13.3` beats `cuda-13`, and a name without a version is skipped.
fn newest(directory: &Path, prefix: &str, names: Vec<OsString>) -> Option<PathBuf> {
    names
        .into_iter()
        .filter_map(|name| {
            let version = name
                .to_str()?
                .strip_prefix(prefix)?
                .split('.')
                .map(|part| part.parse().ok())
                .collect::<Option<Vec<u64>>>()?;
            Some((version, name))
        })
        .max()
        .map(|(_, name)| directory.join(name))
}
/// SDK roots that header lookup tries, in order, and whether a root variable
/// chose them. An explicit root is the only candidate: a different installation
/// never replaces it. Otherwise the order is the installer's fallback, the SDK
/// of each tool on `PATH`, the newest versioned install, the packaged roots and
/// the newest Windows install. No tool is executed.
fn roots(
    sdk: &Sdk,
    mut read: impl FnMut(&str) -> Option<OsString>,
    is_file: impl Fn(&Path) -> bool,
    list: impl Fn(&Path) -> Vec<OsString>,
) -> (Vec<PathBuf>, bool) {
    if let Some(root) = selected(sdk.variables, &mut read) {
        return (vec![root], true);
    }
    let mut roots = vec![PathBuf::from(sdk.fallback)];
    for directory in read("PATH").iter().flat_map(env::split_paths) {
        let holds = |tool: &&str| is_file(&directory.join(format!("{tool}{}", env::consts::EXE_SUFFIX)));
        if sdk.tools.iter().any(holds) {
            roots.extend(directory.parent().map(Path::to_path_buf));
        }
    }
    let (directory, prefix) = sdk.versioned;
    roots.extend(newest(Path::new(directory), prefix, list(Path::new(directory))));
    roots.extend(sdk.packaged.iter().map(PathBuf::from));
    if let Some(programs) = read("ProgramFiles").filter(|value| !value.is_empty()) {
        let directory = PathBuf::from(programs).join(sdk.windows.0);
        roots.extend(newest(&directory, sdk.windows.1, list(&directory)));
    }
    let mut unique = Vec::with_capacity(roots.len());
    for root in roots {
        if !root.as_os_str().is_empty() && !unique.contains(&root) {
            unique.push(root);
        }
    }
    (unique, false)
}
/// An SDK header on the build host.
pub struct Header {
    /// The SDK root that holds it.
    pub root: PathBuf,
    /// The include directory to hand to the compiler.
    pub include: PathBuf,
    /// True when lookup, not a root variable or the installer's fallback, picked the root.
    pub detected: bool,
}
/// A failed header lookup.
pub struct MissingHeader {
    /// Every path tested, in order.
    pub tried: Box<[PathBuf]>,
    /// True when a root variable limited the search to its own root.
    pub explicit: bool,
}
fn search(
    sdk: &Sdk,
    header: &str,
    read: impl FnMut(&str) -> Option<OsString>,
    is_file: impl Fn(&Path) -> bool,
    list: impl Fn(&Path) -> Vec<OsString>,
) -> Result<Header, MissingHeader> {
    let (roots, explicit) = roots(sdk, read, &is_file, list);
    let mut tried = Vec::new();
    for root in roots {
        for layout in INCLUDES {
            let include = root.join(layout);
            let path = include.join(header);
            if is_file(&path) {
                let detected = !explicit && root != Path::new(sdk.fallback);
                return Ok(Header {
                    root,
                    include,
                    detected,
                });
            }
            tried.push(path);
        }
    }
    Err(MissingHeader {
        tried: tried.into_boxed_slice(),
        explicit,
    })
}
/// Find `header`, a path relative to an include directory, in the SDK's roots.
pub fn find_header(sdk: &Sdk, header: &str) -> Result<Header, MissingHeader> {
    search(
        sdk,
        header,
        |name| env::var_os(name),
        Path::is_file,
        |directory| {
            std::fs::read_dir(directory)
                .map(|entries| entries.flatten().map(|entry| entry.file_name()).collect())
                .unwrap_or_default()
        },
    )
}
fn tool(variable: &str, name: &str, mut read: impl FnMut(&str) -> Option<OsString>) -> OsString {
    if let Some(executable) = read(variable) {
        return executable;
    }
    selected(CUDA_ROOTS, &mut read).map_or_else(|| name.into(), |root| root.join("bin").join(name).into_os_string())
}
/// An exact tool override wins, then an explicitly selected CUDA SDK's bin/,
/// otherwise PATH. This does not execute a compiler or inspect the GPU.
pub fn cuda_tool(variable: &str, name: &str) -> OsString {
    tool(variable, name, |key| env::var_os(key))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read<'a>(values: &'a [(&str, &str)]) -> impl FnMut(&str) -> Option<OsString> + 'a {
        move |key| {
            values
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| OsString::from(value))
        }
    }
    #[test]
    fn sdk_roots_use_known_names_in_order_without_probing() {
        assert_eq!(
            selected(
                CUDA_ROOTS,
                read(&[("CUDA_HOME", "/torch/cuda"), ("CUDA_PATH", "/other")])
            ),
            Some("/torch/cuda".into())
        );
        assert_eq!(
            selected(CUDA_ROOTS, read(&[("CUDA_HOME", ""), ("CUDA_PATH", "/path")])),
            Some("/path".into())
        );
        assert_eq!(
            selected(
                HIP_ROOTS,
                read(&[
                    ("ROCM_HOME", "/torch/rocm"),
                    ("ROCM_PATH", "/other"),
                    ("HIP_PATH", "/hip")
                ])
            ),
            Some("/torch/rocm".into())
        );
        assert_eq!(selected(HIP_ROOTS, read(&[("HIP_PATH", "/hip")])), Some("/hip".into()));
        assert_eq!(selected(HIP_ROOTS, read(&[])), None);
    }
    #[test]
    fn explicit_tool_precedes_sdk_and_path() {
        assert_eq!(
            tool(
                "PTXAS",
                "ptxas",
                read(&[("PTXAS", "/chosen/ptxas"), ("CUDA_HOME", "/cuda")])
            ),
            OsString::from("/chosen/ptxas")
        );
        assert_eq!(
            PathBuf::from(tool("PTXAS", "ptxas", read(&[("CUDA_HOME", "/cuda with spaces")]))),
            PathBuf::from("/cuda with spaces/bin/ptxas")
        );
        assert_eq!(tool("PTXAS", "ptxas", read(&[])), OsString::from("ptxas"));
        // An explicitly empty executable is an error for the caller, not a fallback.
        assert_eq!(tool("PTXAS", "ptxas", read(&[("PTXAS", "")])), OsString::new());
    }
    fn names(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }
    #[test]
    fn newest_install_compares_versions_numerically() {
        assert_eq!(
            newest(
                Path::new("/usr/local"),
                "cuda-",
                names(&[
                    "cuda",
                    "cuda-9.2",
                    "cuda-13",
                    "cuda-13.3",
                    "cuda-12.10",
                    "cuda-beta",
                    "cudnn-99"
                ])
            ),
            Some("/usr/local/cuda-13.3".into())
        );
        assert_eq!(
            newest(Path::new("/programs"), "", names(&["6.2", "10.1", "docs"])),
            Some("/programs/10.1".into())
        );
        assert_eq!(newest(Path::new("/opt"), "rocm-", names(&["rocm", "rocm-"])), None);
    }
    #[test]
    fn header_roots_keep_an_explicit_choice_and_order_the_rest() {
        let tools = |path: &Path| {
            [
                format!("/opt/cuda/bin/nvcc{}", env::consts::EXE_SUFFIX),
                format!("/usr/bin/nvcc{}", env::consts::EXE_SUFFIX),
            ]
            .iter()
            .any(|tool| path == Path::new(tool))
        };
        let list = |directory: &Path| match directory.to_str() {
            Some("/usr/local") => names(&["cuda", "cuda-12.9", "cuda-13.3"]),
            Some("/opt") => names(&["rocm", "rocm-7.2.4", "rocm-6.4.1"]),
            _ => names(&["v12.4", "v13.3", "6.2", "7.1"]),
        };
        // An explicit root is never joined by another installation.
        assert_eq!(
            roots(
                &CUDA,
                read(&[("CUDA_PATH", "/chosen"), ("PATH", "/opt/cuda/bin")]),
                tools,
                list
            ),
            (vec!["/chosen".into()], true)
        );
        let path = env::join_paths(["/home/bin", "/opt/cuda/bin", "/usr/bin"]).unwrap();
        let path = path.to_str().unwrap();
        // /opt/cuda and /usr appear once, where PATH put them.
        assert_eq!(
            roots(&CUDA, read(&[("CUDA_HOME", ""), ("PATH", path)]), tools, list),
            (
                ["/usr/local/cuda", "/opt/cuda", "/usr", "/usr/local/cuda-13.3"]
                    .map(PathBuf::from)
                    .to_vec(),
                false
            )
        );
        assert_eq!(
            roots(&ROCM, read(&[("PATH", path)]), tools, list),
            (
                ["/opt/rocm", "/opt/rocm-7.2.4", "/usr"].map(PathBuf::from).to_vec(),
                false
            )
        );
        assert_eq!(
            roots(&CUDA, read(&[("ProgramFiles", "/programs")]), tools, list)
                .0
                .last(),
            Some(
                &Path::new("/programs")
                    .join("NVIDIA GPU Computing Toolkit/CUDA")
                    .join("v13.3")
            )
        );
        assert_eq!(
            roots(&ROCM, read(&[("ProgramFiles", "/programs")]), tools, list)
                .0
                .last(),
            Some(&Path::new("/programs").join("AMD/ROCm").join("7.1"))
        );
    }
    #[test]
    fn header_search_reports_the_layout_the_origin_and_every_miss() {
        let list = |_: &Path| Vec::new();
        let found = |files: &'static [&'static str], values: &[(&str, &str)]| {
            search(
                &CUDA,
                "cublasLt.h",
                read(values),
                |path| files.iter().any(|file| path == Path::new(file)),
                list,
            )
        };
        // The installer's fallback is not a detection worth a warning.
        let Ok(header) = found(&["/usr/local/cuda/include/cublasLt.h"], &[]) else {
            panic!("fallback root")
        };
        assert_eq!(header.include, Path::new("/usr/local/cuda/include"));
        assert!(!header.detected);
        // A packaged root with only the per-target layout.
        let Ok(header) = found(&["/opt/cuda/targets/x86_64-linux/include/cublasLt.h"], &[]) else {
            panic!("packaged root")
        };
        assert_eq!(header.root, Path::new("/opt/cuda"));
        assert_eq!(header.include, Path::new("/opt/cuda/targets/x86_64-linux/include"));
        assert!(header.detected);
        // An explicit root is searched in both layouts and nowhere else.
        let Err(missing) = found(&["/usr/local/cuda/include/cublasLt.h"], &[("CUDA_HOME", "/chosen")]) else {
            panic!("an explicit root must not fall back")
        };
        assert!(missing.explicit);
        assert_eq!(
            *missing.tried,
            [
                "/chosen/include/cublasLt.h",
                "/chosen/targets/x86_64-linux/include/cublasLt.h"
            ]
            .map(PathBuf::from)
        );
        let Ok(header) = found(&["/chosen/include/cublasLt.h"], &[("CUDA_HOME", "/chosen")]) else {
            panic!("explicit root")
        };
        assert!(!header.detected);
        let Err(missing) = found(&[], &[]) else {
            panic!("nothing installed")
        };
        assert!(!missing.explicit);
        assert_eq!(missing.tried.len(), 6);
    }
}
