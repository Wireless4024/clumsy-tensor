use clumsy_vendor::{
    Options,
    Request,
    Resolved,
};
use std::{
    collections::BTreeMap,
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
    sync::OnceLock,
};
static SDKS: OnceLock<Vec<Resolved>> = OnceLock::new();

pub fn prepare() {
    let result = (|| -> Result<Vec<Resolved>, Box<dyn std::error::Error + Send + Sync>> {
        for name in clumsy_vendor::ENVIRONMENT {
            println!("cargo:rerun-if-env-changed={name}");
        }
        for name in crate::environment::CUDA_ROOTS
            .iter()
            .chain(crate::environment::HIP_ROOTS)
            .chain([&"NVTX_INCLUDE_DIR"])
        {
            println!("cargo:rerun-if-env-changed={name}");
        }
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        let target = env::var("TARGET")?;
        let base = out
            .ancestors()
            .find(|p| p.file_name().is_some_and(|n| n == "build"))
            .and_then(Path::parent)
            .and_then(Path::parent)
            .ok_or("cannot locate Cargo target directory; set CLUMSY_VENDOR_CACHE")?;
        let mut options = Options::from_env(base.join("clumsy-vendor"))?;
        // Check-only policy is enforced here, after Cargo has applied its configured environment.
        // Track phase changes even when the cache, target and selected features do not change.
        println!("cargo:rerun-if-env-changed=CLUMSY_VENDOR_SDK_CHECK");
        let managed_only = match env::var("CLUMSY_VENDOR_SDK_CHECK").as_deref() {
            Err(env::VarError::NotPresent) => false,
            Ok("prefetch") => true,
            Ok("offline") => {
                options.offline = true;
                true
            }
            _ => return Err("CLUMSY_VENDOR_SDK_CHECK must be prefetch or offline, or unset".into()),
        };
        if let Some(path) = &options.manifest {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        let mut selections = Vec::new();
        for backend in ["cuda", "rocm"] {
            if backend == "cuda" && !cfg!(feature = "cuda") || backend == "rocm" && !cfg!(feature = "hip") {
                continue;
            }
            let mut components = vec![if backend == "cuda" { "cuda" } else { "hip" }.to_string()];
            for (name, enabled) in if backend == "cuda" {
                [
                    ("cublaslt", cfg!(feature = "cublaslt")),
                    (
                        "nvtx",
                        cfg!(feature = "profiling") && env::var_os("NVTX_INCLUDE_DIR").is_none(),
                    ),
                ]
            } else {
                [
                    ("hipblaslt", cfg!(feature = "hipblaslt")),
                    ("roctx", cfg!(feature = "profiling")),
                ]
            } {
                if enabled {
                    components.push(name.into());
                }
            }
            let roots = if managed_only {
                &[][..]
            } else if backend == "cuda" {
                crate::environment::CUDA_ROOTS
            } else {
                crate::environment::HIP_ROOTS
            };
            let selected = roots.iter().find_map(|name| {
                env::var_os(name)
                    .filter(|v| !v.is_empty())
                    .map(|v| (*name, PathBuf::from(v)))
            });
            if let Some((name, root)) = &selected {
                if options.has_selection(backend) {
                    return Err(format!("explicit {name}={} conflicts with managed {backend} selection. Unset SDK roots to acquire the selected release, or unset the version/manifest selectors to use this installed SDK",root.display()).into());
                }
            } else if backend == "rocm" && options.manifest.is_none() && options.rocm_arch.is_none() {
                return Err("managed ROCm needs CLUMSY_ROCM_ARCH (RX 9070/XT: gfx120X-all) or CLUMSY_VENDOR_MANIFEST; no backend downloads have started".into());
            }
            selections.push((backend, components, selected));
        }
        let mut sdks = Vec::new();
        for (backend, components, selected) in selections {
            let sdk = if let Some((_, root)) = selected {
                external(backend, &root, &components)?
            } else {
                clumsy_vendor::resolve(
                    &Request {
                        backend: backend.into(),
                        target: target.clone(),
                        components,
                    },
                    &options,
                )?
            };
            if !sdk.identity.is_empty() {
                println!(
                    "cargo:warning=vendor-library: {} {} selected; receipt {}. Vendor payloads retain their own licenses.",
                    sdk.backend,
                    sdk.release,
                    sdk.receipt.display()
                );
                println!("cargo:rerun-if-changed={}", sdk.receipt.display());
                for path in sdk.headers.values().chain(sdk.libraries.values()) {
                    let path = if path.is_absolute() {
                        path.clone()
                    } else {
                        sdk.root.join(path)
                    };
                    println!("cargo:rerun-if-changed={}", path.display());
                }
            } else {
                println!(
                    "cargo:warning=vendor-library: using explicit {} SDK {}; acquisition bypassed.",
                    sdk.backend,
                    sdk.root.display()
                );
            }
            sdks.push(sdk);
        }
        let mut code = String::from(
            "// Generated bundle paths; no vendor code or license is embedded here.\npub const LIBRARIES:&[(&str,&str,&str,&str,&str)]=&[\n",
        );
        for sdk in &sdks {
            for (component, path) in &sdk.libraries {
                let variable = match component.as_str() {
                    "hip" => "CLUMSY_HIP_LIBRARY",
                    "cublaslt" => "CLUMSY_CUBLASLT_LIBRARY",
                    "hipblaslt" => "CLUMSY_HIPBLASLT_LIBRARY",
                    "roctx" => "CLUMSY_ROCTX_LIBRARY",
                    _ => continue,
                };
                code.push_str(&format!(
                    "({variable:?},{:?},{:?},{:?},{:?}),\n",
                    sdk.root.to_str().ok_or("bundle path must be UTF-8")?,
                    sdk.identity,
                    path.to_str().ok_or("library path must be UTF-8")?,
                    format!("{} {}", sdk.backend, sdk.release)
                ));
            }
        }
        code.push_str("];\n");
        fs::write(out.join("vendor_libraries.rs"), code)?;
        Ok(sdks)
    })();
    let sdks=result.unwrap_or_else(|e| {
        let mut detail=e.to_string();let mut source=e.source();
        while let Some(cause)=source {detail.push_str(&format!("\nCaused by: {cause}"));source=cause.source();}
        panic!("vendor-library setup failed: {detail}\nSee clumsy-gpu-driver/README.md#managed-vendor-libraries. To bypass acquisition, set a matching SDK root or omit vendor-library. Exact CLUMSY_*_LIBRARY overrides select runtimes after the build.")
    });
    SDKS.set(sdks).expect("vendor SDKs initialized once");
}
fn external(
    backend: &str,
    root: &Path,
    components: &[String],
) -> Result<Resolved, Box<dyn std::error::Error + Send + Sync>> {
    let root = root.canonicalize()?;
    let mut headers = BTreeMap::new();
    let mut libraries = BTreeMap::new();
    for component in components {
        let (header, names): (&str, &[&str]) = match component.as_str() {
            "cuda" => ("cuda.h", &[]),
            "hip" => (
                "hip/hip_runtime_api.h",
                &["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"],
            ),
            "cublaslt" => (
                "cublasLt.h",
                &["libcublasLt.so", "libcublasLt.so.13", "libcublasLt.so.12"],
            ),
            "hipblaslt" => ("hipblaslt/hipblaslt.h", &["libhipblaslt.so.1", "libhipblaslt.so"]),
            "nvtx" => ("nvtx3/nvToolsExt.h", &[]),
            "roctx" => (
                "",
                &[
                    "librocprofiler-sdk-roctx.so",
                    "librocprofiler-sdk-roctx.so.1",
                    "librocprofiler-sdk-roctx.so.0",
                ],
            ),
            _ => return Err(format!("unknown component {component}").into()),
        };
        if !header.is_empty() {
            headers.insert(component.clone(), root.join("include").join(header));
        }
        if !names.is_empty() {
            let path=["lib","lib64",""].iter().flat_map(|d|names.iter().map(move |n|Path::new(d).join(n)))
                .find(|p|root.join(p).is_file()).ok_or_else(||format!("explicit SDK {} has no {} runtime; install its matching libraries or unset the SDK root to use managed acquisition",root.display(),component))?;
            libraries.insert(component.clone(), path);
        }
    }
    Ok(Resolved {
        backend: backend.into(),
        release: "explicit SDK (not download-qualified)".into(),
        root: root.clone(),
        identity: String::new(),
        include_dirs: vec![root.join("include")],
        headers,
        libraries,
        receipt: PathBuf::new(),
    })
}
#[cfg(any(
    feature = "vendor-header",
    feature = "cublaslt",
    all(feature = "profiling", feature = "cuda")
))]
pub fn header(component: &str) -> Option<(PathBuf, Vec<PathBuf>)> {
    SDKS.get()?
        .iter()
        .find_map(|s| s.header(component).map(|p| (p.to_path_buf(), s.include_dirs.clone())))
}
