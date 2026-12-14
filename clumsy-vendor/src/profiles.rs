use crate::{
    Archive,
    Component,
    Location,
    Options,
    Request,
    Sdk,
    archive,
    digest,
    identifier,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

const CUDA_VERSION: &str = "13.3.1";
const ROCM_VERSION: &str = "7.14.1";
const ROCM_ARCH: &str = "gfx120X-all";
// Measured from the official HTTPS tarball; not an AMD-published/signed digest.
const ROCM_SHA256: &str = "b646dd206cdc139ba5ac7c37098eca603780416f4cd409443e983ad00927de0b";
pub(crate) fn resolve(request: &Request, options: &Options, cache: &Path) -> Result<Sdk> {
    ensure!(
        request.target == "x86_64-unknown-linux-gnu",
        "built-in vendor packages support x86_64-unknown-linux-gnu; use CLUMSY_VENDOR_MANIFEST or an installed SDK for {}",
        request.target
    );
    if request.backend == "cuda" {
        cuda(request, options, cache)
    } else {
        rocm(request, options)
    }
}
fn cuda(request: &Request, options: &Options, cache: &Path) -> Result<Sdk> {
    let version = options.cuda_version.as_deref().unwrap_or(CUDA_VERSION);
    ensure!(identifier(version), "invalid CUDA release label {version:?}");
    let url = format!("https://developer.download.nvidia.com/compute/cuda/redist/redistrib_{version}.json");
    let bytes = if version == CUDA_VERSION {
        include_bytes!("../profiles/cuda-13.3.1.json").to_vec()
    } else {
        let dir = cache.join("metadata");
        fs::create_dir_all(&dir)?;
        let path = dir.join(format!("cuda-{version}.json"));
        if path.exists() {
            fs::read(&path)?
        } else {
            let mut bytes = Vec::new();
            archive::fetch(&url, options, 4 * 1024 * 1024, &mut bytes)?;
            let _: Value = serde_json::from_slice(&bytes).context("invalid NVIDIA redistribution manifest")?;
            archive::atomic_write(&path, &bytes)?;
            bytes
        }
    };
    let metadata: Value = serde_json::from_slice(&bytes)?;
    ensure!(
        metadata["release_label"].as_str() == Some(version),
        "NVIDIA manifest release differs from requested {version}"
    );
    let cccl = if metadata.get("cccl").is_some() {
        "cccl"
    } else {
        "cuda_cccl"
    };
    let mut keys = vec!["cuda_cudart", "cuda_crt", cccl];
    if request.components.iter().any(|s| s == "cublaslt") {
        keys.push("libcublas");
    }
    if request.components.iter().any(|s| s == "nvtx") {
        keys.push("cuda_nvtx");
    }
    let mut archives = Vec::new();
    let mut roots = BTreeMap::new();
    let mut include_dirs = Vec::new();
    for key in keys {
        let m = &metadata[key];
        let platform = &m["linux-x86_64"];
        let path = platform["relative_path"].as_str().with_context(|| {
            format!("CUDA {version} has no {key}/linux-x86_64 archive; supply CLUMSY_VENDOR_MANIFEST for this layout")
        })?;
        ensure!(
            !path.contains("..") && !path.starts_with('/'),
            "unexpected NVIDIA relative URL; supply an explicit manifest"
        );
        let filename = path.rsplit('/').next().unwrap();
        let root = filename
            .strip_suffix(".tar.xz")
            .context("NVIDIA archive is not tar.xz; supply an explicit manifest")?;
        roots.insert(key.to_string(), root.to_string());
        include_dirs.push(Location {
            archive: key.into(),
            path: PathBuf::from(root).join("include"),
        });
        let size = platform["size"]
            .as_u64()
            .or_else(|| platform["size"].as_str()?.parse().ok())
            .context("NVIDIA archive size missing")?;
        archives.push(Archive {
            id: key.into(),
            version: m["version"].as_str().context("component version missing")?.into(),
            url: format!("https://developer.download.nvidia.com/compute/cuda/redist/{path}"),
            sha256: platform["sha256"].as_str().context("NVIDIA SHA256 missing")?.into(),
            size,
            format: "tar.xz".into(),
            license: m["license"].as_str().unwrap_or("NVIDIA component terms").into(),
            terms: vec![
                "https://docs.nvidia.com/cuda/eula/".into(),
                format!("https://developer.download.nvidia.com/compute/cuda/redist/{key}/LICENSE.txt"),
            ],
            digest_origin: "NVIDIA redistribution manifest".into(),
        });
    }
    let location = |key: &str, path: &str| Location {
        archive: key.into(),
        path: PathBuf::from(&roots[key]).join(path),
    };
    let mut components = BTreeMap::new();
    components.insert(
        "cuda".into(),
        Component {
            header: Some(location("cuda_cudart", "include/cuda.h")),
            library: None,
        },
    );
    for (component, key, header, library) in [
        (
            "cublaslt",
            "libcublas",
            "include/cublasLt.h",
            Some("lib/libcublasLt.so"),
        ),
        ("nvtx", "cuda_nvtx", "include/nvtx3/nvToolsExt.h", None),
    ] {
        if roots.contains_key(key) {
            components.insert(
                component.into(),
                Component {
                    header: Some(location(key, header)),
                    library: library.map(|p| location(key, p)),
                },
            );
        }
    }
    Ok(Sdk {
        backend: "cuda".into(),
        release: version.into(),
        target: request.target.clone(),
        gpu_targets: Vec::new(),
        provenance: format!(
            "{url} metadata sha256={}",
            metadata["_source_sha256"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| digest(&bytes))
        ),
        archives,
        include_dirs,
        components,
    })
}
fn rocm(request: &Request, options: &Options) -> Result<Sdk> {
    let version = options.rocm_version.as_deref().unwrap_or(ROCM_VERSION);
    let arch=options.rocm_arch.as_deref().context("managed ROCm needs CLUMSY_ROCM_ARCH (for RX 9070/XT: gfx120X-all), or CLUMSY_VENDOR_MANIFEST. GPU resources are target-specific; the build host is not assumed to be the deployment GPU")?;
    ensure!(
        identifier(version) && identifier(arch),
        "invalid ROCm release or architecture label"
    );
    let pinned = version == ROCM_VERSION && arch == ROCM_ARCH;
    let sha=options.rocm_sha256.as_deref().or(if pinned {Some(ROCM_SHA256)}else{None})
        .context("this ROCm release/architecture has no pinned digest; set CLUMSY_ROCM_SHA256 to its independently obtained archive digest, or provide CLUMSY_VENDOR_MANIFEST")?;
    let location = |path: &str| Location {
        archive: "rocm".into(),
        path: path.into(),
    };
    let mut components = BTreeMap::new();
    components.insert(
        "hip".into(),
        Component {
            header: Some(location("include/hip/hip_runtime_api.h")),
            library: Some(location("lib/libamdhip64.so")),
        },
    );
    components.insert(
        "hipblaslt".into(),
        Component {
            header: Some(location("include/hipblaslt/hipblaslt.h")),
            library: Some(location("lib/libhipblaslt.so")),
        },
    );
    components.insert(
        "roctx".into(),
        Component {
            header: None,
            library: Some(location("lib/librocprofiler-sdk-roctx.so")),
        },
    );
    Ok(Sdk {
        backend: "rocm".into(),
        release: version.into(),
        target: request.target.clone(),
        gpu_targets: vec![arch.into()],
        provenance:
            "https://rocm.docs.amd.com/en/docs-7.14.1/install/rocm.html; complete official SDK tarball, original layout"
                .into(),
        archives: vec![Archive {
            id: "rocm".into(),
            version: version.into(),
            url: format!("https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-{arch}-{version}.tar.gz"),
            sha256: sha.into(),
            size: if pinned { 2_335_973_100 } else { 0 },
            format: "tar.gz".into(),
            license: "ROCm component licenses; retain complete SDK notices".into(),
            terms: vec!["https://rocm.docs.amd.com/en/latest/about/license.html".into()],
            digest_origin: if pinned && options.rocm_sha256.is_none() {
                "Clumsy HTTPS acquisition"
            } else {
                "explicit user digest"
            }
            .into(),
        }],
        include_dirs: vec![location("include")],
        components,
    })
}
