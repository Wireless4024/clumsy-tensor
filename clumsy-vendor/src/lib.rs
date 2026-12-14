//! Build-time acquisition only. Vendor payloads retain their own licenses.
//! The manifest is data: no package scripts, compilers or driver installers run.
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    collections::BTreeMap,
    env,
    fs,
    path::{
        Component as PathComponent,
        Path,
        PathBuf,
    },
};
mod archive;
mod profiles;

pub const ENVIRONMENT: &[&str] = &[
    "CLUMSY_CUDA_VERSION",
    "CLUMSY_ROCM_VERSION",
    "CLUMSY_ROCM_ARCH",
    "CLUMSY_ROCM_SHA256",
    "CLUMSY_VENDOR_MANIFEST",
    "CLUMSY_VENDOR_CACHE",
    "CLUMSY_VENDOR_OFFLINE",
    "CLUMSY_VENDOR_ACCEPT_LICENSES",
    "CARGO_NET_OFFLINE",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: u32,
    pub sdks: Vec<Sdk>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sdk {
    pub backend: String,
    pub release: String,
    pub target: String,
    #[serde(default)]
    pub gpu_targets: Vec<String>,
    pub provenance: String,
    pub archives: Vec<Archive>,
    pub include_dirs: Vec<Location>,
    pub components: BTreeMap<String, Component>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Archive {
    pub id: String,
    pub version: String,
    pub url: String,
    pub sha256: String,
    /// Zero is allowed for user profiles whose upstream does not publish a size.
    pub size: u64,
    pub format: String,
    pub license: String,
    pub terms: Vec<String>,
    pub digest_origin: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Location {
    pub archive: String,
    pub path: PathBuf,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    #[serde(default)]
    pub header: Option<Location>,
    #[serde(default)]
    pub library: Option<Location>,
}
#[derive(Clone, Debug)]
pub struct Request {
    pub backend: String,
    pub target: String,
    pub components: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct Options {
    pub cache: PathBuf,
    pub manifest: Option<PathBuf>,
    pub cuda_version: Option<String>,
    pub rocm_version: Option<String>,
    pub rocm_arch: Option<String>,
    pub rocm_sha256: Option<String>,
    pub offline: bool,
    pub accept_licenses: bool,
}
impl Options {
    pub fn from_env(default_cache: PathBuf) -> Result<Self> {
        Ok(Self {
            cache: path_env("CLUMSY_VENDOR_CACHE")?.unwrap_or(default_cache),
            manifest: path_env("CLUMSY_VENDOR_MANIFEST")?,
            cuda_version: string_env("CLUMSY_CUDA_VERSION")?,
            rocm_version: string_env("CLUMSY_ROCM_VERSION")?,
            rocm_arch: string_env("CLUMSY_ROCM_ARCH")?,
            rocm_sha256: string_env("CLUMSY_ROCM_SHA256")?,
            offline: bool_env("CLUMSY_VENDOR_OFFLINE")? || bool_env("CARGO_NET_OFFLINE")?,
            accept_licenses: bool_env("CLUMSY_VENDOR_ACCEPT_LICENSES")?,
        })
    }
    pub fn has_selection(&self, backend: &str) -> bool {
        self.manifest.is_some()
            || if backend == "cuda" {
                self.cuda_version.is_some()
            } else {
                self.rocm_version.is_some() || self.rocm_arch.is_some() || self.rocm_sha256.is_some()
            }
    }
}
fn path_env(name: &str) -> Result<Option<PathBuf>> {
    env::var_os(name)
        .map(|v| {
            ensure!(!v.is_empty(), "{name} is empty; unset it or provide a path");
            let path = PathBuf::from(v);
            ensure!(
                path.is_absolute(),
                "{name} must be absolute so Cargo's build-script working directory cannot change its meaning"
            );
            Ok(path)
        })
        .transpose()
}
fn string_env(name: &str) -> Result<Option<String>> {
    match env::var(name) {
        Ok(v) => {
            ensure!(!v.is_empty(), "{name} is empty; unset it or provide a value");
            Ok(Some(v))
        }
        Err(env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(e.into()),
    }
}
fn bool_env(name: &str) -> Result<bool> {
    match string_env(name)?.as_deref() {
        None | Some("0" | "false") => Ok(false),
        Some("1" | "true") => Ok(true),
        Some(v) => bail!("{name}={v:?}: expected 0, 1, false or true"),
    }
}
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
pub(crate) fn digest(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}
pub(crate) fn relative(path: &Path) -> Result<()> {
    ensure!(!path.as_os_str().is_empty(), "empty archive-relative path");
    ensure!(
        path.components()
            .all(|p| matches!(p, PathComponent::Normal(_) | PathComponent::CurDir)),
        "path must stay inside the bundle: {}",
        path.display()
    );
    Ok(())
}
fn identifier(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)) && s != "." && s != ".."
}

#[derive(Clone, Debug)]
pub struct Resolved {
    pub backend: String,
    pub release: String,
    pub root: PathBuf,
    pub identity: String,
    pub include_dirs: Vec<PathBuf>,
    pub headers: BTreeMap<String, PathBuf>,
    /// Runtime paths are relative to root; relocation preserves their layout.
    pub libraries: BTreeMap<String, PathBuf>,
    pub receipt: PathBuf,
}
impl Resolved {
    pub fn header(&self, component: &str) -> Option<&Path> {
        self.headers.get(component).map(PathBuf::as_path)
    }
}

/// Resolve and acquire a complete profile. Cached entries never imply new terms acceptance.
pub fn resolve(request: &Request, options: &Options) -> Result<Resolved> {
    ensure!(
        matches!(request.backend.as_str(), "cuda" | "rocm"),
        "unknown backend {}",
        request.backend
    );
    let cache = if options.cache.is_absolute() {
        options.cache.clone()
    } else {
        env::current_dir()?.join(&options.cache)
    };
    fs::create_dir_all(&cache).with_context(|| format!("create vendor cache {}", cache.display()))?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache.join(".lock"))?;
    lock.lock().context("lock vendor cache")?;
    let (mut sdk, manifest_provenance, manifest_digest) = if let Some(path) = &options.manifest {
        let bytes = fs::read(path).with_context(|| format!("read CLUMSY_VENDOR_MANIFEST={}", path.display()))?;
        let manifest: Manifest = serde_json::from_slice(&bytes).context("parse vendor manifest (schema 1)")?;
        ensure!(
            manifest.schema == 1,
            "unsupported vendor manifest schema {}; expected 1",
            manifest.schema
        );
        let mut found = manifest.sdks.into_iter().filter(|s| s.backend == request.backend);
        let sdk = found
            .next()
            .with_context(|| format!("manifest has no {} SDK", request.backend))?;
        ensure!(
            found.next().is_none(),
            "manifest contains duplicate {} SDKs",
            request.backend
        );
        let selected = if request.backend == "cuda" {
            &options.cuda_version
        } else {
            &options.rocm_version
        };
        if let Some(version) = selected {
            ensure!(
                *version == sdk.release,
                "version override {version} conflicts with manifest release {}",
                sdk.release
            );
        }
        if request.backend == "rocm" {
            ensure!(
                options.rocm_sha256.is_none(),
                "CLUMSY_ROCM_SHA256 conflicts with an explicit manifest; put hashes in the manifest"
            );
            if let Some(arch) = &options.rocm_arch {
                ensure!(
                    sdk.gpu_targets.contains(arch),
                    "CLUMSY_ROCM_ARCH={arch} is absent from manifest gpu_targets"
                );
            }
        }
        let hash = digest(&bytes);
        (sdk, format!("{} sha256={hash}", path.display()), Some(hash))
    } else {
        (
            profiles::resolve(request, options, &cache)?,
            "built-in release resolver".into(),
            None,
        )
    };
    ensure!(
        sdk.target == request.target,
        "vendor target {} does not match Cargo target {}; select a matching manifest",
        sdk.target,
        request.target
    );
    ensure!(!sdk.archives.is_empty(), "SDK profile has no archives");
    let mut ids = std::collections::BTreeSet::new();
    for a in &mut sdk.archives {
        ensure!(
            identifier(&a.id) && ids.insert(a.id.clone()),
            "invalid or duplicate archive id {:?}",
            a.id
        );
        ensure!(
            a.sha256.len() == 64 && a.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
            "{} needs a full SHA256",
            a.id
        );
        a.sha256.make_ascii_lowercase();
        ensure!(
            !a.license.is_empty() && !a.terms.is_empty(),
            "{} needs its license and terms references",
            a.id
        );
        ensure!(
            matches!(a.format.as_str(), "tar" | "tar.gz" | "tar.xz"),
            "unsupported archive format {}; use tar, tar.gz or tar.xz",
            a.format
        );
        if !a.url.starts_with("https://") {
            let p = a
                .url
                .strip_prefix("file:")
                .context("archive URL must use https:// or file:/absolute/path")?;
            ensure!(
                Path::new(p).is_absolute(),
                "local archive must use an absolute path: {}",
                a.url
            );
        }
    }
    let locate = |l: &Location| -> Result<PathBuf> {
        relative(&l.path)?;
        let a = sdk
            .archives
            .iter()
            .find(|a| a.id == l.archive)
            .with_context(|| format!("unknown archive {}", l.archive))?;
        Ok(PathBuf::from("artifacts").join(&a.sha256).join("payload").join(&l.path))
    };
    for location in &sdk.include_dirs {
        let _ = locate(location)?;
    }
    for component in sdk.components.values() {
        for location in component.header.iter().chain(component.library.iter()) {
            let _ = locate(location)?;
        }
    }
    for component in &request.components {
        let c = sdk.components.get(component).with_context(|| {
            format!(
                "{} profile {} has no {component}; use CLUMSY_VENDOR_MANIFEST or an explicit SDK root",
                sdk.backend, sdk.release
            )
        })?;
        let (backend, header, library) = match component.as_str() {
            "cuda" | "nvtx" => ("cuda", true, false),
            "cublaslt" => ("cuda", true, true),
            "hip" | "hipblaslt" => ("rocm", true, true),
            "roctx" => ("rocm", false, true),
            _ => bail!("unknown managed component {component}"),
        };
        ensure!(
            request.backend == backend,
            "{component} belongs to {backend}, not {}",
            request.backend
        );
        ensure!(
            !header || c.header.is_some(),
            "managed {component} requires a header location; local SDK fallback is not allowed"
        );
        ensure!(
            !library || c.library.is_some(),
            "managed {component} requires a library location; system fallback is not allowed"
        );
        ensure!(
            !header || !sdk.include_dirs.is_empty(),
            "managed {component} requires nonempty include_dirs"
        );
        ensure!(
            library || c.library.is_none(),
            "{component} does not use a managed shared library; CUDA's driver must come from the system"
        );
    }
    let bytes = serde_json::to_vec(&(&sdk, &manifest_digest))?;
    let identity = digest(&bytes);
    let total = sdk
        .archives
        .iter()
        .try_fold(0u64, |n, a| n.checked_add(a.size).context("archive sizes overflow"))?;
    eprintln!(
        "clumsy-vendor: {} {}: {} archives, {} compressed bytes; cache {}",
        sdk.backend,
        sdk.release,
        sdk.archives.len(),
        total,
        cache.display()
    );
    for a in &sdk.archives {
        archive::acquire(a, options, &cache)
            .with_context(|| format!("acquire {} {} from {}", a.id, a.version, a.url))?;
    }
    let mut include_dirs = Vec::new();
    let mut headers = BTreeMap::new();
    let mut libraries = BTreeMap::new();
    for l in &sdk.include_dirs {
        let p = cache.join(locate(l)?);
        ensure!(p.is_dir(), "missing SDK include directory {}", p.display());
        include_dirs.push(p.clone());
        // CCCL archives place CUDA's nv/ and cuda/ headers under include/cccl.
        if p.join("cccl").is_dir() {
            include_dirs.push(p.join("cccl"));
        }
    }
    for component in &request.components {
        let c = &sdk.components[component];
        if let Some(l) = &c.header {
            let p = cache.join(locate(l)?);
            checked_file(&p, &cache)?;
            headers.insert(component.clone(), p);
        }
        if let Some(l) = &c.library {
            let p = locate(l)?;
            checked_file(&cache.join(&p), &cache)?;
            ensure!(
                !p.components().any(|s| s.as_os_str() == "stubs"),
                "refusing SDK stub as runtime: {}",
                p.display()
            );
            libraries.insert(component.clone(), p);
        }
    }
    let bundle = cache.join("bundles").join(&identity);
    fs::create_dir_all(&bundle)?;
    let receipt = bundle.join("receipt.json");
    let record = serde_json::json!({"schema":1,"identity":identity,"manifest_provenance":manifest_provenance,
        "sdk":sdk,"archive_verification":"sha256 before extraction","abi_validation":"not implied by acquisition",
        "redistribution_qualification":"not implied by acquisition","payload_bytes_modified":false,
        "metadata_policy":"original ownership ignored; permission bits restricted to 0777",
        "acquisition_acknowledgement":if options.accept_licenses {"explicit CLUMSY_VENDOR_ACCEPT_LICENSES=1"}else{"cached/local acquisition; no new acknowledgement"}});
    // Keep the first resolution's provenance/acknowledgement rather than
    // rewriting it when an offline consumer subsequently uses the same bundle.
    if receipt.exists() {
        let previous: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        ensure!(
            previous["identity"] == identity && previous["sdk"] == serde_json::to_value(&sdk)?,
            "bundle receipt does not match its selected SDK: {}; remove this generated bundle record and retry",
            receipt.display()
        );
    } else {
        archive::atomic_write(&receipt, &serde_json::to_vec_pretty(&record)?)?;
    }
    archive::atomic_write(
        &bundle.join("manifest.json"),
        &serde_json::to_vec_pretty(&Manifest {
            schema: 1,
            sdks: vec![sdk.clone()],
        })?,
    )?;
    archive::atomic_write(&bundle.join("identity"), identity.as_bytes())?;
    Ok(Resolved {
        backend: sdk.backend,
        release: sdk.release,
        root: cache,
        identity,
        include_dirs,
        headers,
        libraries,
        receipt,
    })
}
fn checked_file(path: &Path, root: &Path) -> Result<()> {
    ensure!(path.is_file(), "required SDK file is missing: {}", path.display());
    ensure!(
        path.canonicalize()?.starts_with(root.canonicalize()?),
        "SDK file escapes bundle: {}",
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests;
