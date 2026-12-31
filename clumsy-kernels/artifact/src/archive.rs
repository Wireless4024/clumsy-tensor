//! Native distribution format: a manifest and target images in one zstd tar.
//! CUDA v1 includes cubins plus the highest target's PTX; portable CUDA v2
//! includes only per-target PTX. Consumers retain only the selected member.
use crate::{
    Backend,
    Entry,
    ImageStore,
    PtxModule,
    StoredImage,
    Target,
};
use serde::{
    Deserialize,
    Serialize,
};
use sha2::{
    Digest as _,
    Sha256,
};
use std::{
    alloc::Layout,
    collections::BTreeSet,
    fs,
    io::{
        Read,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
};

#[cfg(feature = "cli")]
mod distribution;
mod release;
#[cfg(feature = "cli")]
pub use distribution::publish_archives;

/// One compression policy for native, SPIR-V and WGSL streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compression {
    #[default]
    Development,
    #[cfg(feature = "cli")]
    Distribution { workers: u32 },
}
impl Compression {
    pub fn encoder<W: Write>(self, writer: W) -> std::io::Result<libzstd::stream::write::Encoder<'static, W>> {
        let distribution = self != Self::Development;
        let mut encoder = libzstd::stream::write::Encoder::new(writer, if distribution { 19 } else { 9 })?;
        encoder.long_distance_matching(distribution)?;
        encoder.window_log(27)?;
        #[cfg(feature = "cli")]
        if let Self::Distribution { workers } = self
            && workers > 1
        {
            encoder.multithread(workers)?;
            encoder.set_parameter(libzstd::zstd_safe::CParameter::JobSize(distribution::JOB_BYTES))?;
        }
        Ok(encoder)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredArchive {
    pub module: Box<str>,
    pub backend: Backend,
    pub path: PathBuf,
}
impl StoredArchive {
    pub fn from_path(path: impl Into<PathBuf>) -> Option<Self> {
        let path = path.into();
        let name = path.file_name()?.to_str()?;
        let (module, backend) = if let Some(module) = name.strip_suffix(".cuda.tar.zst") {
            (module, Backend::Cuda)
        } else {
            (name.strip_suffix(".hip.tar.zst")?, Backend::Hip)
        };
        crate::validate_module_name(module).ok()?;
        Some(Self {
            module: module.into(),
            backend,
            path,
        })
    }
    pub fn receipt(&self) -> PathBuf {
        self.path.with_file_name(format!(
            "{}.{}.receipt.json",
            self.module,
            self.backend.constant().to_lowercase()
        ))
    }
    /// Verify the compressed publication and read its metadata without decoding it.
    pub fn metadata(&self) -> Result<ArchiveManifest, String> {
        let receipt: ArchiveReceipt = serde_json::from_slice(&fs::read(self.receipt()).map_err(|e| e.to_string())?)
            .map_err(|e| format!("archive receipt {}: {e}", self.receipt().display()))?;
        receipt.manifest.validate(&self.module, self.backend)?;
        let bytes = fs::read(&self.path).map_err(|e| format!("read {}: {e}", self.path.display()))?;
        if digest(&bytes) != receipt.archive_sha256.as_ref() {
            return Err(format!(
                "{} is not the archive its receipt records",
                self.path.display()
            ));
        }
        Ok(receipt.manifest)
    }
}

impl ImageStore {
    pub fn archive(&self, module: &str, backend: Backend) -> Result<StoredArchive, String> {
        crate::validate_module_name(module)?;
        Ok(StoredArchive {
            module: module.into(),
            backend,
            path: self
                .directory()
                .join(format!("{module}.{}.tar.zst", backend.constant().to_lowercase())),
        })
    }
    pub fn archives(&self) -> Result<Vec<StoredArchive>, String> {
        let mut archives = Vec::new();
        for entry in fs::read_dir(self.directory()).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_file()
                && let Some(archive) = StoredArchive::from_path(path)
            {
                archives.push(archive);
            }
        }
        archives.sort_by(|a, b| (&a.module, a.backend).cmp(&(&b.module, b.backend)));
        Ok(archives)
    }
    /// Distribution output is separate from the development image store.
    pub fn distribution(root: &Path, vendor_math: bool) -> Self {
        Self::new(root.join(if vendor_math {
            "target/kernels/vendor-math/distribution"
        } else {
            "target/kernels/distribution"
        }))
    }
}

/// Serializable ABI facts derived from the raw image when it is published.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchiveEntry {
    name: Box<str>,
    parameter_bytes: usize,
    parameter_align: usize,
    cuda_params: Box<[[usize; 3]]>,
}
impl From<Entry> for ArchiveEntry {
    fn from(entry: Entry) -> Self {
        Self {
            name: entry.name.into(),
            parameter_bytes: entry.parameter_bytes,
            parameter_align: entry.parameter_align,
            cuda_params: entry
                .cuda_params
                .into_iter()
                .map(|(offset, layout)| [offset, layout.size(), layout.align()])
                .collect(),
        }
    }
}
impl ArchiveEntry {
    pub fn entry(&self) -> Result<Entry, String> {
        Ok(Entry {
            name: self.name.to_string(),
            parameter_bytes: self.parameter_bytes,
            parameter_align: self.parameter_align,
            cuda_params: self
                .cuda_params
                .iter()
                .map(|&[offset, size, align]| {
                    Layout::from_size_align(size, align)
                        .map(|layout| (offset, layout))
                        .map_err(|e| e.to_string())
                })
                .collect::<Result<_, _>>()?,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchiveImage {
    pub target: Box<str>,
    pub member: Box<str>,
    pub bytes: usize,
    pub entries: Box<[ArchiveEntry]>,
    pub package_features: Option<Box<str>>,
    pub build: serde_json::Value,
}
impl ArchiveImage {
    pub fn runtime_target(&self) -> Result<Target, String> {
        if self.member.ends_with(".ptx") {
            return self
                .target
                .strip_prefix("sm_")
                .and_then(|n| n.parse().ok())
                .map(Target::Sm)
                .ok_or_else(|| format!("invalid PTX target {}", self.target));
        }
        StoredImage::from_path(self.member.as_ref())
            .ok_or_else(|| format!("invalid image member {}", self.member))?
            .runtime_target()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchivePtx {
    pub sm: u32,
    pub member: Box<str>,
    pub bytes: usize,
    pub entries: Box<[ArchiveEntry]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchiveManifest {
    pub version: u32,
    pub module: Box<str>,
    pub backend: Backend,
    pub images: Box<[ArchiveImage]>,
    pub ptx: Option<ArchivePtx>,
}
impl ArchiveManifest {
    /// Portable archives contain only per-SM LLVM PTX, never native images.
    pub fn portable_cuda(&self) -> bool {
        self.version == 2 && self.backend == Backend::Cuda
    }
    fn validate(&self, module: &str, backend: Backend) -> Result<(), String> {
        if (self.version != 1 && !self.portable_cuda())
            || self.module.as_ref() != module
            || self.backend != backend
            || self.images.is_empty()
        {
            return Err(format!(
                "invalid archive manifest for {module} ({})",
                backend.constant()
            ));
        }
        let store = ImageStore::new("");
        let mut targets = BTreeSet::new();
        for image in &self.images {
            let mut expected = store.image_path(module, backend, &image.target)?;
            if self.portable_cuda() {
                expected.set_extension("ptx");
            }
            if expected != Path::new(image.member.as_ref()) || !targets.insert(image.runtime_target()?) {
                return Err(format!("invalid or duplicate archive target {}", image.target));
            }
        }
        match (&self.ptx, backend) {
            (None, Backend::Cuda) if self.portable_cuda() => (),
            (Some(ptx), Backend::Cuda)
                if !self.portable_cuda()
                    && targets.last() == Some(&Target::Sm(ptx.sm))
                    && ptx.member.as_ref() == format!("{module}.ptx") => {}
            (None, Backend::Hip) => (),
            _ => return Err("CUDA archives require the highest target's PTX; HIP archives contain no PTX".into()),
        }
        Ok(())
    }
    fn selected(&self, target: &Target) -> Result<(&str, usize, Option<Target>), ExtractError> {
        if self.portable_cuda() {
            if let Target::Sm(device) = target
                && let Some((sm, image)) = self
                    .images
                    .iter()
                    .filter_map(|i| match i.runtime_target().ok()? {
                        Target::Sm(sm) if sm <= *device => Some((sm, i)),
                        _ => None,
                    })
                    .max_by_key(|(sm, _)| *sm)
            {
                return Ok((&image.member, image.bytes, Some(Target::Sm(sm))));
            }
        } else {
            if let Some(image) = self
                .images
                .iter()
                .find(|image| image.runtime_target().as_ref() == Ok(target))
            {
                return Ok((&image.member, image.bytes, None));
            }
            if let (Target::Sm(sm), Some(ptx)) = (target, &self.ptx)
                && *sm >= ptx.sm
            {
                return Ok((&ptx.member, ptx.bytes, Some(Target::Sm(ptx.sm))));
            }
        }
        Err(ExtractError::MissingTarget(
            format!(
                "module {} has no image for {target}; bundled targets: {}{}",
                self.module,
                self.images
                    .iter()
                    .map(|i| i.target.as_ref())
                    .collect::<Vec<_>>()
                    .join(", "),
                self.ptx
                    .as_ref()
                    .map_or_else(String::new, |p| format!("; PTX requires sm_{} or newer", p.sm))
            )
            .into(),
        ))
    }
}
#[derive(Serialize, Deserialize)]
struct ArchiveReceipt {
    archive_sha256: Box<str>,
    manifest: ArchiveManifest,
}
fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageKind {
    Native,
    Ptx,
}
pub struct ExtractedImage {
    pub kind: ImageKind,
    pub bytes: Box<[u8]>,
}

/// Target absence is distinct from a malformed archive or decoding failure.
#[derive(Debug)]
pub enum ExtractError {
    MissingTarget(Box<str>),
    Invalid(Box<str>),
}
impl std::fmt::Display for ExtractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingTarget(message) | Self::Invalid(message) => f.write_str(message),
        }
    }
}
impl std::error::Error for ExtractError {}

/// Decode only through the selected member. No files are extracted to disk,
/// and unselected images are discarded by the sequential tar reader.
pub fn extract(bytes: &[u8], module: &str, backend: Backend, target: &Target) -> Result<ExtractedImage, ExtractError> {
    let read = || -> Result<ExtractedImage, Box<dyn std::error::Error>> {
        let mut decoder = libzstd::stream::read::Decoder::new(bytes)?;
        decoder.window_log_max(27)?;
        let mut archive = tar::Archive::new(decoder);
        let mut entries = archive.entries()?;
        let mut first = entries.next().ok_or("native archive has no manifest")??;
        if first.path()?.as_ref() != Path::new("manifest.json") || !first.header().entry_type().is_file() {
            return Err("native archive must start with manifest.json".into());
        }
        let manifest: ArchiveManifest = serde_json::from_reader(&mut first)?;
        manifest.validate(module, backend)?;
        let (member, expected, ptx_target) = manifest.selected(target)?;
        drop(first);
        for entry in entries {
            let mut entry = entry?;
            if entry.path()?.as_ref() != Path::new(member) {
                continue;
            }
            if !entry.header().entry_type().is_file() || entry.size() != expected as u64 {
                return Err(format!("invalid member {member}: expected {expected} bytes").into());
            }
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes)?;
            if bytes.len() != expected {
                return Err(format!("truncated member {member}").into());
            }
            let kind = if let Some(target) = ptx_target {
                let ptx = PtxModule::parse(std::str::from_utf8(&bytes)?)?;
                if ptx.header().target() != target.to_string() {
                    return Err("PTX target differs from the archive manifest".into());
                }
                bytes = ptx.into_text().into_owned().into_bytes();
                if !bytes.ends_with(&[0]) {
                    bytes.push(0);
                }
                ImageKind::Ptx
            } else {
                ImageKind::Native
            };
            return Ok(ExtractedImage {
                kind,
                bytes: bytes.into_boxed_slice(),
            });
        }
        Err(format!("archive for {module} is missing {member}").into())
    };
    read().map_err(|error| {
        let message = format!("decode {module} {} archive for {target}: {error}", backend.constant()).into();
        if matches!(
            error.downcast_ref::<ExtractError>(),
            Some(ExtractError::MissingTarget(_))
        ) {
            ExtractError::MissingTarget(message)
        } else {
            ExtractError::Invalid(message)
        }
    })
}

/// Explicit outputs of one target build; publication never scans an old store.
#[cfg(feature = "cli")]
pub struct ArchiveInput<'a> {
    pub target: &'a str,
    /// None selects portable CUDA publication from `ptx` alone.
    pub image: Option<&'a Path>,
    pub receipt: &'a Path,
    /// Required for CUDA, absent for HIP. Used to derive each target's ABI.
    pub ptx: Option<&'a Path>,
}

/// All targets for one module, in its selected output store.
#[cfg(feature = "cli")]
pub struct ArchiveJob<'a> {
    pub module: &'a str,
    pub store: ImageStore,
    pub inputs: Box<[ArchiveInput<'a>]>,
}

fn append<W: Write>(tar: &mut tar::Builder<W>, name: &str, bytes: &[u8]) -> std::io::Result<()> {
    let mut header = tar::Header::new_ustar();
    header.set_size(bytes.len() as u64);
    header.set_mode(0o644);
    tar.append_data(&mut header, name, bytes)
}

// Both published and directly embedded archives use the same manifest-first format.
fn encode_members<'a>(
    manifest: &ArchiveManifest,
    members: impl IntoIterator<Item = (&'a str, &'a [u8])>,
    compression: Compression,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    manifest.validate(&manifest.module, manifest.backend)?;
    let mut tar = tar::Builder::new(compression.encoder(Vec::new())?);
    append(&mut tar, "manifest.json", &serde_json::to_vec(manifest)?)?;
    for (name, payload) in members {
        append(&mut tar, name, payload)?;
    }
    Ok(tar.into_inner()?.finish()?)
}

impl crate::ModuleBuilder {
    /// Cargo supplies one actual NVPTX compilation per family. Never retarget its text.
    pub fn portable_ptx_archive(&mut self, name: &str, sm: u32, ptx: PtxModule<'_>) -> Result<(), String> {
        let target = format!("sm_{sm}");
        if ptx.header().target() != target {
            return Err(format!(
                "requested {target} but Cargo emitted {}; build per-SM PTX with cargo xtask cuda --distribution",
                ptx.header().target()
            ));
        }
        let member = format!("{name}.{target}.ptx");
        let image = ArchiveImage {
            target: target.into(),
            member: member.as_str().into(),
            bytes: ptx.source().len(),
            entries: ptx.entries()?.into_iter().map(ArchiveEntry::from).collect(),
            package_features: ptx.manifest()?.and_then(|m| m.package_features).map(Into::into),
            build: serde_json::Value::Null,
        };
        let manifest = ArchiveManifest {
            version: 2,
            module: name.into(),
            backend: Backend::Cuda,
            images: Box::new([image]),
            ptx: None,
        };
        let bytes = encode_members(
            &manifest,
            [(member.as_str(), ptx.source().as_bytes())],
            Compression::Development,
        )
        .map_err(|e| e.to_string())?;
        self.embed_archive(&manifest, &bytes, &[])?;
        Ok(())
    }
}

#[cfg(feature = "cli")]
impl ArchiveJob<'_> {
    fn publish(&self, backend: Backend, workers: u32) -> anyhow::Result<StoredArchive> {
        use anyhow::{
            Context as _,
            ensure,
        };
        let module = self.module;
        ensure!(!self.inputs.is_empty(), "no images for {module}");
        let portable = self.inputs[0].image.is_none();
        ensure!(
            !portable || backend == Backend::Cuda,
            "PTX-only publication requires CUDA"
        );
        let stored = self.store.archive(module, backend).map_err(anyhow::Error::msg)?;
        let mut records = Vec::new();
        for input in &self.inputs {
            ensure!(
                input.image.is_none() == portable,
                "cannot mix PTX-only and native inputs"
            );
            let mut member = self
                .store
                .image_path(module, backend, input.target)
                .map_err(anyhow::Error::msg)?;
            let named = StoredImage::from_path(&member).expect("validated native filename");
            let target = named.runtime_target().map_err(anyhow::Error::msg)?;
            let mut bytes = match input.image {
                Some(path) => fs::read(path).with_context(|| format!("read {}", path.display()))?,
                None => Vec::new(),
            };
            let (entries, ptx) = match backend {
                Backend::Cuda => {
                    let source = fs::read_to_string(input.ptx.context("CUDA publication requires per-target PTX")?)?;
                    let ptx = PtxModule::parse(&source).map_err(anyhow::Error::msg)?;
                    ensure!(
                        ptx.header().target() == input.target,
                        "distribution PTX must be rebuilt for {}, got {}",
                        input.target,
                        ptx.header().target()
                    );
                    let entries = ptx.entries().map_err(anyhow::Error::msg)?;
                    let text = ptx.into_text().into_owned().into_bytes();
                    if portable {
                        member.set_extension("ptx");
                        bytes = text;
                        (entries, None)
                    } else {
                        ensure!(bytes.starts_with(b"\x7fELF"), "{} is not a cubin", member.display());
                        (entries, Some(text))
                    }
                }
                Backend::Hip => {
                    let (declared, entries) = crate::hsaco::entries(&bytes).map_err(anyhow::Error::msg)?;
                    ensure!(
                        crate::hsaco::gfx(&declared) == input.target,
                        "HSA image target differs from {}",
                        input.target
                    );
                    (entries, None)
                }
            };
            let manifest = crate::image_manifest(
                &bytes,
                match backend {
                    Backend::Cuda => crate::ImageBackend::Cuda,
                    Backend::Hip => crate::ImageBackend::Hip,
                },
            )
            .map_err(anyhow::Error::msg)?;
            let image = ArchiveImage {
                target: input.target.into(),
                member: member.file_name().unwrap().to_str().unwrap().into(),
                bytes: bytes.len(),
                entries: entries.into_iter().map(ArchiveEntry::from).collect(),
                package_features: manifest.and_then(|m| m.package_features).map(Into::into),
                build: serde_json::from_slice(&fs::read(input.receipt)?)?,
            };
            records.push((target, image, bytes, ptx));
        }
        records.sort_by(|a, b| a.0.cmp(&b.0));
        let ptx = records.last().and_then(|(target, image, _, ptx)| {
            let Target::Sm(sm) = target else {
                return None;
            };
            ptx.as_ref().map(|bytes| ArchivePtx {
                sm: *sm,
                member: format!("{module}.ptx").into(),
                bytes: bytes.len(),
                entries: image.entries.clone(),
            })
        });
        let manifest = ArchiveManifest {
            version: if portable { 2 } else { 1 },
            module: module.into(),
            backend,
            images: records.iter().map(|(_, image, _, _)| image.clone()).collect(),
            ptx,
        };
        let members = records
            .iter()
            .map(|(_, image, bytes, _)| (image.member.as_ref(), bytes.as_slice()));
        let fallback = manifest
            .ptx
            .as_ref()
            .map(|p| (p.member.as_ref(), records.last().unwrap().3.as_deref().unwrap()));
        let bytes = encode_members(
            &manifest,
            members.chain(fallback),
            Compression::Distribution { workers },
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let receipt = serde_json::to_vec_pretty(&ArchiveReceipt {
            archive_sha256: digest(&bytes).into(),
            manifest,
        })?;
        crate::toolchain::publish_changed(&stored.path, &bytes)?;
        crate::toolchain::publish_changed(&stored.receipt(), &receipt)?;
        Ok(stored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(backend: Backend) -> (ArchiveManifest, Vec<(String, Vec<u8>)>) {
        let targets = match backend {
            Backend::Cuda => ["sm_80", "sm_89"],
            Backend::Hip => ["gfx1036", "gfx1201"],
        };
        let store = ImageStore::new("");
        let mut members = Vec::new();
        let images = targets
            .into_iter()
            .map(|target| {
                let member = store
                    .image_path("binary", backend, target)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned();
                let bytes = format!("synthetic container payload for {target}").into_bytes();
                let image = ArchiveImage {
                    target: target.into(),
                    member: member.clone().into(),
                    bytes: bytes.len(),
                    entries: Box::new([]),
                    package_features: None,
                    build: serde_json::Value::Null,
                };
                members.push((member, bytes));
                image
            })
            .collect();
        let ptx = (backend == Backend::Cuda).then(|| {
            let bytes =
                b".version 8.8\n.target sm_89\n.address_size 64\n.visible .entry probe(.param .b64 p) { ret; }\n\0"
                    .to_vec();
            let ptx = ArchivePtx {
                sm: 89,
                member: "binary.ptx".into(),
                bytes: bytes.len(),
                entries: Box::new([]),
            };
            members.push(("binary.ptx".into(), bytes));
            ptx
        });
        (
            ArchiveManifest {
                version: 1,
                module: "binary".into(),
                backend,
                images,
                ptx,
            },
            members,
        )
    }
    fn encode(manifest: &ArchiveManifest, members: &[(String, Vec<u8>)], compression: Compression) -> Vec<u8> {
        let members = members.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice()));
        encode_members(manifest, members, compression).unwrap()
    }
    #[test]
    fn exact_members_newer_ptx_and_older_missing_target() {
        #[cfg(feature = "cli")]
        let compression = Compression::Distribution { workers: 2 };
        #[cfg(not(feature = "cli"))]
        let compression = Compression::Development;
        for backend in [Backend::Cuda, Backend::Hip] {
            let (manifest, members) = fixture(backend);
            let bytes = encode(&manifest, &members, compression);
            for (index, image) in manifest.images.iter().enumerate() {
                let extracted = extract(&bytes, "binary", backend, &image.runtime_target().unwrap()).unwrap();
                assert_eq!(extracted.kind, ImageKind::Native);
                assert_eq!(&*extracted.bytes, &members[index].1);
            }
            if backend == Backend::Cuda {
                let extracted = extract(&bytes, "binary", backend, &Target::Sm(120)).unwrap();
                assert_eq!(extracted.kind, ImageKind::Ptx);
                assert_eq!(&*extracted.bytes, &members[2].1);
                let missing = extract(&bytes, "binary", backend, &Target::Sm(86)).err().unwrap();
                assert!(matches!(missing, ExtractError::MissingTarget(_)));
                assert!(missing.to_string().contains("PTX requires sm_89 or newer"));
            } else {
                assert!(extract(&bytes, "binary", backend, &Target::Gfx("gfx1100".into())).is_err());
            }
        }
    }
    #[test]
    #[cfg(feature = "cli")]
    fn portable_publication_round_trips_only_the_closest_compatible_ptx() {
        let dir = std::env::temp_dir().join(format!("clumsy-portable-archive-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let receipt = dir.join("build.json");
        fs::write(&receipt, "{}").unwrap();
        let targets = ["sm_89", "sm_80"];
        let paths = targets.map(|sm| dir.join(format!("{sm}.ptx")));
        let inputs = targets
            .iter()
            .zip(&paths)
            .map(|(sm, path)| {
                fs::write(
                    path,
                    format!(".version 8.8\n.target {sm}\n.address_size 64\n.visible .entry probe(.param .b64 p) {{ ret; }}\n"),
                )
                .unwrap();
                ArchiveInput {
                    target: sm,
                    image: None,
                    ptx: Some(path),
                    receipt: &receipt,
                }
            })
            .collect();
        let job = ArchiveJob {
            module: "probe",
            store: ImageStore::new(&dir),
            inputs,
        };
        let stored = job.store.archive(job.module, Backend::Cuda).unwrap();
        publish_archives(Backend::Cuda, [job]).unwrap();
        assert!(stored.metadata().unwrap().portable_cuda());
        let bytes = fs::read(stored.path).unwrap();
        for (device, chosen) in [(80, 1), (86, 1), (89, 0), (120, 0)] {
            let image = extract(&bytes, "probe", Backend::Cuda, &Target::Sm(device)).unwrap();
            let mut expected = fs::read(&paths[chosen]).unwrap();
            expected.push(0);
            assert_eq!(
                (image.kind, image.bytes.as_ref()),
                (ImageKind::Ptx, expected.as_slice())
            );
        }
        assert!(matches!(
            extract(&bytes, "probe", Backend::Cuda, &Target::Sm(75)),
            Err(ExtractError::MissingTarget(_))
        ));
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn malformed_missing_duplicate_and_wrong_backend_are_errors() {
        let (mut manifest, mut members) = fixture(Backend::Cuda);
        assert!(matches!(
            extract(b"not zstd", "binary", Backend::Cuda, &Target::Sm(89)),
            Err(ExtractError::Invalid(_))
        ));
        members.remove(1);
        let bytes = encode(&manifest, &members, Compression::Development);
        assert!(
            extract(&bytes, "binary", Backend::Cuda, &Target::Sm(89))
                .err()
                .unwrap()
                .to_string()
                .contains("missing binary.sm_89.cubin")
        );
        assert!(extract(&bytes, "binary", Backend::Hip, &Target::Gfx("gfx1201".into())).is_err());
        manifest.images[1].target = "sm_080".into();
        manifest.images[1].member = "binary.sm_080.cubin".into();
        assert!(
            manifest
                .validate("binary", Backend::Cuda)
                .err()
                .unwrap()
                .contains("duplicate")
        );
    }
    #[test]
    fn extraction_stops_before_unselected_payloads() {
        let (manifest, members) = fixture(Backend::Cuda);
        // A prefix containing only the first image is sufficient for that image.
        let bytes = encode(&manifest, &members[..1], Compression::Development);
        assert_eq!(
            &*extract(&bytes, "binary", Backend::Cuda, &Target::Sm(80)).unwrap().bytes,
            &members[0].1
        );
        assert!(extract(&bytes, "binary", Backend::Cuda, &Target::Sm(120)).is_err());
    }
    #[test]
    fn compressed_embedding_keeps_only_archive_and_generated_metadata() {
        let (manifest, members) = fixture(Backend::Cuda);
        let bytes = encode(&manifest, &members, Compression::Development);
        let directory = std::env::temp_dir().join(format!("clumsy-native-archive-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let stored = ImageStore::new(&directory).archive("binary", Backend::Cuda).unwrap();
        fs::write(&stored.path, &bytes).unwrap();
        fs::write(
            stored.receipt(),
            serde_json::to_vec(&ArchiveReceipt {
                archive_sha256: digest(&bytes).into(),
                manifest,
            })
            .unwrap(),
        )
        .unwrap();
        let output = directory.join("embedded");
        let mut builder = crate::ModuleBuilder::at("binary", &directory, &output).unwrap();
        builder.archive(&stored.path, &[]).unwrap();
        let source = fs::read_to_string(builder.finish().unwrap()).unwrap();
        assert!(source.contains(".with_archive(include_bytes!(\"binary.cuda.tar.zst\"))"));
        assert!(!source.contains(".with_ptx("));
        assert_eq!(fs::read(output.join("binary.cuda.tar.zst")).unwrap(), bytes);
        assert!(!output.join("binary.ptx").exists());
        fs::write(&stored.path, b"changed archive").unwrap();
        assert!(
            stored
                .metadata()
                .err()
                .unwrap()
                .contains("not the archive its receipt records")
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
