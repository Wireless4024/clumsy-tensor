//! Flat image publication and discovery shared by author tools and consumers.
use crate::{
    Backend,
    Target,
};
use std::{
    fs,
    path::{
        Path,
        PathBuf,
    },
};

/// A module is one portable filename component; dots within it are preserved.
pub fn validate_module_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || matches!(name, "." | "..")
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
    {
        return Err("module name must be one nonempty file-name component".into());
    }
    Ok(())
}

fn valid_target(backend: Backend, target: &str) -> bool {
    match backend {
        Backend::Cuda => target.strip_prefix("sm_").is_some_and(|sm| {
            let digits = sm.strip_suffix(['a', 'f']).unwrap_or(sm);
            !digits.is_empty() && digits.bytes().all(|c| c.is_ascii_digit())
        }),
        Backend::Hip => target
            .strip_prefix("gfx")
            .is_some_and(|gfx| !gfx.is_empty() && gfx.bytes().all(|c| c.is_ascii_digit() || c.is_ascii_lowercase())),
    }
}

/// An image's exact assembly target and location. In particular, `sm_90a` is
/// distinct from `sm_90`; discovery never strips architecture suffixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredImage {
    pub module: String,
    pub backend: Backend,
    pub target: String,
    pub path: PathBuf,
}
impl StoredImage {
    /// Recognize a loader-shaped filename without reading the file.
    pub fn from_path(path: impl Into<PathBuf>) -> Option<Self> {
        let path = path.into();
        let (stem, extension) = path.file_name()?.to_str()?.rsplit_once('.')?;
        let (module, target) = stem.rsplit_once('.')?;
        let backend = match extension {
            "cubin" => Backend::Cuda,
            "hsaco" => Backend::Hip,
            _ => return None,
        };
        validate_module_name(module).ok()?;
        if !valid_target(backend, target) {
            return None;
        }
        Some(Self {
            module: module.into(),
            backend,
            target: target.into(),
            path,
        })
    }

    /// Convert to the runtime's supported target representation. A valid store
    /// name with a suffix is retained by discovery but cannot become numeric SM.
    pub fn runtime_target(&self) -> Result<Target, String> {
        match self.backend {
            Backend::Hip => Ok(Target::Gfx(self.target.clone().into())),
            Backend::Cuda => self
                .target
                .strip_prefix("sm_")
                .and_then(|sm| sm.parse().ok())
                .map(Target::Sm)
                .ok_or_else(|| {
                    format!(
                        "unsupported runtime target {} in {}; runtime CUDA images require a numeric SM",
                        self.target,
                        self.path.display()
                    )
                }),
        }
    }
}

/// The shader profile of every stored entry. Its baseline is U32/F32
/// computation, packed narrow storage and native shader math; each record's
/// receipt row lists the capabilities, extensions and execution modes its
/// SPIR-V declares beyond that.
pub const SHADER_PROFILE: &str = "portable-u32-f32";

/// Logical subgroup size of [`SHADER_PROFILE`], independent of the device's
/// hardware subgroup size. A record using hardware subgroup operations needs
/// aligned groups of this many lanes in workgroup invocation order.
pub const SHADER_LOGICAL_SUBGROUP_SIZE: u32 = 32;

/// A module's shader entries for one profile: `<module>.<profile>.spv.tar.zst`
/// holds the records of each kernel export, `<entry>.spv` and then
/// `<entry>.<index>.spv`, a sibling archive holds the WGSL translations, and
/// one receipt records the entry table and both archives' hashes. Each member
/// is a whole shader module whose compute entry is `main`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredShaders {
    pub module: String,
    pub profile: String,
    /// The SPIR-V archive.
    pub path: PathBuf,
}
impl StoredShaders {
    fn sibling(&self, suffix: &str) -> PathBuf {
        self.path
            .with_file_name(format!("{}.{}.{suffix}", self.module, self.profile))
    }

    /// The same entries translated to WGSL, for providers that cannot take SPIR-V.
    pub fn wgsl(&self) -> PathBuf {
        self.sibling("wgsl.tar.zst")
    }

    /// The entry table, build configuration and archive hashes.
    pub fn receipt(&self) -> PathBuf {
        self.sibling("receipt.json")
    }
}

fn valid_profile(profile: &str) -> bool {
    !profile.is_empty()
        && profile
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

/// One nonrecursive directory containing `<module>.<target>.cubin`,
/// `<module>.<target>.hsaco` or `<module>.<profile>.spv.tar.zst` and adjacent
/// configuration receipts.
pub struct ImageStore {
    directory: PathBuf,
}
impl ImageStore {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
        }
    }

    pub fn workspace(root: &Path, vendor_math: bool) -> Self {
        Self::new(root.join(if vendor_math {
            "target/kernels/vendor-math/images"
        } else {
            "target/kernels/images"
        }))
    }

    /// Explicit destinations may contain selected images. An implicit store is
    /// reserved for complete builds, so a selection cannot replace that set.
    pub fn for_build(root: &Path, vendor_math: bool, selected: bool, explicit: Option<&Path>) -> Option<Self> {
        explicit
            .map(Self::new)
            .or_else(|| (!selected).then(|| Self::workspace(root, vendor_math)))
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn image_path(&self, module: &str, backend: Backend, target: &str) -> Result<PathBuf, String> {
        validate_module_name(module)?;
        if !valid_target(backend, target) {
            return Err(format!("invalid {} image target {target:?}", backend.constant()));
        }
        let extension = match backend {
            Backend::Cuda => "cubin",
            Backend::Hip => "hsaco",
        };
        Ok(self.directory.join(format!("{module}.{target}.{extension}")))
    }

    /// Receipt names follow the image even for an explicitly supplied file.
    pub fn receipt_path(image: &Path) -> PathBuf {
        image.with_extension("receipt.json")
    }

    /// Discover exact targets without converting them to runtime targets. Other
    /// files and directories are ignored. Backend-specific consumers can filter
    /// before attempting a runtime conversion or opening an executable.
    pub fn images(&self) -> Result<Vec<StoredImage>, String> {
        let read = |error: std::io::Error| format!("read image directory {}: {error}", self.directory.display());
        let mut images = Vec::new();
        for entry in fs::read_dir(&self.directory).map_err(read)? {
            let path = entry.map_err(read)?.path();
            if path.is_file()
                && let Some(image) = StoredImage::from_path(path)
            {
                images.push(image);
            }
        }
        images.sort_by(|a, b| (&a.module, a.backend, &a.target).cmp(&(&b.module, b.backend, &b.target)));
        Ok(images)
    }

    /// Where a module's shader archives for `profile` live, published or not.
    pub fn shaders(&self, module: &str, profile: &str) -> Result<StoredShaders, String> {
        validate_module_name(module)?;
        if !valid_profile(profile) {
            return Err(format!("invalid shader profile {profile:?}"));
        }
        Ok(StoredShaders {
            module: module.into(),
            profile: profile.into(),
            path: self.directory.join(format!("{module}.{profile}.spv.tar.zst")),
        })
    }

    /// Publish caller-validated bytes and their configuration record. Each file
    /// is replaced atomically; image and receipt are not a multi-file transaction.
    #[cfg(feature = "cli")]
    pub fn publish(
        &self,
        module: &str,
        backend: Backend,
        target: &str,
        image: &[u8],
        receipt: &[u8],
    ) -> anyhow::Result<StoredImage> {
        let path = self.image_path(module, backend, target).map_err(anyhow::Error::msg)?;
        crate::toolchain::publish(&path, image)?;
        crate::toolchain::publish(&Self::receipt_path(&path), receipt)?;
        Ok(StoredImage {
            module: module.into(),
            backend,
            target: target.into(),
            path,
        })
    }

    /// Publish a module's validated entries as two archives and one receipt.
    /// Every record of an entry is a SPIR-V member, `<entry>.spv` for the
    /// first and `<entry>.<index>.spv` for those after it; the WGSL archive
    /// holds the entries that translate, which may be none, and the receipt's
    /// entry table says which they are and what each record requires of a
    /// device. Members follow the entries sorted by name, each entry's
    /// records in order, and carry no time or owner. The receipt is written
    /// last and names both archives' hashes, so a reader can tell a torn
    /// publication.
    #[cfg(feature = "spirv")]
    pub fn publish_shaders(
        &self,
        module: &str,
        profile: &str,
        entries: &[crate::spirv::BuiltSpirv],
        compression: crate::archive::Compression,
    ) -> anyhow::Result<StoredShaders> {
        use crate::spirv::sha256;
        use anyhow::Context as _;
        anyhow::ensure!(!entries.is_empty(), "module {module} has no shader entries to publish");
        let stored = self.shaders(module, profile).map_err(anyhow::Error::msg)?;
        let mut entries: Vec<_> = entries.iter().collect();
        entries.sort_by(|a, b| a.entry.cmp(&b.entry));
        anyhow::ensure!(
            entries.windows(2).all(|pair| pair[0].entry != pair[1].entry),
            "module {module} names a shader entry twice"
        );
        let archive = |members: Box<[(String, &Path)]>| -> anyhow::Result<Vec<u8>> {
            let compression = compression.for_files(members.iter().map(|&(_, path)| path))?;
            let mut tar = tar::Builder::new(compression.encoder(Vec::new())?);
            for (name, path) in members {
                let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
                let mut header = tar::Header::new_ustar();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o644);
                tar.append_data(&mut header, name, bytes.as_slice())?;
            }
            Ok(tar.into_inner()?.finish()?)
        };
        let spirv = entries.iter().flat_map(|entry| {
            entry
                .records
                .iter()
                .enumerate()
                .map(|(index, record)| (crate::spirv::member(&entry.entry, index), record.spirv.as_path()))
        });
        let wgsl = entries.iter().filter_map(|entry| {
            let path = entry.wgsl.as_deref()?;
            Some((format!("{}.wgsl", entry.entry), path))
        });
        let spirv = archive(spirv.collect())?;
        let wgsl = archive(wgsl.collect())?;
        // Every entry of one build shares its configuration; the first receipt
        // supplies it and each entry adds its own record.
        let read = |entry: &crate::spirv::BuiltSpirv| -> anyhow::Result<serde_json::Value> {
            Ok(serde_json::from_slice(&fs::read(&entry.receipt)?)?)
        };
        let mut receipt = read(entries[0])?;
        let build = receipt.as_object_mut().context("shader receipt is not an object")?;
        let mut table = Vec::with_capacity(entries.len());
        for entry in &entries {
            let record = read(entry)?;
            let mut row = serde_json::Map::new();
            for field in [
                "entry",
                "workgroup_size",
                "bindings",
                "inputs_sha256",
                "records",
                "wgsl_sha256",
            ] {
                row.insert(field.into(), record[field].clone());
                build.remove(field);
            }
            // A record's path is where this build left the module, which the
            // archive member replaces.
            for record in row["records"]
                .as_array_mut()
                .context("a shader receipt lists no records")?
            {
                record
                    .as_object_mut()
                    .context("a shader record is not an object")?
                    .remove("spirv");
            }
            table.push(serde_json::Value::Object(row));
        }
        // The donor shortcut is specific to one loose entry, not the module.
        build.remove("family_inputs_sha256");
        build.remove("wgsl");
        build.insert("module".into(), module.into());
        build.insert("entries".into(), table.into());
        build.insert("spirv_archive_sha256".into(), sha256(&spirv).into());
        build.insert("wgsl_archive_sha256".into(), sha256(&wgsl).into());
        crate::toolchain::publish_changed(&stored.path, &spirv)?;
        crate::toolchain::publish_changed(&stored.wgsl(), &wgsl)?;
        crate::toolchain::publish_changed(&stored.receipt(), &serde_json::to_vec_pretty(&receipt)?)?;
        Ok(stored)
    }

    /// Remove a module's shader archives and receipt, receipt first so that
    /// no reader takes the rest for a publication. `true` when any existed.
    #[cfg(feature = "spirv")]
    pub fn withdraw_shaders(&self, module: &str, profile: &str) -> anyhow::Result<bool> {
        let stored = self.shaders(module, profile).map_err(anyhow::Error::msg)?;
        let mut removed = false;
        for path in [stored.receipt(), stored.wgsl(), stored.path] {
            match fs::remove_file(&path) {
                Ok(()) => removed = true,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(anyhow::Error::new(error).context(format!("remove {}", path.display()))),
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_targets_preserve_suffixes_and_module_dots() {
        for (file, backend, target) in [
            ("my.module.sm_90a.cubin", Backend::Cuda, "sm_90a"),
            ("module.sm_100f.cubin", Backend::Cuda, "sm_100f"),
            ("module.sm_89.cubin", Backend::Cuda, "sm_89"),
            ("module.gfx90a.hsaco", Backend::Hip, "gfx90a"),
        ] {
            let image = StoredImage::from_path(file).unwrap();
            assert_eq!((image.backend, image.target.as_str()), (backend, target));
            assert_eq!(
                ImageStore::new("").image_path(&image.module, backend, target).unwrap(),
                Path::new(file)
            );
            if target.ends_with(['a', 'f']) && backend == Backend::Cuda {
                assert!(
                    image
                        .runtime_target()
                        .unwrap_err()
                        .contains("unsupported runtime target")
                );
            } else {
                assert!(image.runtime_target().is_ok());
            }
        }
        for file in [
            "x.cubin",
            ".sm_89.cubin",
            "x.sm_.cubin",
            "x.sm_90aa.cubin",
            "x.sm_90a.hsaco",
            "x.gfx.hsaco",
            "x.gfx90a:xnack.hsaco",
            "README",
        ] {
            assert!(StoredImage::from_path(file).is_none(), "{file}");
        }
        assert!(
            ImageStore::new("images")
                .image_path("../x", Backend::Cuda, "sm_89")
                .is_err()
        );
    }

    #[test]
    fn shader_archives_are_named_by_module_and_profile() {
        let stored = ImageStore::new("store").shaders("binary", SHADER_PROFILE).unwrap();
        assert_eq!(stored.path, Path::new("store/binary.portable-u32-f32.spv.tar.zst"));
        assert_eq!(stored.wgsl(), Path::new("store/binary.portable-u32-f32.wgsl.tar.zst"));
        assert_eq!(
            stored.receipt(),
            Path::new("store/binary.portable-u32-f32.receipt.json")
        );
        assert!(StoredImage::from_path(&stored.path).is_none());
        assert!(ImageStore::new("").shaders("../x", SHADER_PROFILE).is_err());
        assert!(ImageStore::new("").shaders("binary", "Portable").is_err());
    }

    #[test]
    fn publication_selection_is_explicit_and_modes_are_separate() {
        let root = Path::new("workspace");
        assert!(ImageStore::for_build(root, false, true, None).is_none());
        assert_eq!(
            ImageStore::for_build(root, false, false, None).unwrap().directory(),
            root.join("target/kernels/images")
        );
        assert_eq!(
            ImageStore::for_build(root, true, false, None).unwrap().directory(),
            root.join("target/kernels/vendor-math/images")
        );
        assert_eq!(
            ImageStore::for_build(root, true, true, Some(Path::new("chosen")))
                .unwrap()
                .directory(),
            Path::new("chosen")
        );
    }

    #[test]
    #[cfg(feature = "spirv")]
    fn module_publication_keeps_each_records_lowering_provenance() {
        use crate::spirv::{
            BuiltRecord,
            BuiltSpirv,
            ShaderRequirements,
        };
        let directory = std::env::temp_dir().join(format!("clumsy-shader-outcomes-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let entries: Vec<_> = [
            ("z_preferred", vec!["preferred"]),
            ("a_fallback", vec!["portable"]),
            ("m_both", vec!["preferred", "portable"]),
        ]
        .into_iter()
        .map(|(entry, profiles)| {
            let records: Vec<_> = profiles
                .iter()
                .enumerate()
                .map(|(index, _)| {
                    let spirv = directory.join(format!("{entry}.{index}.spv"));
                    fs::write(&spirv, b"publication fixture").unwrap();
                    BuiltRecord {
                        spirv,
                        requirements: ShaderRequirements::default(),
                    }
                })
                .collect();
            let table: Vec<_> = records.iter().zip(&profiles).map(|(record, profile)| {
                serde_json::json!({"spirv":record.spirv,"lowering":profile,"requirements":record.requirements,
                    "spirv_sha256":crate::spirv::sha256(b"publication fixture")})
            }).collect();
            let receipt = directory.join(format!("{entry}.json"));
            fs::write(
                &receipt,
                serde_json::to_vec(&serde_json::json!({
                    "int64":"software", "profile":SHADER_PROFILE, "entry":entry,"workgroup_size":[64,1,1],
                    "bindings":[],"family_inputs_sha256":entry,"inputs_sha256":"fixture","records":table,"wgsl":null,"wgsl_sha256":null,
                }))
                .unwrap(),
            )
            .unwrap();
            BuiltSpirv {
                entry: entry.into(),
                records,
                wgsl: None,
                receipt,
                workgroup_size: [64, 1, 1],
                bindings: Vec::new(),
            }
        })
        .collect();
        let stored = ImageStore::new(&directory)
            .publish_shaders(
                "fixture",
                SHADER_PROFILE,
                &entries,
                crate::archive::Compression::Development,
            )
            .unwrap();
        let receipt: serde_json::Value = serde_json::from_slice(&fs::read(stored.receipt()).unwrap()).unwrap();
        assert_eq!(receipt["int64"], "software");
        assert!(receipt.get("lowering").is_none());
        assert!(receipt.get("records").is_none());
        assert!(receipt.get("family_inputs_sha256").is_none());
        let rows = receipt["entries"].as_array().unwrap();
        for (row, (entry, profiles)) in rows.iter().zip([
            ("a_fallback", vec!["portable"]),
            ("m_both", vec!["preferred", "portable"]),
            ("z_preferred", vec!["preferred"]),
        ]) {
            assert_eq!(row["entry"], entry);
            let actual: Vec<_> = row["records"]
                .as_array()
                .unwrap()
                .iter()
                .map(|record| {
                    assert!(record.get("spirv").is_none());
                    record["lowering"].as_str().unwrap()
                })
                .collect();
            assert_eq!(actual, profiles);
        }
        assert_eq!(rows.len(), 3);
        crate::spirv::verify::archive(&stored, &entries).unwrap();
        let mut stale = receipt;
        stale["entries"][1]["records"][1]["spirv_sha256"] = "bad".into();
        fs::write(stored.receipt(), serde_json::to_vec(&stale).unwrap()).unwrap();
        let error = crate::spirv::verify::archive(&stored, &entries).unwrap_err();
        assert!(error.to_string().contains("m_both.1.spv"), "{error:#}");
        // A changed loose file and matching receipt must not vouch for stale archive bytes.
        fs::write(&entries[2].records[1].spirv, b"new fallback").unwrap();
        stale["entries"][1]["records"][1]["spirv_sha256"] = crate::spirv::sha256(b"new fallback").into();
        fs::write(stored.receipt(), serde_json::to_vec(&stale).unwrap()).unwrap();
        let error = crate::spirv::verify::archive(&stored, &entries).unwrap_err();
        assert!(
            error.to_string().contains("archive mismatch for m_both.1.spv"),
            "{error:#}"
        );
        fs::write(&stored.path, b"damaged").unwrap();
        let error = crate::spirv::verify::archive(&stored, &entries).unwrap_err();
        assert!(error.to_string().contains("archive hash"), "{error:#}");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn discovery_keeps_multiple_targets_sorted_and_does_not_recurse() {
        let directory = std::env::temp_dir().join(format!(
            "clumsy-store-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(directory.join("nested")).unwrap();
        for name in [
            "z.sm_90a.cubin",
            "a.gfx1201.hsaco",
            "a.gfx1036.hsaco",
            "a.sm_89.cubin",
            "README",
            "nested/hidden.gfx1201.hsaco",
        ] {
            fs::write(directory.join(name), b"filename fixture").unwrap();
        }
        let images = ImageStore::new(&directory).images().unwrap();
        assert_eq!(
            images
                .iter()
                .map(|i| (i.module.as_str(), i.target.as_str()))
                .collect::<Vec<_>>(),
            [("a", "sm_89"), ("a", "gfx1036"), ("a", "gfx1201"), ("z", "sm_90a")]
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
