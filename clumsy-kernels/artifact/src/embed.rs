//! Build-script packaging, never source compilation or GPU discovery.
use crate::{
    Backend,
    Entry,
    PtxModule,
    write_symbols,
};
use std::{
    collections::BTreeSet,
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

/// One module declaration, with metadata derived from the exact embedded images.
/// Paths are relative to the consuming package, never a guessed Clumsy workspace.
/// Include the result with `clumsy_kernels::include_module!("name")`.
pub struct ModuleBuilder {
    name: String,
    base: PathBuf,
    out: PathBuf,
    ptx: bool,
    hsa: Vec<(String, String)>,
    archives: std::collections::BTreeMap<Backend, Box<str>>,
    sources: Vec<(Backend, Vec<Entry>)>,
    #[cfg(feature = "shaders")]
    shaders: Option<Shaders>,
}

/// Which archives to take from one shader publication. Both use the same receipt.
#[cfg(feature = "shaders")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderFormats {
    Spirv,
    Wgsl,
    Both,
}

/// A module's embedded shader archives and the entry table its receipt records.
#[cfg(feature = "shaders")]
struct Shaders {
    spirv: Option<Box<str>>,
    wgsl: Option<Box<str>>,
    entries: Vec<ShaderRow>,
}
/// One row of a receipt's entry table, as the generated module names it.
#[cfg(feature = "shaders")]
struct ShaderRow {
    name: String,
    workgroup: u64,
    /// One flag per view.
    writable: Vec<bool>,
    /// What each of the entry's SPIR-V modules declares, most native first.
    records: Vec<RecordRow>,
    wgsl_workgroup_bytes: Option<u32>,
}
/// The requirements of one record of an entry.
#[cfg(feature = "shaders")]
struct RecordRow {
    version: [u64; 2],
    workgroup_bytes: u32,
    capabilities: Vec<u64>,
    extensions: Vec<String>,
    bf16_mma: Option<[u32; 3]>,
    modes: Vec<[u64; 2]>,
}
impl ModuleBuilder {
    pub fn new(name: &str) -> Result<Self, String> {
        Self::at(
            name,
            PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR is absent")?),
            PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR is absent; use ModuleBuilder in build.rs")?),
        )
    }
    /// Explicit directories for other packagers and tests. No process environment changes.
    pub fn at(name: &str, base: impl Into<PathBuf>, out: impl Into<PathBuf>) -> Result<Self, String> {
        crate::validate_module_name(name)?;
        let base = std::path::absolute(base.into()).map_err(|e| format!("resolve module base: {e}"))?;
        let out = std::path::absolute(out.into()).map_err(|e| format!("resolve module output: {e}"))?;
        fs::create_dir_all(&out).map_err(|e| format!("create {}: {e}", out.display()))?;
        Ok(Self {
            name: name.into(),
            base,
            out,
            ptx: false,
            hsa: Vec::new(),
            archives: std::collections::BTreeMap::new(),
            sources: Vec::new(),
            #[cfg(feature = "shaders")]
            shaders: None,
        })
    }
    fn path(&self, path: &Path) -> PathBuf {
        if path.is_absolute() {
            path.to_owned()
        } else {
            self.base.join(path)
        }
    }
    fn write(&self, file: &str, bytes: impl AsRef<[u8]>) -> Result<(), String> {
        fs::write(self.out.join(file), bytes).map_err(|e| format!("write {}: {e}", self.out.join(file).display()))
    }
    /// Use the exact artifact supplied by a Cargo build dependency. Package spelling
    /// accepts hyphens/lowercase; callers need not construct Cargo environment names.
    pub fn cargo_ptx(&mut self, package: &str) -> Result<&mut Self, String> {
        self.ptx(crate::cargo_ptx_path(package)?)
    }
    pub fn ptx(&mut self, path: impl AsRef<Path>) -> Result<&mut Self, String> {
        let path = self.path(path.as_ref());
        println!("cargo::rerun-if-changed={}", path.display());
        let source = fs::read_to_string(&path).map_err(|e| format!("read PTX {}: {e}", path.display()))?;
        self.ptx_source(&source)
    }
    /// Package already-read PTX, including a previously NUL-terminated artifact.
    pub fn ptx_source(&mut self, source: &str) -> Result<&mut Self, String> {
        self.ptx_module(PtxModule::parse(source)?)
    }
    /// Package a parsed PTX module without parsing its source again.
    pub fn ptx_module(&mut self, module: PtxModule) -> Result<&mut Self, String> {
        if self.ptx || self.archives.contains_key(&Backend::Cuda) {
            return Err(format!("{} already has PTX", self.name));
        }
        let source = module.source();
        let entries = module.entries()?;
        if entries.is_empty() {
            return Err(format!("{} PTX declares no entries", self.name));
        }
        self.write(&format!("{}.ptx", self.name), format!("{source}\0"))?;
        self.sources.push((Backend::Cuda, entries));
        self.ptx = true;
        Ok(self)
    }
    #[cfg(feature = "hsaco")]
    pub fn hsa(&mut self, path: impl AsRef<Path>) -> Result<&mut Self, String> {
        let path = self.path(path.as_ref());
        println!("cargo::rerun-if-changed={}", path.display());
        let image = fs::read(&path).map_err(|e| format!("read HSA image {}: {e}", path.display()))?;
        self.hsa_bytes(path, &image)
    }
    /// Package already-read bytes. The source path supplies Cargo tracking,
    /// filename validation and diagnostics; these exact bytes are copied.
    #[cfg(feature = "hsaco")]
    pub fn hsa_bytes(&mut self, path: impl AsRef<Path>, image: &[u8]) -> Result<&mut Self, String> {
        let path = self.path(path.as_ref());
        println!("cargo::rerun-if-changed={}", path.display());
        let (target, entries) = crate::hsaco::entries(image)?;
        let gfx = crate::hsaco::gfx(&target).to_owned();
        if !gfx.starts_with("gfx") || !gfx.bytes().all(|c| c.is_ascii_alphanumeric()) || entries.is_empty() {
            return Err(format!("invalid or empty HSA image {}", path.display()));
        }
        if let Some(named) = crate::StoredImage::from_path(&path)
            && named.backend == Backend::Hip
            && named.target != gfx
        {
            return Err(format!(
                "HSA filename target {} disagrees with metadata {gfx}",
                named.target
            ));
        }
        if self.hsa.iter().any(|(g, _)| g == &gfx) {
            return Err(format!("two HSA images for {} and {gfx}", self.name));
        }
        let file = crate::ImageStore::new("").image_path(&self.name, Backend::Hip, &gfx)?;
        let file = file.to_str().expect("validated image filename").to_owned();
        self.write(&file, image)?;
        self.hsa.push((gfx, file));
        self.sources.push((Backend::Hip, entries));
        Ok(self)
    }
    /// Embed a native distribution file unchanged. The receipt supplies the ABI
    /// rows derived by its author from the raw images. Targets replaced by an
    /// explicit raw image are excluded from the archive's symbol table.
    #[cfg(feature = "archive")]
    pub fn archive(&mut self, path: impl AsRef<Path>, excluded_targets: &[&str]) -> Result<&mut Self, String> {
        let path = self.path(path.as_ref());
        let stored = crate::archive::StoredArchive::from_path(&path)
            .ok_or_else(|| format!("not a native archive: {}", path.display()))?;
        println!("cargo::rerun-if-changed={}", path.display());
        println!("cargo::rerun-if-changed={}", stored.receipt().display());
        let record = stored.metadata()?;
        let bytes = fs::read(&path).map_err(|e| e.to_string())?;
        self.embed_archive(&record, &bytes, excluded_targets)
    }
    #[cfg(feature = "archive")]
    pub(crate) fn embed_archive(
        &mut self,
        record: &crate::archive::ArchiveManifest,
        bytes: &[u8],
        excluded_targets: &[&str],
    ) -> Result<&mut Self, String> {
        if record.module.as_ref() != self.name
            || self.archives.contains_key(&record.backend)
            || (record.backend == Backend::Cuda && self.ptx)
        {
            return Err(format!("duplicate or mismatched archive for {}", self.name));
        }
        for image in &record.images {
            if !excluded_targets.contains(&image.target.as_ref()) {
                self.sources.push((
                    record.backend,
                    image
                        .entries
                        .iter()
                        .map(crate::archive::ArchiveEntry::entry)
                        .collect::<Result<_, _>>()?,
                ));
            }
        }
        if let Some(ptx) = &record.ptx {
            self.sources.push((
                Backend::Cuda,
                ptx.entries
                    .iter()
                    .map(crate::archive::ArchiveEntry::entry)
                    .collect::<Result<_, _>>()?,
            ));
        }
        let stored = crate::ImageStore::new("").archive(&self.name, record.backend)?;
        let file = stored.path.to_str().expect("validated archive filename");
        self.write(file, bytes)?;
        self.archives.insert(record.backend, file.into());
        Ok(self)
    }
    /// Collect this module's `<name>.<gfx>.hsaco` files in one explicit directory.
    /// An empty directory or a directory without this module is an error.
    #[cfg(feature = "hsaco")]
    pub fn hsa_directory(&mut self, path: impl AsRef<Path>) -> Result<&mut Self, String> {
        let path = self.path(path.as_ref());
        println!("cargo::rerun-if-changed={}", path.display());
        let images = crate::ImageStore::new(&path).images()?;
        let before = self.hsa.len();
        for image in images {
            if image.module == self.name && image.backend == Backend::Hip {
                self.hsa(image.path)?;
            }
        }
        if self.hsa.len() == before {
            return Err(format!(
                "{} has no {}.<gfx>.hsaco images; {}",
                path.display(),
                self.name,
                self.build_hint(&path, "<gfx>")
            ));
        }
        Ok(self)
    }
    // The packager does not know the kernel crate or the package's own builder
    // flags, so those stay placeholders; so does the processor unless the
    // caller read it from an image name.
    #[cfg(feature = "hsaco")]
    fn build_hint(&self, out_dir: &Path, gfx: &str) -> String {
        format!(
            "run clumsy-kernels-artifact amdgpu --manifest-path <kernel crate>/Cargo.toml --gfx {gfx} --name {} \
             --out-dir {} with the package's own builder flags",
            self.name,
            out_dir.display()
        )
    }
    /// The image is the override when the variable is set, otherwise the
    /// conventional path; either is a file or a directory and must exist and
    /// validate. A package that supplies its HIP image only at run time does
    /// not call this. Cargo reruns a build script on every build while a path
    /// it watches is missing, so a missing image stops the build instead.
    #[cfg(feature = "hsaco")]
    pub fn hsa_from_env(&mut self, variable: &str, conventional: impl AsRef<Path>) -> Result<&mut Self, String> {
        println!("cargo::rerun-if-env-changed={variable}");
        let explicit = env::var_os(variable);
        let path = self.path(
            &explicit
                .clone()
                .map(PathBuf::from)
                .unwrap_or_else(|| conventional.as_ref().to_owned()),
        );
        println!("cargo::rerun-if-changed={}", path.display());
        match fs::metadata(&path) {
            Ok(metadata) => {
                if metadata.is_dir() {
                    self.hsa_directory(path)
                } else {
                    self.hsa(path)
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && explicit.is_none() => {
                // The builder writes `<name>.<gfx>.hsaco` into a directory. Only a
                // path that names exactly that file is built into its parent, for
                // that processor; any other path becomes the directory of images.
                let named = crate::StoredImage::from_path(&path);
                let (out_dir, gfx) = match (&named, path.parent()) {
                    (Some(image), Some(parent)) if image.module == self.name && image.backend == Backend::Hip => {
                        (parent, image.target.as_str())
                    }
                    _ => (path.as_path(), "<gfx>"),
                };
                Err(format!(
                    "no {} HIP image at {}; {}, or set {variable}",
                    self.name,
                    path.display(),
                    self.build_hint(out_dir, gfx)
                ))
            }
            Err(error) => Err(format!("{variable}: read {}: {error}", path.display())),
        }
    }
    /// Embed only the selected archives. The shared receipt supplies their
    /// hashes and entry table; an unselected archive need not exist. Archives
    /// stay compressed, so a build script needs no decoder. Cargo tracks each
    /// file read here.
    ///
    /// The hashes catch a torn or mixed publication, not a forged one. The
    /// generated module hands the archives to `Variant::with_shaders` as
    /// trusted shader code, so name only a store whose archives came from the
    /// shader builder for this module.
    #[cfg(feature = "shaders")]
    pub fn shaders(&mut self, stored: &crate::StoredShaders, formats: ShaderFormats) -> Result<&mut Self, String> {
        use sha2::Digest as _;
        let spirv = formats != ShaderFormats::Wgsl;
        let wgsl = formats != ShaderFormats::Spirv;
        if self.shaders.is_some() {
            return Err(format!("{} already has shaders", self.name));
        }
        let receipt = stored.receipt();
        let fail = |what: &str| format!("{}: {what}; rebuild it with `cargo xtask spirv`", receipt.display());
        let read = |path: &Path| {
            println!("cargo::rerun-if-changed={}", path.display());
            fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))
        };
        let record: serde_json::Value =
            serde_json::from_slice(&read(&receipt)?).map_err(|_| fail("unreadable receipt"))?;
        if record["module"].as_str() != Some(&self.name) || record["profile"].as_str() != Some(&stored.profile) {
            return Err(fail("the receipt names another module or profile"));
        }
        let mut entries = Vec::new();
        for entry in record["entries"].as_array().ok_or_else(|| fail("no entry table"))? {
            let name = entry["entry"].as_str().ok_or_else(|| fail("an entry has no name"))?;
            let [x, 1, 1] = [0, 1, 2].map(|axis| entry["workgroup_size"][axis].as_u64().unwrap_or(0)) else {
                return Err(fail("a workgroup is not one-dimensional"));
            };
            let bindings = entry["bindings"]
                .as_array()
                .ok_or_else(|| fail("an entry has no bindings"))?;
            let mut writable = Vec::with_capacity(bindings.len());
            for binding in bindings {
                let slot = binding["binding"]
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| fail("invalid binding number"))? as usize;
                if binding["group"].as_u64() != Some(0) || slot < writable.len() {
                    return Err(fail("bindings are not strictly increasing in group zero"));
                }
                // Reflection omits unused views, but the packet and the provider
                // still count them. Reserve their slots without granting writes.
                writable.resize(slot, false);
                writable.push(match binding["access"].as_str() {
                    Some("read") => false,
                    Some("read_write") => true,
                    _ => return Err(fail("unknown binding access")),
                });
            }
            // The last binding is the packet, which a provider adds itself.
            if writable.pop() != Some(false) {
                return Err(fail("the packet binding after the views is not read-only"));
            }
            let numbers = |value: &serde_json::Value| -> Option<Vec<u64>> {
                value.as_array()?.iter().map(serde_json::Value::as_u64).collect()
            };
            let record = |record: &serde_json::Value| -> Option<RecordRow> {
                let needs = &record["requirements"];
                let &[major, minor] = numbers(&needs["version"])?.as_slice() else {
                    return None;
                };
                Some(RecordRow {
                    version: [major, minor],
                    workgroup_bytes: needs["workgroup_bytes"].as_u64()?.try_into().ok()?,
                    capabilities: numbers(&needs["capabilities"])?,
                    bf16_mma: serde_json::from_value(needs["bf16_mma"].clone()).ok()?,
                    extensions: needs["extensions"]
                        .as_array()?
                        .iter()
                        .map(|name| name.as_str().map(str::to_owned))
                        .collect::<Option<_>>()?,
                    modes: needs["modes"]
                        .as_array()?
                        .iter()
                        .map(|mode| <[u64; 2]>::try_from(numbers(mode)?).ok())
                        .collect::<Option<_>>()?,
                })
            };
            let records = entry["records"]
                .as_array()
                .filter(|records| !records.is_empty())
                .and_then(|records| records.iter().map(record).collect::<Option<Vec<_>>>())
                .ok_or_else(|| fail("an entry does not record what its SPIR-V requires"))?;
            // WGSL translates the last record. Keep its storage requirement
            // without carrying the Vulkan capability tables into WGSL-only builds.
            let wgsl_workgroup_bytes =
                (wgsl && entry["wgsl_sha256"].is_string()).then(|| records.last().unwrap().workgroup_bytes);
            entries.push(ShaderRow {
                name: name.to_owned(),
                workgroup: x,
                writable,
                records: if spirv { records } else { Vec::new() },
                wgsl_workgroup_bytes,
            });
        }
        if entries.is_empty() || !entries.is_sorted_by(|a, b| a.name < b.name) {
            return Err(fail("the entry table is empty or not sorted by name"));
        }
        if !spirv {
            entries.retain(|entry| entry.wgsl_workgroup_bytes.is_some());
        }
        let embed = |path: PathBuf, field: &str| -> Result<Box<str>, String> {
            let bytes = read(&path)?;
            let hash: String = sha2::Sha256::digest(&bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            if record[field].as_str() != Some(&hash) {
                return Err(fail(&format!(
                    "{} is not the archive the receipt records",
                    path.display()
                )));
            }
            let file = path
                .file_name()
                .and_then(|name| name.to_str())
                .expect("validated archive name");
            self.write(file, bytes)?;
            Ok(file.into())
        };
        let spirv = spirv
            .then(|| embed(stored.path.clone(), "spirv_archive_sha256"))
            .transpose()?;
        let wgsl = wgsl.then(|| embed(stored.wgsl(), "wgsl_archive_sha256")).transpose()?;
        self.shaders = Some(Shaders { spirv, wgsl, entries });
        Ok(self)
    }
    /// Write the checked per-backend symbol tables and complete direct module initializer last.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        self.hsa.sort();
        let sources: Vec<_> = self.sources.iter().map(|(b, e)| (*b, e.as_slice())).collect();
        write_symbols(&self.name, &sources, &self.out)?;
        let mut source = String::from("{\n");
        if self.ptx || self.archives.contains_key(&Backend::Cuda) {
            source.push_str(&format!(
                "    static CUDA_SYMBOLS: &[Symbol] = include!({:?});\n",
                format!("{}_cuda_symbols.rs", self.name)
            ));
        }
        if !self.hsa.is_empty() || self.archives.contains_key(&Backend::Hip) {
            source.push_str(&format!(
                "    static HIP_SYMBOLS: &[Symbol] = include!({:?});\n",
                format!("{}_hip_symbols.rs", self.name)
            ));
        }
        #[cfg(feature = "shaders")]
        if let Some(shaders) = &self.shaders {
            let include = |file: &Option<Box<str>>| match file {
                Some(file) => format!("Some(include_bytes!({file:?}))"),
                None => "None".into(),
            };
            source.push_str(&format!(
                "    static SHADERS: Shaders = Shaders {{\n        spirv: {},\n        wgsl: {},\n        entries: &[\n",
                include(&shaders.spirv),
                include(&shaders.wgsl),
            ));
            for row in &shaders.entries {
                let records: Vec<_> = row
                    .records
                    .iter()
                    .map(|record| {
                        format!(
                            "ShaderRecord {{ version: {:?}, workgroup_bytes: {}, capabilities: &{:?}, extensions: &{:?}, bf16_mma: {:?}, modes: &{:?} }}",
                            record.version, record.workgroup_bytes, record.capabilities, record.extensions, record.bf16_mma, record.modes
                        )
                    })
                    .collect();
                source.push_str(&format!(
                    "            ShaderEntry {{ name: {:?}, workgroup: {}, writable: &{:?}, records: &[{}], wgsl_workgroup_bytes: {:?} }},\n",
                    row.name,
                    row.workgroup,
                    row.writable,
                    records.join(", "),
                    row.wgsl_workgroup_bytes
                ));
            }
            source.push_str("        ],\n    };\n");
        }
        source.push_str(&format!("    Module::new({:?})", self.name));
        if self.ptx || self.archives.contains_key(&Backend::Cuda) {
            source.push_str("\n        .with_variant(Variant::new(BackendKey::CUDA)");
            if self.ptx {
                source.push_str(&format!(
                    "\n            .with_ptx(include_str!({:?}))",
                    format!("{}.ptx", self.name)
                ));
            }
            if let Some(file) = self.archives.get(&Backend::Cuda) {
                source.push_str(&format!("\n            .with_archive(include_bytes!({file:?}))"));
            }
            source.push_str("\n            .with_symbols(CUDA_SYMBOLS))");
        }
        if !self.hsa.is_empty() || self.archives.contains_key(&Backend::Hip) {
            source.push_str("\n        .with_variant(Variant::new(BackendKey::HIP)\n            .with_hsaco(&[\n");
            for (gfx, file) in self.hsa {
                source.push_str(&format!(
                    "                Hsaco {{ gfx: {gfx:?}, image: include_bytes!({file:?}) }},\n"
                ));
            }
            source.push_str("            ])");
            if let Some(file) = self.archives.get(&Backend::Hip) {
                source.push_str(&format!("\n            .with_archive(include_bytes!({file:?}))"));
            }
            source.push_str("\n            .with_symbols(HIP_SYMBOLS))");
        }
        #[cfg(feature = "shaders")]
        if self.shaders.is_some() {
            source.push_str(
                "\n        // SAFETY: the shader builder validated these entries and read their\n        // requirements from the SPIR-V, and the archives hash to what its\n        // receipt records.\n        .with_variant(unsafe { Variant::new(BackendKey::WGPU).with_shaders(&SHADERS) })",
            );
        }
        source.push_str("\n}\n");
        let path = self.out.join(format!("{}_module.rs", self.name));
        fs::write(&path, source).map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(path)
    }
}

/// Cargo may provide both the unqualified and target-qualified name for the same
/// artifact. Deduplicate exact paths; never choose an arbitrary prefix match.
pub(crate) fn cargo_path(
    package: &str,
    variables: impl IntoIterator<Item = (String, PathBuf)>,
) -> Result<PathBuf, String> {
    let package = package.replace('-', "_").to_ascii_uppercase();
    let prefix = format!("CARGO_CDYLIB_FILE_{package}");
    let variables: Vec<_> = variables.into_iter().collect();
    // The exact dependency directory disambiguates names sharing a prefix.
    let directory = variables
        .iter()
        .find(|(name, _)| name == &format!("CARGO_CDYLIB_DIR_{package}"))
        .map(|(_, p)| p);
    let paths: BTreeSet<_> = variables
        .iter()
        .filter(|(name, path)| {
            (name == &prefix || name.starts_with(&format!("{prefix}_")))
                && directory.is_none_or(|d| path.parent() == Some(d.as_path()))
        })
        .map(|(_, path)| path.clone())
        .collect();
    if paths.len() != 1 {
        return Err(format!(
            "Cargo must provide exactly one PTX artifact for {package}, got {paths:?}"
        ));
    }
    Ok(paths.into_iter().next().unwrap())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "hsaco")]
    #[test]
    fn a_missing_conventional_image_is_an_error_that_names_the_fix() {
        let directory = env::temp_dir().join(format!("clumsy-missing-image-{}", std::process::id()));
        let mut module = ModuleBuilder::at("external", &directory, &directory).unwrap();
        let error = module
            .hsa_from_env("CLUMSY_TEST_UNSET_HSA_OVERRIDE", "artifacts")
            .err()
            .expect("a missing image must not leave an empty slot");
        for part in [
            "no external HIP image at",
            "amdgpu --manifest-path <kernel crate>/Cargo.toml --gfx <gfx> --name external --out-dir",
            "CLUMSY_TEST_UNSET_HSA_OVERRIDE",
        ] {
            assert!(error.contains(part), "{error}");
        }
        let beside = format!("--out-dir {} with", directory.join("artifacts").display());
        let error = module
            .hsa_from_env("CLUMSY_TEST_UNSET_HSA_OVERRIDE", "artifacts/external.gfx1201.hsaco")
            .err()
            .expect("a missing image file must not leave an empty slot");
        for part in ["--gfx gfx1201 --name external", beside.as_str()] {
            assert!(error.contains(part), "{error}");
        }
        // The builder cannot produce these file names, so the path itself is the output directory.
        for file in ["artifacts/kernels.hsaco", "artifacts/other.gfx1201.hsaco"] {
            let error = module
                .hsa_from_env("CLUMSY_TEST_UNSET_HSA_OVERRIDE", file)
                .err()
                .expect("a missing image file must not leave an empty slot");
            let at = format!(
                "--gfx <gfx> --name external --out-dir {} with",
                directory.join(file).display()
            );
            assert!(error.contains(&at), "{error}");
        }
        fs::create_dir_all(directory.join("artifacts")).unwrap();
        fs::write(
            directory.join("artifacts/external.sm_90a.cubin"),
            b"ignored CUDA filename fixture",
        )
        .unwrap();
        let error = module
            .hsa_from_env("CLUMSY_TEST_UNSET_HSA_OVERRIDE", "artifacts")
            .err()
            .expect("a directory without this module's images must not leave an empty slot");
        for part in ["has no external.<gfx>.hsaco images", "--name external", beside.as_str()] {
            assert!(error.contains(part), "{error}");
        }
        fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn packaging_derives_symbols_and_hides_import_details() {
        let directory = env::temp_dir().join(format!("clumsy-packaging-{}", std::process::id()));
        let relative = ModuleBuilder::at("relative", Path::new("relative-base"), &directory).unwrap();
        assert!(relative.base.is_absolute());
        assert!(relative.out.is_absolute());
        let resolved = relative.path(Path::new("artifacts/image.hsaco"));
        assert_eq!(relative.path(&resolved), resolved);
        let mut module = ModuleBuilder::at("external", &directory, &directory).unwrap();
        module
            .ptx_source(
                ".version 8.8\n.target sm_89\n.address_size 64\n.visible .entry probe(.param .b64 arg) {\n\
                 // LAUNCH_BOUNDS: max_threads=128 target_registers_per_thread=128\nret; }\n",
            )
            .unwrap();
        assert!(module.ptx_source("anything").is_err());
        let path = module.finish().unwrap();
        let source = fs::read_to_string(path).unwrap();
        assert!(source.contains("Module::new(\"external\")"));
        assert!(source.contains("Variant::new(BackendKey::CUDA)"));
        assert!(source.contains("external_cuda_symbols.rs"));
        assert!(!source.contains("Variant::new(BackendKey::HIP)"));
        let ptx = fs::read_to_string(directory.join("external.ptx")).unwrap();
        assert!(ptx.ends_with('\0'));
        assert!(ptx.contains(".maxntid 128, 1, 1\n.minnctapersm 4\n{"));
        assert!(!ptx.contains("LAUNCH_BOUNDS"));
        let symbols = fs::read_to_string(directory.join("external_cuda_symbols.rs")).unwrap();
        assert!(symbols.contains("parameter_bytes: 8"));
        // A stale file from an earlier build does not invent a current variant.
        let empty = ModuleBuilder::at("external", &directory, &directory)
            .unwrap()
            .finish()
            .unwrap();
        let empty = fs::read_to_string(empty).unwrap();
        assert!(empty.contains("Module::new(\"external\")"));
        assert!(!empty.contains("with_variant"));
        assert!(ModuleBuilder::at("../escape", &directory, &directory).is_err());
        let mut empty = ModuleBuilder::at("bad", &directory, &directory).unwrap();
        assert!(empty.ptx_source("no entries").is_err());
        assert!(empty.ptx_source("a\0b").is_err());
        fs::remove_dir_all(directory).unwrap();
    }
    #[cfg(feature = "shaders")]
    #[test]
    fn shader_archives_embed_only_when_they_match_their_receipt() {
        use sha2::Digest as _;
        let directory = env::temp_dir().join(format!("clumsy-shader-packaging-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let stored = crate::ImageStore::new(&directory)
            .shaders("external", crate::SHADER_PROFILE)
            .unwrap();
        let hash = |bytes: &[u8]| -> String {
            sha2::Sha256::digest(bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        };
        let receipt = |spirv: &[u8]| {
            format!(
                r#"{{"module":"external","profile":"portable-u32-f32","spirv_archive_sha256":"{}",
                "wgsl_archive_sha256":"{}","entries":[{{"entry":"probe","workgroup_size":[64,1,1],"bindings":[
                {{"group":0,"binding":0,"access":"read"}},{{"group":0,"binding":1,"access":"read_write"}},
                {{"group":0,"binding":2,"access":"read"}}],"wgsl_sha256":null,"records":[
                {{"requirements":{{"version":[1,4],"capabilities":[9,4467],"extensions":["SPV_KHR_16bit_storage"],
                "bf16_mma":[16,16,16],"modes":[[4462,16]],"workgroup_bytes":24576}}}},
                {{"requirements":{{"version":[1,4],"workgroup_bytes":25600,"capabilities":[],"extensions":[],"modes":[]}}}}]}}]}}"#,
                hash(spirv),
                hash(b"wgsl archive")
            )
        };
        // Container-only bytes: packaging hashes the archives and never opens them.
        fs::write(&stored.path, b"spirv archive").unwrap();
        fs::write(stored.wgsl(), b"wgsl archive").unwrap();
        fs::write(stored.receipt(), receipt(b"spirv archive")).unwrap();
        let mut module = ModuleBuilder::at("external", &directory, directory.join("out")).unwrap();
        module.shaders(&stored, ShaderFormats::Both).unwrap();
        assert!(module.shaders(&stored, ShaderFormats::Both).is_err());
        let source = fs::read_to_string(module.finish().unwrap()).unwrap();
        for part in [
            "spirv: Some(include_bytes!(\"external.portable-u32-f32.spv.tar.zst\"))",
            "wgsl: Some(include_bytes!(\"external.portable-u32-f32.wgsl.tar.zst\"))",
            "ShaderEntry { name: \"probe\", workgroup: 64, writable: &[false, true], records: &[ShaderRecord { \
             version: [1, 4], workgroup_bytes: 24576, capabilities: &[9, 4467], extensions: &[\"SPV_KHR_16bit_storage\"], bf16_mma: Some([16, 16, 16]), modes: &[[4462, \
             16]] }, ShaderRecord { version: [1, 4], workgroup_bytes: 25600, capabilities: &[], extensions: &[], bf16_mma: None, modes: &[] }], wgsl_workgroup_bytes: None }",
            "unsafe { Variant::new(BackendKey::WGPU).with_shaders(&SHADERS) }",
        ] {
            assert!(source.contains(part), "{part}\n{source}");
        }
        // The shader does not read view 1. Output and packet stay at 2 and 3.
        let mut sparse: serde_json::Value = serde_json::from_str(&receipt(b"spirv archive")).unwrap();
        let bindings = &mut sparse["entries"][0]["bindings"];
        bindings[1]["binding"] = 2.into();
        bindings[2]["binding"] = 3.into();
        let mut translated = sparse["entries"][0].clone();
        translated["entry"] = "translated".into();
        translated["wgsl_sha256"] = hash(b"wgsl").into();
        sparse["entries"].as_array_mut().unwrap().push(translated);
        fs::write(stored.receipt(), sparse.to_string()).unwrap();
        fs::remove_file(stored.wgsl()).unwrap();
        let mut plain = ModuleBuilder::at("external", &directory, directory.join("out")).unwrap();
        plain.shaders(&stored, ShaderFormats::Spirv).unwrap();
        let source = fs::read_to_string(plain.finish().unwrap()).unwrap();
        assert!(source.contains("wgsl: None"));
        assert!(source.contains("writable: &[false, false, true]"));
        assert!(source.contains("name: \"probe\""));
        assert!(!source.contains("wgsl_workgroup_bytes: Some"));
        // Same receipt, no SPIR-V file. A bad WGSL archive must fail even
        // though its translation table and the other archive's hash are intact.
        fs::remove_file(&stored.path).unwrap();
        let mut web = ModuleBuilder::at("external", &directory, directory.join("web")).unwrap();
        fs::write(stored.wgsl(), b"other archive").unwrap();
        let error = web.shaders(&stored, ShaderFormats::Wgsl).err().unwrap();
        assert!(error.contains("is not the archive the receipt records"), "{error}");
        fs::write(stored.wgsl(), b"wgsl archive").unwrap();
        web.shaders(&stored, ShaderFormats::Wgsl).unwrap();
        let source = fs::read_to_string(web.finish().unwrap()).unwrap();
        assert!(source.contains("spirv: None"));
        assert!(source.contains("wgsl: Some(include_bytes!(\"external.portable-u32-f32.wgsl.tar.zst\"))"));
        assert!(!source.contains("name: \"probe\""));
        assert!(source.contains("name: \"translated\", workgroup: 64, writable: &[false, false, true], records: &[], wgsl_workgroup_bytes: Some(25600)"));
        fs::write(&stored.path, b"spirv archive").unwrap();
        let mut stale = sparse.clone();
        stale["entries"][0]["records"][1]["requirements"]["workgroup_bytes"] = serde_json::Value::Null;
        fs::write(stored.receipt(), stale.to_string()).unwrap();
        let mut incomplete = ModuleBuilder::at("external", &directory, directory.join("out")).unwrap();
        assert!(incomplete.shaders(&stored, ShaderFormats::Spirv).is_err());
        sparse["entries"][0]["bindings"][2]["binding"] = 2.into();
        fs::write(stored.receipt(), sparse.to_string()).unwrap();
        let mut duplicate = ModuleBuilder::at("external", &directory, directory.join("out")).unwrap();
        assert!(duplicate.shaders(&stored, ShaderFormats::Spirv).is_err());
        fs::write(stored.receipt(), receipt(b"another archive")).unwrap();
        let error = ModuleBuilder::at("external", &directory, directory.join("out"))
            .unwrap()
            .shaders(&stored, ShaderFormats::Spirv)
            .err()
            .expect("a receipt for other bytes must not embed these");
        assert!(error.contains("is not the archive the receipt records"), "{error}");
        assert!(
            ModuleBuilder::at("other", &directory, directory.join("out"))
                .unwrap()
                .shaders(&stored, ShaderFormats::Spirv)
                .is_err()
        );
        fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn artifact_selection_normalizes_names_and_rejects_ambiguity() {
        let variables = vec![
            ("CARGO_CDYLIB_FILE_MY_KERNEL".into(), "same.ptx".into()),
            ("CARGO_CDYLIB_FILE_MY_KERNEL_my_kernel".into(), "same.ptx".into()),
            ("CARGO_CDYLIB_FILE_MY_KERNEL2".into(), "wrong.ptx".into()),
        ];
        assert_eq!(cargo_path("my-kernel", variables).unwrap(), PathBuf::from("same.ptx"));
        let shared_prefix = vec![
            ("CARGO_CDYLIB_DIR_MY_KERNEL".into(), "one".into()),
            ("CARGO_CDYLIB_FILE_MY_KERNEL_Renamed".into(), "one/custom.ptx".into()),
            ("CARGO_CDYLIB_FILE_MY_KERNEL_OTHER_other".into(), "two/other.ptx".into()),
        ];
        assert_eq!(
            cargo_path("my-kernel", shared_prefix).unwrap(),
            PathBuf::from("one/custom.ptx")
        );
        assert!(cargo_path("none", Vec::new()).is_err());
        assert!(
            cargo_path(
                "x",
                [
                    ("CARGO_CDYLIB_FILE_X".into(), "a".into()),
                    ("CARGO_CDYLIB_FILE_X_x".into(), "b".into())
                ]
            )
            .is_err()
        );
    }
}
