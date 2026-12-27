//! Host-facing family catalogue. Leaf kernels and compute stay independently usable.
include!("../families.rs");
macro_rules! family_exports {
    ($($variant:ident => $constant:ident($package:ident, $alias:ident, $name:literal)),+ $(,)?) => {
        $(pub use $package as $alias;)+
    };
}
kernel_families!(family_exports);
pub mod catalogue;
pub use catalogue::{
    BackendId,
    BackendKey,
    ModuleId,
};
pub use clumsy_compute::launch;
#[cfg(all(feature = "backend", not(target_arch = "wasm32")))]
pub use clumsy_compute_macros::register_backend;
#[cfg(not(target_arch = "wasm32"))]
pub use clumsy_compute_macros::register_module as module;
/// The profile and logical subgroup size of the embedded shader archives.
#[cfg(feature = "shaders")]
pub use clumsy_kernels_artifact::{
    SHADER_LOGICAL_SUBGROUP_SIZE,
    SHADER_PROFILE,
};
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub use linkme as __linkme;
#[cfg(feature = "autotune")]
pub mod autotune;
#[cfg(feature = "backend")]
pub mod backend;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod binary_tuning;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod gemm;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod module_runtime;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod packed_ggml;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub use module_runtime::{
    Ineligibility,
    IneligibilityReason,
    ModuleRuntime,
    Probe,
    ResolvedKernel,
};
pub mod profiling;
mod tuning_level;
pub use tuning_level::{
    ProfileProvenance,
    TuningLevel,
    TuningPolicy,
};
#[cfg(feature = "hip")]
pub mod hip;

/// One entry as the selected variant's artifacts declare it: the span through the last
/// parameter and block alignment (zero when no artifact states them). Tables are derived
/// by build scripts, never written by hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub name: &'static str,
    pub parameter_bytes: usize,
    pub parameter_align: usize,
    /// Each PTX parameter's byte offset and value layout in declaration order. Absent on HIP.
    pub cuda_params: &'static [(usize, core::alloc::Layout)],
}

/// Why a typed descriptor does not match the module's catalogue or selected image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolError {
    Missing {
        module: &'static str,
        name: &'static str,
    },
    Parameter {
        module: &'static str,
        name: &'static str,
        requested_bytes: usize,
        requested_align: usize,
        declared_bytes: usize,
        declared_align: usize,
    },
}
impl core::fmt::Display for SymbolError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Missing { module, name } => write!(f, "{module} has no entry {name}"),
            Self::Parameter {
                module,
                name,
                requested_bytes,
                requested_align,
                declared_bytes,
                declared_align,
            } => write!(
                f,
                "{module}::{name} takes {declared_bytes} bytes aligned {declared_align}, the descriptor has {requested_bytes} aligned {requested_align}"
            ),
        }
    }
}
impl core::error::Error for SymbolError {}

// Byte order of names, which is what `str::cmp`, `write_symbols` and binary search agree on.
const fn sorted(symbols: &[Symbol]) -> bool {
    let mut index = 1;
    while index < symbols.len() {
        if !precedes(symbols[index - 1].name.as_bytes(), symbols[index].name.as_bytes()) {
            return false;
        }
        index += 1;
    }
    true
}
const fn precedes(a: &[u8], b: &[u8]) -> bool {
    let mut index = 0;
    while index < a.len() && index < b.len() {
        if a[index] != b[index] {
            return a[index] < b[index];
        }
        index += 1;
    }
    a.len() < b.len()
}

/// Include the single initializer produced by `clumsy_kernels_artifact::ModuleBuilder`.
/// The macro owns its imports; downstream crates need no generated symbol/image plumbing.
#[macro_export]
macro_rules! include_module {
    ($name:literal) => {{
        #[allow(unused_imports)]
        use $crate::{
            BackendKey,
            Hsaco,
            Module,
            ShaderEntry,
            ShaderRecord,
            Shaders,
            Symbol,
            Variant,
        };
        include!(concat!(env!("OUT_DIR"), "/", $name, "_module.rs"))
    }};
}

/// One linked AMD code object for exactly one processor (`gfx1036`, for
/// example); the HIP loader selects by the name the device reports.
pub struct Hsaco {
    pub gfx: &'static str,
    pub image: &'static [u8],
}
/// One assembled CUDA image for exactly one numeric SM version (89, for
/// example); the CUDA loader selects by the probed version.
pub struct CubinImage {
    pub sm: u32,
    pub image: &'static [u8],
}

/// One kernel export in a module's shader archives. Its shader's compute entry
/// is `main`, with a one-dimensional workgroup of `workgroup` invocations.
/// Storage bindings `0..writable.len()` are the packet's views in field order,
/// read-only unless flagged, and the next binding is the read-only packet.
/// Every record of the entry has that workgroup and those bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderEntry {
    pub name: &'static str,
    pub workgroup: u32,
    pub writable: &'static [bool],
    /// SPIR-V modules, most native first. Empty without a SPIR-V archive.
    /// They compute the same function; a provider runs the first whose
    /// requirements its device grants.
    pub records: &'static [ShaderRecord],
    /// Required workgroup storage of the translation, if embedded. Zero
    /// means no scratch is needed, not that the translation is missing.
    pub wgsl_workgroup_bytes: Option<u32>,
}
/// What one SPIR-V module of an entry declares. The shader builder publishes
/// whatever validates, so a provider compares these with what its device
/// grants before handing the module to a driver, which does not check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderRecord {
    /// SPIR-V version, major then minor.
    pub version: [u8; 2],
    /// Required workgroup storage, with each variable rounded up to 16 bytes.
    pub workgroup_bytes: u32,
    /// `OpCapability` enumerants other than `Shader`, ascending.
    pub capabilities: &'static [u32],
    /// `OpExtension` names, ascending.
    pub extensions: &'static [&'static str],
    /// M, N and K of a non-saturating subgroup BF16 × BF16 + F32 → F32
    /// cooperative matrix operation, if this record uses one.
    pub bf16_mma: Option<[u32; 3]>,
    /// `OpExecutionMode` declarations other than the workgroup size,
    /// ascending: the mode, then its first operand, or zero when it has none.
    pub modes: &'static [[u32; 2]],
}
/// A module's shaders: one or both zstd-compressed tar archives. `spirv` has one member
/// per record of an entry, `<name>.spv` for the first and
/// `<name>.<index>.spv` for those after it, and `wgsl` has `<name>.wgsl` for
/// the entries that translate. They stay compressed in the binary; a provider
/// extracts them when it loads the module.
#[derive(Clone, Copy, Debug)]
pub struct Shaders {
    pub spirv: Option<&'static [u8]>,
    /// Translations for the entries with [`ShaderEntry::wgsl_workgroup_bytes`].
    pub wgsl: Option<&'static [u8]>,
    /// Sorted by name in byte order.
    pub entries: &'static [ShaderEntry],
}
impl Shaders {
    /// Format names and compressed bytes for identifying the embedded archives,
    /// independent of which one an adapter will use.
    pub fn archives(&self) -> impl Iterator<Item = (&'static str, &'static [u8])> {
        self.spirv
            .into_iter()
            .map(|bytes| ("spirv", bytes))
            .chain(self.wgsl.map(|bytes| ("wgsl", bytes)))
    }
}

/// A logical catalogue reference or an explicitly supplied set of backend variants.
/// Direct descriptors retain their own implementations even when their name is
/// registered. Use [`catalogue::with_variant`] to resolve either kind of descriptor.
pub struct Module {
    name: &'static str,
    source: ModuleSource,
}

enum ModuleSource {
    Catalogue,
    Direct(std::vec::Vec<Variant>),
}

impl Module {
    /// Start a direct descriptor. Its variants load independently of same-named
    /// catalogue entries. An empty descriptor can be served by a supplied image.
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            source: ModuleSource::Direct(std::vec::Vec::new()),
        }
    }

    /// Refer to the resolved logical module in the current thread's catalogue.
    /// The name must be registered when the descriptor is resolved on each
    /// thread. This const constructor does not validate it; resolving an
    /// unknown name with [`catalogue::with_variant`] panics.
    pub const fn registered(name: &'static str) -> Self {
        Self {
            name,
            source: ModuleSource::Catalogue,
        }
    }

    /// Add one complete backend implementation to a direct descriptor.
    /// Duplicate backend keys are rejected rather than silently discarding code
    /// or metadata. Catalogue replacement is expressed by a registration role.
    pub fn with_variant(mut self, variant: Variant) -> Self {
        let ModuleSource::Direct(variants) = &mut self.source else {
            panic!("a catalogue reference cannot carry direct variants");
        };
        assert!(
            variants.iter().all(|entry| entry.backend() != variant.backend()),
            "duplicate direct backend variant for {}:{}",
            self.name,
            variant.backend()
        );
        variants.push(variant);
        self
    }

    // Host packaging assembles these cubins from the already-packaged PTX.
    // Extend that direct CUDA variant without creating a second backend entry.
    #[cfg(feature = "cuda")]
    fn with_builtin_cubins(mut self, cubins: &'static [CubinImage]) -> Self {
        if cubins.is_empty() {
            return self;
        }
        let ModuleSource::Direct(variants) = &mut self.source else {
            panic!("built-in images need a direct module");
        };
        let variant = variants
            .iter_mut()
            .find(|v| v.backend() == BackendKey::CUDA)
            .expect("assembled built-in cubins require packaged CUDA PTX");
        assert!(
            variant.ptx.is_some(),
            "assembled built-in cubins require packaged CUDA PTX"
        );
        variant.cubins = cubins;
        self
    }

    pub fn name(&self) -> &'static str {
        self.name
    }
}

/// One backend's complete host-side implementation of a logical module.
/// Native images, entry metadata and owned typed payloads are replaced together.
/// Loaded device resources belong to the execution owner, not this descriptor.
pub struct Variant {
    backend: BackendKey,
    ptx: Option<&'static str>,
    cubins: &'static [CubinImage],
    hsaco: &'static [Hsaco],
    archive: Option<&'static [u8]>,
    shaders: Option<&'static Shaders>,
    symbols: &'static [Symbol],
    artifacts: std::collections::BTreeMap<core::any::TypeId, std::boxed::Box<dyn core::any::Any + Send + Sync>>,
}
impl Variant {
    pub const fn new(backend: BackendKey) -> Self {
        Self {
            backend,
            ptx: None,
            cubins: &[],
            hsaco: &[],
            archive: None,
            shaders: None,
            symbols: &[],
            artifacts: std::collections::BTreeMap::new(),
        }
    }
    pub const fn backend(&self) -> BackendKey {
        self.backend
    }
    /// Attach an owned payload, replacing any previous payload of exactly `T`.
    pub fn with_artifact<T: Send + Sync + 'static>(mut self, artifact: T) -> Self {
        self.artifacts
            .insert(core::any::TypeId::of::<T>(), std::boxed::Box::new(artifact));
        self
    }
    pub fn get_artifact<T: Send + Sync + 'static>(&self) -> Option<&T> {
        crate::profiling::artifact_looked_up();
        self.artifacts.get(&core::any::TypeId::of::<T>())?.downcast_ref()
    }
    /// One complete PTX module ending in the driver's NUL. CUDA loads it through
    /// the cubin cache with driver fallback, and it identifies the module.
    pub const fn with_ptx(mut self, ptx: &'static str) -> Self {
        assert!(matches!(ptx.as_bytes().last(), Some(0)), "external PTX must end in NUL");
        self.ptx = Some(ptx);
        self
    }
    /// Assembled CUDA images selected by exact SM version before PTX assembly.
    /// A matching image can load without PTX. Any attached PTX must describe
    /// the same module and supplies assembly or driver-JIT fallback.
    pub const fn with_cubins(mut self, cubins: &'static [CubinImage]) -> Self {
        self.cubins = cubins;
        self
    }
    /// Linked AMD code objects, one per processor: selection is by processor
    /// name alone, so xnack/sramecc feature variants of one processor cannot
    /// coexist, and HIP has no fallback for a processor without an image.
    pub const fn with_hsaco(mut self, hsaco: &'static [Hsaco]) -> Self {
        self.hsaco = hsaco;
        self
    }
    /// A native tar.zst publication. The loader retains the selected image and
    /// discards decoded preceding members. Exact raw cubins or HSACOs take
    /// precedence, allowing an override beside the other archived targets.
    pub const fn with_archive(mut self, archive: &'static [u8]) -> Self {
        self.archive = Some(archive);
        self
    }
    pub fn archive(&self) -> Option<&'static [u8]> {
        self.archive
    }
    /// Attach the shader archives a build script embedded
    /// (`clumsy_kernels_artifact::ModuleBuilder::shaders`). Missing archives,
    /// inconsistent entry metadata or unsorted names fail compilation in a
    /// static and panic in a runtime call.
    ///
    /// # Safety
    /// Every `spirv` member is `spirv` output for the export it is named
    /// after: a module valid for a Vulkan device that enables what it
    /// declares, whose `main` has the entry's workgroup width, decodes its
    /// packet as `clumsy_compute::shader_arg` documents and writes only the
    /// views flagged writable. The archive holds a member for each record of
    /// each entry. Each record must match its module's `version`, `capabilities`,
    /// `extensions`, `modes` and optional `bf16_mma` shape. Its `workgroup_bytes`
    /// must count all workgroup variables, rounding each up to 16 bytes before
    /// adding them. The provider trusts these requirements when selecting a
    /// record and passes the SPIR-V to the driver without validating it. A WGSL archive,
    /// when attached, holds a member exactly for the entries with
    /// `wgsl_workgroup_bytes`. Each is the translation of the last record,
    /// with its workgroup storage, width and bindings, whether or not the
    /// SPIR-V is attached.
    pub const unsafe fn with_shaders(mut self, shaders: &'static Shaders) -> Self {
        assert!(
            shaders.spirv.is_some() || shaders.wgsl.is_some(),
            "missing shader archives"
        );
        let mut index = 0;
        while index < shaders.entries.len() {
            let entry = &shaders.entries[index];
            assert!(
                entry.records.is_empty() == shaders.spirv.is_none(),
                "SPIR-V records must match the archive selection"
            );
            if let Some(bytes) = entry.wgsl_workgroup_bytes {
                assert!(shaders.wgsl.is_some(), "translation without a WGSL archive");
                if let Some(last) = entry.records.last() {
                    assert!(bytes == last.workgroup_bytes, "WGSL translates the last record");
                }
            } else {
                assert!(shaders.spirv.is_some(), "entry has no embedded shader");
            }
            assert!(
                index == 0
                    || precedes(
                        shaders.entries[index - 1].name.as_bytes(),
                        shaders.entries[index].name.as_bytes()
                    ),
                "shader entries must be sorted by name"
            );
            index += 1;
        }
        self.shaders = Some(shaders);
        self
    }
    /// Attach the table a build script derived from this variant's artifacts
    /// (`clumsy_kernels_artifact::write_symbols`), sorted by name in byte order as
    /// that helper emits it; an unsorted table fails compilation in a static and
    /// panics in a runtime call. Loaders check embedded entries against a
    /// nonempty table before resolving them; embedded HIP images require one.
    /// CUDA also queries the loaded function's parameters where the driver
    /// exports that query, while HIP checks the selected code object's metadata.
    /// Supplied images on both backends bypass this table and use those
    /// image-specific checks; a CUDA driver without the query leaves a supplied
    /// image unchecked.
    pub const fn with_symbols(mut self, symbols: &'static [Symbol]) -> Self {
        assert!(sorted(symbols), "symbols must be sorted by name");
        self.symbols = symbols;
        self
    }
    /// Build-validated PTX text, including its final NUL for the CUDA driver.
    pub fn ptx(&self) -> Option<&'static str> {
        self.ptx
    }
    pub fn cubins(&self) -> &'static [CubinImage] {
        self.cubins
    }
    pub fn hsaco(&self) -> &'static [Hsaco] {
        self.hsaco
    }
    pub fn shaders(&self) -> Option<&'static Shaders> {
        self.shaders
    }
    pub fn symbols(&self) -> &'static [Symbol] {
        self.symbols
    }
    pub fn symbol(&self, name: &str) -> Option<&'static Symbol> {
        self.symbols
            .binary_search_by(|symbol| symbol.name.cmp(name))
            .ok()
            .map(|index| &self.symbols[index])
    }
    fn declared_symbol(
        &self,
        module: &'static str,
        name: &'static str,
    ) -> Result<Option<&'static Symbol>, SymbolError> {
        if self.symbols.is_empty() {
            return Ok(None);
        }
        let symbol = self.symbol(name).ok_or(SymbolError::Missing { module, name })?;
        Ok(Some(symbol))
    }
    /// Compare the parameter span (excluding any host record's trailing padding)
    /// and block alignment to the catalogue. An artifact may align the block more
    /// strictly than the descriptor; this does not change compiled field offsets.
    pub fn check(
        &self,
        module: &'static str,
        name: &'static str,
        bytes: usize,
        align: usize,
    ) -> Result<(), SymbolError> {
        if let Some(symbol) = self.declared_symbol(module, name)?
            && symbol.parameter_bytes != 0
            && (symbol.parameter_bytes != bytes || symbol.parameter_align < align)
        {
            return Err(SymbolError::Parameter {
                module,
                name,
                requested_bytes: bytes,
                requested_align: align,
                declared_bytes: symbol.parameter_bytes,
                declared_align: symbol.parameter_align,
            });
        }
        Ok(())
    }
}
cfg_if::cfg_if! {
    if #[cfg(any(feature = "cuda", feature = "hip"))] {
        use std::{borrow::Cow, vec::Vec};
        use anyhow::Context as _;
        pub use clumsy_kernels_artifact::Target;

        /// No image was supplied or embedded for this module and device.
        /// An invalid image or a driver failure is not an optional-image miss.
        #[derive(Debug)]
        pub struct MissingImage(pub &'static str, pub Target);
        impl core::fmt::Display for MissingImage {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(
                    f,
                    "module {} has no image for {}: none was embedded at build time (CLUMSY_KERNEL_BUNDLE) or supplied at run time (CLUMSY_KERNEL_IMAGES)",
                    self.0, self.1
                )
            }
        }
        impl core::error::Error for MissingImage {}

        /// Native code or a compressed module archive supplied at run time,
        /// used ahead of embedded images. Raw code matches an exact target;
        /// an archive selects its native image or supported PTX at load time.
        /// The bytes are trusted executable code for that
        /// target: loaders validate headers, AMD metadata and the CUDA parameter
        /// query, but cannot certify arbitrary code.
        /// Static names/images need no heap copy. Files and generated buffers own
        /// their data; `'static` constrains borrowed references, not owned values.
        /// <https://doc.rust-lang.org/std/borrow/enum.Cow.html>
        pub enum Image {
            Raw { module: Cow<'static, str>, target: Target, bytes: Cow<'static, [u8]> },
            Archive { module: Cow<'static, str>, backend: clumsy_kernels_artifact::Backend, bytes: Cow<'static, [u8]> },
        }
        impl Image {
            pub fn module(&self) -> &Cow<'static, str> {
                match self { Self::Raw {module, ..} | Self::Archive {module, ..} => module }
            }
            /// Stored bytes: raw code for one target, or the still-compressed archive.
            pub fn bytes(&self) -> &Cow<'static, [u8]> {
                match self { Self::Raw {bytes, ..} | Self::Archive {bytes, ..} => bytes }
            }
            pub fn target(&self) -> Option<&Target> {
                match self { Self::Raw {target, ..} => Some(target), Self::Archive {..} => None }
            }
            fn backend(&self) -> clumsy_kernels_artifact::Backend {
                match self {
                    Self::Raw {target: Target::Sm(_), ..} => clumsy_kernels_artifact::Backend::Cuda,
                    Self::Raw {target: Target::Gfx(_), ..} => clumsy_kernels_artifact::Backend::Hip,
                    Self::Archive {backend, ..} => *backend,
                }
            }
            // Selection is exact and unambiguous; unrelated modules and targets
            // remain pending. Loading owns removal only after native success.
            pub(crate) fn select(images: &[Self], module: &str, target: &Target) -> anyhow::Result<Option<usize>> {
                let backend = match target { Target::Sm(_) => clumsy_kernels_artifact::Backend::Cuda, Target::Gfx(_) => clumsy_kernels_artifact::Backend::Hip };
                let mut matching = images.iter().enumerate().filter(|(_, image)| image.module().as_ref() == module
                    && image.backend() == backend && image.target().is_none_or(|exact| exact == target));
                let selected = matching.next().map(|(index, _)| index);
                anyhow::ensure!(matching.next().is_none(), "duplicate supplied images for module {module} ({target})");
                Ok(selected)
            }
            /// Read the image store in module/target order, keeping native
            /// archives compressed until the module loads. A module/backend
            /// cannot mix loose images and an archive in the same directory.
            /// Numeric SM aliases
            /// are duplicates; suffixed CUDA targets cannot be represented by
            /// the runtime and produce an explicit error, never a numeric fallback.
            pub fn from_directory(directory: &std::path::Path) -> anyhow::Result<Vec<Self>> {
                let mut targets = std::collections::BTreeSet::new();
                let store = clumsy_kernels_artifact::ImageStore::new(directory);
                let mut images = store.images().map_err(anyhow::Error::msg)?.into_iter().map(|image| {
                    let target = image.runtime_target().map_err(anyhow::Error::msg)?;
                    anyhow::ensure!(targets.insert((image.module.clone(), target.clone())), "two images for module {} and {target} in {}", image.module, directory.display());
                    let bytes = std::fs::read(&image.path).with_context(|| std::format!("read image {}", image.path.display()))?;
                    Ok(Self::Raw { module: image.module.into(), target, bytes: bytes.into() })
                }).collect::<anyhow::Result<std::vec::Vec<_>>>()?;
                for archive in store.archives().map_err(anyhow::Error::msg)? {
                    anyhow::ensure!(!images.iter().any(|image| image.module().as_ref() == archive.module.as_ref() && image.backend() == archive.backend),
                        "mixed loose and archived images for module {} ({}) in {}", archive.module, archive.backend.constant(), directory.display());
                    let bytes = std::fs::read(&archive.path).with_context(|| std::format!("read archive {}", archive.path.display()))?;
                    images.push(Self::Archive {module: archive.module.into_string().into(), backend: archive.backend, bytes: bytes.into()});
                }
                images.sort_by(|a, b| (a.module(), a.backend(), a.target()).cmp(&(b.module(), b.backend(), b.target())));
                Ok(images)
            }
        }
        #[cfg(test)]
        mod image_tests {
            use super::{Cow, Image, Target};
            #[test]
            fn selection_requires_exact_module_target_and_rejects_matching_duplicates() {
                fn image(module: &'static str, target: Target, bytes: &'static [u8]) -> Image {
                    Image::Raw {module: Cow::Borrowed(module), target, bytes: Cow::Borrowed(bytes)}
                }
                let images = [
                    image("binary", Target::Sm(86), b"older"),
                    image("data", Target::Sm(89), b"other module"),
                    image("binary", Target::Sm(90), b"newer"),
                    image("binary", Target::Sm(89), b"exact"),
                    image("binary", Target::Gfx("gfx1201".into()), b"hip"),
                ];
                assert_eq!(Image::select(&images, "binary", &Target::Sm(89)).unwrap(), Some(3));
                assert_eq!(Image::select(&images, "data", &Target::Sm(89)).unwrap(), Some(1));
                assert_eq!(Image::select(&images, "binary", &Target::Sm(87)).unwrap(), None);
                assert_eq!(Image::select(&images, "binary", &Target::Gfx("gfx1201".into())).unwrap(), Some(4));
                let duplicates = [image("binary", Target::Sm(89), b"first"), image("binary", Target::Sm(89), b"second")];
                assert!(Image::select(&duplicates, "binary", &Target::Sm(89)).is_err());
                assert_eq!(Image::select(&duplicates, "binary", &Target::Sm(90)).unwrap(), None);
            }
            #[test]
            fn static_and_owned_images_preserve_their_storage() {
                // Container-only bytes, not a claimed executable image.
                const BYTES:&[u8]=b"image storage fixture";
                const STATIC:Image=Image::Raw {module:Cow::Borrowed("custom"),
                    target:Target::Gfx(Cow::Borrowed("gfx1201")),bytes:Cow::Borrowed(BYTES)};
                let borrowed=STATIC;
                assert!(matches!(borrowed.module(),Cow::Borrowed("custom")));
                assert!(matches!(borrowed.bytes(),Cow::Borrowed(_)));
                assert_eq!(borrowed.bytes().as_ptr(),BYTES.as_ptr());
                assert_eq!(borrowed.target().unwrap(),&Target::Gfx(std::string::String::from("gfx1201").into()));
                let name=std::string::String::from("custom");let bytes=BYTES.to_vec();
                let (name_ptr,bytes_ptr)=(name.as_ptr(),bytes.as_ptr());
                let owned=Image::Raw {module:name.into(),target:Target::Sm(89),bytes:bytes.into()};
                assert!(matches!(owned.module(),Cow::Owned(_)) && matches!(owned.bytes(),Cow::Owned(_)));
                assert_eq!(owned.module().as_ptr(),name_ptr);assert_eq!(owned.bytes().as_ptr(),bytes_ptr);
            }
            #[test]
            fn directories_yield_sorted_images_and_reject_duplicate_targets() {
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
                let directory = std::env::temp_dir().join(std::format!("clumsy-images-{}-{stamp}", std::process::id()));
                std::fs::create_dir_all(directory.join("arity.sm_90.cubin")).unwrap();
                for (name, bytes) in [("zeta.sm_90.cubin", "z"), ("arity.gfx1036.hsaco", "h"), ("arity.sm_89.cubin", "c"), ("README", "-")] {
                    std::fs::write(directory.join(name), bytes).unwrap();
                }
                let images = Image::from_directory(&directory).unwrap();
                assert!(images.iter().all(|image|matches!(image.module(),Cow::Owned(_)) && matches!(image.bytes(),Cow::Owned(_))));
                let listed: std::vec::Vec<_> = images.iter().map(|image| (image.module().as_ref(), image.target().unwrap().clone(), image.bytes().as_ref())).collect();
                assert_eq!(listed, [("arity", Target::Sm(89), &b"c"[..]), ("arity", Target::Gfx("gfx1036".into()), b"h"), ("zeta", Target::Sm(90), b"z")]);
                std::fs::write(directory.join("arity.sm_089.cubin"), "dup").unwrap();
                let error = Image::from_directory(&directory).err().expect("duplicate target");
                assert!(std::format!("{error}").starts_with("two images for module arity and sm_89"), "{error}");
                std::fs::remove_file(directory.join("arity.sm_089.cubin")).unwrap();
                std::fs::write(directory.join("arity.sm_90a.cubin"), "suffix").unwrap();
                let error = Image::from_directory(&directory).err().expect("unsupported runtime target");
                assert!(std::format!("{error}").contains("unsupported runtime target sm_90a"), "{error}");
                std::fs::remove_dir_all(directory).unwrap();
            }
            #[cfg(feature = "cuda")]
            #[test]
            fn assembled_cubins_extend_one_cuda_variant() {
                use crate::{Module, ModuleSource, Variant, BackendKey, CubinImage};
                static CUBINS: &[CubinImage] = &[CubinImage { sm: 89, image: b"packaging fixture" }];
                let empty = Module::new("empty").with_builtin_cubins(&[]);
                assert!(matches!(empty.source, ModuleSource::Direct(ref variants) if variants.is_empty()));
                let module = Module::new("one").with_variant(Variant::new(BackendKey::CUDA).with_ptx("ptx fixture\0"))
                    .with_builtin_cubins(CUBINS);
                let ModuleSource::Direct(variants) = module.source else { panic!("direct"); };
                assert_eq!(variants.len(), 1);
                assert_eq!(variants[0].cubins().len(), 1);
                assert_eq!(variants[0].ptx(), Some("ptx fixture\0"));
            }
        }

        mod native;
        pub use native::{Entry, Modules, NativeLoader};
        mod image_fact;
        pub use image_fact::{ImageFact, ImageReader};
        #[cfg(feature = "hip")]
        mod family_facts;

        #[cfg(feature = "cuda")]
        pub mod cuda;
    }
}

macro_rules! modules {
    ($($variant:ident => $constant:ident($package:ident, $alias:ident, $name:literal)),+ $(,)?) => {
        mod builtin {
            use super::*;
            $(
                pub(super) const fn $alias() -> Module {
                    Module::registered($name)
                }
            )+
            pub(crate) mod registration {
                use super::*;
                $(
                    fn $alias() -> catalogue::Registration {
                        #[cfg(any(feature = "cuda", feature = "hip", feature = "shaders"))]
                        let module = crate::include_module!($name);
                        #[cfg(not(any(feature = "cuda", feature = "hip", feature = "shaders")))]
                        let module = Module::new($name);
                        #[cfg(feature = "cuda")]
                        let module = module.with_builtin_cubins(include!(concat!(env!("OUT_DIR"), "/", $name, "_cubins.rs")));
                        catalogue::Registration::new(catalogue::RegistrationRole::Default, module)
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    #[linkme::distributed_slice(catalogue::MODULES)]
                    static $constant: fn() -> catalogue::Registration = $alias;
                )+
                // WebAssembly has no linkme distributed slices. Keep the same
                // factories and role validation, in family declaration order.
                #[cfg(target_arch = "wasm32")]
                pub static MODULES: &[fn() -> catalogue::Registration] = &[$($alias),+];
            }
        }
        $(pub static $constant: Module = builtin::$alias();)+
        /// Builtin logical descriptors, including families with no selected artifact.
        pub const MODULES: &[&Module] = &[$(&$constant),+];
    };
}
kernel_families!(modules);
