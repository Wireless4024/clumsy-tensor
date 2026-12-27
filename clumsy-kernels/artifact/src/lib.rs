//! Kernel-family artifact parsing: locate and embed device images, derive entry
//! symbol tables from what they declare and validate images supplied at run time.
//! Embedding never invokes Cargo. The optional author-side CLI builds explicit
//! source packages; neither path opens a GPU or a driver.
use std::{
    alloc::Layout,
    borrow::Cow,
    collections::BTreeMap,
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

#[cfg(feature = "cli")]
pub mod amdgpu;
#[cfg(feature = "archive")]
pub mod archive;
#[cfg(feature = "cli")]
pub mod cli;
#[cfg(feature = "cli")]
pub mod cuda;
#[cfg(feature = "cli")]
pub mod cuda_config;
mod embed;
#[cfg(feature = "cli")]
pub mod hsa;
#[cfg(feature = "cli")]
mod image_build;
mod launch_bounds;
mod manifest;
#[cfg(feature = "cli")]
pub mod metadata;
#[cfg(feature = "cli")]
pub mod native;
#[cfg(feature = "cli")]
pub mod nvptx_linker;
mod ptx;
mod ptx_words;
#[cfg(feature = "cli")]
pub mod rustflags;
mod selection;
#[cfg(feature = "spirv")]
pub mod shader_build;
#[cfg(feature = "spirv")]
pub mod spirv;
mod store;
#[cfg(feature = "cli")]
pub mod toolchain;
pub use embed::ModuleBuilder;
#[cfg(feature = "shaders")]
pub use embed::ShaderFormats;
#[cfg(feature = "elf")]
pub use manifest::image_manifest;
pub use manifest::{
    Capabilities,
    DenseMma,
    I8Mmq,
    ImageBackend,
    ImageManifest,
    MmaImplementation,
};
pub use ptx::{
    PtxHeader,
    PtxModule,
};
pub use selection::{
    check_package_selection,
    emit_package_features,
};
pub use store::{
    ImageStore,
    SHADER_LOGICAL_SUBGROUP_SIZE,
    SHADER_PROFILE,
    StoredImage,
    StoredShaders,
    validate_module_name,
};

/// One kernel entry as its artifact declares it. Zero parameter facts mean the
/// artifact does not state them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub parameter_bytes: usize,
    pub parameter_align: usize,
    /// Each PTX parameter's byte offset and value layout in declaration order. Absent on HIP.
    pub cuda_params: Vec<(usize, Layout)>,
}

/// Artifact origin of an entry list and its backend-specific symbol table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "archive", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "archive", serde(rename_all = "lowercase"))]
pub enum Backend {
    Cuda,
    Hip,
}
impl Backend {
    pub const fn constant(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Hip => "HIP",
        }
    }
}

/// The exact device an image was built for. Static processor names can be
/// borrowed; parsed file names own their processor string.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Target {
    Sm(u32),
    Gfx(Cow<'static, str>),
}
impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sm(sm) => write!(f, "sm_{sm}"),
            Self::Gfx(gfx) => f.write_str(gfx),
        }
    }
}

/// Resolve a Cargo cdylib artifact without building or probing the GPU.
pub fn cargo_ptx_path(package: &str) -> Result<PathBuf, String> {
    embed::cargo_path(
        package,
        env::vars_os().filter_map(|(key, path)| Some((key.into_string().ok()?, PathBuf::from(path)))),
    )
}

fn parse_entries(text: &str) -> Result<Vec<Entry>, String> {
    let mut entries = Vec::new();
    let mut tokens = ptx_words::words(text).peekable();
    let mut depth = 0usize;
    while let Some(token) = tokens.next() {
        match token {
            "{" => depth += 1,
            "}" => depth = depth.saturating_sub(1),
            ".entry" if depth == 0 => {
                let name = tokens.next().ok_or("entry without a name")?;
                if !ptx::identifier(name) {
                    return Err(format!("invalid entry name {name:?}"));
                }
                if tokens.next() != Some("(") {
                    return Err(format!("{name}: entry without a parameter list"));
                }
                if tokens.peek() == Some(&")") {
                    return Err(format!("{name}: expected at least one by-value parameter"));
                }
                let mut block = Layout::new::<()>();
                let mut cuda_params = Vec::new();
                loop {
                    let mut parameter = String::new();
                    let end = loop {
                        let next = tokens
                            .next()
                            .ok_or_else(|| format!("{name}: unterminated parameter list"))?;
                        if matches!(next, "," | ")") {
                            break next;
                        }
                        if !parameter.is_empty() {
                            parameter.push(' ');
                        }
                        parameter.push_str(next);
                    };
                    let layout = parse_parameter(&parameter)
                        .filter(|l| l.size() != 0)
                        .ok_or_else(|| format!("{name}: unsupported parameter {parameter:?}"))?;
                    let (extended, offset) = block
                        .extend(layout)
                        .map_err(|_| format!("{name}: parameter block overflow"))?;
                    block = extended;
                    cuda_params.push((offset, layout));
                    if end == ")" {
                        break;
                    }
                }
                entries.push(Entry {
                    name: name.to_owned(),
                    parameter_bytes: block.size(),
                    parameter_align: block.align(),
                    cuda_params,
                });
            }
            _ => {}
        }
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    if let Some(pair) = entries.windows(2).find(|pair| pair[0].name == pair[1].name) {
        return Err(format!("duplicate entry {}", pair[0].name));
    }
    Ok(entries)
}

// `.param .align 8 .b8 x[112]` or `.param .u64 .ptr .global .align 16 x`; the
// latter's alignment and address space describe the pointee, not the parameter.
fn parse_parameter(parameter: &str) -> Option<Layout> {
    let (parameter, count) = match parameter.split_once('[') {
        Some((declaration, bound)) => (declaration, Some(ptx_uint(bound.strip_suffix(']')?.trim())?)),
        None => (parameter, None),
    };
    let mut words = parameter.split_whitespace().peekable();
    if words.next()? != ".param" {
        return None;
    }
    let align = if words.next_if_eq(&".align").is_some() {
        Some(ptx_uint(words.next()?)?)
    } else {
        None
    };
    let kind = words.next()?;
    if words.next_if_eq(&".ptr").is_some() {
        words.next_if(|w| matches!(*w, ".global" | ".shared" | ".const" | ".local"));
        if words.next_if_eq(&".align").is_some() {
            ptx_uint(words.next()?)?;
        }
    }
    let operand = words.next()?;
    if words.next().is_some()
        || operand.starts_with('.')
        || !operand
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_$%.".contains(&b))
    {
        return None;
    }
    if let Some(count) = count {
        if kind != ".b8" {
            return None;
        }
        return Layout::from_size_align(count, align.unwrap_or(1)).ok();
    }
    let bits = kind
        .strip_prefix('.')?
        .strip_prefix(['b', 'u', 's', 'f'])?
        .parse::<usize>()
        .ok()?;
    if bits == 0 || !bits.is_multiple_of(8) {
        return None;
    }
    Layout::from_size_align(bits / 8, align.unwrap_or(bits / 8)).ok()
}

// PTX uses C-style integer literals for array bounds and alignment.
fn ptx_uint(literal: &str) -> Option<usize> {
    let text = literal.strip_suffix('U').unwrap_or(literal);
    let (digits, radix) = match text.as_bytes() {
        [b'0', b'x' | b'X', ..] => (&text[2..], 16),
        [b'0', b'b' | b'B', ..] => (&text[2..], 2),
        [b'0', _, ..] => (&text[1..], 8),
        _ => (text, 10),
    };
    // `from_str_radix` also accepts a leading `+`; after a radix prefix that
    // would treat an expression such as `0+10` as a single octal literal.
    if !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    usize::from_str_radix(digits, radix).ok()
}

/// Write `<name>_cuda_symbols.rs` and `<name>_hip_symbols.rs` under `out`, each an
/// expression of type `&'static [Symbol]` sorted by name, for `include!` where
/// `Symbol` from clumsy_kernels is in scope. Entries from several
/// images of the same backend must agree on their stated parameter span; their
/// strictest alignment is kept. Different backends have independent entry sets
/// and ABI metadata. A backend without images gets an empty table.
pub fn write_symbols(name: &str, sources: &[(Backend, &[Entry])], out: &Path) -> Result<(), String> {
    for backend in [Backend::Cuda, Backend::Hip] {
        let mut merged: BTreeMap<&str, Entry> = BTreeMap::new();
        for (origin, entries) in sources {
            if *origin != backend {
                continue;
            }
            for entry in *entries {
                let Some(first) = merged.get_mut(entry.name.as_str()) else {
                    merged.insert(&entry.name, entry.clone());
                    continue;
                };
                if backend == Backend::Cuda && first.cuda_params != entry.cuda_params {
                    return Err(format!(
                        "{}: incompatible CUDA parameter lists across artifacts",
                        entry.name
                    ));
                }
                let stated = first.parameter_bytes != 0 && entry.parameter_bytes != 0;
                if stated && first.parameter_bytes != entry.parameter_bytes {
                    return Err(format!(
                        "{}: {backend:?} artifacts declare incompatible parameter spans ({} and {} bytes)",
                        entry.name, first.parameter_bytes, entry.parameter_bytes
                    ));
                }
                if first.parameter_bytes == 0 {
                    first.parameter_bytes = entry.parameter_bytes;
                }
                first.parameter_align = first.parameter_align.max(entry.parameter_align);
            }
        }
        let mut source = String::from("{\n");
        if merged.values().any(|entry| !entry.cuda_params.is_empty()) {
            source.push_str("const fn layout(bytes: usize, align: usize) -> core::alloc::Layout {\n    match core::alloc::Layout::from_size_align(bytes, align) { Ok(l) => l, Err(_) => panic!(\"invalid PTX layout\") }\n}\n");
        }
        source.push_str("&[\n");
        for (symbol, entry) in &merged {
            let params = entry
                .cuda_params
                .iter()
                .map(|(offset, l)| format!("({offset}, layout({}, {}))", l.size(), l.align()))
                .collect::<Vec<_>>()
                .join(", ");
            source.push_str(&format!(
                "    Symbol {{ name: {symbol:?}, parameter_bytes: {}, parameter_align: {}, cuda_params: &[{params}] }},\n",
                entry.parameter_bytes, entry.parameter_align
            ));
        }
        source.push_str("]\n}\n");
        let file = format!("{name}_{}_symbols.rs", backend.constant().to_ascii_lowercase());
        fs::write(out.join(file), source).map_err(|error| format!("write {name} {backend:?} symbols: {error}"))?;
    }
    Ok(())
}

/// AMD code objects: validate the linked HSA ELF and read its kernel metadata note.
/// <https://llvm.org/docs/AMDGPUUsage.html#code-object-metadata>
#[cfg(feature = "hsaco")]
pub mod hsaco {
    use super::Entry;
    use object::{
        Object,
        ObjectSection,
        ObjectSymbol,
        read::elf::SectionHeader,
    };
    use serde::Deserialize;
    use std::{
        collections::BTreeSet,
        io::Cursor,
        path::Path,
    };

    #[derive(Deserialize)]
    struct Metadata {
        #[serde(rename = "amdhsa.version")]
        version: [u32; 2],
        #[serde(rename = "amdhsa.target")]
        target: String,
        #[serde(rename = "amdhsa.kernels")]
        kernels: Vec<Kernel>,
    }
    #[derive(Deserialize)]
    struct Kernel {
        #[serde(rename = ".name")]
        name: String,
        #[serde(rename = ".symbol")]
        symbol: String,
        #[serde(rename = ".args")]
        args: Vec<Arg>,
        #[serde(rename = ".kernarg_segment_size")]
        bytes: usize,
        #[serde(rename = ".kernarg_segment_align")]
        align: usize,
        #[serde(rename = ".wavefront_size")]
        wavefront_size: u32,
    }
    #[derive(Deserialize)]
    struct Arg {
        #[serde(rename = ".size")]
        bytes: usize,
        #[serde(rename = ".offset")]
        offset: usize,
        #[serde(rename = ".value_kind")]
        kind: String,
    }

    /// The processor a metadata target names: `amdgcn-amd-amdhsa-unknown-gfx1036`
    /// gives `gfx1036`, with any `:feature` suffix dropped as HIP's device property is.
    pub fn gfx(target: &str) -> &str {
        let base = target.split(':').next().unwrap_or(target);
        base.rsplit('-').next().unwrap_or(base)
    }

    fn metadata(image: &[u8]) -> Result<(object::read::elf::ElfFile64<'_, object::LittleEndian>, Metadata), String> {
        let file = object::read::elf::ElfFile64::<object::LittleEndian>::parse(image)
            .map_err(|error| format!("parse AMD ELF64: {error}"))?;
        if file.elf_header().e_machine.get(file.endian()) != object::elf::EM_AMDGPU {
            return Err("code object is not AMDGPU".into());
        }
        if file.kind() != object::ObjectKind::Dynamic {
            return Err("code object is not a linked ELF".into());
        }
        if image.get(7) != Some(&64) {
            return Err("code object does not use the AMDGPU HSA OSABI".into());
        }
        let mut metadata = None;
        for section in file.sections() {
            let Some(mut notes) = section
                .elf_section_header()
                .notes(file.endian(), file.data())
                .map_err(|error| format!("ELF notes: {error}"))?
            else {
                continue;
            };
            while let Some(note) = notes.next().map_err(|error| format!("ELF note: {error}"))? {
                if note.name() != b"AMDGPU" || note.n_type(file.endian()).0 != 32 {
                    continue;
                }
                if metadata.is_some() {
                    return Err("duplicate AMDGPU metadata".into());
                }
                let mut decoder = rmp_serde::Deserializer::new(Cursor::new(note.desc()));
                let parsed = Metadata::deserialize(&mut decoder)
                    .map_err(|error| format!("AMDGPU MessagePack metadata: {error}"))?;
                if decoder.position() != note.desc().len() as u64 {
                    return Err("trailing AMD metadata bytes".into());
                }
                metadata = Some(parsed);
            }
        }
        let metadata = metadata.ok_or("missing AMDGPU code-object metadata")?;
        if !matches!(metadata.version, [1, 1] | [1, 2]) {
            return Err(format!("unsupported AMD metadata version {:?}", metadata.version));
        }
        if !metadata.target.starts_with("amdgcn-amd-amdhsa-") {
            return Err(format!("wrong AMD target environment {}", metadata.target));
        }
        Ok((file, metadata))
    }

    impl Metadata {
        fn wavefront_size(&self) -> Result<u32, String> {
            let first = self
                .kernels
                .first()
                .ok_or("code object declares no kernels")?
                .wavefront_size;
            for kernel in &self.kernels {
                if !matches!(kernel.wavefront_size, 32 | 64) {
                    return Err(format!(
                        "{}: unsupported wave width {}",
                        kernel.name, kernel.wavefront_size
                    ));
                }
                if kernel.wavefront_size != first {
                    return Err(format!(
                        "{}: wave width {} differs from {first}",
                        kernel.name, kernel.wavefront_size
                    ));
                }
            }
            Ok(first)
        }
    }
    /// Native width shared by every kernel. The author-side builder requires a
    /// single supported width for the complete device dependency graph.
    pub fn wavefront_size(image: &[u8]) -> Result<u32, String> {
        metadata(image)?.1.wavefront_size()
    }

    /// Inspect an optional compiler-emitted section in an already validated code object.
    pub fn section<'a>(image: &'a [u8], name: &str) -> Result<Option<&'a [u8]>, String> {
        object::read::elf::ElfFile64::<object::LittleEndian>::parse(image)
            .and_then(|file| file.section_by_name(name).map(|section| section.data()).transpose())
            .map_err(|error| format!("read AMD ELF section {name}: {error}"))
    }

    /// Validate a linked AMD HSA code object and list its kernels: the name, the
    /// single explicit by-value argument's size and the kernarg segment alignment,
    /// sorted by name, together with the metadata target string.
    pub fn entries(image: &[u8]) -> Result<(String, Vec<Entry>), String> {
        let (file, metadata) = metadata(image)?;
        let mut defined = BTreeSet::new();
        for symbol in file.dynamic_symbols() {
            let name = symbol.name().map_err(|error| format!("ELF symbol name: {error}"))?;
            if name.is_empty() {
                continue;
            }
            if symbol.is_undefined() {
                return Err(format!("unresolved symbol {name}"));
            }
            defined.insert(name);
        }
        let mut entries = Vec::new();
        for kernel in &metadata.kernels {
            if !defined.contains(kernel.symbol.as_str()) || !defined.contains(kernel.name.as_str()) {
                return Err(format!("{}: missing entry or descriptor symbol", kernel.name));
            }
            if !kernel.align.is_power_of_two() {
                return Err(format!("{}: invalid kernarg alignment {}", kernel.name, kernel.align));
            }
            let explicit: Vec<_> = kernel
                .args
                .iter()
                .filter(|arg| !arg.kind.starts_with("hidden_"))
                .collect();
            let [arg] = explicit[..] else {
                return Err(format!(
                    "{}: expected one explicit aggregate argument, found {}",
                    kernel.name,
                    explicit.len()
                ));
            };
            if arg.kind != "by_value" || arg.offset != 0 || arg.bytes == 0 || arg.bytes > kernel.bytes {
                return Err(format!("{}: incompatible aggregate ABI", kernel.name));
            }
            entries.push(Entry {
                name: kernel.name.clone(),
                parameter_bytes: arg.bytes,
                parameter_align: kernel.align,
                cuda_params: Vec::new(),
            });
        }
        if entries.is_empty() {
            return Err("code object declares no kernels".into());
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        if let Some(pair) = entries.windows(2).find(|pair| pair[0].name == pair[1].name) {
            return Err(format!("duplicate kernel {}", pair[0].name));
        }
        Ok((metadata.target, entries))
    }

    /// What an embedding build knows about the image it found and about itself.
    pub struct Embedding<'a> {
        /// Module name.
        pub name: &'a str,
        /// Processor the image declares.
        pub gfx: &'a str,
        /// Image length.
        pub bytes: usize,
        /// Whether the embedding build selects vendor math.
        pub vendor_math: bool,
        /// `rustc -vV` of the compiler building the host.
        pub rustc: &'a str,
    }

    /// Check the receipt beside `image` against the build that embeds it. The
    /// receipt must describe this image, and the image must come from the
    /// host's compiler release and math selection; the compiler's own host
    /// triple may differ. Resolved export selections come from the image
    /// manifest, not the requested features in this receipt. The receipt records nothing
    /// about device sources: an image older than an edited kernel still passes.
    pub fn verify_receipt(image: &Path, embedding: &Embedding) -> Result<(), String> {
        let path = crate::ImageStore::receipt_path(image);
        let text = std::fs::read(&path).map_err(|error| format!("read receipt {}: {error}", path.display()))?;
        let receipt = serde_json::from_slice(&text).map_err(|error| format!("receipt {}: {error}", path.display()))?;
        check_receipt(&receipt, embedding).map_err(|error| format!("receipt {}: {error}", path.display()))
    }

    /// Check an already-read receipt, including one retained in an archive's metadata.
    pub fn check_receipt(receipt: &serde_json::Value, embedding: &Embedding) -> Result<(), String> {
        for (field, wanted) in [
            ("name", serde_json::json!(embedding.name)),
            ("gpu", serde_json::json!(embedding.gfx)),
            ("bytes", serde_json::json!(embedding.bytes)),
            ("vendor_math", serde_json::json!(embedding.vendor_math)),
        ] {
            if receipt[field] != wanted {
                return Err(format!(
                    "{field} is {}, the embedding build has {wanted}",
                    receipt[field]
                ));
            }
        }
        // The builder may run another host's build of the same compiler: on
        // Windows the device toolchain is not the application's. Everything
        // but the host line identifies the release.
        let release = |version: &str| -> Vec<String> {
            version
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with("host:"))
                .map(str::to_owned)
                .collect()
        };
        let built = receipt["rustc"].as_str().unwrap_or_default();
        if release(built) != release(embedding.rustc) {
            let summary = |version: &str| version.lines().next().unwrap_or("no compiler").to_owned();
            return Err(format!(
                "the image was built by {}, the host by {}",
                summary(built),
                summary(embedding.rustc)
            ));
        }
        Ok(())
    }

    #[test]
    fn a_receipt_must_describe_the_embedded_image_and_its_build() {
        let rustc = "rustc 1.0.0-nightly (abc 2026-01-01)\nbinary: rustc\n";
        let receipt = serde_json::json!({"name":"optim","gpu":"gfx1201","bytes":64,"vendor_math":false,"rustc":rustc});
        let embedding = |name, gfx, bytes, vendor_math, rustc| Embedding {
            name,
            gfx,
            bytes,
            vendor_math,
            rustc,
        };
        assert_eq!(
            check_receipt(&receipt, &embedding("optim", "gfx1201", 64, false, rustc.trim())),
            Ok(())
        );
        for (other, field) in [
            (embedding("nn", "gfx1201", 64, false, rustc), "name"),
            (embedding("optim", "gfx1036", 64, false, rustc), "gpu"),
            (embedding("optim", "gfx1201", 65, false, rustc), "bytes"),
            (embedding("optim", "gfx1201", 64, true, rustc), "vendor_math"),
            (
                embedding("optim", "gfx1201", 64, false, "rustc 1.1.0-nightly"),
                "built by rustc 1.0.0",
            ),
        ] {
            assert!(check_receipt(&receipt, &other).unwrap_err().contains(field), "{field}");
        }
        // Another host's build of the same compiler is the same compiler.
        let hosted = |host: &str, release: &str| {
            format!("rustc 1.0.0-nightly (abc 2026-01-01)\r\nhost: {host}\r\nrelease: {release}\r\n")
        };
        let windows = serde_json::json!({"name":"optim","gpu":"gfx1201","bytes":64,"vendor_math":false,
            "rustc":hosted("x86_64-pc-windows-gnullvm", "1.0.0-nightly")});
        let on = |rustc: &str| {
            check_receipt(
                &windows,
                &Embedding {
                    name: "optim",
                    gfx: "gfx1201",
                    bytes: 64,
                    vendor_math: false,
                    rustc,
                },
            )
        };
        assert_eq!(on(&hosted("x86_64-pc-windows-msvc", "1.0.0-nightly")), Ok(()));
        assert!(on(&hosted("x86_64-pc-windows-gnullvm", "1.1.0-nightly")).is_err());
        assert!(
            check_receipt(&serde_json::json!({}), &embedding("optim", "gfx1201", 64, false, rustc))
                .unwrap_err()
                .contains("name is null")
        );
        assert_eq!(
            crate::ImageStore::receipt_path(Path::new("images/optim.gfx1201.hsaco")),
            Path::new("images/optim.gfx1201.receipt.json")
        );
    }

    #[test]
    fn receipt_requests_do_not_stand_in_for_resolved_image_features() {
        let rustc = "rustc 1.0.0-nightly (abc 2026-01-01)\n";
        let mut receipt = serde_json::json!({"name":"nn","gpu":"gfx1201","bytes":64,
            "vendor_math":false,"rustc":rustc});
        let embedding = Embedding {
            name: "nn",
            gfx: "gfx1201",
            bytes: 64,
            vendor_math: false,
            rustc,
        };
        for features in [
            serde_json::json!([]),
            serde_json::json!(["codec-alias"]),
            serde_json::json!(["another-package/ggml"]),
            serde_json::Value::Null,
        ] {
            receipt["features"] = features;
            assert_eq!(check_receipt(&receipt, &embedding), Ok(()));
        }
    }

    #[test]
    fn processor_names_drop_the_triple_and_feature_suffix() {
        assert_eq!(gfx("amdgcn-amd-amdhsa-unknown-gfx1036"), "gfx1036");
        assert_eq!(gfx("amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-"), "gfx90a");
        assert_eq!(gfx("gfx1201"), "gfx1201");
    }

    #[cfg(feature = "cli")]
    #[test]
    fn wavefront_metadata_requires_one_supported_width() {
        let kernel = |width| {
            serde_json::json!({".name":"probe",".symbol":"probe.kd",".args":[],
            ".kernarg_segment_size":0,".kernarg_segment_align":8,".wavefront_size":width})
        };
        let decode = |kernels| {
            serde_json::from_value::<Metadata>(serde_json::json!({"amdhsa.version":[1,2],
            "amdhsa.target":"amdgcn-amd-amdhsa-unknown-gfx1201","amdhsa.kernels":kernels}))
        };
        for width in [32, 64] {
            assert_eq!(
                decode(vec![kernel(width), kernel(width)])
                    .unwrap()
                    .wavefront_size()
                    .unwrap(),
                width
            );
        }
        assert!(
            decode(vec![kernel(32), kernel(64)])
                .unwrap()
                .wavefront_size()
                .unwrap_err()
                .contains("differs")
        );
        assert!(
            decode(vec![kernel(16)])
                .unwrap()
                .wavefront_size()
                .unwrap_err()
                .contains("unsupported")
        );
        assert!(
            decode(vec![])
                .unwrap()
                .wavefront_size()
                .unwrap_err()
                .contains("no kernels")
        );
        let mut missing = kernel(32);
        missing.as_object_mut().unwrap().remove(".wavefront_size");
        assert!(decode(vec![missing]).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
.version 8.8\n.target sm_89\n.address_size 64\n\
.func  (.param .b32 func_retval0) helper(\n\t.param .b64 helper_param_0\n)\n{ ret; }\n\
.visible .entry zeta(\n\t.param .align 8 .b8 zeta_param_0[112]\n)\n{\n\t{ .param .b64 param0; .param .b32 retval0; call helper; }\n\tret;\n}\n\
.visible .entry alpha(\n\t.param .u32 alpha_param_0\n)\n{ ret; }\n\
// .entrypoint markers in comments are not declarations\n\
.visible .entry\tglobal(\r\n\t.param .u64 .ptr .global .align 16 global_param_0\r\n)\r\n{ ret; }\r\n\
.visible .entry pointer(\n\t.param .u64 .ptr .align 1 pointer_param_0\n)\n{ ret; }\n";

    #[test]
    fn entries_are_sorted_and_read_only_the_entry_parameter_list() {
        let entries = parse_entries(SAMPLE).unwrap();
        let facts: Vec<_> = entries
            .iter()
            .map(|e| (e.name.as_str(), e.parameter_bytes, e.parameter_align))
            .collect();
        assert_eq!(
            facts,
            [("alpha", 4, 4), ("global", 8, 8), ("pointer", 8, 8), ("zeta", 112, 8)]
        );
        for entry in entries {
            assert_eq!(
                entry.cuda_params,
                [(
                    0,
                    Layout::from_size_align(entry.parameter_bytes, entry.parameter_align).unwrap()
                )]
            );
        }
    }

    #[test]
    fn parameter_offsets_follow_value_alignment_and_exclude_trailing_padding() {
        let entries = parse_entries(
            ".visible .entry three(.param .u32 value, .param .u64 .ptr .global .align 4 dst, .param .u8 flag)",
        )
        .unwrap();
        assert_eq!((entries[0].parameter_bytes, entries[0].parameter_align), (17, 8));
        assert_eq!(
            entries[0].cuda_params,
            [
                (0, Layout::new::<u32>()),
                (8, Layout::new::<u64>()),
                (16, Layout::new::<u8>())
            ]
        );
    }

    #[test]
    fn array_bounds_are_ptx_tokens_not_decimal_suffixes_of_names() {
        for bound in ["a[8]", "a [010]", "a[ 0x8U ]"] {
            let input = format!(".entry k(.param .align 010 .b8 {bound}, .param .u32 n)");
            let entries = parse_entries(&input).unwrap();
            assert_eq!(
                entries[0].cuda_params,
                [(0, Layout::new::<u64>()), (8, Layout::new::<u32>())]
            );
        }
        let entries = parse_entries(".entry k(.param .align 8 .b8 args [16])").unwrap();
        assert_eq!(entries[0].cuda_params, [(0, Layout::from_size_align(16, 8).unwrap())]);
        assert!(parse_entries(".entry k(.param .b8 a[0+10])").is_err());
        let scalar = parse_entries(".entry k(.param .b8 flag// [16]\n)").unwrap();
        assert_eq!(scalar[0].parameter_bytes, 1);
    }

    #[test]
    fn malformed_entries_are_errors_naming_the_entry() {
        assert!(
            parse_entries(".entry empty()")
                .unwrap_err()
                .contains("empty: expected at least one")
        );
        assert!(
            parse_entries(".visible .entry odd(\n\t.param .b12 x\n)")
                .unwrap_err()
                .starts_with("odd: unsupported")
        );
        assert!(
            parse_entries(".visible .entry open(\n\t.param .b32 x\n")
                .unwrap_err()
                .contains("unterminated")
        );
        assert_eq!(
            parse_entries(".visible .entry dup(.param .b32 x) .visible .entry dup(.param .b32 x)").unwrap_err(),
            "duplicate entry dup"
        );
        assert!(parse_entries("no entries here").unwrap().is_empty());
    }

    #[test]
    fn symbols_keep_backends_independent_and_check_each_variant() {
        let directory = std::env::temp_dir().join(format!(
            "clumsy-kernels-build-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&directory).unwrap();
        let entry = |name: &str, bytes, align| Entry {
            name: name.into(),
            parameter_bytes: bytes,
            parameter_align: align,
            cuda_params: Vec::new(),
        };
        let cuda =
            parse_entries(".entry add(.param .align 8 .b8 arg[112]) .entry vector(.param .align 8 .b8 arg[112])")
                .unwrap();
        // Backend variants may expose different ABIs for the same entry name.
        let hip = [entry("add", 120, 16)];
        let sources = [(Backend::Cuda, &cuda[..]), (Backend::Hip, &hip[..])];
        for inputs in [sources, [sources[1], sources[0]]] {
            write_symbols("fam", &inputs, &directory).unwrap();
            let written = fs::read_to_string(directory.join("fam_cuda_symbols.rs")).unwrap();
            let mut symbols = written.lines().filter(|s| s.contains("Symbol {"));
            let add = symbols.next().unwrap();
            assert!(add.contains(
                "name: \"add\", parameter_bytes: 112, parameter_align: 8, cuda_params: &[(0, layout(112, 8))]"
            ));
            assert!(symbols.next().unwrap().contains("name: \"vector\""));
            assert!(symbols.next().is_none());
            let written = fs::read_to_string(directory.join("fam_hip_symbols.rs")).unwrap();
            let mut symbols = written.lines().filter(|s| s.contains("Symbol {"));
            let add = symbols.next().unwrap();
            assert!(add.contains("name: \"add\", parameter_bytes: 120, parameter_align: 16, cuda_params: &[]"));
            assert!(symbols.next().is_none());
        }
        let stricter = [entry("add", 120, 32)];
        write_symbols("fam", &[(Backend::Hip, &hip), (Backend::Hip, &stricter)], &directory).unwrap();
        let written = fs::read_to_string(directory.join("fam_hip_symbols.rs")).unwrap();
        assert!(written.contains("parameter_bytes: 120, parameter_align: 32"));
        let other = [entry("add", 128, 8)];
        let error = write_symbols("fam", &[(Backend::Hip, &hip), (Backend::Hip, &other)], &directory).unwrap_err();
        assert_eq!(
            error,
            "add: Hip artifacts declare incompatible parameter spans (120 and 128 bytes)"
        );
        let other = parse_entries(".entry add(.param .align 8 .b8 arg[120])").unwrap();
        let error = write_symbols("fam", &[(Backend::Cuda, &cuda), (Backend::Cuda, &other)], &directory).unwrap_err();
        assert_eq!(error, "add: incompatible CUDA parameter lists across artifacts");
        write_symbols("empty", &[], &directory).unwrap();
        for backend in ["cuda", "hip"] {
            let written = fs::read_to_string(directory.join(format!("empty_{backend}_symbols.rs"))).unwrap();
            assert!(!written.contains("Symbol {"));
        }
        fs::remove_dir_all(directory).unwrap();
    }
}
