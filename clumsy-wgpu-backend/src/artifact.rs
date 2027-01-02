//! A module's embedded shader archives and their WGPU pipelines.
use crate::{
    KEY,
    device::Device,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_kernels::{
    ShaderEntry,
    ShaderRecord,
    Shaders,
    Variant,
    catalogue,
};
use std::{
    borrow::Cow,
    cell::OnceCell,
    collections::BTreeMap,
    io::Read,
    rc::Rc,
};

/// Shader code in the form a device accepts.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    /// A little-endian SPIR-V module, handed to the driver as is.
    Spirv(&'a [u8]),
    /// WGSL, which WGPU validates and translates.
    Wgsl(&'a str),
}

/// A compiled entry. Bindings `0..writable.len()` are the packet's views in
/// field order; the next binding is the metadata packet.
pub(crate) struct Pipeline {
    pub entry: &'static str,
    pub raw: wgpu::ComputePipeline,
    pub group_layout: wgpu::BindGroupLayout,
    pub workgroup: u32,
    pub writable: Box<[bool]>,
    pub row_grids: OnceCell<Option<crate::dispatch::RowGrids>>,
}

/// Refuse static entry requirements before selecting a record or probing its
/// subgroup ordering. An unsupported sibling must not poison the whole module.
fn geometry_refusal(workgroup: u32, views: usize, limits: &wgpu::Limits) -> Option<Box<str>> {
    if workgroup == 0
        || workgroup > limits.max_compute_workgroup_size_x
        || workgroup > limits.max_compute_invocations_per_workgroup
    {
        return Some(
            format!(
                "unsupported workgroup width {workgroup} (X limit {}, invocation limit {})",
                limits.max_compute_workgroup_size_x, limits.max_compute_invocations_per_workgroup
            )
            .into(),
        );
    }
    if views >= limits.max_storage_buffers_per_shader_stage as usize {
        return Some(
            format!(
                "{} views plus the packet exceed the storage-binding limit {}",
                views, limits.max_storage_buffers_per_shader_stage
            )
            .into(),
        );
    }
    None
}

impl Pipeline {
    /// Compile `source` with an explicit layout: one storage binding per view,
    /// read-only unless `writable`, then the read-only packet. SPIR-V reaches
    /// the driver unchecked, so the layout cannot come from reflection.
    pub(crate) async fn create(
        device: &Device,
        entry: &'static str,
        source: Source<'_>,
        workgroup: u32,
        writable: &[bool],
    ) -> Result<Self> {
        let limits = device.raw.limits();
        if let Some(reason) = geometry_refusal(workgroup, writable.len(), &limits) {
            anyhow::bail!("WGPU entry {entry}: {reason}");
        }
        let words;
        let module = match source {
            Source::Spirv(bytes) => {
                ensure!(device.passthrough, "this adapter cannot load SPIR-V directly");
                words = spirv_words(bytes).with_context(|| format!("load {entry}"))?;
                Module::Spirv(&words)
            }
            Source::Wgsl(text) => Module::Wgsl(text),
        };
        let (raw, group_layout) = device
            .checked(|| {
                let module = match module {
                    // SAFETY: `Variant::with_shaders`' caller vouches for the module
                    // and for the requirements its record lists, `Loaded::entry`
                    // compiles only a record whose requirements this device grants,
                    // and the device was opened with the passthrough feature.
                    Module::Spirv(words) => unsafe {
                        device
                            .raw
                            .create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                                label: Some(entry),
                                entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                                    name: Cow::Borrowed("main"),
                                    workgroup_size: (workgroup, 1, 1),
                                }]),
                                spirv: Some(Cow::Borrowed(words)),
                                ..Default::default()
                            })
                    },
                    Module::Wgsl(text) => device.raw.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(entry),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(text)),
                    }),
                };
                let entries: Vec<_> = bindings(writable).collect();
                let group_layout = device.raw.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(entry),
                    entries: &entries,
                });
                let layout = device.raw.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(entry),
                    bind_group_layouts: &[Some(&group_layout)],
                    immediate_size: 0,
                });
                let pipeline = device.raw.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (pipeline, group_layout)
            })
            .await
            .with_context(|| format!("load {entry}"))?;
        Ok(Self {
            entry,
            raw,
            group_layout,
            workgroup,
            writable: writable.into(),
            row_grids: OnceCell::new(),
        })
    }
}

enum Module<'a> {
    Spirv(&'a [u32]),
    Wgsl(&'a str),
}

/// The layout entries of an entry's bind group: its views, then the packet.
fn bindings(writable: &[bool]) -> impl Iterator<Item = wgpu::BindGroupLayoutEntry> {
    writable
        .iter()
        .copied()
        .chain([false])
        .enumerate()
        .map(|(binding, writable)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: !writable },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
}

/// The module's words. Embedded bytes carry no alignment, so they are copied.
fn spirv_words(bytes: &[u8]) -> Result<Vec<u32>> {
    const MAGIC: u32 = 0x0723_0203;
    let (words, rest) = bytes.as_chunks::<4>();
    let words: Vec<_> = words.iter().map(|&word| u32::from_le_bytes(word)).collect();
    ensure!(
        rest.is_empty() && words.len() > 5 && words[0] == MAGIC,
        "shader is not a little-endian SPIR-V module"
    );
    Ok(words)
}

/// The members of one embedded archive, by file name without the extension:
/// a zstd-compressed tar whose files are named `<member>.<extension>`.
fn members(archive: &[u8], extension: &str) -> Result<BTreeMap<Box<str>, Box<[u8]>>> {
    ensure!(!archive.is_empty(), "shader archive is not a zstd frame");
    let mut decoder = libzstd::stream::read::Decoder::new(archive).context("open shader zstd archive")?;
    decoder.window_log_max(27)?;
    let mut members = BTreeMap::new();
    for member in tar::Archive::new(decoder).entries()? {
        let mut member = member?;
        let path = member.path()?.into_owned();
        let name = path
            .to_str()
            .and_then(|path| path.strip_suffix(extension)?.strip_suffix('.'))
            .with_context(|| format!("shader archive member {} is not a .{extension} file", path.display()))?
            .into();
        let mut bytes = Vec::new();
        member.read_to_end(&mut bytes)?;
        ensure!(
            members.insert(name, bytes.into_boxed_slice()).is_none(),
            "shader archive names {} twice",
            path.display()
        );
    }
    Ok(members)
}

/// The error for a module this build embedded no shaders for. `clumsy-kernels`
/// reads the image store when it is built, so the fix is a store and a build.
pub(crate) fn missing(name: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "WGPU module {name} has no embedded {} shaders: enable `spirv` or `wgsl` and supply that archive \
         with its receipt. `cargo xtask spirv` publishes the families that declare shader entries, and \
         CLUMSY_KERNEL_BUNDLE names another store. Build again afterwards; if Cargo does not rebuild \
         `clumsy-kernels` by itself, touch its `build.rs` first",
        clumsy_kernels::SHADER_PROFILE
    )
}

/// Scalar features granted directly from the adapter, without a matrix probe.
pub(crate) const SCALAR_FEATURES: wgpu::Features = wgpu::Features::SHADER_F16
    .union(wgpu::Features::SHADER_F64)
    .union(wgpu::Features::SHADER_INT64)
    .union(wgpu::Features::SHADER_I16);
/// The newest SPIR-V a Vulkan 1.2 driver accepts.
const NEWEST_SPIRV: [u8; 2] = [1, 5];
/// SPIR-V's `Float16` and `Float64` capabilities.
const FLOAT16: u32 = 9;
const FLOAT64: u32 = 10;
/// The float-controls execution modes, in enumerant order from the first:
/// `DenormPreserve`, `DenormFlushToZero`, `SignedZeroInfNanPreserve`,
/// `RoundingModeRTE` and `RoundingModeRTZ`. Each takes a float width, and
/// the capability of each has the mode's name and its number plus five.
const FLOAT_CONTROLS: [&str; 5] = [
    "DenormPreserve",
    "DenormFlushToZero",
    "SignedZeroInfNanPreserve",
    "RoundingModeRTE",
    "RoundingModeRTZ",
];
const FIRST_FLOAT_CONTROL: u32 = 4459;
/// The float widths an execution mode can name.
const FLOAT_WIDTHS: [u32; 3] = [16, 32, 64];
/// SPIR-V's `GroupNonUniform` capability. The six after it name the further
/// subgroup operations of [`SUBGROUP_OPERATIONS`], in the order of Vulkan's
/// `VkSubgroupFeatureFlagBits` from `BASIC`. The quad operations that end
/// both lists belong to fragment shaders and are not granted.
const FIRST_SUBGROUP_OPERATION: u32 = 61;
const SUBGROUP_OPERATIONS: [&str; 7] = [
    "basic",
    "vote",
    "arithmetic",
    "ballot",
    "shuffle",
    "relative shuffle",
    "clustered",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MatrixGrant {
    pub shape: [u32; 3],
    pub subgroup_size: u32,
    pub int8: bool,
}

/// What a device lets the SPIR-V it is handed declare.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Grants {
    /// The WGPU features the device was opened with.
    pub features: wgpu::Features,
    pub workgroup_bytes: u32,
    pub float_controls: FloatControls,
    pub subgroups: Subgroups,
    pub packed_dot4: bool,
    pub bf16_mma: Option<MatrixGrant>,
}

/// What a Vulkan driver's subgroups offer a compute shader: its
/// `VkPhysicalDeviceSubgroupProperties`. The default offers nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Subgroups {
    /// The supported operations as `VkSubgroupFeatureFlags`, or zero where
    /// the compute stage has no subgroups.
    pub operations: u32,
    /// The fewest invocations the driver runs together as one subgroup.
    pub smallest: u32,
}
impl Subgroups {
    /// Hardware sizes are powers of two. If the smallest fits a whole number
    /// of logical subgroups, all larger sizes do too.
    pub(crate) fn hold_logical_subgroups(self) -> bool {
        self.smallest != 0
            && self
                .smallest
                .is_multiple_of(clumsy_kernels::SHADER_LOGICAL_SUBGROUP_SIZE)
    }
}

/// The float-controls execution modes a Vulkan driver honors: its
/// `VkPhysicalDeviceFloatControlsProperties`. The default honors none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FloatControls {
    /// Whether the driver honors each mode of [`FLOAT_CONTROLS`] for each
    /// width of [`FLOAT_WIDTHS`].
    pub honors: [[bool; 3]; 5],
    /// Which widths may differ in their denormal mode, and in their rounding mode.
    pub denormals: Independence,
    pub rounding: Independence,
}

/// The float widths a driver lets a shader set one kind of mode for separately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Independence {
    /// Every width has the same mode.
    #[default]
    None,
    /// 32-bit floats have their own mode; the other widths share one.
    #[cfg(not(target_arch = "wasm32"))]
    Only32,
    /// Each width has its own mode.
    #[cfg(not(target_arch = "wasm32"))]
    All,
}

/// The device feature that enables a SPIR-V capability, if WGPU has one.
fn feature(capability: u32) -> Option<wgpu::Features> {
    Some(match capability {
        FLOAT16 => wgpu::Features::SHADER_F16,
        FLOAT64 => wgpu::Features::SHADER_F64,
        11 => wgpu::Features::SHADER_INT64,
        22 => wgpu::Features::SHADER_I16,
        _ => return None,
    })
}

/// Logical 32-lane collectives require the invocation-order probe. A matrix
/// kernel using only SubgroupId and NumSubgroups operates on entire hardware
/// subgroups and does not assign work to individual lanes.
fn needs_subgroup_order(record: &ShaderRecord) -> bool {
    record.capabilities.iter().any(|&capability| {
        (capability.wrapping_sub(FIRST_SUBGROUP_OPERATION) as usize) < SUBGROUP_OPERATIONS.len()
            && (record.bf16_mma.is_none() || capability != FIRST_SUBGROUP_OPERATION)
    })
}

/// Workgroup storage may differ across records: a software collective
/// can require extra scratch where a hardware subgroup needs none.
fn storage_refusal(bytes: u32, grants: &Grants) -> Option<String> {
    (bytes > grants.workgroup_bytes).then(|| {
        format!(
            "workgroup storage needs {bytes} bytes but this device grants {}",
            grants.workgroup_bytes
        )
    })
}

/// Why a device with these grants cannot run `record`'s SPIR-V.
fn refusal(record: &ShaderRecord, grants: &Grants) -> Option<String> {
    if let Some(reason) = storage_refusal(record.workgroup_bytes, grants) {
        return Some(reason);
    }
    if record.version > NEWEST_SPIRV {
        return Some(format!(
            "its SPIR-V is version {}.{}, newer than {}.{}",
            record.version[0], record.version[1], NEWEST_SPIRV[0], NEWEST_SPIRV[1]
        ));
    }
    let matrix = if let Some(shape) = record.bf16_mma {
        let Some(grant) = grants.bf16_mma.filter(|grant| {
            grant.shape == shape
                && grants
                    .features
                    .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        }) else {
            return Some(format!(
                "no subgroup BF16/F32 cooperative matrix for M, N, K = {shape:?}"
            ));
        };
        Some(grant)
    } else {
        None
    };
    let controls = FIRST_FLOAT_CONTROL..FIRST_FLOAT_CONTROL + FLOAT_CONTROLS.len() as u32;
    for &capability in record.capabilities {
        // DotProductInput4x8BitPacked and DotProduct, not the vector types.
        if grants.packed_dot4 && matches!(capability, 6018 | 6019) {
            continue;
        }
        if let Some(grant) = matrix
            && (matches!(capability, 5116 | 5118 | 5345 | 6022) || capability == 39 && grant.int8)
        {
            continue;
        }
        // A float-controls capability is the device's where it honors that
        // mode for some width; each mode declared under it is judged below.
        if controls.contains(&(capability.wrapping_sub(5))) {
            let control = (capability - 5 - FIRST_FLOAT_CONTROL) as usize;
            if !grants.float_controls.honors[control].contains(&true) {
                return Some(format!(
                    "this device honors {} for no float width",
                    FLOAT_CONTROLS[control]
                ));
            }
            continue;
        }
        // A subgroup operation is the device's where its compute shaders
        // have it. The record then counts on complete logical subgroups.
        let operation = capability.wrapping_sub(FIRST_SUBGROUP_OPERATION) as usize;
        if let Some(name) = SUBGROUP_OPERATIONS.get(operation) {
            if grants.subgroups.operations & (1 << operation) == 0 {
                return Some(format!(
                    "this device's compute shaders have no {name} subgroup operations"
                ));
            }
            if needs_subgroup_order(record) && !grants.subgroups.hold_logical_subgroups() {
                return Some(format!(
                    "a hardware subgroup of this device can hold {} invocations, which is no whole number of {}-lane logical subgroups",
                    grants.subgroups.smallest,
                    clumsy_kernels::SHADER_LOGICAL_SUBGROUP_SIZE
                ));
            }
            continue;
        }
        match feature(capability) {
            Some(needed) if grants.features.contains(needed) => {}
            Some(needed) => return Some(format!("this device does not grant {needed:?}")),
            None => return Some(format!("SPIR-V capability {capability} has no WGPU feature")),
        }
    }
    for &extension in record.extensions {
        if grants.packed_dot4 && extension == "SPV_KHR_integer_dot_product" {
            continue;
        }
        if matrix.is_none()
            || !matches!(
                extension,
                "SPV_KHR_cooperative_matrix" | "SPV_KHR_bfloat16" | "SPV_KHR_vulkan_memory_model"
            )
        {
            return Some(format!("SPIR-V extension {extension} is not one this provider enables"));
        }
    }
    for &[mode, width] in record.modes {
        let known = controls
            .contains(&mode)
            .then(|| FLOAT_WIDTHS.iter().position(|&known| known == width))
            .flatten();
        let Some(width_index) = known else {
            return Some(format!(
                "SPIR-V execution mode {mode} with operand {width} is not one this provider grants"
            ));
        };
        let control = (mode - FIRST_FLOAT_CONTROL) as usize;
        if !grants.float_controls.honors[control][width_index] {
            return Some(format!(
                "this device does not honor {} for {width}-bit floats",
                FLOAT_CONTROLS[control]
            ));
        }
    }
    // A driver that ties widths together wants one mode for all of them that
    // the module may hold. No capability announces 32-bit floats, so they
    // count in every module; the other widths count with their capability.
    let computes = |width: u32| match width {
        16 => record.capabilities.contains(&FLOAT16),
        64 => record.capabilities.contains(&FLOAT64),
        _ => true,
    };
    for (kind, modes, independence) in [
        ("denormal", 0..2, grants.float_controls.denormals),
        ("rounding", 3..5, grants.float_controls.rounding),
    ] {
        let declared = |width: u32| {
            record
                .modes
                .iter()
                .find(|[mode, operand]| modes.contains(&(mode.wrapping_sub(FIRST_FLOAT_CONTROL))) && *operand == width)
                .map(|[mode, _]| *mode)
        };
        let tied: &[[u32; 2]] = match independence {
            #[cfg(not(target_arch = "wasm32"))]
            Independence::All => &[],
            #[cfg(not(target_arch = "wasm32"))]
            Independence::Only32 => &[[16, 64]],
            Independence::None => &[[16, 32], [16, 64], [32, 64]],
        };
        for &[one, other] in tied {
            if computes(one) && computes(other) && declared(one) != declared(other) {
                return Some(format!(
                    "this device wants one {kind} mode for {one}-bit and {other}-bit floats"
                ));
            }
        }
    }
    None
}

/// Select the first runnable record. Logical subgroup operations also need
/// [`crate::subgroup_order::ordered`] to confirm lane order for this workgroup size.
pub(crate) fn granted(entry: &ShaderEntry, grants: &Grants, ordered: bool) -> Result<usize, String> {
    let disordered = |record: &ShaderRecord| {
        if record.bf16_mma.is_some()
            && let Some(grant) = grants.bf16_mma
            && (grant.subgroup_size == 0 || !entry.workgroup.is_multiple_of(grant.subgroup_size))
        {
            return Some("cooperative matrix workgroup must contain whole subgroups".into());
        }
        (needs_subgroup_order(record) && !ordered).then(|| {
            format!(
                "this device was not seen to run a workgroup of {} invocations as whole {}-lane logical subgroups in \
                 invocation order",
                entry.workgroup,
                clumsy_kernels::SHADER_LOGICAL_SUBGROUP_SIZE
            )
        })
    };
    let mut refusals = Vec::with_capacity(entry.records.len());
    for (index, record) in entry.records.iter().enumerate() {
        match refusal(record, grants).or_else(|| disordered(record)) {
            None => return Ok(index),
            Some(reason) if entry.records.len() == 1 => return Err(reason),
            Some(reason) => refusals.push(format!("record {index}: {reason}")),
        }
    }
    Err(refusals.join("; "))
}

/// Select a stream for the whole module, never a fallback for an individual
/// entry. Passthrough is a device capability, not a promise of SPIR-V bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderFormat {
    Spirv,
    Wgsl,
}

fn archive(passthrough: bool, name: &str, shaders: &Shaders) -> Result<(ShaderFormat, &'static [u8])> {
    if passthrough && let Some(bytes) = shaders.spirv {
        return Ok((ShaderFormat::Spirv, bytes));
    }
    let bytes = shaders.wgsl.with_context(|| {
        format!(
            "this adapter cannot load SPIR-V directly and module {name} carries no WGSL translation; build \
         clumsy-wgpu-backend with the `wgsl` feature"
        )
    })?;
    Ok((ShaderFormat::Wgsl, bytes))
}

impl ShaderFormat {
    // Both archives share the table, but the WGSL archive can be sparse.
    fn index(self, entries: &[ShaderEntry], name: &str) -> Option<usize> {
        let at = entries.binary_search_by_key(&name, |entry| entry.name).ok()?;
        let present = match self {
            Self::Spirv => !entries[at].records.is_empty(),
            Self::Wgsl => entries[at].wgsl_workgroup_bytes.is_some(),
        };
        present.then_some(at)
    }

    fn admit(self, entry: &ShaderEntry, grants: &Grants, ordered: bool) -> Result<usize, String> {
        match self {
            Self::Spirv => granted(entry, grants, ordered),
            Self::Wgsl => {
                // Each translation has one unsuffixed archive member.
                let bytes = entry
                    .wgsl_workgroup_bytes
                    .ok_or_else(|| "it has no WGSL translation".to_owned())?;
                storage_refusal(bytes, grants).map_or(Ok(0), Err)
            }
        }
    }

    /// Check geometry before probing lane order. WGSL never needs that probe.
    pub(crate) async fn selected(self, device: &Rc<Device>, entry: &ShaderEntry) -> Result<Result<usize, String>> {
        if let Some(reason) = geometry_refusal(entry.workgroup, entry.writable.len(), &device.raw.limits()) {
            return Ok(Err(reason.into()));
        }
        let ordered = self == Self::Spirv
            && entry
                .records
                .iter()
                .any(|record| record.workgroup_bytes <= device.grants.workgroup_bytes && needs_subgroup_order(record))
            && crate::subgroup_order::ordered(device, entry.workgroup).await?;
        Ok(self.admit(entry, &device.grants, ordered))
    }

    /// A required future pass cannot count on a successful subgroup probe
    /// that has not run yet. A compatible software record suffices in that case.
    pub(crate) fn eligible(self, entry: &ShaderEntry, limits: &wgpu::Limits, grants: &Grants, ordered: bool) -> bool {
        geometry_refusal(entry.workgroup, entry.writable.len(), limits).is_none()
            && self.admit(entry, grants, ordered).is_ok()
    }
}

/// The archive member of an entry's record: the entry's name for the first,
/// with the record's index after a dot for the others.
fn member(entry: &str, record: usize) -> Cow<'_, str> {
    match record {
        0 => Cow::Borrowed(entry),
        later => Cow::Owned(format!("{entry}.{later}")),
    }
}

/// Read the embedded entry table without extracting or compiling a shader.
/// A module this build cannot load at all is the error its loading reports.
pub(crate) fn published(
    device: &Device,
    module: &clumsy_kernels::Module,
    entry: &str,
) -> Result<Option<(ShaderFormat, &'static ShaderEntry)>> {
    let shaders = catalogue::with_variant(module, KEY, |_, variant| variant.and_then(Variant::shaders))
        .ok_or_else(|| missing(module.name()))?;
    let (format, _) = archive(device.passthrough, module.name(), shaders)?;
    Ok(format
        .index(shaders.entries, entry)
        .map(|at| (format, &shaders.entries[at])))
}

/// One device's archive and its pipelines. The device owns the cache, so
/// it must not hold a reference back to the device.
#[derive(Clone)]
pub(crate) struct Loaded {
    name: &'static str,
    pub(crate) format: ShaderFormat,
    shaders: &'static Shaders,
    sources: Rc<BTreeMap<Box<str>, Box<[u8]>>>,
    pipelines: Rc<[OnceCell<Compiled>]>,
}
struct Compiled {
    record: usize,
    pipeline: Rc<Pipeline>,
}
impl Loaded {
    pub(crate) fn load(
        device: Rc<Device>,
        name: &'static str,
        variant: &Variant,
    ) -> impl std::future::Future<Output = Result<Self>> + 'static + use<> {
        let shaders = variant.shaders();
        async move { device.module(name, shaders.ok_or_else(|| missing(name))?) }
    }
    /// Extract one compressed stream per module, not once per requested entry.
    pub(crate) fn extract(passthrough: bool, name: &'static str, shaders: &'static Shaders) -> Result<Self> {
        let (format, bytes) = archive(passthrough, name, shaders)?;
        let extension = match format {
            ShaderFormat::Spirv => "spv",
            ShaderFormat::Wgsl => "wgsl",
        };
        let sources = members(bytes, extension).with_context(|| format!("extract the shaders of {name}"))?;
        Ok(Self {
            name,
            format,
            shaders,
            sources: Rc::new(sources),
            pipelines: shaders.entries.iter().map(|_| OnceCell::new()).collect(),
        })
    }
    /// Only the requested entry may probe subgroup ordering or reach the
    /// driver. The SDK has checked that `device` owns this module.
    pub(crate) async fn entry(&self, device: &Rc<Device>, name: &'static str) -> Result<Rc<Pipeline>> {
        let Some(at) = self.format.index(self.shaders.entries, name) else {
            return Err(crate::unsupported(name).context(format!("WGPU module has no {:?} entry {name}", self.format)));
        };
        let slot = &self.pipelines[at];
        if let Some(compiled) = slot.get() {
            return Ok(compiled.pipeline.clone());
        }
        let entry = &self.shaders.entries[at];
        let record = self.format.selected(device, entry).await?.map_err(|reason| {
            crate::unsupported(name).context(format!("WGPU entry {name} cannot run on this device: {reason}"))
        })?;
        let pipeline = self.compile(device, entry, record).await?;
        // A concurrent preparation may have finished while this one yielded.
        let compiled = slot.get_or_init(|| Compiled {
            record,
            pipeline: Rc::new(pipeline),
        });
        Ok(compiled.pipeline.clone())
    }

    /// Identity for a built-in recipe: a direct archive can use the same module
    /// and entry names without promising the same grid or replay semantics.
    pub(crate) fn registered_source(&self, module: &clumsy_kernels::Module, entry: &'static str) -> Option<&[u8]> {
        let shaders = catalogue::with_variant(module, KEY, |_, variant| variant.and_then(Variant::shaders))?;
        if !std::ptr::eq(shaders, self.shaders) {
            return None;
        }
        let at = self.format.index(shaders.entries, entry)?;
        let compiled = self.pipelines[at].get()?;
        self.sources.get(&*member(entry, compiled.record)).map(AsRef::as_ref)
    }

    async fn compile(&self, device: &Rc<Device>, entry: &ShaderEntry, record: usize) -> Result<Pipeline> {
        let name = entry.name;
        let member = member(name, record);
        let bytes = self
            .sources
            .get(&*member)
            .with_context(|| format!("the shader archive of {} has no member {member}", self.name))?;
        let source = match self.format {
            ShaderFormat::Spirv => Source::Spirv(bytes),
            ShaderFormat::Wgsl => {
                Source::Wgsl(std::str::from_utf8(bytes).with_context(|| format!("{name} is not UTF-8"))?)
            }
        };
        Pipeline::create(device, name, source, entry.workgroup, entry.writable)
            .await
            .with_context(|| format!("{}::{name} record {record}", self.name))
    }

    // Verification must not install a fallback into the normal first-granted pipeline slot.
    #[cfg(any(test, feature = "verify-pipelines"))]
    async fn verify_records(&self, device: &Rc<Device>) -> Result<usize> {
        ensure!(!self.shaders.entries.is_empty(), "{} contains no entries", self.name);
        let mut compiled = 0;
        let mut excluded = 0;
        for entry in self.shaders.entries {
            ensure!(
                !entry.records.is_empty(),
                "{}::{} has no records",
                self.name,
                entry.name
            );
            for (index, record) in entry.records.iter().enumerate() {
                // Use ordinary feature and subgroup admission, but ask about this record alone.
                let single = ShaderEntry {
                    records: std::slice::from_ref(record),
                    ..*entry
                };
                let admission = self
                    .format
                    .selected(device, &single)
                    .await
                    .with_context(|| format!("check admission for {}::{} record {index}", self.name, entry.name))?;
                if let Err(reason) = admission {
                    eprintln!(
                        "WGPU_PIPELINE_EXCLUDED {}::{} record {index}: {reason}",
                        self.name, entry.name
                    );
                    excluded += 1;
                    continue;
                }
                self.compile(device, entry, index).await?;
                compiled += 1;
            }
        }
        eprintln!("WGPU_PIPELINES {} compiled={compiled} excluded={excluded}", self.name);
        Ok(compiled)
    }
}

/// Compile each admitted record of the built-in modules, without dispatching the kernels.
/// Returns false only when the selected hardware cannot take SPIR-V.
#[cfg(all(feature = "verify-pipelines", not(target_arch = "wasm32")))]
pub fn verify_pipelines() -> Result<bool> {
    let Some(device) = Device::try_open("", true)? else {
        return Ok(false);
    };
    clumsy_runtime::block_on_bare(verify_modules(&Rc::new(device), clumsy_kernels::MODULES))?;
    Ok(true)
}

#[cfg(any(test, feature = "verify-pipelines"))]
pub(crate) async fn verify_modules(device: &Rc<Device>, modules: &[&clumsy_kernels::Module]) -> Result<usize> {
    eprintln!("WGPU_PIPELINE_ADAPTER {:?}", device.raw.adapter_info());
    ensure!(device.passthrough, "SPIR-V verification requires shader passthrough");
    let mut compiled = 0;
    for module in modules {
        let shaders = catalogue::with_variant(module, KEY, |_, variant| variant.and_then(Variant::shaders))
            .ok_or_else(|| missing(module.name()))?;
        ensure!(
            shaders.spirv.is_some(),
            "{} has no SPIR-V archive to verify",
            module.name()
        );
        // Keep only the current family's uncompressed archive resident.
        let loaded = Loaded::extract(true, module.name(), shaders)?;
        compiled += loaded.verify_records(device).await?;
    }
    device.check_error()?;
    ensure!(compiled != 0, "no compatible SPIR-V pipelines were compiled");
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_uses_granted_limits_and_reserves_the_packet_binding() {
        let mut limits = wgpu::Limits {
            max_compute_workgroup_size_x: 128,
            max_compute_invocations_per_workgroup: 256,
            max_storage_buffers_per_shader_stage: 4,
            ..Default::default()
        };
        assert!(geometry_refusal(128, 3, &limits).is_none());
        assert!(geometry_refusal(0, 0, &limits).is_some());
        assert!(geometry_refusal(256, 0, &limits).is_some());
        assert!(geometry_refusal(128, 4, &limits).is_some());
        limits.max_compute_workgroup_size_x = 512;
        assert!(geometry_refusal(512, 0, &limits).is_some());
        limits.max_compute_invocations_per_workgroup = 512;
        assert!(geometry_refusal(512, 3, &limits).is_none());
    }

    #[test]
    fn archive_selection_requires_a_usable_format_and_prefers_passthrough() {
        let both = Shaders {
            spirv: Some(b"spv"),
            wgsl: Some(b"wgsl"),
            entries: &[],
        };
        let web = Shaders { spirv: None, ..both };
        let native = Shaders { wgsl: None, ..both };
        for shaders in [&both, &native] {
            assert_eq!(
                archive(true, "probe", shaders).unwrap(),
                (ShaderFormat::Spirv, &b"spv"[..])
            );
        }
        for (passthrough, shaders) in [(true, &web), (false, &web), (false, &both)] {
            assert_eq!(
                archive(passthrough, "probe", shaders).unwrap(),
                (ShaderFormat::Wgsl, &b"wgsl"[..])
            );
        }
        assert!(
            archive(false, "probe", &native)
                .unwrap_err()
                .to_string()
                .contains("`wgsl`")
        );
    }

    #[test]
    fn required_pass_must_fit_before_the_module_loads() {
        use ShaderFormat::{
            Spirv,
            Wgsl,
        };
        let mut limits = wgpu::Limits {
            max_compute_workgroup_size_x: 512,
            max_compute_invocations_per_workgroup: 256,
            ..Default::default()
        };
        let grants = Grants {
            workgroup_bytes: 1024,
            ..Default::default()
        };
        let entry = |workgroup| ShaderEntry {
            name: "required",
            workgroup,
            writable: &[false, true],
            records: &[ShaderRecord {
                version: [1, 4],
                workgroup_bytes: 1024,
                capabilities: &[],
                bf16_mma: None,
                extensions: &[],
                modes: &[],
            }],
            wgsl_workgroup_bytes: Some(1024),
        };
        for format in [Spirv, Wgsl] {
            assert!(format.eligible(&entry(256), &limits, &grants, false));
            assert!(!format.eligible(&entry(512), &limits, &grants, false));
            assert!(!format.eligible(&entry(256), &limits, &Grants::default(), false));
        }
        limits.max_compute_invocations_per_workgroup = 512;
        assert!(Spirv.eligible(&entry(512), &limits, &grants, false));
        let web = ShaderEntry {
            records: &[],
            ..entry(512)
        };
        assert!(Wgsl.eligible(&web, &limits, &grants, false));
        assert!(!Wgsl.eligible(&web, &limits, &Grants::default(), false));
        let native = ShaderEntry {
            wgsl_workgroup_bytes: None,
            ..entry(512)
        };
        let entries = [
            native,
            ShaderEntry {
                name: "translated",
                ..entry(512)
            },
        ];
        assert_eq!(Spirv.index(&entries, native.name), Some(0));
        assert_eq!(Wgsl.index(&entries, native.name), None);
        assert_eq!(Wgsl.index(&entries, "translated"), Some(1));
        assert!(!Wgsl.eligible(&native, &limits, &grants, false));
        // BNB8 has eight views even with its master disabled. A device
        // admitting dense AdamW can still be one packet binding short.
        let mut update = entry(256);
        limits.max_storage_buffers_per_shader_stage = 8;
        update.writable = &[true, true, true, false];
        assert!(Spirv.eligible(&update, &limits, &grants, false));
        update.writable = &[true, true, false, true, true, true, true, true];
        assert!(!Spirv.eligible(&update, &limits, &grants, false));
        limits.max_storage_buffers_per_shader_stage = 9;
        assert!(Spirv.eligible(&update, &limits, &grants, false));
    }

    #[test]
    #[ignore = "requires a reserved Vulkan adapter and CLUMSY_WGPU_GEOMETRY_SHADER naming a baseline U32 map shader"]
    fn native_geometry_refusal_keeps_compatible_siblings_and_skips_subgroup_probe() -> Result<()> {
        let mut runtime = clumsy_runtime::Runtime::builder()
            .backend(clumsy_runtime::Backend::Poll)
            .build()?;
        runtime.block_on(async {
            let selector = std::env::var("CLUMSY_DEVICE").unwrap_or_else(|_| "wgpu".into());
            let arguments = selector
                .strip_prefix("wgpu")
                .and_then(|rest| {
                    if rest.is_empty() {
                        Some("")
                    } else {
                        rest.strip_prefix('(')?.strip_suffix(')')
                    }
                })
                .context("CLUMSY_DEVICE must select wgpu")?;
            let device = Rc::new(Device::open(arguments)?);
            ensure!(device.passthrough, "geometry fixture requires Vulkan passthrough");
            let bytes =
                std::fs::read(std::env::var_os("CLUMSY_WGPU_GEOMETRY_SHADER").context("set the U32 map shader path")?)?;
            let mut tar = tar::Builder::new(libzstd::stream::write::Encoder::new(Vec::new(), 0)?);
            let mut header = tar::Header::new_ustar();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            tar.append_data(&mut header, "compatible.spv", &bytes[..])?;
            tar.append_data(&mut header, "other.spv", &bytes[..])?;
            let archive = Box::leak(tar.into_inner()?.finish()?.into_boxed_slice());
            const BASELINE: &[ShaderRecord] = &[ShaderRecord {
                version: [1, 4],
                workgroup_bytes: 0,
                capabilities: &[],
                bf16_mma: None,
                extensions: &[],
                modes: &[],
            }];
            let good = ShaderEntry {
                name: "compatible",
                workgroup: 64,
                writable: &[true],
                records: BASELINE,
                wgsl_workgroup_bytes: None,
            };
            let limits = device.raw.limits();
            let oversized = limits
                .max_compute_workgroup_size_x
                .min(limits.max_compute_invocations_per_workgroup)
                / 32
                * 32
                + 32;
            const HARDWARE: &[ShaderRecord] = &[ShaderRecord {
                version: [1, 4],
                workgroup_bytes: 0,
                capabilities: &[61, 65],
                bf16_mma: None,
                extensions: &[],
                modes: &[],
            }];
            let mut entries = vec![
                good,
                ShaderEntry { name: "other", ..good },
                ShaderEntry {
                    name: "rejected_0_width",
                    workgroup: oversized,
                    records: HARDWARE,
                    ..good
                },
                ShaderEntry {
                    name: "rejected_1_bindings",
                    writable: Box::leak(
                        vec![false; limits.max_storage_buffers_per_shader_stage as usize].into_boxed_slice(),
                    ),
                    ..good
                },
                ShaderEntry {
                    name: "rejected_2_storage",
                    records: Box::leak(Box::new([ShaderRecord {
                        workgroup_bytes: limits.max_compute_workgroup_storage_size + 16,
                        ..HARDWARE[0]
                    }])),
                    ..good
                },
            ];
            entries.sort_by_key(|entry| entry.name);
            let shaders = Box::leak(Box::new(Shaders {
                entries: Box::leak(entries.into_boxed_slice()),
                spirv: Some(archive),
                wgsl: None,
            }));
            // Refused entries deliberately have no archive members. Their
            // metadata must be rejected before probing or reading their code.
            let loaded = device.module("geometry_fixture", shaders)?;
            assert!(loaded.pipelines.iter().all(|slot| slot.get().is_none()));
            let pipeline = loaded.entry(&device, good.name).await?;
            assert!(Rc::ptr_eq(&pipeline, &loaded.entry(&device, good.name).await?));
            assert_eq!(loaded.pipelines.iter().filter(|slot| slot.get().is_some()).count(), 1);
            let other = loaded.entry(&device, "other").await?;
            assert_eq!(other.entry, "other");
            assert!(!Rc::ptr_eq(&pipeline, &other));
            for (name, reason) in [
                ("rejected_0_width", "workgroup width"),
                ("rejected_1_bindings", "storage-binding limit"),
                ("rejected_2_storage", "workgroup storage"),
            ] {
                let error = loaded
                    .entry(&device, name)
                    .await
                    .err()
                    .context("unsupported sibling was admitted")?;
                ensure!(
                    error.is::<clumsy_kernels::backend::UnsupportedOperation>() && error.to_string().contains(reason),
                    "{error:#}"
                );
            }
            ensure!(
                device.subgroup_order(oversized).is_none() && device.subgroup_order(good.workgroup).is_none(),
                "refused geometry reached the subgroup probe"
            );
            eprintln!(
                "WGPU_GEOMETRY_PASS {} good={} refused_width={oversized}",
                device.raw.adapter_info().name,
                good.name
            );
            device.check_error()
        })
    }

    fn record(
        version: [u8; 2],
        capabilities: &'static [u32],
        extensions: &'static [&'static str],
        modes: &'static [[u32; 2]],
    ) -> ShaderRecord {
        ShaderRecord {
            version,
            workgroup_bytes: 0,
            capabilities,
            extensions,
            bf16_mma: None,
            modes,
        }
    }

    /// A record with native `half` values: the type, its bit pattern, and the
    /// three modes that define 16-bit floats.
    const HALF: ShaderRecord = ShaderRecord {
        version: [1, 4],
        workgroup_bytes: 0,
        capabilities: &[9, 22, 4464, 4466, 4467],
        bf16_mma: None,
        extensions: &[],
        modes: &[[4459, 16], [4461, 16], [4462, 16]],
    };
    const HALF_FEATURES: wgpu::Features = wgpu::Features::SHADER_F16.union(wgpu::Features::SHADER_I16);
    const EVERY_MODE: FloatControls = FloatControls {
        honors: [[true; 3]; 5],
        denormals: Independence::All,
        rounding: Independence::All,
    };

    #[test]
    fn a_record_runs_only_where_the_device_grants_what_its_spirv_declares() {
        let grants = |features| Grants {
            features,
            ..Default::default()
        };
        let (none, all) = (grants(wgpu::Features::empty()), grants(wgpu::Features::all()));
        assert_eq!(refusal(&record([1, 4], &[], &[], &[]), &none), None);
        assert!(refusal(&record([1, 6], &[], &[], &[]), &all).unwrap().contains("1.6"));
        let wide = record([1, 5], &[10, 11], &[], &[]);
        assert!(
            refusal(&wide, &grants(wgpu::Features::SHADER_F64))
                .unwrap()
                .contains("SHADER_INT64")
        );
        assert_eq!(
            refusal(
                &wide,
                &grants(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64)
            ),
            None
        );
        // Neither an 8-bit integer capability nor an extension has a WGPU switch.
        assert!(
            refusal(&record([1, 4], &[39], &[], &[]), &all)
                .unwrap()
                .contains("capability 39")
        );
        let extended = record([1, 4], &[], &["SPV_KHR_16bit_storage"], &[]);
        assert!(refusal(&extended, &all).unwrap().contains("SPV_KHR_16bit_storage"));
    }

    #[test]
    fn cooperative_matrix_needs_a_matching_logical_grant_and_whole_subgroups() {
        const MATRIX: ShaderRecord = ShaderRecord {
            version: [1, 4],
            workgroup_bytes: 2048,
            capabilities: &[39, 61, 5116, 5118, 5345, 6022],
            extensions: &[
                "SPV_KHR_bfloat16",
                "SPV_KHR_cooperative_matrix",
                "SPV_KHR_vulkan_memory_model",
            ],
            bf16_mma: Some([16, 16, 16]),
            modes: &[],
        };
        let mut entry = ShaderEntry {
            name: "matrix",
            workgroup: 64,
            writable: &[],
            records: &[MATRIX],
            wgsl_workgroup_bytes: None,
        };
        let mut grants = Grants {
            workgroup_bytes: 2048,
            subgroups: Subgroups {
                operations: 1,
                smallest: 32,
            },
            features: wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
            ..Default::default()
        };
        assert!(granted(&entry, &grants, true).is_err());
        let grant = MatrixGrant {
            shape: [16, 16, 16],
            subgroup_size: 64,
            int8: true,
        };
        grants.bf16_mma = Some(MatrixGrant {
            shape: [16, 16, 8],
            ..grant
        });
        assert!(granted(&entry, &grants, true).is_err());
        grants.bf16_mma = Some(grant);
        assert_eq!(granted(&entry, &grants, false), Ok(0));
        entry.workgroup = 32;
        assert!(granted(&entry, &grants, true).is_err());
        grants.features = wgpu::Features::empty();
        assert!(refusal(&MATRIX, &grants).is_some());
        grants.features = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        assert!(
            refusal(
                &ShaderRecord {
                    extensions: &["SPV_unknown"],
                    ..MATRIX
                },
                &grants
            )
            .is_some()
        );
        grants.bf16_mma = Some(MatrixGrant { int8: false, ..grant });
        assert!(refusal(&MATRIX, &grants).unwrap().contains("capability 39"));
    }

    #[test]
    fn float_control_modes_need_a_driver_that_honors_them() {
        let grants = |float_controls| Grants {
            features: HALF_FEATURES,
            float_controls,
            ..Default::default()
        };
        let refused = |record: &ShaderRecord, float_controls| refusal(record, &grants(float_controls)).unwrap();
        assert_eq!(refusal(&HALF, &grants(EVERY_MODE)), None);
        assert!(refused(&HALF, FloatControls::default()).contains("DenormPreserve for no float width"));
        let mut controls = EVERY_MODE;
        controls.honors[3][0] = false;
        assert!(refused(&HALF, controls).contains("RoundingModeRTE for 16-bit"));
        // A capability without a mode still needs a driver that honors the
        // mode for some width; the type still needs its feature.
        let bare = record([1, 4], &[4464, 4468], &[], &[]);
        assert!(refused(&bare, FloatControls::default()).contains("DenormPreserve for no float width"));
        let mut controls = FloatControls::default();
        (controls.honors[0][2], controls.honors[4][1]) = (true, true);
        assert_eq!(refusal(&bare, &grants(controls)), None);
        let half_only = Grants {
            features: wgpu::Features::SHADER_F16,
            float_controls: EVERY_MODE,
            ..Default::default()
        };
        assert!(refusal(&HALF, &half_only).unwrap().contains("SHADER_I16"));

        // 32-bit floats apart is enough for a record without 64-bit ones.
        let mut controls = EVERY_MODE;
        (controls.denormals, controls.rounding) = (Independence::Only32, Independence::Only32);
        assert_eq!(refusal(&HALF, &grants(controls)), None);
        controls.rounding = Independence::None;
        assert!(refused(&HALF, controls).contains("one rounding mode for 16-bit and 32-bit"));
        (controls.denormals, controls.rounding) = (Independence::None, Independence::All);
        assert!(refused(&HALF, controls).contains("one denormal mode for 16-bit and 32-bit"));
        // The same mode on every width the module computes in satisfies a
        // driver that ties them all.
        let uniform = record([1, 4], &[9, 22, 4467], &[], &[[4462, 16], [4462, 32]]);
        controls.rounding = Independence::None;
        assert_eq!(refusal(&uniform, &grants(controls)), None);
        // With 64-bit floats in the module, a driver that only sets 32-bit
        // ones apart ties them to the 16-bit ones.
        let wide = Grants {
            features: HALF_FEATURES | wgpu::Features::SHADER_F64,
            float_controls: FloatControls {
                rounding: Independence::Only32,
                ..EVERY_MODE
            },
            ..Default::default()
        };
        let both = record([1, 4], &[9, 10, 22, 4467], &[], &[[4462, 16]]);
        assert!(
            refusal(&both, &wide)
                .unwrap()
                .contains("one rounding mode for 16-bit and 64-bit")
        );

        // Another mode, or a width no float has, is not granted.
        for modes in [&[[11, 0]], &[[4462, 8]]] {
            let reason = refused(&record([1, 4], &[], &[], modes), EVERY_MODE);
            assert!(reason.contains("execution mode"), "{reason}");
        }
    }

    #[test]
    fn an_entry_runs_its_first_granted_record() {
        let entry = |records| ShaderEntry {
            name: "probe",
            workgroup: 64,
            writable: &[],
            records,
            wgsl_workgroup_bytes: None,
        };
        const PORTABLE: ShaderRecord = ShaderRecord {
            version: [1, 4],
            workgroup_bytes: 0,
            capabilities: &[],
            bf16_mma: None,
            extensions: &[],
            modes: &[],
        };
        const NEWER: ShaderRecord = ShaderRecord {
            version: [1, 6],
            ..PORTABLE
        };
        const PACKED: ShaderRecord = ShaderRecord {
            capabilities: &[6018, 6019],
            extensions: &["SPV_KHR_integer_dot_product"],
            ..PORTABLE
        };
        let mut dot = Grants::default();
        let product = entry(&[PACKED, PORTABLE]);
        assert_eq!(granted(&product, &dot, false), Ok(1));
        dot.packed_dot4 = true;
        assert_eq!(granted(&product, &dot, false), Ok(0));
        assert!(refusal(&record([1, 4], &[6017, 6019], PACKED.extensions, &[]), &dot).is_some());
        let native = Grants {
            features: HALF_FEATURES,
            float_controls: EVERY_MODE,
            ..Default::default()
        };
        const TILE: ShaderRecord = ShaderRecord {
            workgroup_bytes: 48 * 1024,
            ..PORTABLE
        };
        let mut device = Grants {
            workgroup_bytes: 32 * 1024,
            ..Default::default()
        };
        let tiles = entry(&[TILE, PORTABLE]);
        assert_eq!(granted(&tiles, &device, false), Ok(1));
        assert!(granted(&entry(&[TILE]), &device, false).unwrap_err().contains("49152"));
        device.workgroup_bytes = TILE.workgroup_bytes;
        assert_eq!(granted(&tiles, &device, false), Ok(0));
        let both = entry(&[HALF, PORTABLE]);
        assert_eq!(granted(&both, &native, false), Ok(0));
        assert_eq!(granted(&both, &Grants::default(), false), Ok(1));
        // An entry with one record reports its reason alone.
        let reason = granted(&entry(&[HALF]), &Grants::default(), false).unwrap_err();
        assert!(reason.starts_with("this device does not grant"), "{reason}");
        let reason = granted(&entry(&[HALF, NEWER]), &Grants::default(), false).unwrap_err();
        assert!(
            reason.starts_with("record 0: this device does not grant") && reason.contains("; record 1: its SPIR-V"),
            "{reason}"
        );
        assert_eq!(member("probe", 0), "probe");
        assert_eq!(member("probe", 2), "probe.2");
    }

    #[test]
    fn hardware_record_requires_complete_logical_subgroups_in_order() {
        // Subgroup basics, ballot and shuffle, as SPIR-V capabilities and as
        // `VkSubgroupFeatureFlags`.
        const HARDWARE: ShaderRecord = ShaderRecord {
            version: [1, 4],
            workgroup_bytes: 0,
            capabilities: &[61, 64, 65],
            bf16_mma: None,
            extensions: &[],
            modes: &[],
        };
        const OPERATIONS: u32 = 0b1_1001;
        let grants = |operations, smallest| Grants {
            subgroups: Subgroups { operations, smallest },
            ..Grants::default()
        };
        // A 64-lane hardware subgroup holds two logical subgroups.
        assert_eq!(refusal(&HARDWARE, &grants(OPERATIONS, 32)), None);
        assert_eq!(refusal(&HARDWARE, &grants(OPERATIONS, 64)), None);
        let refused = |record: &ShaderRecord, grants| refusal(record, &grants).unwrap();
        assert!(refused(&HARDWARE, Grants::default()).contains("no basic subgroup operations"));
        assert!(refused(&HARDWARE, grants(0b1001, 32)).contains("no shuffle subgroup operations"));
        for narrow in [0, 8, 16, 48] {
            let reason = refused(&HARDWARE, grants(OPERATIONS, narrow));
            assert!(reason.contains(&format!("can hold {narrow} invocations")), "{reason}");
        }
        // Each further operation has its own bit, and quad operations none.
        let vote = record([1, 4], &[61, 62], &[], &[]);
        assert!(refused(&vote, grants(OPERATIONS, 32)).contains("no vote subgroup operations"));
        assert_eq!(refusal(&vote, &grants(OPERATIONS | 0b10, 32)), None);
        let quad = record([1, 4], &[61, 68], &[], &[]);
        assert!(refused(&quad, grants(u32::MAX, 32)).contains("capability 68"));

        // The grants do not say which invocations a subgroup holds: a record
        // using hardware operations also needs the lane order check.
        const PORTABLE: ShaderRecord = ShaderRecord {
            capabilities: &[],
            ..HARDWARE
        };
        let entry = |records| ShaderEntry {
            name: "probe",
            workgroup: 64,
            writable: &[],
            records,
            wgsl_workgroup_bytes: None,
        };
        let device = grants(OPERATIONS, 32);
        assert_eq!(granted(&entry(&[HARDWARE]), &device, true), Ok(0));
        let reason = granted(&entry(&[HARDWARE]), &device, false).unwrap_err();
        assert!(
            reason.contains("a workgroup of 64 invocations as whole 32-lane logical subgroups"),
            "{reason}"
        );
        assert_eq!(granted(&entry(&[HARDWARE, PORTABLE]), &device, false), Ok(1));
        assert_eq!(granted(&entry(&[HARDWARE, PORTABLE]), &Grants::default(), true), Ok(1));
        // A module may leave `GroupNonUniform` to the operations that imply it.
        const IMPLIED: ShaderRecord = ShaderRecord {
            capabilities: &[64, 65],
            ..HARDWARE
        };
        assert_eq!(granted(&entry(&[IMPLIED, PORTABLE]), &device, true), Ok(0));
        assert_eq!(granted(&entry(&[IMPLIED, PORTABLE]), &device, false), Ok(1));
        // A record without subgroup operations asks nothing of the order.
        assert_eq!(granted(&entry(&[PORTABLE]), &Grants::default(), false), Ok(0));
    }

    #[test]
    fn layouts_bind_each_view_then_a_read_only_packet() {
        let read_only: Vec<_> = bindings(&[false, true])
            .map(|entry| match entry.ty {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    ..
                } => (entry.binding, read_only),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(read_only, [(0, true), (1, false), (2, true)]);
    }

    #[test]
    fn archives_that_are_not_zstd_tar_are_rejected() {
        assert!(members(b"", "spv").is_err());
        assert!(members(b"not a zstd frame", "spv").is_err());
        // An empty zstd frame holds no tar members.
        assert!(
            members(&[0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x00, 0x01, 0x00, 0x00], "spv")
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn shader_archives_decode_default_and_distribution_frames() {
        for distribution in [false, true] {
            let mut encoder =
                libzstd::stream::write::Encoder::new(Vec::new(), if distribution { 22 } else { 0 }).unwrap();
            encoder.long_distance_matching(distribution).unwrap();
            if distribution {
                encoder.window_log(27).unwrap();
            }
            let mut tar = tar::Builder::new(encoder);
            let payload = b"shader member bytes";
            let mut header = tar::Header::new_ustar();
            header.set_size(payload.len() as u64);
            header.set_mode(0o644);
            tar.append_data(&mut header, "probe.spv", &payload[..]).unwrap();
            let bytes = tar.into_inner().unwrap().finish().unwrap();
            let decoded = members(&bytes, "spv").unwrap();
            assert_eq!(decoded.len(), 1);
            assert_eq!(&*decoded["probe"], payload);
            assert!(members(&bytes, "wgsl").is_err());
        }
    }

    #[test]
    fn embedded_bytes_must_be_a_whole_spirv_module() {
        let module: Vec<u8> = [0x0723_0203u32, 0x0001_0500, 0, 1, 0, 0x0002_0011, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(spirv_words(&module).unwrap().len(), 7);
        assert!(spirv_words(&module[..module.len() - 1]).is_err());
        assert!(spirv_words(&module[4..]).is_err());
    }
}
