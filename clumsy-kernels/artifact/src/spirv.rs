//! Author-side Rust bitcode to portable compute shaders.
//!
//! Rust's WASM32 layout is retained until pointer-bearing Rust objects have
//! disappeared. Resource roots, memory legalization and representation checks
//! use LLVM APIs in the embedded pass, never the spelling of printed Rust IR.
mod discovery;
pub(crate) mod verify;

use crate::toolchain::{
    capture,
    compile_plugin,
    llvm_config,
    llvm_flags,
    llvm_major,
    pooled,
    publish_changed,
    tool,
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clap::{
    Args,
    ValueEnum,
};
use naga::valid::{
    Capabilities,
    TypeFlags,
    ValidationFlags,
    Validator,
};
use sha2::{
    Digest,
    Sha256,
};
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    env,
    fs,
    path::{
        Path,
        PathBuf,
    },
    process::Command,
};

const DONOR: &str = "wasm32-unknown-unknown";
const SHADER: &str = "spirv-unknown-vulkan1.2-compute";
// WebGPU's default dispatch limit; the entry enforces this profile explicitly.
const MAX_WORKGROUPS_PER_DIMENSION: u32 = 65_535;
/// The inline cost up to which LLVM folds a callee into its caller, far above
/// LLVM's default. Packet decoding can be on a cold branch after admission;
/// both call-site limits must expose resource bindings captured from the caller.
/// Explicitly outlined or recursive helpers can still survive and be refused.
const INLINE_THRESHOLDS: [&str; 2] = ["-inline-threshold=100000", "-inline-cold-callsite-threshold=100000"];
// A logical storage binding has no address relative to a different binding.
// Keep vectorization when statically legal, but never version a loop by
// comparing physical pointers, before or after resource introduction.
const STATIC_VECTOR_ALIASING: &str = "-vectorize-memory-check-threshold=0";

/// How ordinary 64-bit integers are represented in published shader records.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Int64Policy {
    /// Lower to U32 words without requiring native Int64 arithmetic.
    #[default]
    Software,
    /// Allow native Int64 in the preferred record, with a software fallback when available.
    Native,
}

impl Int64Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Native => "native",
        }
    }

    fn preferred(self) -> &'static str {
        match self {
            Self::Software => "float16;subgroup;float64",
            Self::Native => "float16;int64;subgroup;float64",
        }
    }
}

#[derive(Args, Clone, Debug)]
pub struct BuildSpirv {
    /// Manifest containing a no_std library and zero-argument shader exports.
    #[arg(long)]
    pub manifest_path: Option<PathBuf>,
    /// Workspace package; required for a virtual workspace manifest.
    #[arg(short = 'p', long)]
    pub package: Option<String>,
    /// Diagnostic export filter. By default discover every source-eligible
    /// #[kernel] wrapper; explicit raw zero-argument exports are also accepted.
    #[arg(long, value_delimiter = ',')]
    pub entry: Vec<String>,
    /// Workgroup dimensions for entries without a source-owned fixed shape,
    /// with at most 1024 invocations.
    /// The runtime must also admit the compiled size against the selected device.
    #[arg(long, value_delimiter = ',', num_args = 1, default_value = "64,1,1")]
    pub workgroup_size: Vec<u32>,
    /// Workgroup dimensions of one export, as `ENTRY=X,Y,Z`, in place of the
    /// shared ones. Repeat it for each such export. A source-owned fixed shape
    /// cannot be overridden.
    #[arg(long, value_name = "ENTRY=X,Y,Z", value_parser = EntryWorkgroup::parse)]
    pub entry_workgroup_size: Vec<EntryWorkgroup>,
    /// Raw output directory; standalone defaults to artifacts, module builds to their working directory.
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Cargo outputs, cached lowering plugin, LLVM intermediates and diagnostic logs.
    #[arg(long)]
    pub target_dir: Option<PathBuf>,
    #[arg(long)]
    pub toolchain: Option<String>,
    /// Features of the selected device package; defaults are disabled.
    #[arg(long, value_delimiter = ',')]
    pub features: Vec<String>,
    /// U64/I64 representation; floating-point and subgroup capabilities remain independent.
    #[arg(long, value_enum, default_value = "software")]
    pub int64: Int64Policy,
    #[arg(long)]
    pub locked: bool,
    #[arg(long)]
    pub offline: bool,
    /// Shared budget for donors, Cargo and entry lowering, capped by CPUs and CARGO_BUILD_JOBS.
    #[arg(long)]
    pub jobs: Option<usize>,
    /// Also publish the entries in `--out-dir` as this module's SPIR-V and
    /// WGSL archives with their receipt, the form `ModuleBuilder::shaders` embeds.
    #[arg(long)]
    pub name: Option<String>,
    /// Verify the published SPIR-V bytes and receipts, including reused records.
    #[arg(long)]
    pub verify: bool,
}

/// One export's own workgroup dimensions: a kernel whose workers each own a
/// fixed part of a tile runs only in the workgroup it was written for.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntryWorkgroup {
    pub entry: Box<str>,
    pub size: Box<[u32]>,
}
impl EntryWorkgroup {
    fn parse(text: &str) -> Result<Self> {
        let (entry, size) = text.split_once('=').context("expected ENTRY=X,Y,Z")?;
        Ok(Self {
            entry: entry.into(),
            size: size
                .split(',')
                .map(|dimension| dimension.parse().context("a workgroup dimension is a number"))
                .collect::<Result<_>>()?,
        })
    }
}

pub struct BuiltSpirv {
    pub entry: String,
    /// The entry's SPIR-V modules, most native first; see [`BuiltRecord`].
    pub records: Vec<BuiltRecord>,
    /// The WGSL translation of the last record, when it has one.
    pub wgsl: Option<PathBuf>,
    pub receipt: PathBuf,
    pub workgroup_size: [u32; 3],
    /// Every storage binding the shader declares: its views, then the packet.
    /// Each record declares the same ones.
    pub bindings: Vec<ShaderBinding>,
}

/// Loose files and archive members use the same preference order.
pub(crate) fn member(entry: &str, index: usize) -> String {
    match index {
        0 => format!("{entry}.spv"),
        later => format!("{entry}.{later}.spv"),
    }
}

/// One SPIR-V module of an entry. A shader that asks nothing optional of a
/// device is its entry's only record. Otherwise the records run from the one
/// that uses the most device capabilities to the one that uses the fewest,
/// and a device runs the first whose requirements it grants.
pub struct BuiltRecord {
    pub spirv: PathBuf,
    pub requirements: ShaderRequirements,
}

/// What an entry's SPIR-V asks of a device. A loader compares it with what
/// the device grants; the builder publishes whatever LLVM's shader backend
/// emits and SPIRV-Tools validates.
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShaderRequirements {
    /// SPIR-V version, major then minor.
    pub version: [u8; 2],
    /// Static workgroup bytes, each variable rounded up to 16 bytes.
    pub workgroup_bytes: u32,
    /// `OpCapability` enumerants other than `Shader`, ascending.
    pub capabilities: Vec<u32>,
    /// `OpExtension` names, ascending.
    pub extensions: Vec<String>,
    /// Non-saturating subgroup BF16 × BF16 + F32 → F32, in M, N, K order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bf16_mma: Option<[u32; 3]>,
    /// `OpExecutionMode` declarations other than the workgroup size,
    /// ascending: the mode, then its first operand, or zero when it has none.
    pub modes: Vec<[u32; 2]>,
}
impl ShaderRequirements {
    /// Whether a different lowering could avoid optional shader features.
    /// Device limits, including workgroup storage, are checked separately.
    pub fn optional(&self) -> bool {
        !(self.capabilities.is_empty() && self.extensions.is_empty() && self.modes.is_empty())
    }
}

/// Lowercase hexadecimal SHA-256, as receipts record it.
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Physical storage access reflected from the emitted shader, not inferred
/// from the logical dtype or the host's intended use of a resource.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingAccess {
    Read,
    ReadWrite,
}

/// A descriptor used by the emitted portable shader. Runtime codecs must agree
/// with these declarations; multiple read-only bindings may share one buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ShaderBinding {
    pub group: u32,
    pub binding: u32,
    pub access: BindingAccess,
}

/// The requirements and storage bindings a SPIR-V module declares, read from
/// its own instructions. A buffer is read-only when the module says so: its
/// variable, or every member of its block, is `NonWritable`.
fn reflect(bytes: &[u8]) -> Result<(ShaderRequirements, Vec<ShaderBinding>)> {
    use std::collections::{
        BTreeMap,
        BTreeSet,
    };
    const MAGIC: u32 = 0x0723_0203;
    const SHADER: u32 = 1;
    const WORKGROUP: u32 = 4;
    const STORAGE_BUFFER: u32 = 12;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    const NON_WRITABLE: u32 = 24;
    const LOCAL_SIZE: u32 = 17;
    let (words, rest) = bytes.as_chunks::<4>();
    let word = |at: usize| u32::from_le_bytes(words[at]);
    ensure!(
        rest.is_empty() && words.len() >= 5 && word(0) == MAGIC,
        "generated SPIR-V has no module header"
    );
    let mut requirements = ShaderRequirements {
        version: [(word(1) >> 16) as u8, (word(1) >> 8) as u8],
        ..Default::default()
    };
    let (mut sets, mut slots) = (BTreeMap::new(), BTreeMap::new());
    let (mut read_only, mut read_only_members) = (BTreeSet::new(), BTreeMap::<u32, BTreeSet<u32>>::new());
    let (mut members, mut pointees, mut variables) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
    let (mut words32, mut lengths, mut arrays) = (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
    let (mut bf16, mut f32) = (None, None);
    let mut matrices = [None; 3];
    let mut multiply = false;
    let mut at = 5;
    while at < words.len() {
        let count = (word(at) >> 16) as usize;
        ensure!(
            count > 0 && at + count <= words.len(),
            "generated SPIR-V has a truncated instruction at word {at}"
        );
        match (word(at) & 0xffff, count) {
            // OpExtension: a NUL-terminated name in little-endian words.
            (10, 2..) => {
                let name: Vec<u8> = words[at + 1..at + count]
                    .iter()
                    .flatten()
                    .copied()
                    .take_while(|byte| *byte != 0)
                    .collect();
                requirements.extensions.push(String::from_utf8(name)?);
            }
            // OpExecutionMode: the entry point, the mode and its operands.
            (16, 3..) if word(at + 2) != LOCAL_SIZE => {
                let operand = if count > 3 { word(at + 3) } else { 0 };
                requirements.modes.push([word(at + 2), operand]);
            }
            // OpCapability.
            (17, 2) if word(at + 1) != SHADER => requirements.capabilities.push(word(at + 1)),
            // Workgroup storage is always a fixed array of 32-bit words.
            // OpTypeInt, OpConstant and OpTypeArray precede their uses.
            (21, 4) if word(at + 2) == 32 => drop(words32.insert(word(at + 1))),
            (43, 4) if words32.contains(&word(at + 1)) => drop(lengths.insert(word(at + 2), word(at + 3))),
            // OpTypeFloat and OpTypeCooperativeMatrixKHR. Admit one fixed
            // subgroup operation per module, never a spec-dependent tuple.
            (22, 4) if word(at + 2) == 16 && word(at + 3) == 0 => bf16 = Some(word(at + 1)),
            (22, 3) if word(at + 2) == 32 => f32 = Some(word(at + 1)),
            (4456, 7) => {
                let constant = |i: usize| {
                    lengths
                        .get(&word(at + i))
                        .copied()
                        .context("matrix operand is not constant")
                };
                ensure!(constant(3)? == 3, "matrix scope is not Subgroup");
                let usage = constant(6)? as usize;
                let shape = [constant(4)?, constant(5)?];
                let component = if usage == 2 { f32 } else { bf16 };
                ensure!(
                    component == Some(word(at + 2)),
                    "expected BF16 operands and F32 accumulator"
                );
                let slot = matrices.get_mut(usage).context("unknown cooperative matrix use")?;
                ensure!(slot.is_none_or(|previous| previous == shape), "mixed matrix shapes");
                *slot = Some(shape);
            }
            // OpCooperativeMatrixMulAddKHR. Validation ties its three roles
            // and result to the declared types; reject all optional flags.
            (4459, _) => {
                ensure!(
                    count == 6 || count == 7 && word(at + 6) == 0,
                    "unsupported matrix operands"
                );
                multiply = true;
            }
            (28, 4) if words32.contains(&word(at + 2)) => {
                if let Some(&len) = lengths.get(&word(at + 3)) {
                    arrays.insert(word(at + 1), len);
                }
            }
            // OpTypeStruct, OpTypePointer and OpVariable.
            (30, 2..) => drop(members.insert(word(at + 1), count - 2)),
            (32, 4) => drop(pointees.insert(word(at + 1), word(at + 3))),
            (59, 4..) => variables.push((word(at + 2), word(at + 1), word(at + 3))),
            // OpDecorate and OpMemberDecorate.
            (71, 4) if word(at + 2) == BINDING => drop(slots.insert(word(at + 1), word(at + 3))),
            (71, 4) if word(at + 2) == DESCRIPTOR_SET => drop(sets.insert(word(at + 1), word(at + 3))),
            (71, 3) if word(at + 2) == NON_WRITABLE => drop(read_only.insert(word(at + 1))),
            (72, 4) if word(at + 3) == NON_WRITABLE => {
                read_only_members.entry(word(at + 1)).or_default().insert(word(at + 2));
            }
            _ => {}
        }
        at += count;
    }
    if multiply || matrices.iter().any(Option::is_some) {
        let [Some([m, k]), Some([inner, n]), Some(output)] = matrices else {
            anyhow::bail!("incomplete cooperative matrix operation");
        };
        ensure!(
            multiply && inner == k && output == [m, n],
            "inconsistent cooperative matrix operation"
        );
        requirements.bf16_mma = Some([m, n, k]);
    }
    requirements.capabilities.sort_unstable();
    requirements.capabilities.dedup();
    requirements.extensions.sort_unstable();
    requirements.extensions.dedup();
    requirements.modes.sort_unstable();
    requirements.modes.dedup();
    let mut bindings = Vec::new();
    for (variable, pointer, class) in variables {
        if class == WORKGROUP {
            let words = pointees
                .get(&pointer)
                .and_then(|ty| arrays.get(ty))
                .context("workgroup variable is not a fixed array of 32-bit words")?;
            requirements.workgroup_bytes = words
                .div_ceil(4)
                .checked_mul(16)
                .and_then(|bytes| requirements.workgroup_bytes.checked_add(bytes))
                .context("workgroup storage size overflow")?;
        }
        let Some(&binding) = slots.get(&variable) else {
            continue;
        };
        ensure!(class == STORAGE_BUFFER, "shader descriptors must be storage buffers");
        let group = *sets
            .get(&variable)
            .context("a bound shader variable names no descriptor set")?;
        let block = pointees
            .get(&pointer)
            .context("a bound shader variable has no pointer type")?;
        let fields = members.get(block).copied().unwrap_or(0);
        let frozen = read_only.contains(&variable)
            || (fields > 0
                && read_only_members
                    .get(block)
                    .is_some_and(|frozen| frozen.len() == fields));
        bindings.push(ShaderBinding {
            group,
            binding,
            access: if frozen {
                BindingAccess::Read
            } else {
                BindingAccess::ReadWrite
            },
        });
    }
    bindings.sort_unstable_by_key(|binding| (binding.group, binding.binding));
    Ok((requirements, bindings))
}

/// Validate the emitted WGSL and read its layout independently of SPIR-V.
fn storage_bindings(module: &naga::Module) -> Result<Vec<ShaderBinding>> {
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .context("validate emitted WGSL")?;
    let mut bindings = Vec::new();
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = &variable.binding else {
            continue;
        };
        let naga::AddressSpace::Storage { access } = variable.space else {
            anyhow::bail!("portable shader descriptors must be storage buffers");
        };
        let access = if access == naga::StorageAccess::LOAD {
            // Naga accepts read-only atomicLoad, but atomic-containing types
            // (which lack COPY) require read_write even without a store.
            ensure!(
                info[variable.ty].contains(TypeFlags::COPY),
                "portable atomic storage requires read_write"
            );
            BindingAccess::Read
        } else if access.contains(naga::StorageAccess::STORE) {
            BindingAccess::ReadWrite
        } else {
            anyhow::bail!("unsupported portable storage access {access:?}");
        };
        bindings.push(ShaderBinding {
            group: binding.group,
            binding: binding.binding,
            access,
        });
    }
    bindings.sort_unstable_by_key(|binding| (binding.group, binding.binding));
    Ok(bindings)
}

impl BuildSpirv {
    pub(crate) fn workers(&self) -> Result<usize> {
        let limit = crate::image_build::worker_limit()?;
        Ok(self.jobs.unwrap_or(limit).clamp(1, limit))
    }

    fn command(&self, program: impl AsRef<std::ffi::OsStr>, root: &Path) -> Command {
        let mut command = Command::new(program);
        command.current_dir(root);
        if let Some(toolchain) = &self.toolchain {
            command.env("RUSTUP_TOOLCHAIN", toolchain);
        }
        command
    }

    fn cargo(&self, root: &Path) -> Command {
        let mut command = self.command(tool("CARGO", "cargo"), root);
        command.arg("-Zbindeps");
        command
    }

    fn resolution(&self, command: &mut Command) {
        if self.locked {
            command.arg("--locked");
        }
        if self.offline {
            command.arg("--offline");
        }
    }
}

fn symbol(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && name != "main"
}

fn workgroup(dimensions: &[u32]) -> Result<[u32; 3]> {
    let [x, y, z]: [u32; 3] = dimensions.try_into().context("a workgroup size is X,Y,Z")?;
    ensure!(
        x > 0 && y > 0 && z > 0 && x <= 1024 && y <= 1024 && z <= 64,
        "workgroup dimensions exceed the shader build profile"
    );
    ensure!(
        u64::from(x) * u64::from(y) * u64::from(z) <= 1024,
        "shader workgroups allow at most 1024 invocations"
    );
    Ok([x, y, z])
}

fn glue(entry: &str, layout: &str, [x, y, z]: [u32; 3]) -> String {
    format!(
        r#"target datalayout = {layout:?}
target triple = "{SHADER}"
declare void @{entry}()
declare i32 @__clumsy_spv_num_workgroups_x()
declare i32 @__clumsy_spv_num_workgroups_y()
declare i32 @__clumsy_spv_num_workgroups_z()
define void @main() #0 {{
  %groups_x = call i32 @__clumsy_spv_num_workgroups_x()
  %groups_y = call i32 @__clumsy_spv_num_workgroups_y()
  %groups_z = call i32 @__clumsy_spv_num_workgroups_z()
  %x_minus_one = sub i32 %groups_x, 1
  %y_minus_one = sub i32 %groups_y, 1
  %z_minus_one = sub i32 %groups_z, 1
  %valid_x = icmp ult i32 %x_minus_one, {MAX_WORKGROUPS_PER_DIMENSION}
  %valid_y = icmp ult i32 %y_minus_one, {MAX_WORKGROUPS_PER_DIMENSION}
  %valid_z = icmp ult i32 %z_minus_one, {MAX_WORKGROUPS_PER_DIMENSION}
  %valid_xy = and i1 %valid_x, %valid_y
  %valid = and i1 %valid_xy, %valid_z
  br i1 %valid, label %work, label %done
work:
  call void @{entry}()
  br label %done
done:
  ret void
}}
define i32 @__clumsy_spv_workgroup_size_x() alwaysinline {{ ret i32 {x} }}
define i32 @__clumsy_spv_workgroup_size_y() alwaysinline {{ ret i32 {y} }}
define i32 @__clumsy_spv_workgroup_size_z() alwaysinline {{ ret i32 {z} }}
attributes #0 = {{ "hlsl.shader"="compute" "hlsl.numthreads"="{x},{y},{z}" }}
"#
    )
}

/// SPIR-V instructions whose signed meaning Naga's frontend does not keep.
///
/// LLVM's shader encoder declares every integer unsigned, and Naga takes an
/// integer operation's signedness from its types rather than its opcode, so
/// each of these would compute its U32 meaning. The `clumsy-spirv-signed-ops`
/// stage rewrites the LLVM operations that encode as them; this list also
/// covers anything code generation or SPIRV-Tools forms afterwards.
const SIGNED_INSTRUCTIONS: [(u32, &str); 9] = [
    (110, "OpConvertFToS"),
    (111, "OpConvertSToF"),
    (114, "OpSConvert"),
    (135, "OpSDiv"),
    (138, "OpSRem"),
    (139, "OpSMod"),
    (202, "OpBitFieldSExtract"),
    (236, "OpAtomicSMin"),
    (238, "OpAtomicSMax"),
];
/// GLSL.std.450 extended instructions with the same signedness problem.
const SIGNED_GLSL_INSTRUCTIONS: [(u32, &str); 6] = [
    (5, "SAbs"),
    (7, "SSign"),
    (39, "SMin"),
    (42, "SMax"),
    (45, "SClamp"),
    (74, "FindSMsb"),
];
/// Float comparisons whose NaN result the WGPU path does not keep. Naga's
/// frontend writes the unordered forms as the ordered WGSL operators and both
/// not-equal forms as `!=`, which WGPU's Vulkan backend compiles back to the
/// ordered not-equal. The `clumsy-spirv-float-compares` stage rewrites the
/// LLVM predicates that encode as them.
const MISREAD_COMPARISONS: [(u32, &str); 7] = [
    (181, "OpFUnordEqual"),
    (182, "OpFOrdNotEqual"),
    (183, "OpFUnordNotEqual"),
    (185, "OpFUnordLessThan"),
    (187, "OpFUnordGreaterThan"),
    (189, "OpFUnordLessThanEqual"),
    (191, "OpFUnordGreaterThanEqual"),
];

#[derive(Debug)]
struct WgslInput {
    bytes: Box<[u8]>,
    prune_constants: bool,
}

/// Naga cannot import OpUMulExtended. Keep the wrapping low product and
/// compute the high word from 16-bit limbs, as in LLVM's upperProductWord.
/// A limb product plus one limb of carry fits in a single U32.
fn product_words(
    lowered: &mut Vec<u32>,
    fresh: &mut impl FnMut() -> Result<u32>,
    uint: u32,
    [half, mask]: [u32; 2],
    x: u32,
    y: u32,
) -> Result<[u32; 2]> {
    const I_ADD: u32 = 128;
    const I_MUL: u32 = 132;
    const SHIFT_RIGHT_LOGICAL: u32 = 194;
    const BITWISE_AND: u32 = 199;
    let mut emit = |opcode, a, b| -> Result<u32> {
        let id = fresh()?;
        lowered.extend([(5 << 16) | opcode, uint, id, a, b]);
        Ok(id)
    };
    let low = emit(I_MUL, x, y)?;
    let xl = emit(BITWISE_AND, x, mask)?;
    let xh = emit(SHIFT_RIGHT_LOGICAL, x, half)?;
    let yl = emit(BITWISE_AND, y, mask)?;
    let yh = emit(SHIFT_RIGHT_LOGICAL, y, half)?;

    let ll = emit(I_MUL, xl, yl)?;
    let hl = emit(I_MUL, xh, yl)?;
    let lh = emit(I_MUL, xl, yh)?;
    let hh = emit(I_MUL, xh, yh)?;
    let carry = emit(SHIFT_RIGHT_LOGICAL, ll, half)?;
    let middle = emit(I_ADD, hl, carry)?;
    let remainder = emit(BITWISE_AND, middle, mask)?;
    let cross = emit(I_ADD, lh, remainder)?;
    let carry1 = emit(SHIFT_RIGHT_LOGICAL, middle, half)?;
    let carry2 = emit(SHIFT_RIGHT_LOGICAL, cross, half)?;
    let carries = emit(I_ADD, carry1, carry2)?;
    let high = emit(I_ADD, hh, carries)?;
    Ok([low, high])
}

/// An address computed inside a loop may dominate a later memory operation
/// even though its defining expression is out of scope in WGSL. Naga spills
/// such expressions to function variables, which cannot hold pointers. Repeat
/// the access chain at the use instead. The generated arrays are variables,
/// so only the original integer indices may need spills. Never repeat or
/// move the memory operation itself.
#[derive(Default)]
struct LoopAddresses {
    header_by_merge: BTreeMap<u32, usize>,
    active: Vec<(usize, u32)>,
    escaped: BTreeMap<u32, usize>,
}

impl LoopAddresses {
    fn enter_block(&mut self, label: u32) {
        // The generated blocks are in structured order. Include the whole
        // header, not just instructions after its OpLoopMerge declaration.
        if let Some(header) = self.header_by_merge.remove(&label) {
            while let Some((at, id)) = self.active.pop_if(|(at, _)| *at >= header) {
                self.escaped.insert(id, at);
            }
        }
    }
}

/// Check the instructions Naga will read and make a private WGSL input
/// only for modules that need a rewrite.
fn wgsl_input(bytes: &[u8]) -> Result<Option<WgslInput>> {
    const MAGIC: u32 = 0x0723_0203;
    const EXT_INST_IMPORT: u32 = 11;
    const EXT_INST: u32 = 12;
    const TYPE_INT: u32 = 21;
    const TYPE_FLOAT: u32 = 22;
    const TYPE_STRUCT: u32 = 30;
    const CONSTANT: u32 = 43;
    const FUNCTION: u32 = 54;
    const LOAD: u32 = 61;
    const STORE: u32 = 62;
    const ACCESS_CHAIN: u32 = 65;
    const IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const COMPOSITE_CONSTRUCT: u32 = 80;
    const BITCAST: u32 = 124;
    const U_MUL_EXTENDED: u32 = 151;
    const LOGICAL_AND: u32 = 167;
    const SELECT: u32 = 169;
    const I_EQUAL: u32 = 170;
    const I_NOT_EQUAL: u32 = 171;
    const U_LESS_THAN_EQUAL: u32 = 178;
    const F_ORD_EQUAL: u32 = 180;
    const F_ORD_LESS: u32 = 184;
    const F_ORD_GREATER: u32 = 186;
    const F_ORD_LESS_EQUAL: u32 = 188;
    const F_ORD_GREATER_EQUAL: u32 = 190;
    const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    const BITWISE_AND: u32 = 199;
    const ATOMIC_LOAD: u32 = 227;
    const ATOMIC_STORE: u32 = 228;
    const ATOMIC_XOR: u32 = 242;
    const PHI: u32 = 245;
    const LOOP_MERGE: u32 = 246;
    const SELECTION_MERGE: u32 = 247;
    const LABEL: u32 = 248;
    const BRANCH: u32 = 249;
    const BRANCH_CONDITIONAL: u32 = 250;
    const SWITCH: u32 = 251;
    #[derive(PartialEq)]
    enum Rewrite {
        Shift,
        Product,
        InfinityEqual,
        InfinityOrder,
        Select,
        Phi(u32),
    }
    let (chunks, rest) = bytes.as_chunks::<4>();
    let words = chunks.iter().map(|&word| u32::from_le_bytes(word)).collect::<Vec<_>>();
    ensure!(
        rest.is_empty() && words.len() >= 5 && words[0] == MAGIC,
        "generated SPIR-V has no little-endian module header"
    );
    let mut glsl = None;
    let (mut uint, mut sint, mut float) = (None, None, None);
    let mut uint_pairs = BTreeSet::new();
    // WGSL cannot spell non-finite literals and a browser can fold -0f to
    // +0f. Carry these choices as words. Only infinities compare by bits:
    // NaNs are unordered and the two zero signs compare equal.
    let mut bit_literals = BTreeMap::new();
    let is_infinity = |&bits: &u32| f32::from_bits(bits).is_infinite();
    let mut label = 0;
    let mut block = 0;
    let mut addresses = LoopAddresses::default();
    let mut address_uses = Vec::new();
    let mut after_phis = BTreeMap::new();
    let mut before_branch = BTreeMap::new();
    let mut functions = words.len();
    let mut rewrites = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        ensure!(
            count > 0 && at + count <= words.len(),
            "generated SPIR-V has a truncated instruction at word {at}"
        );
        let operands = &words[at + 1..at + count];
        let signed = match opcode {
            EXT_INST_IMPORT if !operands.is_empty() => {
                let set = operands[1..]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|&byte| byte != 0)
                    .collect::<Vec<_>>();
                if set == b"GLSL.std.450" {
                    glsl = Some(operands[0]);
                }
                None
            }
            EXT_INST if operands.len() >= 4 && Some(operands[2]) == glsl => {
                SIGNED_GLSL_INSTRUCTIONS.iter().find(|&&(code, _)| code == operands[3])
            }
            _ => SIGNED_INSTRUCTIONS.iter().find(|&&(code, _)| code == opcode),
        };
        if let Some((_, name)) = signed {
            bail!("generated SPIR-V uses {name}, which Naga would translate as the U32 operation");
        }
        if let Some((_, name)) = MISREAD_COMPARISONS.iter().find(|&&(code, _)| code == opcode) {
            bail!("generated SPIR-V uses {name}, whose NaN result the WGPU path would not keep");
        }
        match (opcode, operands) {
            (TYPE_INT, &[id, 32, 0]) => uint = Some(id),
            (TYPE_INT, &[id, 32, 1]) => sint = Some(id),
            (TYPE_FLOAT, &[id, 32]) => float = Some(id),
            (TYPE_STRUCT, &[id, low, high]) if Some(low) == uint && high == low => {
                uint_pairs.insert(id);
            }
            (CONSTANT, &[ty, id, bits])
                if Some(ty) == float && (!f32::from_bits(bits).is_finite() || bits == (-0.0f32).to_bits()) =>
            {
                bit_literals.insert(id, bits);
            }
            (FUNCTION, _) => functions = functions.min(at),
            (U_MUL_EXTENDED, &[ty, _, _, _]) if uint_pairs.contains(&ty) => {
                rewrites.push((at, Rewrite::Product));
            }
            (U_MUL_EXTENDED, _) => bail!("expected a scalar U32 pair for OpUMulExtended"),
            (SHIFT_RIGHT_ARITHMETIC, &[ty, _, _, _]) if Some(ty) == uint => {
                rewrites.push((at, Rewrite::Shift));
            }
            (SHIFT_RIGHT_ARITHMETIC, _) => bail!("expected scalar U32 OpShiftRightArithmetic"),
            (F_ORD_EQUAL | F_ORD_LESS | F_ORD_GREATER | F_ORD_LESS_EQUAL | F_ORD_GREATER_EQUAL, &[_, _, a, b])
                if [a, b].iter().any(|id| bit_literals.get(id).is_some_and(is_infinity)) =>
            {
                rewrites.push((
                    at,
                    if opcode == F_ORD_EQUAL {
                        Rewrite::InfinityEqual
                    } else {
                        Rewrite::InfinityOrder
                    },
                ));
            }
            (SELECT, &[ty, _, _, a, b])
                if Some(ty) == float && (bit_literals.contains_key(&a) || bit_literals.contains_key(&b)) =>
            {
                rewrites.push((at, Rewrite::Select));
            }
            (LABEL, &[id]) => {
                label = id;
                block = at;
                addresses.enter_block(id);
            }
            (ACCESS_CHAIN | IN_BOUNDS_ACCESS_CHAIN, [_, id, _, _, ..]) => addresses.active.push((at, *id)),
            (LOAD | STORE | ATOMIC_LOAD..=ATOMIC_XOR, _) => {
                // Stores have no result type or ID. Keep all memory operands,
                // including any alignment, scope and ordering, verbatim.
                let slot = if matches!(opcode, STORE | ATOMIC_STORE) { 0 } else { 2 };
                if let Some(&chain) = operands.get(slot).and_then(|id| addresses.escaped.get(id)) {
                    address_uses.push((at, slot, chain));
                }
            }
            (PHI, [ty, _, pairs @ ..]) if !bit_literals.is_empty() => {
                after_phis.insert(label, at + count);
                let (pairs, rest) = pairs.as_chunks::<2>();
                if Some(*ty) == float && pairs.iter().any(|[value, _]| bit_literals.contains_key(value)) {
                    ensure!(rest.is_empty(), "incomplete OpPhi input");
                    rewrites.push((at, Rewrite::Phi(label)));
                }
            }
            (LOOP_MERGE | SELECTION_MERGE | BRANCH | BRANCH_CONDITIONAL | SWITCH, _) => {
                if let (LOOP_MERGE, [merge, ..]) = (opcode, operands) {
                    addresses.header_by_merge.insert(*merge, block);
                }
                if !bit_literals.is_empty() {
                    // A merge must stay immediately before its terminator.
                    before_branch.entry(label).or_insert(at);
                }
            }
            _ => {}
        }
        at += count;
    }
    if rewrites.is_empty() && address_uses.is_empty() {
        return Ok(None);
    }

    let mut bound = words[3];
    let mut fresh = || -> Result<u32> {
        let id = bound;
        bound = bound.checked_add(1).context("SPIR-V ID bound overflow")?;
        Ok(id)
    };
    let mut lowered = words[..functions].to_vec();
    let mut integer = |existing, signed| -> Result<u32> {
        if let Some(id) = existing {
            return Ok(id);
        }
        let id = fresh()?;
        lowered.extend([(4 << 16) | TYPE_INT, id, 32, signed]);
        Ok(id)
    };
    let uint = integer(uint, 0)?;
    let needs = |kind| rewrites.iter().any(|(_, op)| *op == kind);
    let sint = needs(Rewrite::Shift).then(|| integer(sint, 1)).transpose()?;
    let mut constant = |bits| -> Result<u32> {
        let id = fresh()?;
        lowered.extend([(4 << 16) | CONSTANT, uint, id, bits]);
        Ok(id)
    };
    let limbs = if needs(Rewrite::Product) {
        Some([constant(16)?, constant(0xffff)?])
    } else {
        None
    };
    // Keep the original floats for unhandled uses. A live non-finite literal
    // must still fail validation, not silently change meaning or type.
    let prune_constants = rewrites
        .iter()
        .any(|(_, op)| !matches!(op, Rewrite::Shift | Rewrite::Product));
    let mut constants = BTreeMap::new();
    if prune_constants {
        for (&id, &bits) in &bit_literals {
            constants.insert(id, constant(bits)?);
        }
    }
    let magnitude = if needs(Rewrite::InfinityOrder) {
        Some((constant(0x7fff_ffff)?, constant(f32::INFINITY.to_bits())?))
    } else {
        None
    };

    // A phi input can come from a later block. Schedule casts on both sides
    // before emitting in source order. In a phi-only block we must recover
    // the F32 results before casting any of them for an outgoing edge.
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    enum Position {
        AfterPhis,
        BeforeBranch,
        Replace,
    }
    let mut edits = BTreeMap::<_, Vec<u32>>::new();
    for (at, slot, chain) in address_uses {
        let access = &words[chain..chain + (words[chain] >> 16) as usize];
        let memory = &words[at..at + (words[at] >> 16) as usize];
        let id = fresh()?;
        let mut code = [access, memory].concat();
        code[2] = id;
        code[access.len() + 1 + slot] = id;
        edits.insert((at, Position::Replace), code);
    }
    for (at, rewrite) in rewrites {
        let (ty, result, a, b) = (words[at + 1], words[at + 2], words[at + 3], words[at + 4]);
        let mut code = Vec::new();
        let mut bits = |code: &mut Vec<u32>, value| -> Result<u32> {
            if let Some(&id) = constants.get(&value) {
                return Ok(id);
            }
            let id = fresh()?;
            code.extend([(4 << 16) | BITCAST, uint, id, value]);
            Ok(id)
        };
        match rewrite {
            Rewrite::Product => {
                let limbs = limbs.expect("a product needs the limb constants");
                let [low, high] = product_words(&mut code, &mut fresh, uint, limbs, a, b)?;
                code.extend([(5 << 16) | COMPOSITE_CONSTRUCT, ty, result, low, high]);
            }
            Rewrite::Shift => {
                // Private word indexing can introduce an arithmetic shift after
                // SignedOps. Make only the shifted value signed, not the count
                // or any user of the original U32 result.
                let sint = sint.expect("a shift needs the signed type");
                let value = fresh()?;
                let shifted = fresh()?;
                code.extend([(4 << 16) | BITCAST, sint, value, a]);
                code.extend([(5 << 16) | SHIFT_RIGHT_ARITHMETIC, sint, shifted, value, b]);
                code.extend([(4 << 16) | BITCAST, uint, result, shifted]);
            }
            Rewrite::InfinityEqual => {
                // Each infinity has one bit pattern. Bit equality rejects every
                // NaN too, but isn't general float equality (consider ±0).
                let (a, b) = (bits(&mut code, a)?, bits(&mut code, b)?);
                code.extend([(5 << 16) | I_EQUAL, ty, result, a, b]);
            }
            Rewrite::InfinityOrder => {
                let opcode = words[at] & 0xffff;
                let less = matches!(opcode, F_ORD_LESS | F_ORD_LESS_EQUAL);
                let inclusive = matches!(opcode, F_ORD_LESS_EQUAL | F_ORD_GREATER_EQUAL);
                let (x, limit, less) = if bit_literals.get(&b).is_some_and(is_infinity) {
                    (a, b, less)
                } else {
                    (b, a, !less)
                };
                let x = bits(&mut code, x)?;
                let positive = bit_literals[&limit] == f32::INFINITY.to_bits();
                let limit = constants[&limit];
                if less != positive {
                    // Nothing is below -inf or above +inf. At most a tie can pass.
                    let (op, lhs) = if inclusive { (I_EQUAL, x) } else { (I_NOT_EQUAL, limit) };
                    code.extend([(5 << 16) | op, ty, result, lhs, limit]);
                } else {
                    // All non-NaNs lie in [-inf, +inf]. A strict comparison
                    // excludes just the endpoint being tested, not the other one.
                    let (mask, infinity) = magnitude.expect("an ordered comparison needs magnitude constants");
                    let abs = fresh()?;
                    let ordered = if inclusive { result } else { fresh()? };
                    code.extend([(5 << 16) | BITWISE_AND, uint, abs, x, mask]);
                    code.extend([(5 << 16) | U_LESS_THAN_EQUAL, ty, ordered, abs, infinity]);
                    if !inclusive {
                        let different = fresh()?;
                        code.extend([(5 << 16) | I_NOT_EQUAL, ty, different, x, limit]);
                        code.extend([(5 << 16) | LOGICAL_AND, ty, result, ordered, different]);
                    }
                }
            }
            Rewrite::Select => {
                let yes = bits(&mut code, b)?;
                let no = bits(&mut code, words[at + 5])?;
                let selected = fresh()?;
                code.extend([words[at], uint, selected, a, yes, no]);
                code.extend([(4 << 16) | BITCAST, ty, result, selected]);
            }
            Rewrite::Phi(label) => {
                let end = at + (words[at] >> 16) as usize;
                code.extend_from_slice(&words[at..end]);
                for [value, predecessor] in code[3..].as_chunks_mut::<2>().0 {
                    let branch = *before_branch
                        .get(predecessor)
                        .context("missing OpPhi predecessor branch")?;
                    *value = bits(edits.entry((branch, Position::BeforeBranch)).or_default(), *value)?;
                }
                code[1] = uint;
                code[2] = fresh()?;
                edits
                    .entry((after_phis[&label], Position::AfterPhis))
                    .or_default()
                    .extend([(4 << 16) | BITCAST, ty, result, code[2]]);
            }
        }
        edits.insert((at, Position::Replace), code);
    }
    let mut start = functions;
    for ((at, position), code) in edits {
        ensure!(start <= at, "SPIR-V operation outside a function");
        lowered.extend_from_slice(&words[start..at]);
        lowered.extend(code);
        start = if position == Position::Replace {
            at + (words[at] >> 16) as usize
        } else {
            at
        };
    }
    lowered.extend_from_slice(&words[start..]);
    lowered[3] = bound;
    Ok(Some(WgslInput {
        bytes: lowered.into_iter().flat_map(u32::to_le_bytes).collect(),
        prune_constants,
    }))
}

/// Drop `OpCapability Int8` from a module that declares no 8-bit integer type.
/// LLVM declares it for byte-typed IR that the lowering has already rewritten
/// to words, and `spirv-opt --trim-capabilities` keeps it. Vulkan requires a
/// device feature for every declared capability, used or not.
fn without_unused_int8(bytes: &[u8]) -> Result<Vec<u8>> {
    const CAPABILITY: u32 = 17;
    const TYPE_INT: u32 = 21;
    const INT8: u32 = 39;
    let (words, rest) = bytes.as_chunks::<4>();
    ensure!(
        rest.is_empty() && words.len() >= 5,
        "generated SPIR-V has no module header"
    );
    let word = |at: usize| u32::from_le_bytes(words[at]);
    let (mut declared, mut used) = (None, false);
    let mut at = 5;
    while at < words.len() {
        let count = (word(at) >> 16) as usize;
        ensure!(
            count > 0 && at + count <= words.len(),
            "generated SPIR-V has a truncated instruction at word {at}"
        );
        match word(at) & 0xffff {
            CAPABILITY if count == 2 && word(at + 1) == INT8 => declared = Some(at),
            TYPE_INT if count == 4 && word(at + 2) == 8 => used = true,
            _ => {}
        }
        at += count;
    }
    Ok(match declared {
        Some(at) if !used => [&bytes[..at * 4], &bytes[(at + 2) * 4..]].concat(),
        _ => bytes.to_vec(),
    })
}

/// LLVM 23's shader target emits the KHR types but leaves the operations
/// as imports (the builtins are OpenCL-only). Replace just Compute's typed
/// imports with their SPIR-V opcodes *before* optimization and validation.
/// All result IDs, operand IDs, control flow and types come from LLVM.
fn encode_matrix(bytes: &[u8]) -> Result<Vec<u8>> {
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let mut out = words[..5].to_vec();
    let mut imports = std::collections::BTreeMap::new();
    let mut declaration = false;
    let mut at = 5;
    while at < words.len() {
        // prepare_shader already checked the instruction boundaries.
        let end = at + (words[at] >> 16) as usize;
        let inst = &words[at..end];
        match (inst[0] & 0xffff, &inst[1..]) {
            (17, [5]) => {} // OpCapability Linkage
            (5, [id, ..]) => {
                let name = bytes[(at + 2) * 4..end * 4].split(|&b| b == 0).next().unwrap();
                let opcode = match name {
                    b"__clumsy_matrix_splat" => Some(80), // OpCompositeConstruct
                    b"__clumsy_matrix_load_a"
                    | b"__clumsy_matrix_load_b"
                    | b"__clumsy_matrix_load_shared_a"
                    | b"__clumsy_matrix_load_shared_b"
                    | b"__clumsy_matrix_load_shared_c" => Some(4457),
                    b"__clumsy_matrix_store" => Some(4458),
                    b"__clumsy_matrix_multiply_add" => Some(4459),
                    _ => None,
                };
                if let Some(opcode) = opcode {
                    imports.insert(*id, opcode);
                } else {
                    out.extend_from_slice(inst);
                }
            }
            (71, [id, 41, ..]) if imports.contains_key(id) => {} // LinkageAttributes
            (54, [_, id, ..]) if imports.contains_key(id) => declaration = true,
            (55, _) if declaration => {} // OpFunctionParameter
            (56, _) if declaration => declaration = false,
            (57, [ty, result, function, args @ ..]) if imports.contains_key(function) => {
                let opcode = imports[function];
                if opcode == 4458 {
                    ensure!(args.len() == 4, "invalid matrix store");
                    out.push((5 << 16) | opcode);
                } else {
                    let count = if opcode == 80 { 1 } else { 3 };
                    ensure!(args.len() == count, "invalid matrix instruction operands");
                    out.extend([((count as u32 + 3) << 16) | opcode, *ty, *result]);
                }
                out.extend_from_slice(args);
            }
            _ => out.extend_from_slice(inst),
        }
        at = end;
    }
    ensure!(imports.len() == 5 && !declaration, "incomplete KHR matrix imports");
    Ok(out.into_iter().flat_map(u32::to_le_bytes).collect())
}

/// Complete LLVM's shader encoding before SPIRV-Tools optimizes the module.
/// LLVM 23 omits mode capabilities and permits a driver to fuse an ordinary
/// product into a following sum or difference. Preserve both operations'
/// rounding when emitted separately; explicit fused instructions stay fused.
fn prepare_shader(bytes: &[u8]) -> Result<(Vec<u8>, bool)> {
    use std::collections::BTreeSet;
    const EXECUTION_MODE: u32 = 16;
    const CAPABILITY: u32 = 17;
    const DECORATE: u32 = 71;
    const NO_CONTRACTION: u32 = 42;
    const F_ADD: u32 = 129;
    const F_SUB: u32 = 131;
    const F_MUL: u32 = 133;
    // DenormPreserve, DenormFlushToZero, SignedZeroInfNanPreserve,
    // RoundingModeRTE and RoundingModeRTZ. The capability of each has the
    // mode's name and its number plus five.
    const MODES: std::ops::RangeInclusive<u32> = 4459..=4463;
    let (words, rest) = bytes.as_chunks::<4>();
    ensure!(
        rest.is_empty() && words.len() >= 5,
        "generated SPIR-V has no module header"
    );
    let word = |at: usize| u32::from_le_bytes(words[at]);
    let (mut declared, mut needed) = (BTreeSet::new(), BTreeSet::new());
    let (mut products, mut decorated) = (BTreeSet::new(), BTreeSet::new());
    let mut sums = Vec::new();
    let mut types = words.len();
    let mut functions = words.len();
    let mut class_masks = std::collections::BTreeMap::new();
    let mut relaxed = Vec::new();
    // Capabilities open the module; the missing ones follow the last of them.
    let (mut at, mut end) = (5, 5);
    while at < words.len() {
        let count = (word(at) >> 16) as usize;
        ensure!(
            count > 0 && at + count <= words.len(),
            "generated SPIR-V has a truncated instruction at word {at}"
        );
        match word(at) & 0xffff {
            CAPABILITY if count == 2 => {
                declared.insert(word(at + 1));
                end = at + count;
            }
            EXECUTION_MODE if count >= 3 && MODES.contains(&word(at + 2)) => drop(needed.insert(word(at + 2) + 5)),
            // The annotation section precedes the first OpType* instruction.
            19..=39 => types = types.min(at),
            DECORATE if count == 3 && word(at + 2) == NO_CONTRACTION => {
                decorated.insert(word(at + 1));
            }
            F_MUL if count == 5 => {
                products.insert(word(at + 2));
            }
            F_ADD | F_SUB if count == 5 => sums.push((word(at + 2), [word(at + 3), word(at + 4)])),
            // LLVM 23 includes UniformMemory or WorkgroupMemory even on
            // monotonic atomics. Vulkan forbids those bits without an ordering
            // (VUID-StandaloneSpirv-MemorySemantics-10871). Only rewrite the
            // semantics operand, never its potentially shared OpConstant.
            43 if count == 4 && matches!(word(at + 3), 0x40 | 0x100) => {
                class_masks.insert(word(at + 2), word(at + 1));
            }
            54 => functions = functions.min(at), // OpFunction
            opcode @ (227..=229 | 232..=242) => {
                // OpAtomicStore has no result type or result ID. The other
                // supported atomics are load, exchange and integer RMWs.
                let operand = if opcode == 228 { 3 } else { 5 };
                ensure!(count > operand, "truncated SPIR-V atomic");
                if let Some(&ty) = class_masks.get(&word(at + operand)) {
                    relaxed.push((at + operand, ty));
                }
            }
            _ => {}
        }
        at += count;
    }
    let mut module = bytes[..end * 4].to_vec();
    for &capability in needed.difference(&declared) {
        module.extend(
            [(2 << 16) | CAPABILITY, capability]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        );
    }
    ensure!(end <= types, "generated SPIR-V declares a capability after its types");
    module.extend(&bytes[end * 4..types * 4]);
    for (sum, operands) in sums {
        for product in operands.into_iter().filter(|id| products.contains(id)) {
            for id in [product, sum] {
                if decorated.insert(id) {
                    module.extend(
                        [(3 << 16) | DECORATE, id, NO_CONTRACTION]
                            .into_iter()
                            .flat_map(u32::to_le_bytes),
                    );
                }
            }
        }
    }
    ensure!(types <= functions, "generated SPIR-V function before its types");
    module.extend(&bytes[types * 4..functions * 4]);
    if let Some(&(_, ty)) = relaxed.first() {
        // A fresh zero of the semantics type, before the first function.
        let zero = word(3);
        module[12..16].copy_from_slice(&zero.checked_add(1).context("SPIR-V ID overflow")?.to_le_bytes());
        module.extend([0x0004_002b, ty, zero, 0].into_iter().flat_map(u32::to_le_bytes));
    }
    let start = module.len();
    module.extend(&bytes[functions * 4..]);
    for (index, _) in relaxed {
        ensure!(index >= functions, "SPIR-V atomic outside a function");
        let at = start + (index - functions) * 4;
        module[at..at + 4].copy_from_slice(&word(3).to_le_bytes());
    }
    let matrix = declared.contains(&6022); // CooperativeMatrixKHR
    Ok((if matrix { encode_matrix(&module)? } else { module }, matrix))
}

#[cfg(test)]
mod capability_tests {
    use super::{
        BindingAccess,
        prepare_shader,
        reflect,
        without_unused_int8,
    };

    fn module(int_width: u32) -> Vec<u8> {
        // Header, OpCapability Shader, OpCapability Int8, OpTypeInt %1 width 0.
        [
            0x0723_0203,
            0x0001_0500,
            0,
            2,
            0,
            0x0002_0011,
            1,
            0x0002_0011,
            39,
            0x0004_0015,
            1,
            int_width,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    #[test]
    fn an_unused_int8_capability_is_dropped_and_a_used_one_kept() {
        let unused = module(32);
        let stripped = without_unused_int8(&unused).unwrap();
        assert_eq!(stripped.len(), unused.len() - 8);
        assert_eq!(
            [&stripped[..28], &stripped[28..]].concat(),
            [&unused[..28], &unused[36..]].concat()
        );
        let used = module(8);
        assert_eq!(without_unused_int8(&used).unwrap(), used);
        assert!(without_unused_int8(&unused[..unused.len() - 4]).is_err());
    }

    fn instruction(opcode: u32, operands: &[u32]) -> Vec<u32> {
        let mut words = vec![(operands.len() as u32 + 1) << 16 | opcode];
        words.extend(operands);
        words
    }

    const INFINITIES: [f32; 2] = [f32::NEG_INFINITY, f32::INFINITY];
    const NANS: [f32; 2] = [f32::from_bits(0x7fc1_2345), f32::from_bits(0xff80_0001)];

    // %14 is a loaded F32, %7 and %8 are the supplied literals, %9 is zero.
    fn float_shader(bound: u32, [a, b]: [f32; 2], body: impl IntoIterator<Item = Vec<u32>>) -> Vec<u8> {
        [
            vec![0x0723_0203, 0x0001_0400, 0, bound, 0],
            instruction(17, &[1]),
            instruction(14, &[0, 1]),
            instruction(15, &[5, 10, u32::from_le_bytes(*b"main"), 0]),
            instruction(16, &[10, 17, 1, 1, 1]),
            instruction(19, &[1]), // void
            instruction(33, &[2, 1]),
            instruction(20, &[3]), // bool
            instruction(22, &[4, 32]),
            instruction(32, &[5, 7, 4]),
            instruction(32, &[6, 7, 3]),
            instruction(43, &[4, 7, a.to_bits()]),
            instruction(43, &[4, 8, b.to_bits()]),
            instruction(43, &[4, 9, 0]),
            instruction(54, &[1, 10, 0, 2]),
            instruction(248, &[11]),
            instruction(59, &[5, 12, 7, 9]),
            instruction(59, &[6, 13, 7]),
            instruction(61, &[4, 14, 12]),
        ]
        .into_iter()
        .chain(body)
        .chain([instruction(253, &[]), instruction(56, &[])])
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    fn infinity_comparisons(store: bool) -> Vec<u8> {
        let comparisons = [(15, 14, 7), (16, 8, 14), (17, 14, 9)]
            .into_iter()
            .flat_map(|(result, a, b)| [instruction(180, &[3, result, a, b]), instruction(62, &[13, result])]);
        float_shader(
            18,
            INFINITIES,
            comparisons.chain(store.then(|| instruction(62, &[12, 7]))),
        )
    }

    #[test]
    fn wgsl_compares_infinity_bits_without_retyping_other_uses() {
        let input = super::wgsl_input(&infinity_comparisons(true)).unwrap().unwrap();
        assert!(input.prune_constants);
        let words = u32s(&input.bytes);
        assert_eq!(words[3], 23); // new U32 type, two constants and two bitcasts
        for expected in [
            instruction(21, &[18, 32, 0]),
            instruction(43, &[18, 19, 0xff80_0000]),
            instruction(43, &[18, 20, 0x7f80_0000]),
            instruction(124, &[18, 21, 14]),
            instruction(170, &[3, 15, 21, 19]),
            instruction(124, &[18, 22, 14]),
            instruction(170, &[3, 16, 20, 22]),
            instruction(180, &[3, 17, 14, 9]), // zero still uses float equality
            instruction(43, &[4, 7, 0xff80_0000]),
            instruction(62, &[12, 7]), // the store still takes the original F32
        ] {
            assert!(words.windows(expected.len()).any(|op| op == expected), "{expected:?}");
        }
    }

    #[test]
    fn wgsl_orders_both_infinity_endpoints_without_accepting_nans() {
        let inf = f32::INFINITY;
        for (a, b, literals) in [
            (14, 7, INFINITIES),
            (14, 8, INFINITIES),
            (7, 14, INFINITIES),
            (8, 14, INFINITIES),
            (7, 8, INFINITIES),
            (8, 8, INFINITIES),
            (7, 8, [inf, f32::NAN]),
            (7, 8, [f32::NAN, -inf]),
        ] {
            let ops = (15..)
                .zip([180, 184, 186, 188, 190])
                .map(|(id, op)| instruction(op, &[3, id, a, b]));
            let input = super::wgsl_input(&float_shader(20, literals, ops)).unwrap().unwrap();
            let words = u32s(&input.bytes);
            // Evaluate the generated integer comparisons against Rust's float
            // predicates. No dependency on the order of temporary IDs.
            for x in [-inf, f32::MIN, -0., 0., 1., f32::MAX, inf, f32::NAN, -f32::NAN] {
                let mut values = vec![0u32; words[3] as usize];
                values[14] = x.to_bits();
                let mut at = 5;
                while at < words.len() {
                    let end = at + (words[at] >> 16) as usize;
                    match words[at..end] {
                        [0x4002b, _, id, bits] => values[id as usize] = bits,
                        [0x4007c, _, id, value] => values[id as usize] = values[value as usize],
                        [op, _, id, l, r] if id >= 15 => {
                            let (l, r) = (values[l as usize], values[r as usize]);
                            values[id as usize] = match op & 0xffff {
                                167 | 199 => l & r,
                                170 => u32::from(l == r),
                                171 => u32::from(l != r),
                                178 => u32::from(l <= r),
                                code => panic!("unexpected comparison instruction {code}"),
                            };
                        }
                        _ => {}
                    }
                    at = end;
                }
                let [l, r] = [a, b].map(|id| match id {
                    7 => literals[0],
                    8 => literals[1],
                    _ => x,
                });
                let expected = [l == r, l < r, l > r, l <= r, l >= r].map(u32::from);
                assert_eq!(values[15..20], expected, "{l:?} vs {r:?}");
            }
        }
    }

    #[test]
    fn wgsl_does_not_apply_infinity_comparisons_to_nan_or_signed_zero() {
        let bytes = float_shader(
            17,
            [f32::NAN, -0.0],
            [
                instruction(180, &[3, 15, 7, 7]), // NaN == itself must not become bit equality
                instruction(180, &[3, 16, 9, 8]), // +0 == -0 must remain true
            ],
        );
        assert!(super::wgsl_input(&bytes).unwrap().is_none());
    }

    fn float_choices(literals: [f32; 2]) -> Vec<u8> {
        float_shader(
            22,
            literals,
            [
                instruction(186, &[3, 15, 14, 9]), // ordinary x > 0 stays float
                instruction(169, &[4, 16, 15, 7, 14]),
                instruction(247, &[18, 0]),
                instruction(250, &[15, 18, 17]),
                instruction(248, &[17]),
                instruction(249, &[18]),
                instruction(248, &[18]),
                instruction(245, &[4, 19, 16, 11, 8, 17]),
                instruction(245, &[4, 20, 7, 11, 14, 17]),
                instruction(245, &[4, 21, 14, 11, 9, 17]),
                instruction(62, &[12, 19]),
                instruction(62, &[12, 20]),
                instruction(62, &[12, 21]),
            ],
        )
    }

    #[test]
    fn wgsl_carries_literal_bits_across_selects_and_phi_edges() {
        let expected = [
            instruction(186, &[3, 15, 14, 9]),
            instruction(124, &[22, 25, 14]),
            instruction(169, &[22, 26, 15, 23, 25]),
            instruction(124, &[4, 16, 26]),
            instruction(124, &[22, 27, 16]), // before the merge, not between it and the branch
            instruction(247, &[18, 0]),
            instruction(250, &[15, 18, 17]),
            instruction(248, &[17]),
            instruction(124, &[22, 29, 14]),
            instruction(249, &[18]),
            instruction(248, &[18]),
            instruction(245, &[22, 28, 27, 11, 24, 17]),
            instruction(245, &[22, 30, 23, 11, 29, 17]),
            instruction(245, &[4, 21, 14, 11, 9, 17]), // the entire phi group stays together
            instruction(124, &[4, 19, 28]),
            instruction(124, &[4, 20, 30]),
            instruction(62, &[12, 19]),
        ]
        .concat();
        for literals in [INFINITIES, NANS, [-0.0, f32::NEG_INFINITY]] {
            let input = super::wgsl_input(&float_choices(literals)).unwrap().unwrap();
            assert!(input.prune_constants);
            let words = u32s(&input.bytes);
            for (id, literal) in (23..).zip(literals) {
                let constant = instruction(43, &[22, id, literal.to_bits()]);
                assert!(words.windows(constant.len()).any(|op| op == constant));
            }
            assert!(words.windows(expected.len()).any(|op| op == expected));
        }
    }

    #[test]
    #[ignore = "requires spirv-opt"]
    fn wgsl_translates_infinity_comparisons_and_bit_choices_but_not_non_finite_stores() {
        let stage = std::env::temp_dir().join(format!("clumsy-wgsl-comparisons-{}", std::process::id()));
        std::fs::create_dir_all(&stage).unwrap();
        let (text, _) = super::portable_shader(&infinity_comparisons(false), &[], &stage).unwrap();
        assert!(text.contains("bitcast<u32>") && text.contains("4286578688u") && text.contains("2139095040u"));
        for literals in [INFINITIES, NANS, [-0.0, f32::NEG_INFINITY]] {
            let (text, _) = super::portable_shader(&float_choices(literals), &[], &stage).unwrap();
            assert!(text.contains("bitcast<f32>") && text.contains("select("), "{text}");
            if literals[0].to_bits() == (-0.0f32).to_bits() {
                assert!(text.contains("2147483648u") && !text.contains("-0f"), "{text}");
            }
        }
        let error = super::portable_shader(&infinity_comparisons(true), &[], &stage).unwrap_err();
        assert!(format!("{error:#}").contains("Float literal is infinite"), "{error:#}");
        let store = float_shader(15, NANS, [instruction(62, &[12, 7])]);
        let error = super::portable_shader(&store, &[], &stage).unwrap_err();
        assert!(format!("{error:#}").contains("Float literal is NaN"), "{error:#}");
        std::fs::remove_dir_all(stage).unwrap();
    }

    // One invocation loads two U32s from a storage block into %14 and %15.
    // %12 and %13 point to those words; %16 is the plain (non-block) pair.
    fn two_word_shader(body: impl IntoIterator<Item = Vec<u32>>) -> Vec<u8> {
        [
            vec![0x0723_0203, 0x0001_0400, 0, 20, 0],
            instruction(17, &[1]),
            instruction(14, &[0, 1]),
            instruction(15, &[5, 10, u32::from_le_bytes(*b"main"), 0, 9]),
            instruction(16, &[10, 17, 1, 1, 1]),
            instruction(71, &[4, 2]),
            instruction(72, &[4, 0, 35, 0]),
            instruction(72, &[4, 1, 35, 4]),
            instruction(71, &[9, 34, 0]),
            instruction(71, &[9, 33, 0]),
            instruction(19, &[1]),
            instruction(33, &[2, 1]),
            instruction(21, &[3, 32, 0]),
            instruction(30, &[4, 3, 3]),
            instruction(30, &[16, 3, 3]),
            instruction(32, &[5, 12, 4]),
            instruction(32, &[6, 12, 3]),
            instruction(43, &[3, 7, 0]),
            instruction(43, &[3, 8, 1]),
            instruction(59, &[5, 9, 12]),
            instruction(54, &[1, 10, 0, 2]),
            instruction(248, &[11]),
            instruction(65, &[6, 12, 9, 7]),
            instruction(65, &[6, 13, 9, 8]),
            instruction(61, &[3, 14, 12]),
            instruction(61, &[3, 15, 13]),
        ]
        .into_iter()
        .chain(body)
        .chain([instruction(253, &[]), instruction(56, &[])])
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    #[test]
    fn wgsl_rebuilds_only_out_of_scope_loop_addresses_with_the_original_index() {
        // Write both words of a local array. The last iteration's address
        // %17 dominates the merge, but only the index %16 can live in a WGSL var.
        let bytes: Vec<_> = [
            vec![0x0723_0203, 0x0001_0400, 0, 22, 0],
            instruction(17, &[1]),
            instruction(14, &[0, 1]),
            instruction(15, &[5, 10, u32::from_le_bytes(*b"main"), 0]),
            instruction(16, &[10, 17, 1, 1, 1]),
            instruction(19, &[1]), // void
            instruction(33, &[2, 1]),
            instruction(20, &[3]), // bool
            instruction(21, &[4, 32, 0]),
            instruction(43, &[4, 5, 0]),
            instruction(43, &[4, 6, 1]),
            instruction(43, &[4, 7, 2]),
            instruction(28, &[8, 4, 7]), // array<u32, 2>
            instruction(32, &[11, 7, 8]),
            instruction(32, &[12, 7, 4]),
            instruction(54, &[1, 10, 0, 2]),
            instruction(248, &[13]),
            instruction(59, &[11, 9, 7]),
            instruction(65, &[12, 14, 9, 5]), // array[0], outside the loop
            instruction(249, &[15]),
            instruction(248, &[15]),
            instruction(245, &[4, 16, 5, 13, 6, 19]),
            instruction(66, &[12, 17, 9, 16]), // array[i], in the header
            instruction(62, &[17, 16]),
            instruction(170, &[3, 18, 16, 6]),
            instruction(246, &[20, 19, 0]),
            instruction(250, &[18, 20, 19]),
            instruction(248, &[19]),
            instruction(249, &[15]),
            instruction(248, &[20]),
            instruction(61, &[4, 21, 17]),
            instruction(62, &[14, 21]),
            instruction(62, &[17, 5]),
            instruction(253, &[]),
            instruction(56, &[]),
        ]
        .into_iter()
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect();
        let input = super::wgsl_input(&bytes).unwrap().unwrap();
        assert!(!input.prune_constants);
        let expected = [
            instruction(248, &[20]),
            instruction(66, &[12, 22, 9, 16]),
            instruction(61, &[4, 21, 22]),
            instruction(62, &[14, 21]),
            instruction(66, &[12, 23, 9, 16]),
            instruction(62, &[23, 5]),
        ]
        .concat();
        assert!(u32s(&input.bytes).windows(expected.len()).any(|op| op == expected));
        super::portable_shader(&bytes, &[], &std::env::temp_dir()).unwrap();
    }

    #[test]
    fn wgsl_keeps_a_writable_block_even_when_the_entry_only_loads_it() {
        let bytes = two_word_shader([]);
        let (_, bindings) = reflect(&bytes).unwrap();
        assert_eq!(bindings[0].access, BindingAccess::ReadWrite);
        super::portable_shader(&bytes, &bindings, &std::env::temp_dir()).unwrap();
    }

    #[test]
    fn wgsl_shifts_the_word_as_i32_and_keeps_the_count_and_result_unsigned() {
        let bytes = two_word_shader([instruction(195, &[3, 17, 14, 15]), instruction(62, &[12, 17])]);
        let (text, _) = super::portable_shader(&bytes, &reflect(&bytes).unwrap().1, &std::env::temp_dir()).unwrap();
        assert!(
            text.contains("bitcast<i32>") && text.contains(" >> ") && text.contains("bitcast<u32>"),
            "{text}"
        );
    }

    #[test]
    fn wgsl_keeps_the_low_and_high_words_of_an_extended_product() {
        let bytes = two_word_shader([
            instruction(151, &[16, 17, 14, 15]),
            instruction(81, &[3, 18, 17, 0]),
            instruction(81, &[3, 19, 17, 1]),
            instruction(62, &[12, 18]),
            instruction(62, &[13, 19]),
        ]);
        let (_, limits) = super::portable_shader(&bytes, &reflect(&bytes).unwrap().1, &std::env::temp_dir()).unwrap();
        assert_eq!(limits, None);

        // Evaluate the emitted integer instructions, not another spelling of
        // the limb algorithm. The first member must be the wrapping product.
        let input = super::wgsl_input(&bytes).unwrap().unwrap();
        assert!(!input.prune_constants);
        let words = u32s(&input.bytes);
        let product = |x, y| {
            let mut values = vec![0u32; words[3] as usize];
            values[14] = x;
            values[15] = y;
            let mut at = 5;
            loop {
                let end = at + (words[at] >> 16) as usize;
                match words[at..end] {
                    [0x4002b, 3, id, bits] => values[id as usize] = bits,
                    [0x50050, 16, 17, low, high] => break [values[low as usize], values[high as usize]],
                    [op, 3, id, a, b] => {
                        let (a, b) = (values[a as usize], values[b as usize]);
                        values[id as usize] = match op & 0xffff {
                            128 => a + b,
                            132 => a.wrapping_mul(b),
                            194 => a >> b,
                            199 => a & b,
                            code => panic!("unexpected integer instruction {code}"),
                        };
                    }
                    _ => {}
                }
                at = end;
            }
        };
        let cases = [
            0,
            1,
            0xffff,
            0x10000,
            0x10001,
            0x8000_0000,
            0xffff_0001,
            0xdead_beef,
            u32::MAX,
        ];
        for x in cases {
            for y in cases {
                let expected = u64::from(x) * u64::from(y);
                assert_eq!(product(x, y), [expected as u32, (expected >> 32) as u32]);
            }
        }
    }

    #[test]
    fn wgsl_reuses_one_signed_type_for_shifts_around_an_infinity_comparison() {
        let bytes = [
            vec![0x0723_0203, 0x0001_0400, 0, 14, 0],
            instruction(21, &[1, 32, 0]),
            instruction(21, &[2, 32, 1]),
            instruction(22, &[3, 32]),
            instruction(43, &[3, 4, f32::INFINITY.to_bits()]),
            instruction(54, &[5, 6, 0, 7]),
            instruction(195, &[1, 10, 8, 9]),
            instruction(180, &[11, 12, 4, 4]),
            instruction(195, &[1, 13, 10, 9]),
        ]
        .into_iter()
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
        let input = super::wgsl_input(&bytes).unwrap().unwrap();
        assert!(input.prune_constants);
        let words = u32s(&input.bytes);
        assert_eq!(words[3], 19);
        let expected = [
            instruction(124, &[2, 15, 8]),
            instruction(195, &[2, 16, 15, 9]),
            instruction(124, &[1, 10, 16]),
            instruction(170, &[11, 12, 14, 14]),
            instruction(124, &[2, 17, 10]),
            instruction(195, &[2, 18, 17, 9]),
            instruction(124, &[1, 13, 18]),
        ]
        .concat();
        assert!(words.ends_with(&expected));
    }

    #[test]
    fn reflection_reads_requirements_and_binding_access_from_the_module() {
        let (requirements, bindings) = reflect(&module(8)).unwrap();
        assert_eq!(requirements.version, [1, 5]);
        assert_eq!(requirements.capabilities, [39]);
        assert!(requirements.extensions.is_empty() && requirements.modes.is_empty() && bindings.is_empty());
        assert!(requirements.optional());

        // Variables 10 and 11 are storage buffers of blocks 2 and 3; block 2
        // is wholly NonWritable. Variable 12 has no binding. Two 12-byte
        // workgroup arrays of the same type must each count as 16 bytes.
        let words: Vec<u32> = [
            vec![0x0723_0203, 0x0001_0400, 0, 20, 0],
            instruction(17, &[1]),
            instruction(17, &[11]),
            instruction(10, &u32s(b"SPV_KHR_16bit_storage\0\0\0")),
            // LocalSize is the workgroup, not a requirement; RoundingModeRTE
            // for 16-bit floats and the operand-free Xfb are.
            instruction(16, &[1, 17, 64, 1, 1]),
            instruction(16, &[1, 4462, 16]),
            instruction(16, &[1, 11]),
            instruction(71, &[11, 34, 0]),
            instruction(71, &[11, 33, 1]),
            instruction(71, &[10, 34, 0]),
            instruction(71, &[10, 33, 0]),
            instruction(72, &[2, 0, 24]),
            instruction(30, &[2, 1]),
            instruction(30, &[3, 1]),
            instruction(32, &[4, 12, 2]),
            instruction(32, &[5, 12, 3]),
            instruction(21, &[6, 32, 0]),
            instruction(43, &[6, 7, 3]),
            instruction(28, &[8, 6, 7]),
            instruction(32, &[9, 4, 8]),
            instruction(59, &[4, 10, 12]),
            instruction(59, &[5, 11, 12]),
            instruction(59, &[5, 12, 12]),
            instruction(59, &[9, 13, 4]),
            instruction(59, &[9, 14, 4]),
        ]
        .concat();
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let (requirements, bindings) = reflect(&bytes).unwrap();
        assert_eq!(requirements.version, [1, 4]);
        assert_eq!(requirements.workgroup_bytes, 32);
        assert_eq!(requirements.capabilities, [11]);
        assert_eq!(requirements.extensions, ["SPV_KHR_16bit_storage"]);
        assert_eq!(requirements.modes, [[11, 0], [4462, 16]]);
        let table: Vec<_> = bindings.iter().map(|b| (b.group, b.binding, b.access)).collect();
        assert_eq!(table, [(0, 0, BindingAccess::Read), (0, 1, BindingAccess::ReadWrite)]);
        assert!(reflect(&bytes[..bytes.len() - 4]).is_err());
        assert!(reflect(&bytes[4..]).is_err());
    }

    #[test]
    fn cooperative_matrix_reflection_requires_one_exact_bf16_f32_operation() {
        let reflect_tile = |scope, component, flags| {
            let words = [
                vec![0x0723_0203, 0x0001_0400, 0, 20, 0],
                instruction(21, &[1, 32, 0]),
                instruction(22, &[2, 16, 0]), // BFloat16KHR
                instruction(22, &[3, 32]),
                instruction(43, &[1, 4, scope]),
                instruction(43, &[1, 5, 8]),
                instruction(43, &[1, 6, 16]),
                instruction(43, &[1, 7, 32]),
                instruction(43, &[1, 8, 0]),
                instruction(43, &[1, 9, 1]),
                instruction(43, &[1, 10, 2]),
                instruction(4456, &[11, component, 4, 5, 7, 8]),
                instruction(4456, &[12, 2, 4, 7, 6, 9]),
                instruction(4456, &[13, 3, 4, 5, 6, 10]),
                instruction(4459, &[13, 14, 15, 16, 17, flags]),
            ];
            let bytes: Vec<_> = words.into_iter().flatten().flat_map(u32::to_le_bytes).collect();
            reflect(&bytes).map(|(requirements, _)| requirements.bf16_mma)
        };
        assert_eq!(reflect_tile(3, 2, 0).unwrap(), Some([8, 16, 32]));
        assert!(reflect_tile(2, 2, 0).is_err()); // Workgroup
        assert!(reflect_tile(3, 3, 0).is_err()); // F32 input
        assert!(reflect_tile(3, 2, 16).is_err()); // SaturatingAccumulation
    }

    #[test]
    fn relaxed_atomics_drop_only_the_storage_class_operand() {
        let module = |bound, zero| {
            let mut words = vec![0x0723_0203, 0x0001_0400, 0, bound, 0];
            words.extend(instruction(21, &[1, 32, 0]));
            words.extend(instruction(43, &[1, 2, 64]));
            words.extend(instruction(43, &[1, 3, 256]));
            words.extend(instruction(43, &[1, 4, 66])); // Acquire | UniformMemory
            if let Some(id) = zero {
                words.extend(instruction(43, &[1, id, 0]));
            }
            words.extend(instruction(54, &[5, 6, 0, 7]));
            words.extend(instruction(227, &[1, 8, 9, 10, zero.unwrap_or(2)]));
            words.extend(instruction(228, &[9, 10, zero.unwrap_or(3), 3]));
            words.extend(instruction(240, &[1, 11, 9, 10, zero.unwrap_or(2), 2]));
            words.extend(instruction(227, &[1, 12, 9, 10, 4]));
            words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()
        };
        let fixed = prepare_shader(&module(13, None)).unwrap().0;
        assert_eq!(fixed, module(14, Some(13)));
        assert_eq!(prepare_shader(&fixed).unwrap().0, fixed);
    }

    #[test]
    fn float_control_modes_get_the_capabilities_they_need() {
        let words = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
        let header = [0x0723_0203, 0x0001_0400, 0, 2, 0];
        // OpCapability Shader and SignedZeroInfNanPreserve, then the modes
        // DenormPreserve, SignedZeroInfNanPreserve and RoundingModeRTE.
        let capabilities = [0x0002_0011, 1, 0x0002_0011, 4466];
        let modes = [
            0x0004_0010,
            1,
            4459,
            16,
            0x0004_0010,
            1,
            4461,
            16,
            0x0004_0010,
            1,
            4462,
            16,
        ];
        let module = words(&[&header[..], &capabilities, &modes].concat());
        let (declared, _) = prepare_shader(&module).unwrap();
        assert_eq!(
            declared,
            words(
                &[
                    &header[..],
                    &capabilities,
                    &[0x0002_0011, 4464, 0x0002_0011, 4467],
                    &modes
                ]
                .concat()
            )
        );
        assert_eq!(prepare_shader(&declared).unwrap().0, declared);
        let (requirements, _) = reflect(&declared).unwrap();
        assert_eq!(requirements.capabilities, [4464, 4466, 4467]);
        assert_eq!(requirements.modes, [[4459, 16], [4461, 16], [4462, 16]]);
        // A module without such a mode is left as it is.
        let plain = words(&[&header[..], &capabilities[..2]].concat());
        assert_eq!(prepare_shader(&plain).unwrap().0, plain);
        assert!(!reflect(&plain).unwrap().0.optional());
        assert!(prepare_shader(&module[..module.len() - 4]).is_err());
    }

    #[test]
    fn separate_products_and_sums_keep_their_rounding_points() {
        let op = |code: u32, result, a, b| [(5u32 << 16) | code, 1, result, a, b];
        let mut bytes = module(32);
        // Two products feed one difference; the first also feeds an addition.
        // The third product stands alone.
        for instruction in [
            op(133, 4, 2, 3),
            op(133, 5, 2, 2),
            op(131, 6, 4, 5),
            op(129, 7, 4, 3),
            op(133, 8, 3, 3),
        ] {
            bytes.extend(instruction.into_iter().flat_map(u32::to_le_bytes));
        }
        let (controlled, _) = prepare_shader(&bytes).unwrap();
        let before_types = 9 * 4;
        let decorations = [4, 6, 5, 7]
            .into_iter()
            .flat_map(|id| [0x0003_0047u32, id, 42])
            .flat_map(u32::to_le_bytes);
        bytes.splice(before_types..before_types, decorations);
        assert_eq!(controlled, bytes);
        assert_eq!(prepare_shader(&controlled).unwrap().0, controlled);
    }

    fn u32s(text: &[u8]) -> Vec<u32> {
        text.as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }
}

/// Return WGSL with the record's binding layout and any limit it exceeds.
fn portable_shader(bytes: &[u8], bindings: &[ShaderBinding], stage: &Path) -> Result<(String, Option<String>)> {
    // WGSL cannot spell a non-finite constant, even an unused one. Let
    // SPIRV-Tools remove only dead constants: a remaining value use still
    // reaches Naga's normal validation. Never edit the published record.
    let cleaned;
    let input = wgsl_input(bytes)?;
    let bytes = input.as_ref().map_or(bytes, |input| &input.bytes);
    let bytes = if input.as_ref().is_some_and(|input| input.prune_constants) {
        let path = stage.join("wgsl-input.spv");
        fs::write(&path, bytes)?;
        cleaned = capture(
            Command::new(tool("SPIRV_OPT", "spirv-opt"))
                .arg("--eliminate-dead-const")
                .arg(path)
                .args(["-o", "-"]),
            stage,
            "wgsl-constants",
        )?;
        &cleaned.stdout[..]
    } else {
        bytes
    };
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: true,
        block_ctx_dump_prefix: None,
    };
    let mut module = naga::front::spv::parse_u8_slice(bytes, &options).context("parse generated SPIR-V")?;
    pass_workgroup_inputs(&mut module);
    portable_module(module, bindings)
}

/// Naga imports SPIR-V input variables as private globals initialized by a
/// compute wrapper. WGSL cannot prove a private load is uniform, even in the
/// dispatch guard around the whole kernel. Pass the two workgroup-wide inputs
/// by value instead. Invocation IDs must remain invocation-dependent.
fn pass_workgroup_inputs(module: &mut naga::Module) {
    use naga::{
        Binding,
        BuiltIn,
        Expression,
        Statement,
    };

    let [entry] = module.entry_points.as_mut_slice() else {
        return;
    };
    let wrapper = &mut entry.function;
    // The generated wrapper initializes inputs, calls the inlined kernel once
    // and returns. Match bindings and handles, never generated identifier names.
    let body = match &mut wrapper.body[..] {
        [body @ .., Statement::Return { value: None }] => body,
        body => body,
    };
    let [
        stores @ ..,
        Statement::Call {
            function,
            arguments,
            result: None,
        },
    ] = body
    else {
        return;
    };
    if module.functions.len() != 1 || !arguments.is_empty() {
        return;
    }
    let kernel = &mut module.functions[*function];
    let mut inputs = Vec::new();
    for (at, statement) in stores.iter().enumerate() {
        let Statement::Store { pointer, value } = *statement else {
            return;
        };
        let (Expression::GlobalVariable(global), Expression::FunctionArgument(index)) =
            (&wrapper.expressions[pointer], &wrapper.expressions[value])
        else {
            return;
        };
        let input = &wrapper.arguments[*index as usize];
        if module.global_variables[*global].space != naga::AddressSpace::Private {
            return;
        }
        if matches!(
            input.binding,
            Some(Binding::BuiltIn(BuiltIn::NumWorkGroups | BuiltIn::WorkGroupId))
        ) {
            inputs.push((at, *global, value, input.ty));
        }
    }
    if inputs.is_empty() {
        return;
    }
    for &(_, _, value, ty) in &inputs {
        kernel.arguments.push(naga::FunctionArgument {
            name: None,
            ty,
            binding: None,
        });
        arguments.push(value);
    }
    let mut forwarded = BTreeSet::new();
    for (handle, expression) in kernel.expressions.iter_mut() {
        match *expression {
            Expression::GlobalVariable(global) => {
                let Some(index) = inputs.iter().position(|&(_, input, _, _)| input == global) else {
                    continue;
                };
                *expression = Expression::FunctionArgument(index as u32);
                forwarded.insert(handle);
            }
            Expression::Load { pointer } if forwarded.contains(&pointer) => {
                // Arguments are in scope on entry. An identity .xyz preserves
                // the load's position in its block's Emit range, including in loops.
                *expression = Expression::Swizzle {
                    size: naga::VectorSize::Tri,
                    vector: pointer,
                    pattern: naga::SwizzleComponent::XYZW,
                };
            }
            _ => {}
        }
    }
    for (at, ..) in inputs.into_iter().rev() {
        wrapper.body.cull(at..=at);
    }
}

/// Naga 30's Metal writer emits `continuing` before the loop body. A body
/// value used there can be recomputed after an earlier assignment has changed
/// its inputs (e.g. advance a packet index, then sum the wrong packet).
/// Keep the backedge stores in the scope that computed their values instead.
///
/// LLVM's structured loops end in a conditional break or continue. A continue
/// in tail position is just fallthrough. Return whether any other continue
/// targets the enclosing loop: moving its updates would skip them on that path.
fn inline_loop_updates(block: &mut naga::Block, tail: bool) -> bool {
    use naga::Statement;

    if tail && matches!(block.last(), Some(Statement::Continue)) {
        block.cull(block.len() - 1..);
    }
    let mut jumps = false;
    let len = block.len();
    for (i, statement) in block.iter_mut().enumerate() {
        let tail = tail && i + 1 == len;
        match statement {
            Statement::Block(inner) => jumps |= inline_loop_updates(inner, tail),
            Statement::If { accept, reject, .. } => {
                jumps |= inline_loop_updates(accept, tail);
                jumps |= inline_loop_updates(reject, tail);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    jumps |= inline_loop_updates(&mut case.body, false);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let inline = break_if.is_none() && !continuing.is_empty();
                let early = inline_loop_updates(body, inline);
                inline_loop_updates(continuing, false);
                if inline && !early {
                    body.append(continuing);
                }
            }
            Statement::Continue => jumps = true,
            _ => {}
        }
    }
    jumps
}

fn portable_module(mut module: naga::Module, bindings: &[ShaderBinding]) -> Result<(String, Option<String>)> {
    for (_, function) in module.functions.iter_mut() {
        inline_loop_updates(&mut function.body, false);
    }
    for entry in &mut module.entry_points {
        inline_loop_updates(&mut entry.function.body, false);
    }
    // Naga 30 loses member NonWritable on Block + StorageBuffer. Restore only
    // the reflected read-only bindings: a pass can read a writable scratch
    // buffer without writing it. Its layout still has to match the packet.
    for (_, variable) in module.global_variables.iter_mut() {
        let (Some(slot), naga::AddressSpace::Storage { access }) = (&variable.binding, &mut variable.space) else {
            continue;
        };
        if bindings.contains(&ShaderBinding {
            group: slot.group,
            binding: slot.binding,
            access: BindingAccess::Read,
        }) {
            access.remove(naga::StorageAccess::STORE);
        }
    }
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .context("validate portable shader capabilities")?;
    let text =
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty()).context("write WGSL")?;
    let parsed = naga::front::wgsl::parse_str(&text).map_err(|error| anyhow::anyhow!(error.emit_to_string(&text)))?;
    ensure!(
        storage_bindings(&parsed)? == bindings,
        "the WGSL translation declares other storage bindings than the SPIR-V"
    );
    Ok((text, past_wgsl_limits(&parsed)?))
}

/// The bytes of variables one function may declare before a WGSL
/// implementation is free to refuse it.
const WGSL_FUNCTION_VARIABLE_BYTES: u64 = 8192;
/// The elements one array constructor may have before a WGSL implementation
/// is free to refuse it.
const WGSL_ARRAY_CONSTRUCTOR_ELEMENTS: usize = 2047;

/// Which of two limits that WGSL guarantees only up to the translation
/// passes, if either: the bytes of variables one function declares and the
/// elements of one array constructor. Naga, which reads the translation for a
/// provider, checks neither, so such a translation is published and accepted
/// there; another implementation may refuse it. A constant table, which the
/// translation keeps as a variable of each function that reads it with an
/// array constructor for its initializer, can pass both. The other limits of
/// WGSL are not asked.
fn past_wgsl_limits(module: &naga::Module) -> Result<Option<String>> {
    let mut layouter = naga::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|error| anyhow::anyhow!("lay out the WGSL translation's types: {error}"))?;
    let constructed = |expressions: &naga::Arena<naga::Expression>| {
        expressions
            .iter()
            .filter_map(|(_, expression)| match expression {
                naga::Expression::Compose { ty, components }
                    if matches!(module.types[*ty].inner, naga::TypeInner::Array { .. }) =>
                {
                    Some(components.len())
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    };
    // WGSL's byte-size. Naga lays a bool out in one byte where WGSL counts
    // four, which is all the two disagree on for the scalars and vectors a
    // translation declares; a composite is counted as Naga lays it out.
    let size = |ty: naga::Handle<naga::Type>| match module.types[ty].inner {
        naga::TypeInner::Scalar(scalar) if scalar.kind == naga::ScalarKind::Bool => 4,
        naga::TypeInner::Vector { size, scalar } if scalar.kind == naga::ScalarKind::Bool => 4 * size as u64,
        _ => u64::from(layouter[ty].size),
    };
    let (mut bytes, mut elements) = (0, constructed(&module.global_expressions));
    let functions = module
        .functions
        .iter()
        .map(|(_, function)| function)
        .chain(module.entry_points.iter().map(|entry| &entry.function));
    for function in functions {
        let declared = function
            .local_variables
            .iter()
            .map(|(_, variable)| size(variable.ty))
            .sum();
        bytes = bytes.max(declared);
        elements = elements.max(constructed(&function.expressions));
    }
    let mut past = Vec::new();
    if bytes > WGSL_FUNCTION_VARIABLE_BYTES {
        past.push(format!(
            "a function declares {bytes} bytes of variables and WGSL guarantees {WGSL_FUNCTION_VARIABLE_BYTES}"
        ));
    }
    if elements > WGSL_ARRAY_CONSTRUCTOR_ELEMENTS {
        past.push(format!(
            "an array constructor has {elements} elements and WGSL guarantees {WGSL_ARRAY_CONSTRUCTOR_ELEMENTS}"
        ));
    }
    Ok((!past.is_empty()).then(|| past.join("; ")))
}

#[derive(serde::Deserialize)]
struct DeviceLibraries {
    version: u32,
    target: String,
    libraries: Vec<PathBuf>,
}

// LLVM emission stops before rustc's native link step. Consume the same input
// list that compute's build.rs uses for its device-link.rs declarations.
fn device_libraries(cargo_output: &[u8], compute_id: &str) -> Result<Vec<PathBuf>> {
    let mut manifests = Vec::new();
    for line in cargo_output
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let message: serde_json::Value = serde_json::from_slice(line).context("read Cargo build messages")?;
        if message["reason"] != "build-script-executed" || message["package_id"] != compute_id {
            continue;
        }
        let out_dir = message["out_dir"].as_str().context("compute build-script OUT_DIR")?;
        let path = Path::new(out_dir).join("device-libraries.json");
        if !path.is_file() {
            continue;
        } // A host-side instance has no device libraries.
        let manifest: DeviceLibraries =
            serde_json::from_slice(&fs::read(&path)?).with_context(|| format!("read {}", path.display()))?;
        if manifest.target != DONOR {
            continue;
        }
        ensure!(
            manifest.version == 1,
            "unsupported compute device-library manifest version"
        );
        manifests.push((path, manifest));
    }
    manifests.sort_by(|left, right| left.0.cmp(&right.0));
    manifests.dedup_by(|left, right| left.0 == right.0);
    ensure!(
        manifests.len() == 1,
        "expected one clumsy-compute device-library manifest for {DONOR}, found {}",
        manifests.len()
    );
    let (_, manifest) = manifests.pop().expect("one manifest");
    ensure!(
        !manifest.libraries.is_empty(),
        "compute declared no device bitcode libraries"
    );
    manifest
        .libraries
        .into_iter()
        .map(|path| {
            ensure!(path.is_absolute(), "compute device-library paths must be absolute");
            path.canonicalize()
                .with_context(|| format!("resolve declared device bitcode {}", path.display()))
        })
        .collect()
}

struct Llvm {
    directory: PathBuf,
    plugin: PathBuf,
    plugin_identity: Box<str>,
    version: String,
}

impl Llvm {
    fn command(&self, name: &str) -> Command {
        Command::new(self.directory.join(name))
    }

    fn opt(&self, layout: &str) -> Command {
        let mut command = self.command("opt");
        command
            .arg(format!("-load-pass-plugin={}", self.plugin.display()))
            .arg(format!("--data-layout={layout}"));
        command
    }
}

/// Each family keeps its own plugin alongside the pass diagnostics. Concurrent
/// families in one xtask can also share a single cold C++ compilation.
fn shader_plugin(directory: &Path, bindir: &Path, version: &str, flags: &[String]) -> Result<(PathBuf, Box<str>)> {
    const SOURCE: &str = include_str!("spirv/lowering.cpp");
    const OPTIONS: [&str; 3] = ["-shared", "-fPIC", "-O2"];
    let cxx = tool("CXX", "clang++");
    let compiler = capture(Command::new(&cxx).arg("--version"), directory, "cxx-version")?;
    let key = sha256(&serde_json::to_vec(&(
        SOURCE,
        bindir,
        version,
        OPTIONS,
        flags,
        cxx.as_encoded_bytes(),
        compiler.stdout,
        compiler.stderr,
    ))?);
    let name = format!("clumsy-spirv{}", env::consts::DLL_SUFFIX);
    let plugin = directory.join(&name);
    let receipt = directory.join("clumsy-spirv.sha256");
    let identity = |bytes: &[u8]| format!("{key} {}", sha256(bytes));
    if let Ok(bytes) = fs::read(&plugin) {
        let expected = identity(&bytes);
        if fs::read_to_string(&receipt).is_ok_and(|value| value == expected) {
            return Ok((plugin, expected.into()));
        }
    }

    struct Compiled {
        key: Box<str>,
        bytes: Box<[u8]>,
    }
    static COMPILED: std::sync::Mutex<Option<Compiled>> = std::sync::Mutex::new(None);
    let mut compiled = COMPILED.lock().expect("shader plugin build panicked");
    if compiled.as_ref().is_none_or(|built| *built.key != key) {
        let staged = compile_plugin(
            directory,
            "lowering.cpp",
            SOURCE,
            &format!("build-{name}"),
            |cxx, source| {
                cxx.args(OPTIONS).args(flags).arg(source);
            },
        )?;
        let bytes = fs::read(&staged)?;
        fs::remove_file(staged)?;
        *compiled = Some(Compiled {
            key: key.clone().into(),
            bytes: bytes.into_boxed_slice(),
        });
    }
    let bytes = &compiled.as_ref().expect("compiled plugin").bytes;
    let built = identity(bytes);
    publish_changed(&plugin, bytes)?;
    publish_changed(&receipt, built.as_bytes())?;
    Ok((plugin, built.into()))
}

fn llvm(directory: &Path) -> Result<Llvm> {
    let executable = tool("LLVM_CONFIG", "llvm-config-23");
    let version = llvm_config(&executable, directory, &["--version"], "llvm-version")?;
    ensure!(
        llvm_major(&version, "") == Some(23),
        "the shader pass requires LLVM 23, found {version}"
    );
    let bindir = PathBuf::from(llvm_config(&executable, directory, &["--bindir"], "llvm-bindir")?);
    // This plugin is loaded by the SDK's opt, so it links that SDK's libraries.
    let flags = llvm_flags(
        &executable,
        directory,
        &[
            "--cxxflags",
            "--ldflags",
            "--system-libs",
            "--libs",
            "core",
            "passes",
            "analysis",
        ],
        "llvm-flags",
    )?;
    let (plugin, plugin_identity) = shader_plugin(directory, &bindir, &version, &flags)?;
    Ok(Llvm {
        directory: bindir,
        plugin,
        plugin_identity,
        version,
    })
}

const DONOR_FLAGS: &[&str] = &[
    "--cfg=clumsy_spirv",
    "--check-cfg=cfg(clumsy_spirv)",
    "-Copt-level=3",
    "-Ccodegen-units=1",
    "-Cpanic=immediate-abort",
    "-Zunstable-options",
    "-Cno-prepopulate-passes",
    "-Cembed-bitcode=yes",
    // Family manifests may also request cdylibs. Their incidental WASM
    // links must not consume shader bitcode: the final LLVM link owns it.
    "-Zlink-native-libraries=no",
    // These unused cdylibs may import shader markers. The selected shader's
    // final verifier rejects every unresolved nonintrinsic declaration.
    "-Clink-arg=--allow-undefined",
    "-Zmerge-functions=disabled",
    "-Zmir-enable-passes=-JumpThreading",
    "-Coverflow-checks=off",
    "-Cdebug-assertions=off",
];

/// Select the same Rust target, cfgs and core for shader compilation and linting.
pub fn configure_donor(cargo: &mut Command) {
    cargo
        .args([
            "--target",
            DONOR,
            "-Zbuild-std=core",
            "-Zbuild-std-features=compiler-builtins-mem",
        ])
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS")
        .env("CARGO_ENCODED_RUSTFLAGS", DONOR_FLAGS.join("\x1f"));
}

/// Compile the donor once, discover its generated wrappers, then lower and
/// validate every eligible entry (or the explicit diagnostic selection).
pub fn build(options: &BuildSpirv) -> Result<Vec<BuiltSpirv>> {
    ensure!(
        env::var_os("OUT_DIR").is_none(),
        "run spirv before the host build, never recursively from build.rs"
    );
    let dimensions = workgroup(&options.workgroup_size)?;
    for entry in &options.entry {
        ensure!(
            symbol(entry),
            "invalid shader export {entry:?}; use an unmangled identifier other than main"
        );
    }
    let mut unique = options.entry.clone();
    unique.sort();
    unique.dedup();
    ensure!(unique.len() == options.entry.len(), "duplicate shader exports");
    let manifest = options
        .manifest_path
        .as_deref()
        .unwrap_or(Path::new("Cargo.toml"))
        .canonicalize()
        .context("resolve shader manifest")?;
    let root = manifest.parent().context("manifest directory")?;
    let directory = options
        .target_dir
        .clone()
        .unwrap_or_else(|| root.join("target/clumsy-spirv"));
    fs::create_dir_all(&directory)?;
    let directory = directory.canonicalize()?;
    let mut metadata = options.cargo(root);
    metadata
        .args(["metadata", "--format-version=1", "--manifest-path"])
        .arg(&manifest)
        .arg("--no-default-features")
        // Keep dependency IDs while restricting metadata to the shader donor.
        .args(["--filter-platform", DONOR]);
    options.resolution(&mut metadata);
    let metadata: serde_json::Value = serde_json::from_slice(&capture(&mut metadata, &directory, "metadata")?.stdout)?;
    let members = metadata["workspace_members"].as_array().context("workspace members")?;
    let selected: Vec<_> = metadata["packages"]
        .as_array()
        .context("packages")?
        .iter()
        .filter(|p| {
            members.contains(&p["id"])
                && match &options.package {
                    Some(name) => p["name"] == *name,
                    None => p["manifest_path"].as_str() == manifest.to_str(),
                }
        })
        .collect();
    ensure!(selected.len() == 1, "select exactly one shader package with --package");
    let package = selected[0]["name"].as_str().context("package name")?;
    let compute: Vec<_> = metadata["packages"]
        .as_array()
        .context("packages")?
        .iter()
        .filter(|p| p["name"] == "clumsy-compute")
        .collect();
    ensure!(
        compute.len() == 1,
        "shader package requires one clumsy-compute dependency"
    );
    let compute_id = compute[0]["id"].as_str().context("compute package ID")?;
    let targets = selected[0]["targets"].as_array().context("package targets")?;
    ensure!(
        targets.iter().any(|t| t["kind"]
            .as_array()
            .is_some_and(|k| k.iter().any(|v| matches!(v.as_str(), Some("lib" | "rlib" | "cdylib"))))),
        "shader package must contain a library"
    );

    let rustc = capture(
        options.command(tool("RUSTC", "rustc"), root).arg("-vV"),
        &directory,
        "rustc",
    )?;
    let rustc = String::from_utf8(rustc.stdout)?;
    ensure!(
        rustc.contains("nightly") || rustc.contains("-dev"),
        "spirv requires nightly Rust and rust-src"
    );
    ensure!(
        llvm_major(&rustc, "LLVM version:") == Some(23),
        "rustc and the shader SDK must both use LLVM 23"
    );
    let spec = capture(
        options.command(tool("RUSTC", "rustc"), root).args([
            "--target",
            DONOR,
            "-Zunstable-options",
            "--print",
            "target-spec-json",
        ]),
        &directory,
        "donor-spec",
    )?;
    let spec: serde_json::Value = serde_json::from_slice(&spec.stdout)?;
    let layout = spec["data-layout"].as_str().context("donor data layout")?;
    ensure!(
        spec["target-pointer-width"] == 32 || spec["target-pointer-width"] == "32",
        "expected a 32-bit donor"
    );
    let llvm = llvm(&directory)?;
    let bitcode = directory.join("rust.bc");
    let mut cargo = options.cargo(root);
    cargo
        .args(["rustc", "--message-format=json-render-diagnostics", "--manifest-path"])
        .arg(&manifest)
        .args(["-p", package, "--lib", "--release", "--no-default-features"]);
    configure_donor(&mut cargo);
    let jobs = options.workers()?;
    cargo.arg("--jobs").arg(jobs.to_string());
    cargo.arg("--target-dir").arg(directory.join("cargo"));
    options.resolution(&mut cargo);
    for feature in &options.features {
        cargo.arg("--features").arg(feature);
    }
    cargo
        .args(["--crate-type=cdylib", "--", "-Clto=fat"])
        .arg(format!("--emit=llvm-bc={}", bitcode.display()))
        // This bitcode is input to the shader passes, not a host executable.
        // Incremental rustc changes MIR inlining even with one codegen unit,
        // leaving wide arithmetic and byte arrays the passes cannot legalize.
        // Reuse happens at the selective LLVM link below.
        .env("CARGO_INCREMENTAL", "0");
    let cargo_output = capture(&mut cargo, &directory, "cargo")?;
    ensure!(bitcode.is_file(), "rustc did not produce the requested bitcode");
    let libraries = device_libraries(&cargo_output.stdout, compute_id)?;
    let out = std::path::absolute(options.out_dir.as_deref().unwrap_or(Path::new("artifacts")))?;
    let discovered = directory.join("discovered.bc");
    let registrations = capture(
        llvm.opt(layout)
            .arg("-passes=clumsy-spirv-discover")
            .arg(&bitcode)
            .arg("-o")
            .arg(&discovered),
        &directory,
        "discovery",
    )?;
    let source = discovery::read(&registrations.stdout)?;
    let plan = discovery::Plan::new(&source, &options.entry, dimensions, &options.entry_workgroup_size)?;
    let inventory = out.join("shader-inventory.json");
    plan.save(&inventory)?;
    eprintln!(
        "SPIRV_DISCOVERED {} registrations, {} selected; {}",
        source.len(),
        plan.candidates.len(),
        inventory.display()
    );
    // Keep the donor separate: a sibling edit need not change this entry.
    // Device libraries also supply leaves after optimization, so the first
    // selective link alone cannot account for them. Naga always runs.
    let mut inputs = Sha256::new();
    let mut add_input = |bytes: &[u8]| {
        inputs.update((bytes.len() as u64).to_le_bytes());
        inputs.update(bytes);
    };
    for part in [
        include_str!("spirv.rs"),
        include_str!("spirv/discovery.rs"),
        include_str!("spirv/lowering.cpp"),
        include_str!("toolchain/mod.rs"),
        include_str!("toolchain/command.rs"),
        layout,
        &rustc,
        &llvm.version,
        &llvm.plugin_identity,
    ] {
        add_input(part.as_bytes());
    }
    for (name, fallback) in [("SPIRV_OPT", "spirv-opt"), ("SPIRV_VAL", "spirv-val")] {
        let version = capture(
            Command::new(tool(name, fallback)).arg("--version"),
            &directory,
            fallback,
        )?;
        // Some SPIRV-Tools builds report the optimizer version on stderr.
        add_input(&version.stdout);
        add_input(&version.stderr);
    }
    for path in &libraries {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        add_input(&bytes);
    }
    let family = Family {
        int64: options.int64,
        llvm: &llvm,
        layout,
        bitcode: &discovered,
        libraries: &libraries,
        directory: &directory,
        out: &out,
        record: serde_json::json!({"package":package,"manifest":manifest,
            "max_workgroups_per_dimension":MAX_WORKGROUPS_PER_DIMENSION,
            "profile":crate::SHADER_PROFILE,"math":"native-shader",
            "donor":DONOR,"donor_layout":layout,"target":SHADER,"rustc":rustc,
            "llvm":llvm.version,"rustflags":DONOR_FLAGS,"root_rustflags":["-Clto=fat"],"features":options.features,
            "device_libraries":libraries,"int64":options.int64,
            "preferred_native":options.int64.preferred()}),
        inputs: inputs
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
            .into(),
        donor: sha256(&fs::read(&discovered)?).into(),
    };
    let results = pooled(jobs, &plan.candidates, |entry| {
        if let Some(reason) = &entry.refusal {
            bail!("{reason}");
        }
        family
            .entry(&entry.entry, entry.dimensions)
            .with_context(|| format!("build shader {}", entry.entry))
    });
    let built = plan.finish(results, &inventory)?;
    if built.is_empty() {
        if let Some(name) = &options.name {
            crate::ImageStore::new(&out).withdraw_shaders(name, crate::SHADER_PROFILE)?;
        }
        ensure!(!options.verify, "no SPIR-V entries to verify");
        return Ok(built);
    }
    if let Some(name) = &options.name {
        let stored = crate::ImageStore::new(&out).publish_shaders(
            name,
            crate::SHADER_PROFILE,
            &built,
            crate::archive::Compression::Development,
        )?;
        if options.verify {
            verify::published(&stored, &built, jobs)?;
        }
        eprintln!("SPIRV_MODULE_PASS {}", stored.path.display());
    } else if options.verify {
        verify::loose(&built, jobs)?;
    }
    Ok(built)
}

/// What the entries of one build share.
struct Family<'a> {
    int64: Int64Policy,
    llvm: &'a Llvm,
    layout: &'a str,
    bitcode: &'a Path,
    libraries: &'a [PathBuf],
    directory: &'a Path,
    out: &'a Path,
    /// The receipt fields that are the same for every entry.
    record: serde_json::Value,
    /// Inputs shared even when the family is recompiled.
    inputs: Box<str>,
    /// The whole discovered module, for skipping even the selective link.
    donor: Box<str>,
}

impl Family<'_> {
    /// Publish one export. Its records are lowered and validated unless the
    /// receipt already records these inputs and the modules it names are
    /// still the ones built. The binding table and each record's requirements
    /// are read from the SPIR-V. The WGSL translation is attempted on every
    /// run, since it follows the builder's own Naga, which no receipt
    /// records; an entry that does not translate is published without one.
    fn entry(&self, entry: &str, dimensions: [u32; 3]) -> Result<BuiltSpirv> {
        let stage = self.directory.join(entry);
        fs::create_dir_all(&stage)?;
        let glue = glue(entry, self.layout, dimensions);
        let spirv_path = |index| self.out.join(member(entry, index));
        let wgsl_path = self.out.join(format!("{entry}.wgsl"));
        let receipt = self.out.join(format!("{entry}.json"));
        let key = |module: &str| entry_inputs(&self.inputs, module, entry, &glue, self.int64);
        let family_inputs = key(&self.donor);
        let linked = stage.join("linked.bc");
        let (inputs, cached) = reuse(&receipt, &family_inputs, spirv_path, || {
            let entry_glue = stage.join("entry.ll");
            fs::write(&entry_glue, &glue)?;
            // The first module roots the link. Import only this wrapper's
            // transitive definitions, not every export in the family.
            capture(
                self.llvm
                    .command("llvm-link")
                    .arg("--only-needed")
                    .arg(&entry_glue)
                    .arg(self.bitcode)
                    .args(self.libraries)
                    .arg("-o")
                    .arg(&linked),
                &stage,
                "link",
            )?;
            Ok(key(&sha256(&fs::read(&linked)?)))
        })?;
        let (modules, status) = match cached {
            Some(modules) => (modules, "CURRENT"),
            None => (self.lower(entry, &stage, &linked)?, "PASS"),
        };
        let mut records = Vec::with_capacity(modules.len());
        let mut bindings = None;
        for (index, module) in modules.iter().enumerate() {
            let (requirements, declared) = reflect(&module.bytes)?;
            ensure!(
                self.int64 != Int64Policy::Software || !requirements.capabilities.contains(&11),
                "software Int64 policy rejected an Int64 requirement in {entry} record {index}"
            );
            // A provider builds one layout for the entry, whichever record
            // its device takes.
            ensure!(
                *bindings.get_or_insert_with(|| declared.clone()) == declared,
                "the records of {entry} declare different storage bindings"
            );
            records.push(BuiltRecord {
                spirv: spirv_path(index),
                requirements,
            });
        }
        let (bindings, last) = bindings.zip(modules.last()).context("an entry has no record")?;
        // The translation is a second product: an entry without one still
        // publishes its SPIR-V. It has no requirements of its own to compare
        // with a device, so only a record that asks nothing optional gets
        // one. A translation that declares other bindings would not fit the
        // layout a provider builds from this record.
        let wgsl = if records.last().is_some_and(|record| record.requirements.optional()) {
            Err(anyhow::anyhow!("every record asks for an optional device capability"))
        } else {
            portable_shader(&last.bytes, &bindings, &stage).map(|(text, past)| {
                if let Some(past) = past {
                    eprintln!("SPIRV_BUILD_WGSL_LIMIT {entry}: {past}");
                }
                text
            })
        };
        let wgsl = match wgsl {
            Ok(text) => Some(text),
            Err(error) => {
                eprintln!("SPIRV_BUILD_NO_WGSL {entry}: {error:#}");
                None
            }
        };
        let mut record = self.record.clone();
        let table: Vec<_> = records
            .iter()
            .zip(&modules)
            .map(|(record, module)| {
                serde_json::json!({
                    "spirv": record.spirv,
                    "spirv_sha256": sha256(&module.bytes),
                    "requirements": record.requirements,
                    "lowering": module.profile,
                })
            })
            .collect();
        for (field, value) in [
            ("entry", serde_json::json!(entry)),
            ("workgroup_size", serde_json::json!(dimensions)),
            ("bindings", serde_json::json!(bindings)),
            ("family_inputs_sha256", serde_json::json!(family_inputs)),
            ("inputs_sha256", serde_json::json!(inputs)),
            ("records", serde_json::json!(table)),
            ("wgsl", serde_json::json!(wgsl.as_ref().map(|_| &wgsl_path))),
            (
                "wgsl_sha256",
                serde_json::json!(wgsl.as_ref().map(|text| sha256(text.as_bytes()))),
            ),
        ] {
            record[field] = value;
        }
        for (record, module) in records.iter().zip(&modules) {
            publish_changed(&record.spirv, &module.bytes)?;
        }
        // Records an earlier build published beyond these are no longer the entry's.
        for stale in (records.len()..).map(spirv_path).take_while(|path| path.exists()) {
            fs::remove_file(stale)?;
        }
        match &wgsl {
            Some(text) => publish_changed(&wgsl_path, text.as_bytes())?,
            // A translation left by an earlier build no longer belongs to this module.
            None if wgsl_path.exists() => fs::remove_file(&wgsl_path)?,
            None => {}
        }
        publish_changed(&receipt, &serde_json::to_vec_pretty(&record)?)?;
        let published: Vec<_> = records
            .iter()
            .map(|record| record.spirv.display().to_string())
            .collect();
        eprintln!(
            "SPIRV_BUILD_{status} {entry}: {} int64={} lowering={}",
            published.join(", "),
            self.int64.name(),
            lowering_outcome(&modules)
        );
        Ok(BuiltSpirv {
            entry: entry.to_owned(),
            records,
            wgsl: wgsl.map(|_| wgsl_path),
            receipt,
            workgroup_size: dimensions,
            bindings,
        })
    }

    /// The validated SPIR-V of each record of the linked entry,
    /// most native first, with the intermediate files in `stage`.
    ///
    /// One optimized module serves every record. The first is lowered for the
    /// capabilities selected by the Int64 policy. A shader that then asks nothing optional
    /// is the only record: the portable lowering would produce the same
    /// module. Otherwise the portable lowering follows as the last record, for
    /// a device that refuses the first. Either form may be missing: an entry
    /// with no portable form runs only where its native record is granted,
    /// and an entry whose native form does not lower keeps the portable one.
    fn lower(&self, entry: &str, stage: &Path, linked: &Path) -> Result<Vec<LoweredRecord>> {
        let optimized = stage.join("optimized.ll");
        capture(
            self.llvm
                .opt(self.layout)
                .args([
                    "-S",
                    "-passes=internalize,default<O3>,globaldce",
                    STATIC_VECTOR_ALIASING,
                    "-internalize-public-api-list=main",
                ])
                .args(INLINE_THRESHOLDS)
                .arg(linked)
                .arg("-o")
                .arg(&optimized),
            stage,
            "optimize",
        )?;
        let preferred = self.record(&stage.join("native"), &optimized, self.int64.preferred());
        select_records(entry, preferred, || {
            self.record(&stage.join("portable"), &optimized, "")
        })
    }

    /// Lower the optimized module to one validated record, for the optional
    /// capabilities `native` names, with the intermediate files in `stage`.
    /// No capability gives the portable record.
    fn record(&self, stage: &Path, optimized: &Path, native: &str) -> Result<Vec<u8>> {
        let Self {
            llvm,
            layout,
            libraries,
            ..
        } = *self;
        fs::create_dir_all(stage)?;
        let native = if native.is_empty() {
            String::new()
        } else {
            format!("<native={native}>")
        };
        let prepared = stage.join("prepared.ll");
        capture(
            llvm.opt(layout)
                .arg("-S")
                .arg(format!(
                    "-passes=clumsy-spirv-prepare{native},default<O3>,\
                     function(infer-address-spaces,instcombine<no-verify-fixpoint>),\
                     globaldce,verify"
                ))
                .arg(STATIC_VECTOR_ALIASING)
                .arg(optimized)
                .arg("-o")
                .arg(&prepared),
            stage,
            "prepare",
        )?;
        let accesses = stage.join("accesses.ll");
        capture(
            llvm.opt(layout)
                .arg("-S")
                .arg(format!(
                    "-passes=function(clumsy-spirv-packet-copies,sroa,scalarizer<load-store>,\
                     clumsy-spirv-private-choices,dce,\
                     clumsy-spirv-private-storage,sroa,instcombine<no-verify-fixpoint>,dce,\
                     scalarizer<load-store>,\
                     clumsy-spirv-selected-accesses,clumsy-spirv-wide-compares,clumsy-spirv-accesses{native},\
                     instcombine<no-verify-fixpoint>,dce),globaldce,verify"
                ))
                .arg(&prepared)
                .arg("-o")
                .arg(&accesses),
            stage,
            "accesses",
        )?;
        let leaves = stage.join("leaves.ll");
        capture(
            llvm.command("llvm-link")
                .arg("-S")
                .arg(&accesses)
                .args(libraries)
                .arg("-o")
                .arg(&leaves),
            stage,
            "link-leaves",
        )?;
        let lowered = stage.join("lowered.ll");
        // Final legalization follows normal optimization. InstCombine here would
        // recreate funnel intrinsics whose backend expansion exports helpers.
        // Expand vector reductions first: scalarizer alone leaves their narrow
        // vector operands live across the integer widening pass.
        // StructurizeCFG requires switches to have been lowered to branches.
        // Word-array access chains must be finalized after EarlyCSE and helper
        // inlining: either can fold a constant GEP back into a constant expression.
        // Private pointer choices may also return during optimization/inlining;
        // normalize them after the final inliner without another InstCombine.
        // `internalize` also makes workgroup variables local, so no pass that
        // reasons about a whole program's globals may follow it.
        capture(
            llvm.opt(layout)
                .arg("-S")
                .arg(format!(
                    "-passes=internalize,clumsy-spirv-inline-narrow,always-inline,clumsy-spirv-constant-tables,\
                     function(infer-address-spaces,clumsy-spirv-atomics,\
                     clumsy-spirv-storage-words,\
                     clumsy-spirv-packed-vectors,expand-reductions,scalarizer,clumsy-spirv-narrow-integers,\
                     clumsy-spirv-signed-ops,clumsy-spirv-numeric-conversions{native},\
                     clumsy-spirv-bit-scans,clumsy-spirv-float-extrema,clumsy-spirv-copysign,clumsy-spirv-float-rounding,\
                     clumsy-spirv-multiply-high{native},lower-switch,clumsy-spirv-word-pairs{native},dce,early-cse),\
                     clumsy-spirv-word-divisions,always-inline,\
                     function(clumsy-spirv-bit-scans,clumsy-spirv-private-choices,dce,structurizecfg,\
                     clumsy-spirv-float-compares,clumsy-spirv-word-arrays,dce),\
                     globaldce,clumsy-spirv-float-controls{native},\
                     clumsy-spirv-verify{native},verify"
                ))
                .arg("-internalize-public-api-list=main")
                .arg(&leaves)
                .arg("-o")
                .arg(&lowered),
            stage,
            "legalize",
        )?;
        let raw = stage.join("raw.spv");
        // LLVM IR is already optimized. LLVM 23's machine scheduling can move
        // instructions between OpSelectionMerge and its branch; encode without
        // that scheduling, then optimize validated SPIR-V with SPIRV-Tools.
        capture(
            llvm.command("llc")
                .args(["-O0", "-filetype=obj"])
                .arg("--spirv-ext=+SPV_KHR_vulkan_memory_model,+SPV_KHR_bfloat16,+SPV_KHR_cooperative_matrix")
                .arg(format!("-mtriple={SHADER}"))
                .arg(&lowered)
                .arg("-o")
                .arg(&raw),
            stage,
            "codegen",
        )?;
        let (bytes, matrix) = prepare_shader(&fs::read(&raw)?)?;
        fs::write(&raw, bytes)?;
        let clean = stage.join("shader.spv");
        // SPIRV-Tools 2026.1 trims SPV_KHR_vulkan_memory_model even for
        // SPIR-V 1.4, where VulkanMemoryModel still needs that extension.
        capture(
            Command::new(tool("SPIRV_OPT", "spirv-opt"))
                .arg("-O")
                .args((!matrix).then_some("--trim-capabilities"))
                .arg(&raw)
                .arg("-o")
                .arg(&clean),
            stage,
            "spirv-opt",
        )?;
        let bytes = without_unused_int8(&fs::read(&clean)?)?;
        fs::write(&clean, &bytes)?;
        capture(verify::validator().arg(&clean), stage, "spirv-val")?;
        Ok(bytes)
    }
}

/// Lowering choices are provenance, distinct from capabilities that survived optimization.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum LoweringProfile {
    Preferred,
    Portable,
}

#[derive(Debug, Eq, PartialEq)]
struct LoweredRecord {
    bytes: Box<[u8]>,
    profile: LoweringProfile,
}

fn select_records(
    entry: &str,
    preferred: Result<Vec<u8>>,
    portable: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Vec<LoweredRecord>> {
    let preferred = preferred.map(|bytes| LoweredRecord {
        bytes: bytes.into_boxed_slice(),
        profile: LoweringProfile::Preferred,
    });
    if let Ok(record) = &preferred {
        let requirements = reflect(&record.bytes)?.0;
        // A matrix entry has no software lowering. Its caller retains the
        // distinct ALU entry, with its own launch geometry.
        if !requirements.optional() || requirements.bf16_mma.is_some() {
            return Ok(vec![preferred?]);
        }
    }
    let portable = portable().map(|bytes| LoweredRecord {
        bytes: bytes.into_boxed_slice(),
        profile: LoweringProfile::Portable,
    });
    match (preferred, portable) {
        (Ok(preferred), Ok(portable)) => Ok(vec![preferred, portable]),
        (Ok(preferred), Err(error)) => {
            eprintln!("SPIRV_BUILD_NO_PORTABLE {entry}: {error:#}");
            Ok(vec![preferred])
        }
        (Err(error), Ok(portable)) => {
            eprintln!("SPIRV_BUILD_NO_PREFERRED {entry}: {error:#}");
            Ok(vec![portable])
        }
        (Err(preferred), Err(portable)) => {
            Err(portable).context(format!("preferred lowering also failed: {preferred:#}"))
        }
    }
}

fn lowering_outcome(records: &[LoweredRecord]) -> &'static str {
    if records
        .iter()
        .any(|record| record.profile == LoweringProfile::Preferred)
    {
        "preferred"
    } else {
        "fallback-only"
    }
}

fn entry_inputs(shared: &str, module: &str, entry: &str, glue: &str, int64: Int64Policy) -> String {
    sha256(format!("{shared}\n{module}\n{entry}\n{}\n{glue}", int64.name()).as_bytes())
}

/// A matching family key proves the link would produce the previous entry.
/// Otherwise compare the selective link itself. A miss always leaves fresh
/// linked bitcode for the optimizer, even if only an output file was lost.
fn reuse(
    receipt: &Path,
    family_inputs: &str,
    spirv: impl Fn(usize) -> PathBuf,
    link: impl FnOnce() -> Result<String>,
) -> Result<(String, Option<Vec<LoweredRecord>>)> {
    let previous: serde_json::Value = fs::read(receipt)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default();
    let prior = previous["inputs_sha256"].as_str();
    if previous["family_inputs_sha256"] == family_inputs
        && let Some(inputs) = prior
        && let Some(records) = current(&previous, &spirv)
    {
        return Ok((inputs.to_owned(), Some(records)));
    }
    let inputs = link()?;
    let records = prior
        .filter(|&key| key == inputs)
        .and_then(|_| current(&previous, spirv));
    Ok((inputs, records))
}

fn current(record: &serde_json::Value, spirv: impl Fn(usize) -> PathBuf) -> Option<Vec<LoweredRecord>> {
    let records = record["records"].as_array().filter(|records| !records.is_empty())?;
    records
        .iter()
        .enumerate()
        .map(|(index, record)| {
            let profile = serde_json::from_value(record.get("lowering")?.clone()).ok()?;
            let bytes = fs::read(spirv(index)).ok()?;
            (record["spirv_sha256"].as_str()? == sha256(&bytes)).then_some(LoweredRecord {
                bytes: bytes.into_boxed_slice(),
                profile,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int64_cli_policy_keeps_other_capabilities_independent() {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            build: BuildSpirv,
        }
        for (arguments, expected) in [
            (vec!["shader", "--entry", "example"], Int64Policy::Software),
            (
                vec!["shader", "--entry", "example", "--int64", "software"],
                Int64Policy::Software,
            ),
            (
                vec!["shader", "--entry", "example", "--int64", "native"],
                Int64Policy::Native,
            ),
        ] {
            let policy = Cli::try_parse_from(arguments).unwrap().build.int64;
            assert_eq!(policy, expected);
            for capability in ["float16", "float64", "subgroup"] {
                assert!(policy.preferred().split(';').any(|name| name == capability));
            }
            assert_eq!(
                policy.preferred().split(';').any(|name| name == "int64"),
                policy == Int64Policy::Native
            );
        }
        assert!(Cli::try_parse_from(["shader", "--entry", "example", "--int64", "guess"]).is_err());
    }

    #[test]
    fn software_policy_rejects_an_int64_cached_module_before_publication() {
        let directory = std::env::temp_dir().join(format!("clumsy-shader-policy-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let llvm = Llvm {
            directory: directory.clone(),
            plugin: directory.join("unused.so"),
            plugin_identity: "unused".into(),
            version: "fixture".into(),
        };
        let family = Family {
            int64: Int64Policy::Software,
            llvm: &llvm,
            layout: "e-p:32:32",
            bitcode: Path::new("unused.bc"),
            libraries: &[],
            directory: &directory,
            out: &directory,
            record: serde_json::Value::Null,
            inputs: "shared".into(),
            donor: "family".into(),
        };
        let bytes: Vec<_> = [
            0x0723_0203u32,
            0x0001_0400,
            0,
            1,
            0,
            (2 << 16) | 17,
            1,
            (2 << 16) | 17,
            11,
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
        let family_inputs = entry_inputs(
            &family.inputs,
            &family.donor,
            "entry",
            &glue("entry", family.layout, [64, 1, 1]),
            family.int64,
        );
        let receipt = serde_json::to_vec(
            &serde_json::json!({"family_inputs_sha256":family_inputs,"inputs_sha256":"linked","records":[{
                "lowering":"preferred","spirv_sha256":sha256(&bytes)
            }]}),
        )
        .unwrap();
        fs::write(directory.join("entry.spv"), bytes).unwrap();
        fs::write(directory.join("entry.json"), &receipt).unwrap();
        let error = family
            .entry("entry", [64, 1, 1])
            .err()
            .expect("software policy must reject capability 11");
        assert!(
            error
                .to_string()
                .contains("software Int64 policy rejected an Int64 requirement")
        );
        assert_eq!(fs::read(directory.join("entry.json")).unwrap(), receipt);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn lowering_provenance_survives_capability_free_records_and_cache_hits() {
        // A small reflection fixture supplies the requirements; select_records
        // receives already validated modules in production.
        let module = |optional: bool| {
            let mut words = vec![0x0723_0203u32, 0x0001_0400, 0, 1, 0, (2 << 16) | 17, 1];
            if optional {
                words.extend([(2 << 16) | 17, 11]);
            }
            words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>()
        };
        let preferred = select_records("preferred", Ok(module(false)), || panic!("unnecessary fallback")).unwrap();
        let fallback = select_records("fallback", Err(anyhow::anyhow!("preferred failed")), || {
            Ok(module(false))
        })
        .unwrap();
        let both = select_records("both", Ok(module(true)), || Ok(module(false))).unwrap();
        let preferred_only = select_records("preferred-only", Ok(module(true)), || {
            Err(anyhow::anyhow!("no portable form"))
        })
        .unwrap();
        assert!(
            select_records("neither", Err(anyhow::anyhow!("preferred failed")), || Err(
                anyhow::anyhow!("portable failed")
            ))
            .is_err()
        );
        assert_eq!(
            preferred[0].bytes, fallback[0].bytes,
            "requirements do not encode provenance"
        );
        let directory = std::env::temp_dir().join(format!("clumsy-shader-provenance-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let receipt = directory.join("entry.json");
        let spirv = |index: usize| directory.join(format!("entry.{index}.spv"));
        for (records, expected) in [
            (preferred, "preferred"),
            (fallback, "fallback-only"),
            (both, "preferred"),
            (preferred_only, "preferred"),
        ] {
            assert_eq!(lowering_outcome(&records), expected);
            let table: Vec<_> = records
                .iter()
                .enumerate()
                .map(|(index, record)| {
                    fs::write(spirv(index), &record.bytes).unwrap();
                    serde_json::json!({"lowering":record.profile,"spirv_sha256":sha256(&record.bytes)})
                })
                .collect();
            fs::write(
                &receipt,
                serde_json::to_vec(&serde_json::json!({"inputs_sha256":"inputs","records":table})).unwrap(),
            )
            .unwrap();
            let (_, cached) = reuse(&receipt, "other family", spirv, || Ok("inputs".into())).unwrap();
            let cached = cached.unwrap();
            assert_eq!(lowering_outcome(&cached), expected);
            assert_eq!(cached, records);
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "requires fresh ordinary affine/cast donors, entry receipts and the Linux LLVM 23 SDK"]
    fn qualifies_float64_without_int64_from_ordinary_donors() {
        qualify_float64_without_int64(&[
            ("clumsy_affine_f16_contiguous", true),
            ("clumsy_affine_f16_strided", true),
            ("clumsy_cast_f32_f64", true),
            ("clumsy_cast_f64_f32", true),
            ("clumsy_cast_f64_f16", false),
        ]);
    }

    #[test]
    #[ignore = "requires fresh ordinary wide conversion donors, entry receipts and the Linux LLVM 23 SDK"]
    fn qualifies_wide_conversions_without_int64_from_ordinary_donors() {
        // Admission still requires Float64. A numerical bit encoder/decoder
        // can cancel its floating bitcasts against storage transport, so the
        // resulting module need not retain a live Double type or capability.
        qualify_float64_without_int64(&[
            ("clumsy_cast_u64_f64", false),
            ("clumsy_cast_i64_f64", false),
            ("clumsy_cast_f64_u64", false),
            ("clumsy_cast_f64_i64", false),
        ]);
    }

    fn qualify_float64_without_int64(entries: &[(&str, bool)]) {
        let directory = PathBuf::from(env::var_os("CLUMSY_SPIRV_BUILD_DIR").expect("donor build directory"));
        let artifacts = PathBuf::from(env::var_os("CLUMSY_SPIRV_ARTIFACT_DIR").expect("ordinary entry receipts"));
        let out = PathBuf::from(env::var_os("CLUMSY_SPIRV_QUALIFICATION_DIR").expect("separate qualification output"));
        assert_ne!(artifacts, out, "qualification must not overwrite ordinary receipts");
        fs::create_dir_all(&out).unwrap();
        // Resolve the plugin against the current embedded lowering source,
        // not just the one that produced this donor.
        let llvm = llvm(&directory).unwrap();
        pooled(entries.len(), entries, |&(entry, live_float64)| {
            let receipt: serde_json::Value =
                serde_json::from_slice(&fs::read(artifacts.join(format!("{entry}.json"))).unwrap()).unwrap();
            assert_eq!(receipt["entry"], entry);
            let layout = receipt["donor_layout"].as_str().expect("matching donor layout");
            let libraries: Vec<PathBuf> = serde_json::from_value(receipt["device_libraries"].clone()).unwrap();
            assert!(
                libraries.iter().all(|library| library.is_file()),
                "retained donor libraries"
            );
            let optimized = directory.join(entry).join("optimized.ll");
            let family = Family {
                int64: Int64Policy::Software,
                llvm: &llvm,
                layout,
                bitcode: &optimized,
                libraries: &libraries,
                directory: &directory,
                out: &out,
                record: serde_json::Value::Null,
                inputs: "".into(),
                donor: "".into(),
            };
            let bytes = family.record(&out.join(entry), &optimized, "float64").unwrap();
            let (requirements, bindings) = reflect(&bytes).unwrap();
            assert!(!requirements.capabilities.contains(&11), "{entry}: no native Int64");
            if live_float64 {
                assert!(requirements.capabilities.contains(&10), "{entry}: live Float64 witness");
            }
            if entry.starts_with("clumsy_affine") {
                for mode in [[4461, 64], [4462, 64]] {
                    assert!(requirements.modes.contains(&mode));
                }
            }
            assert!(!requirements.modes.contains(&[4459, 64]), "native F64 denormal policy");
            fs::write(out.join(format!("{entry}.spv")), &bytes).unwrap();
            // These are explicitly qualification records, not production cache
            // receipts. Bindings and requirements come from the new bytes.
            let record = serde_json::json!({
                "entry": entry,
                "workgroup_size": receipt["workgroup_size"],
                "bindings": bindings,
                "records": [{"requirements": requirements, "spirv_sha256": sha256(&bytes)}],
                "qualification": {"native": "float64", "donor": optimized, "llvm": llvm.version},
            });
            fs::write(
                out.join(format!("{entry}.json")),
                serde_json::to_vec_pretty(&record).unwrap(),
            )
            .unwrap();
            eprintln!("SPIRV_FLOAT64_QUALIFICATION_PASS {entry}: {}", out.display());
        });
    }

    #[test]
    fn published_spirv_is_reused_only_for_the_same_inputs_and_bytes() {
        let directory = std::env::temp_dir().join(format!("clumsy-shader-current-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let receipt = directory.join("entry.json");
        let spirv = |record: usize| directory.join(format!("entry.{record}.spv"));
        fs::write(spirv(0), b"native").unwrap();
        fs::write(spirv(1), b"portable").unwrap();
        let record = serde_json::json!({"family_inputs_sha256":"family", "inputs_sha256": "inputs", "records": [
            {"lowering":"preferred","spirv_sha256": sha256(b"native")},
            {"lowering":"portable","spirv_sha256": sha256(b"portable")}]});
        fs::write(&receipt, serde_json::to_vec(&record).unwrap()).unwrap();
        let cached = |key: &str| {
            reuse(&receipt, "changed family", spirv, || Ok(key.to_owned()))
                .unwrap()
                .1
        };
        let (key, warm) = reuse(&receipt, "family", spirv, || panic!("unchanged donor must not relink")).unwrap();
        assert_eq!(key, "inputs");
        assert_eq!(warm, cached("inputs"));
        assert_eq!(
            warm,
            Some(vec![
                LoweredRecord {
                    bytes: b"native".to_vec().into_boxed_slice(),
                    profile: LoweringProfile::Preferred
                },
                LoweredRecord {
                    bytes: b"portable".to_vec().into_boxed_slice(),
                    profile: LoweringProfile::Portable
                },
            ])
        );
        assert!(cached("other inputs").is_none());
        fs::write(spirv(1), b"edited").unwrap();
        assert!(cached("inputs").is_none());
        fs::remove_file(spirv(1)).unwrap();
        let (key, missing) = reuse(&receipt, "family", spirv, || Ok("relinked".into())).unwrap();
        assert_eq!(key, "relinked");
        assert!(missing.is_none());
        fs::write(spirv(1), b"portable").unwrap();
        for invalid in [serde_json::Value::Null, serde_json::json!("unknown")] {
            let mut invalid_record = record.clone();
            invalid_record["records"][0]["lowering"] = invalid;
            fs::write(&receipt, serde_json::to_vec(&invalid_record).unwrap()).unwrap();
            assert!(cached("inputs").is_none());
        }
        for (written, other) in [
            (Int64Policy::Software, Int64Policy::Native),
            (Int64Policy::Native, Int64Policy::Software),
        ] {
            let identity = entry_inputs("same shared inputs", "module", "entry", "same glue", written);
            let changed = entry_inputs("same shared inputs", "module", "entry", "same glue", other);
            assert_ne!(identity, changed);
            let mut policy_record = record.clone();
            policy_record["inputs_sha256"] = serde_json::json!(identity);
            fs::write(&receipt, serde_json::to_vec(&policy_record).unwrap()).unwrap();
            assert!(cached(&identity).is_some());
            assert!(cached(&changed).is_none());
        }
        // A receipt without records is not a publication.
        fs::write(&receipt, br#"{"inputs_sha256": "inputs", "records": []}"#).unwrap();
        assert!(cached("inputs").is_none());
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn export_and_workgroup_contract() {
        assert!(symbol("copy_u32"));
        for name in ["main", "", "foo/bar", "a\"\n", "2copy"] {
            assert!(!symbol(name));
        }
        assert_eq!(workgroup(&[8, 8, 4]).unwrap(), [8, 8, 4]);
        assert_eq!(workgroup(&[512, 1, 1]).unwrap(), [512, 1, 1]);
        assert_eq!(workgroup(&[32, 32, 1]).unwrap(), [32, 32, 1]);
        for shape in [&[64, 1][..], &[0, 1, 1], &[1025, 1, 1], &[32, 32, 2], &[1, 1, 65]] {
            assert!(workgroup(shape).is_err());
        }
    }

    #[test]
    fn rejects_instructions_naga_misreads() {
        fn module(body: &[u32]) -> Vec<u8> {
            let mut words = vec![0x0723_0203, 0x0001_0500, 0, 16, 0, (6 << 16) | 11, 1];
            words.extend(
                b"GLSL.std.450\0\0\0\0"
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&word| u32::from_le_bytes(word)),
            );
            words.extend(body);
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        }
        let binary = |opcode: u32| vec![(5 << 16) | opcode, 2, 3, 4, 5];
        let extended = |set: u32, instruction: u32| vec![(7 << 16) | 12, 2, 3, set, instruction, 4, 5];
        // OpUDiv, OpUMod, OpFOrdEqual, OpFOrdGreaterThanEqual and GLSL UMin
        // and FAbs keep their meaning; so does SMin's number in another
        // instruction set.
        for body in [
            binary(134),
            binary(132), // OpIMul
            binary(137),
            binary(194), // OpShiftRightLogical
            binary(180),
            binary(190),
            extended(1, 38),
            extended(1, 4),
            extended(9, 39),
        ] {
            assert!(wgsl_input(&module(&body)).unwrap().is_none());
        }
        for (body, name) in [
            (binary(135), "OpSDiv"),
            (binary(151), "OpUMulExtended"),
            (
                vec![
                    0x40015, 1, 32, 0, 0x40017, 6, 1, 2, 0x4001e, 2, 6, 6, 0x50097, 2, 3, 4, 5,
                ],
                "OpUMulExtended",
            ),
            (binary(195), "OpShiftRightArithmetic"),
            (vec![0x40015, 2, 32, 0, 0x400c3, 2, 3, 4], "OpShiftRightArithmetic"),
            (
                vec![0x40015, 1, 32, 0, 0x40017, 2, 1, 2, 0x500c3, 2, 3, 4, 5],
                "OpShiftRightArithmetic",
            ),
            (extended(1, 39), "SMin"),
            (extended(1, 5), "SAbs"),
            (binary(191), "OpFUnordGreaterThanEqual"),
            (binary(182), "OpFOrdNotEqual"),
            (binary(183), "OpFUnordNotEqual"),
        ] {
            let error = wgsl_input(&module(&body)).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
        assert!(wgsl_input(&[0; 8]).is_err());
        assert!(wgsl_input(&module(&[(5 << 16) | 134, 2])).is_err());
    }

    #[test]
    fn receipt_reflects_storage_access_and_orders_bindings() {
        let source = r#"
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read> parameters: array<u32>;
@group(0) @binding(0) var<storage, read> input: array<u32>;
@compute @workgroup_size(1) fn main() {
    output[0] = input[parameters[0]];
}
"#;
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let bindings = storage_bindings(&module).unwrap();
        assert_eq!(
            serde_json::to_value(bindings).unwrap(),
            serde_json::json!([
                {"group":0,"binding":0,"access":"read"},
                {"group":0,"binding":2,"access":"read_write"},
                {"group":0,"binding":3,"access":"read"}
            ])
        );
    }

    #[test]
    fn portable_wgsl_names_a_guaranteed_limit_it_passes() {
        let translate = |table: &str| {
            let source = format!(
                "@group(0) @binding(0) var<storage, read_write> output: array<u32>;\n@compute @workgroup_size(1) fn \
                 main() {{\n    {table}\n    output[0] = table[output[1]];\n}}\n"
            );
            let module = naga::front::wgsl::parse_str(&source).unwrap();
            let bindings = storage_bindings(&module).unwrap();
            portable_module(module, &bindings).unwrap().1
        };
        let constructed = |count: usize| {
            let elements: Vec<_> = (0..count).map(|at| format!("{at}u")).collect();
            format!("var table = array<u32, {count}>({});", elements.join(", "))
        };
        // 2047 elements in 8188 bytes fit both limits, and so do 8192 bytes
        // that no constructor fills. A bool is four of those bytes.
        assert_eq!(translate(&constructed(2047)), None);
        assert_eq!(translate("var table: array<u32, 2048>;"), None);
        assert_eq!(translate("var table: array<u32, 2047>; var one: bool;"), None);
        let past = translate(&constructed(2048)).unwrap();
        assert!(past.contains("2048 elements") && !past.contains("bytes"), "{past}");
        let past = translate("var table: array<u32, 2049>;").unwrap();
        assert!(past.contains("8196 bytes") && !past.contains("elements"), "{past}");
        let past = translate("var table: array<u32, 2047>; var one: bool; var two: bool;").unwrap();
        assert!(past.contains("8196 bytes"), "{past}");
        let past = translate(&constructed(2049)).unwrap();
        assert!(past.contains("8196 bytes") && past.contains("2049 elements"), "{past}");
    }

    #[test]
    fn portable_wgsl_keeps_the_old_index_in_loop_updates() {
        // The index changes before the sum, but both values use the old index.
        let source = r#"
@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@compute @workgroup_size(1) fn main() {
    var idx = 0u;
    var sum = 0u;
    loop {
        let new_idx = idx + 1u;
        let new_sum = sum + idx;
        if new_idx == 4u { result[0] = new_sum; break; } else { continue; }
        continuing {
            idx = new_idx;
            sum = new_sum;
        }
    }
}
"#;
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let bindings = storage_bindings(&module).unwrap();
        let (text, _) = portable_module(module, &bindings).unwrap();
        let (before, after) = text.split_once("idx = new_idx;").unwrap();
        assert!(before.contains("let new_sum =") && before.contains("break;"), "{text}");
        assert!(after.contains("sum = new_sum;"), "{text}");
        assert!(!text.contains("continuing") && !text.contains("continue;"), "{text}");
    }

    #[test]
    fn portable_wgsl_passes_workgroup_builtins_to_barrier_guards_by_value() {
        // The SPIR-V frontend wraps one kernel. The invocation ID is not uniform.
        let source = r#"
var<private> grid: vec3<u32>;
var<private> lane: vec3<u32>;
var<private> groupId: vec3<u32>;
fn kernel() {
    if any(groupId >= grid) { return; }
    if all(groupId == vec3<u32>(0)) {
        workgroupBarrier();
        if lane.x == 0 { return; }
    }
}
@compute @workgroup_size(32) fn main(@builtin(num_workgroups) count: vec3<u32>,
    @builtin(local_invocation_id) localId: vec3<u32>, @builtin(workgroup_id) id: vec3<u32>) {
    grid = count;
    lane = localId;
    groupId = id;
    kernel();
}
"#;
        let mut module = naga::front::wgsl::parse_str(source).unwrap();
        pass_workgroup_inputs(&mut module);
        let (text, _) = portable_module(module, &[]).unwrap();
        let (_, body) = text.split_once("fn kernel(").unwrap();
        assert!(
            body.contains("kernel(count, id);") && body.contains("lane = localId;"),
            "{text}"
        );
        assert!(!body.contains("groupId") && !body.contains("grid"), "{text}");
        assert!(
            body.contains("workgroupBarrier();") && body.contains("any(") && body.contains("all("),
            "{text}"
        );
    }

    #[test]
    fn portable_wgsl_restores_only_the_declared_read_only_bindings() {
        // The frontend lost the input's NonWritable member decoration.
        // Both groups read slot zero, but only one declares it read-only.
        let source = r#"
@group(1) @binding(0) var<storage, read_write> parameters: array<u32>;
@group(0) @binding(0) var<storage, read_write> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
fn read_input() -> u32 { return input[parameters[0]]; }
fn write_output(value: u32) { output[0] = value; }
@compute @workgroup_size(1) fn main() {
    write_output(read_input() + atomicLoad(&counters[0]));
}
"#;
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let mut bindings = storage_bindings(&module).unwrap();
        bindings[0].access = BindingAccess::Read;
        let (text, _) = portable_module(module, &bindings).unwrap();
        let emitted = naga::front::wgsl::parse_str(&text).unwrap();
        assert_eq!(storage_bindings(&emitted).unwrap(), bindings);

        let translate =
            |declared: &[ShaderBinding]| portable_module(naga::front::wgsl::parse_str(source).unwrap(), declared);
        let mismatch = translate(&bindings[..3]).unwrap_err();
        assert!(mismatch.to_string().contains("other storage bindings"));
        for slot in [2, 3] {
            let mut invalid = bindings.clone();
            invalid.iter_mut().find(|b| b.binding == slot).unwrap().access = BindingAccess::Read;
            assert!(translate(&invalid).is_err(), "read-only slot {slot}");
        }
    }

    #[test]
    fn portable_wgsl_rejects_writes_even_in_unused_functions() {
        let source = r#"
@group(0) @binding(0) var<storage, read_write> input: array<u32>;
fn write_input() { input[0] = 42u; }
@compute @workgroup_size(1) fn main() { let x = input[0]; }
"#;
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let mut bindings = storage_bindings(&module).unwrap();
        bindings[0].access = BindingAccess::Read;
        assert!(portable_module(module, &bindings).is_err());
    }
}
