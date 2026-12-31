//! Target identity and compiler policy are separate from instruction eligibility.
use core::{
    fmt,
    str::FromStr,
};

use crate::{
    CodegenFlags,
    capabilities::{
        CudaCapability,
        CudaGate,
        PTX_LEVELS,
        TargetCapabilities,
    },
};

/// Architecture-specific (`a`) and family-specific (`f`) instruction sets are
/// not ordered by the numeric part of an SM name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SmSuffix {
    Architecture,
    Family,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Sm {
    pub number: u32,
    pub suffix: Option<SmSuffix>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetParseError(pub &'static str);
impl fmt::Display for TargetParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl core::error::Error for TargetParseError {}

impl FromStr for Sm {
    type Err = TargetParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let text = text.strip_prefix("sm_").unwrap_or(text);
        let (digits, suffix) = if let Some(digits) = text.strip_suffix('a') {
            (digits, Some(SmSuffix::Architecture))
        } else if let Some(digits) = text.strip_suffix('f') {
            (digits, Some(SmSuffix::Family))
        } else {
            (text, None)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(TargetParseError("invalid SM target"));
        }
        Ok(Self {
            number: digits.parse().map_err(|_| TargetParseError("SM number exceeds u32"))?,
            suffix,
        })
    }
}
impl fmt::Display for Sm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sm_{}{}",
            self.number,
            match self.suffix {
                None => "",
                Some(SmSuffix::Architecture) => "a",
                Some(SmSuffix::Family) => "f",
            }
        )
    }
}

/// A PTX ISA level, in rustc's notation: 88 is PTX 8.8.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Ptx(pub u32);
impl FromStr for Ptx {
    type Err = TargetParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let text = text.strip_prefix("ptx").unwrap_or(text);
        let number = if let Some((major, minor)) = text.split_once('.') {
            if major.is_empty()
                || !major.bytes().all(|b| b.is_ascii_digit())
                || minor.len() != 1
                || !minor.as_bytes()[0].is_ascii_digit()
            {
                return Err(TargetParseError("invalid PTX version"));
            }
            major
                .parse::<u32>()
                .ok()
                .and_then(|n| n.checked_mul(10))
                .and_then(|n| n.checked_add(u32::from(minor.as_bytes()[0] - b'0')))
        } else if text.len() >= 2 && text.bytes().all(|b| b.is_ascii_digit()) {
            text.parse().ok()
        } else {
            None
        };
        number.map(Self).ok_or(TargetParseError("invalid PTX version"))
    }
}
impl fmt::Display for Ptx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ptx{:02}", self.0)
    }
}

/// An AMD processor spelling, including its `gfx` prefix. `gfx90a` is not a number.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gfx<'a>(&'a str);
impl<'a> Gfx<'a> {
    pub fn parse(text: &'a str) -> Result<Self, TargetParseError> {
        let suffix = text
            .strip_prefix("gfx")
            .ok_or(TargetParseError("AMD target needs a gfx prefix"))?;
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(TargetParseError("invalid gfx target"));
        }
        Ok(Self(text))
    }
    pub const fn as_str(self) -> &'a str {
        self.0
    }
}
impl fmt::Display for Gfx<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Wave {
    Wave32,
    Wave64,
}
impl Wave {
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 => 64,
        }
    }
    /// Rust codegen, the native extent and linked bitcode must share one wave ABI.
    pub const fn rustflags(self) -> [&'static str; 3] {
        match self {
            Self::Wave32 => [
                "-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
                "--cfg=clumsy_amdgpu_wave=\"32\"",
                "-Clink-arg=-plugin-opt=-mattr=+wavefrontsize32,-wavefrontsize64",
            ],
            Self::Wave64 => [
                "-Ctarget-feature=-wavefrontsize32,+wavefrontsize64",
                "--cfg=clumsy_amdgpu_wave=\"64\"",
                "-Clink-arg=-plugin-opt=-mattr=-wavefrontsize32,+wavefrontsize64",
            ],
        }
    }
}
impl TryFrom<u32> for Wave {
    type Error = TargetParseError;
    fn try_from(lanes: u32) -> Result<Self, Self::Error> {
        match lanes {
            32 => Ok(Self::Wave32),
            64 => Ok(Self::Wave64),
            _ => Err(TargetParseError("native wave width must be 32 or 64")),
        }
    }
}

/// HIP link stages, separate from the common prefix used to probe a wave ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HipLink {
    /// Emit only the compiler prefix, without a linker policy.
    None,
    /// Keep bitcode until link time, including for compiler-only probes.
    Lto,
    /// Link a complete device image, including synthesized kernel descriptors.
    Image,
}
impl HipLink {
    pub const fn rustflags(self) -> &'static [&'static str] {
        match self {
            Self::None => &[],
            Self::Lto => &["-Clinker-plugin-lto"],
            // Device libraries may be enabled by any dependency (alloc or vendor-math).
            // Link their bitcode with Rust before codegen, including hidden heap metadata.
            // Kernel .kd exports are synthesized during LTO, after LLD reads rustc's
            // version script. Keep --no-undefined and validate final HSA metadata.
            Self::Image => &["-Clinker-plugin-lto", "-Clink-arg=--undefined-version"],
        }
    }
}

/// Current compiler policies. Callers choose installed versus rebuilt core and
/// debug information explicitly; selecting a target does not choose these.
#[derive(Clone, Copy, Debug)]
pub enum Codegen<'a> {
    Cuda {
        panic: &'a str,
        /// Optional device checks; independent of profile and debug information.
        debug_assertions: bool,
        debuginfo: Option<&'a str>,
        strip: Option<&'a str>,
        installed_core: bool,
        /// A final-state PTX feature list, when overriding Cargo's inherited
        /// levels. The builder disables advertised higher levels explicitly.
        ptx_features: Option<&'a str>,
    },
    /// The common HIP prefix, before plugin and resolved-wave flags. The builder
    /// probes an automatic wave with this prefix before committing its wave ABI.
    Hip {
        opt_level: u32,
        panic: &'a str,
        /// Optional device checks; independent of profile and debug information.
        debug_assertions: bool,
        line_info: bool,
    },
}
impl Codegen<'_> {
    fn debug_assertions(self) -> &'static str {
        let (Self::Cuda { debug_assertions, .. } | Self::Hip { debug_assertions, .. }) = self;
        if debug_assertions { "on" } else { "off" }
    }
}

/// Compilation identity, effective overrides and rustc's cfg inventory.
/// A constructed profile has no rustc cfg features until it is read back from
/// a compilation. In particular, an SM spelling alone grants no CUDA instruction.
#[derive(Clone, Copy, Debug)]
pub struct TargetProfile<'a> {
    arch: &'a str,
    cpu: Option<&'a str>,
    sm: Option<Sm>,
    ptx: Option<Ptx>,
    gfx: Option<Gfx<'a>>,
    wave: Option<Wave>,
    spirv: bool,
    flags: CodegenFlags<'a>,
    cfg_features: &'a str,
}
impl<'a> TargetProfile<'a> {
    /// Read the final options through the shared tokenizer. Absent/unknown
    /// identity stays absent/unknown; a build script enforces its required facts.
    pub fn from_rustflags(arch: &'a str, encoded: &'a str, cfg_features: &'a str, spirv: bool) -> Self {
        let flags = CodegenFlags::from_encoded(encoded);
        let cpu = flags.target_cpu();
        Self {
            arch,
            cpu,
            sm: (arch == "nvptx64")
                .then(|| flags.nvptx_cpu().ok()?.parse().ok())
                .flatten(),
            ptx: (arch == "nvptx64").then(|| flags.ptx_level().map(Ptx)).flatten(),
            gfx: (arch == "amdgpu").then(|| Gfx::parse(cpu?).ok()).flatten(),
            wave: match arch {
                "nvptx64" => Some(Wave::Wave32),
                "amdgpu" => flags
                    .amdgpu_wave64()
                    .map(|wide| if wide { Wave::Wave64 } else { Wave::Wave32 }),
                _ => None,
            },
            spirv,
            flags,
            cfg_features,
        }
    }
    pub const fn cuda(sm: Sm, ptx: Ptx) -> Self {
        Self {
            arch: "nvptx64",
            cpu: None,
            sm: Some(sm),
            ptx: Some(ptx),
            gfx: None,
            wave: Some(Wave::Wave32),
            spirv: false,
            flags: CodegenFlags::from_encoded(""),
            cfg_features: "",
        }
    }
    pub const fn hip(gfx: Gfx<'a>, wave: Option<Wave>) -> Self {
        Self {
            arch: "amdgpu",
            cpu: Some(gfx.as_str()),
            sm: None,
            ptx: None,
            gfx: Some(gfx),
            wave,
            spirv: false,
            flags: CodegenFlags::from_encoded(""),
            cfg_features: "",
        }
    }
    pub const fn arch(self) -> &'a str {
        self.arch
    }
    pub const fn is_spirv(self) -> bool {
        self.spirv
    }
    /// Native backend identity, independent of instruction eligibility.
    pub fn is_cuda(self) -> bool {
        self.arch == "nvptx64"
    }
    pub fn is_hip(self) -> bool {
        self.arch == "amdgpu"
    }
    /// Host policies and allocation adapters exclude all three device backends.
    pub fn is_host(self) -> bool {
        !self.is_cuda() && !self.is_hip() && !self.spirv
    }
    /// Backends whose entries use device execution rather than a host policy.
    pub fn is_device(self) -> bool {
        !self.is_host()
    }
    /// Availability of the 32/64-byte packet implementations. The SPIR-V donor
    /// retains these declarations even though PacketElement requires only 16 bytes.
    pub fn wide_packets(self) -> bool {
        !self.is_cuda() && !self.is_hip()
    }
    pub const fn sm(self) -> Option<Sm> {
        self.sm
    }
    pub const fn ptx(self) -> Option<Ptx> {
        self.ptx
    }
    pub const fn gfx(self) -> Option<Gfx<'a>> {
        self.gfx
    }
    pub const fn wave(self) -> Option<Wave> {
        self.wave
    }
    pub fn capabilities(self) -> TargetCapabilities<'a> {
        TargetCapabilities::from_parts(
            self.arch,
            self.flags,
            self.cfg_features,
            self.cpu,
            self.ptx.map(|p| p.0),
            self.wave.map(|w| w == Wave::Wave64),
        )
    }
    /// Processor identity for an image slot, without compiler-policy suffixes.
    pub fn slug(self) -> impl fmt::Display + 'a {
        Slug(self)
    }
    /// Complete argv tokens joined by U+001F, without allocation. An unresolved
    /// HIP wave emits the pre-probe prefix; a resolved wave appends its ABI flags.
    /// Pass the codegen variant matching this profile's backend.
    pub fn rustflags<'b>(&'b self, codegen: &'b Codegen<'b>) -> impl fmt::Display + 'b {
        Rustflags {
            target: *self,
            codegen: *codegen,
        }
    }
    /// Cargo cfg registration, execution identity and instruction eligibility.
    /// This deliberately does
    /// not infer an ISA level when rustflags leave none explicitly enabled.
    pub fn emit_cfgs(self) -> impl fmt::Display + 'a {
        Cfgs(self)
    }
}
struct Slug<'a>(TargetProfile<'a>);
impl fmt::Display for Slug<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(cpu) = self.0.cpu {
            f.write_str(cpu)
        } else if let Some(sm) = self.0.sm {
            sm.fmt(f)
        } else {
            f.write_str(if self.0.spirv { "spirv" } else { self.0.arch })
        }
    }
}
struct Rustflags<'a> {
    target: TargetProfile<'a>,
    codegen: Codegen<'a>,
}
impl fmt::Display for Rustflags<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let debug_assertions = self.codegen.debug_assertions();
        match self.codegen {
            Codegen::Cuda {
                panic,
                debuginfo,
                strip,
                installed_core,
                ptx_features,
                ..
            } => {
                let sm = self.target.sm.ok_or(fmt::Error)?;
                let ptx = self.target.ptx.ok_or(fmt::Error)?;
                let features = PtxFeatures(ptx, ptx_features, self.target.flags);
                if installed_core {
                    write!(
                        f,
                        "-C\x1ftarget-cpu={sm}\x1f-C\x1ftarget-feature={features}\x1f-C\x1funsafe-allow-abi-mismatch=target-cpu\x1f-C\x1fopt-level=3\x1f-C\x1fpanic={panic}"
                    )?;
                } else {
                    write!(f, "-C\x1fopt-level=3\x1f-C\x1fpanic={panic}")?;
                }
                write!(
                    f,
                    "\x1f-C\x1fcodegen-units=1\x1f-C\x1foverflow-checks=off\x1f-C\x1fdebug-assertions={debug_assertions}"
                )?;
                if !installed_core {
                    write!(f, "\x1f-C\x1ftarget-cpu={sm}\x1f-C\x1ftarget-feature={features}")?;
                }
                if let Some(debug) = debuginfo {
                    write!(f, "\x1f-C\x1fdebuginfo={debug}")?;
                }
                if let Some(strip) = strip {
                    write!(f, "\x1f-C\x1fstrip={strip}")?;
                }
                f.write_str(if installed_core {
                    "\x1f-Z\x1funstable-options"
                } else {
                    "\x1f-Zunstable-options"
                })
            }
            Codegen::Hip {
                opt_level,
                panic,
                line_info,
                ..
            } => {
                let gfx = self.target.gfx.ok_or(fmt::Error)?;
                write!(
                    f,
                    "-Ctarget-cpu={gfx}\x1f-Copt-level={opt_level}\x1f-Cpanic={panic}\x1f-Ccodegen-units=1\x1f-Coverflow-checks=off\x1f-Cdebug-assertions={debug_assertions}\x1f-Zmerge-functions=disabled\x1f-Zunstable-options\x1f-Clink-arg=--no-undefined"
                )?;
                if line_info {
                    f.write_str("\x1f-Cdebuginfo=line-tables-only\x1f-Cstrip=none")?;
                }
                let mut first = true;
                for (name, enabled) in self.target.flags.target_features().filter(|(name, _)| {
                    self.target.wave.is_none() || !matches!(*name, "wavefrontsize32" | "wavefrontsize64")
                }) {
                    f.write_str(if first { "\x1f-Ctarget-feature=" } else { "," })?;
                    first = false;
                    write!(f, "{}{name}", if enabled { '+' } else { '-' })?;
                }
                if let Some(wave) = self.target.wave {
                    for flag in wave.rustflags() {
                        write!(f, "\x1f{flag}")?;
                    }
                }
                Ok(())
            }
        }
    }
}
struct PtxFeatures<'a>(Ptx, Option<&'a str>, CodegenFlags<'a>);
impl fmt::Display for PtxFeatures<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.1 {
            Some(features) => f.write_str(features)?,
            None => write!(f, "+{}", self.0)?,
        }
        for (name, enabled) in self
            .2
            .target_features()
            .filter(|(name, _)| !name.strip_prefix("ptx").is_some_and(|n| n.parse::<u32>().is_ok()))
        {
            write!(f, ",{}{name}", if enabled { '+' } else { '-' })?;
        }
        Ok(())
    }
}
struct Cfgs<'a>(TargetProfile<'a>);
impl fmt::Display for Cfgs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "cargo::rustc-check-cfg=cfg(clumsy_spirv)")?;
        f.write_str("cargo::rustc-check-cfg=cfg(clumsy_min_ptx, values(")?;
        for (i, level) in PTX_LEVELS.enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "\"{level}\"")?;
        }
        f.write_str("))\n")?;
        if let Some(Ptx(level)) = self.0.ptx {
            for minimum in PTX_LEVELS.filter(|minimum| *minimum <= level) {
                writeln!(f, "cargo::rustc-cfg=clumsy_min_ptx=\"{minimum}\"")?;
            }
        }
        let capabilities = self.0.capabilities();
        f.write_str("cargo::rustc-check-cfg=cfg(clumsy_cuda_cap, values(")?;
        for (i, (_, name)) in CudaCapability::CFGS.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{name:?}")?;
        }
        f.write_str("))\n")?;
        for (capability, name) in CudaCapability::CFGS {
            if capabilities.cuda(capability) {
                writeln!(f, "cargo::rustc-cfg=clumsy_cuda_cap={name:?}")?;
            }
        }
        for (name, enabled) in [
            ("clumsy_cuda", self.0.is_cuda()),
            ("clumsy_hip", self.0.is_hip()),
            ("clumsy_host", self.0.is_host()),
            ("clumsy_device", self.0.is_device()),
            ("clumsy_wide_packets", self.0.wide_packets()),
            ("clumsy_half_arithmetic", capabilities.half_arithmetic()),
            ("clumsy_gfx12_wave32_wmma", capabilities.amdgpu().gfx12_wave32_wmma),
            (
                "clumsy_ocp_fp8_conversion",
                capabilities.cuda(CudaCapability::OcpFp8Conversion) || capabilities.amdgpu().ocp_fp8_conversion,
            ),
            // Declaration/override visibility is deliberately independent of
            // backend identity and the FP8 conversion instruction's PTX floor.
            ("clumsy_nvvm_sm89", CudaGate::Sm89.enabled(self.0.cfg_features)),
        ] {
            writeln!(f, "cargo::rustc-check-cfg=cfg({name})")?;
            if enabled {
                writeln!(f, "cargo::rustc-cfg={name}")?;
            }
        }
        Ok(())
    }
}
