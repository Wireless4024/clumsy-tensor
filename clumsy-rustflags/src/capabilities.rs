//! Compile-time instruction eligibility, separate from processor identity.
//!
//! CUDA rules use rustc's actual cfg feature inventory. A processor spelling is
//! not evidence that rustc exposed a feature, and architecture suffixes are not
//! ordered numbers. AMD rules use reviewed processor encodings and the final
//! LLVM feature overrides, which rustc does not expose as target-feature cfgs.
//!
//! AMD processor policy follows the reviewed
//! [LLVM 23 definitions](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.3/llvm/lib/Target/AMDGPU/AMDGPU.td).
use crate::CodegenFlags;
use core::{
    fmt,
    ops::RangeInclusive,
};

/// Registered `clumsy_min_ptx` values. Levels outside this range add no cfg names.
pub const PTX_LEVELS: RangeInclusive<u32> = 70..=150;

/// Rust-visible gates on the generated NVVM declarations. Instruction callers
/// may additionally require a PTX level; declaration visibility alone is not
/// instruction availability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaGate {
    Sm70,
    Sm75,
    Sm80,
    Sm89,
    BlackwellA,
}

impl CudaGate {
    fn features(self) -> &'static [&'static str] {
        match self {
            Self::Sm70 => &["sm_70"],
            Self::Sm75 => &["sm_75"],
            Self::Sm80 => &["sm_80"],
            Self::Sm89 => &["sm_89"],
            Self::BlackwellA => &["sm_100a", "sm_101a", "sm_120a"],
        }
    }

    pub(crate) fn enabled(self, cfg_features: &str) -> bool {
        self.features().iter().any(|required| has_cfg(cfg_features, required))
    }
}

/// The Rust cfg expression for a declaration gate.
impl fmt::Display for CudaGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let features = self.features();
        if features.len() > 1 {
            f.write_str("any(")?;
        }
        for (i, feature) in features.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            write!(f, "target_feature = {feature:?}")?;
        }
        if features.len() > 1 {
            f.write_str(")")?;
        }
        Ok(())
    }
}

/// Instruction forms selected by the CUDA source gates. Matrix shape and
/// accumulator type are part of the capability, not interchangeable ABIs.
/// `TargetProfile::emit_cfgs` exposes these rules as `clumsy_cuda_cap` values;
/// processor identity alone never establishes instruction availability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaCapability {
    HalfArithmetic,
    Dp4a,
    LdMatrix,
    TanhApprox,
    AsyncCopy,
    AsyncCopyL2Prefetch,
    ReduxSync,
    Tf32RnaConversion,
    MmaM16N8K16F16F32,
    MmaM16N8K16F16F16,
    MmaM16N8K16Bf16F32,
    MmaM16N8K16I8,
    MmaM16N8K32I8,
    MmaM16N8K8Tf32,
    OcpFp8Conversion,
    MmaM16N8K32Fp8F32,
    MmaM16N8K32Fp8F16,
    Fp4Conversion,
    E8m0Conversion,
}

impl CudaCapability {
    pub(crate) const CFGS: [(Self, &'static str); 19] = [
        (Self::HalfArithmetic, "half_arithmetic"),
        (Self::Dp4a, "dp4a"),
        (Self::LdMatrix, "ld_matrix"),
        (Self::TanhApprox, "tanh_approx"),
        (Self::AsyncCopy, "async_copy"),
        (Self::AsyncCopyL2Prefetch, "async_copy_l2_prefetch"),
        (Self::ReduxSync, "redux_sync"),
        (Self::Tf32RnaConversion, "tf32_rna_conversion"),
        (Self::MmaM16N8K16F16F32, "mma_m16n8k16_f16_f32"),
        (Self::MmaM16N8K16F16F16, "mma_m16n8k16_f16_f16"),
        (Self::MmaM16N8K16Bf16F32, "mma_m16n8k16_bf16_f32"),
        (Self::MmaM16N8K16I8, "mma_m16n8k16_i8"),
        (Self::MmaM16N8K32I8, "mma_m16n8k32_i8"),
        (Self::MmaM16N8K8Tf32, "mma_m16n8k8_tf32"),
        (Self::OcpFp8Conversion, "ocp_fp8_conversion"),
        (Self::MmaM16N8K32Fp8F32, "mma_m16n8k32_fp8_f32"),
        (Self::MmaM16N8K32Fp8F16, "mma_m16n8k32_fp8_f16"),
        (Self::Fp4Conversion, "fp4_conversion"),
        (Self::E8m0Conversion, "e8m0_conversion"),
    ];

    fn requirement(self) -> (CudaGate, Option<u32>) {
        use CudaGate::*;
        match self {
            Self::HalfArithmetic | Self::Dp4a => (Sm70, None),
            Self::LdMatrix | Self::TanhApprox => (Sm75, None),
            Self::AsyncCopy
            | Self::ReduxSync
            | Self::Tf32RnaConversion
            | Self::MmaM16N8K16F16F32
            | Self::MmaM16N8K16F16F16
            | Self::MmaM16N8K16Bf16F32
            | Self::MmaM16N8K16I8
            | Self::MmaM16N8K32I8
            | Self::MmaM16N8K8Tf32 => (Sm80, None),
            Self::AsyncCopyL2Prefetch => (Sm80, Some(74)),
            Self::OcpFp8Conversion => (Sm89, Some(81)),
            Self::MmaM16N8K32Fp8F32 => (Sm89, Some(84)),
            Self::MmaM16N8K32Fp8F16 => (Sm89, Some(87)),
            // These source gates have no additional PTX condition.
            Self::Fp4Conversion | Self::E8m0Conversion => (BlackwellA, None),
        }
    }
}

/// Reviewed AMD BF16 operand encodings. The discriminants are the generated
/// `BF16_MATRIX_KIND` ABI, independent of conversion eligibility.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum Bf16MatrixAbi {
    #[default]
    Portable = 0,
    Gfx11Wave32 = 1,
    Gfx12Wave32 = 2,
    /// BF16-1k MFMA with wave64 operands.
    MfmaBf16Wave64 = 3,
}

/// Static AMD instruction eligibility. Integer WMMA operand width is a separate
/// assembler result and is deliberately not inferred from these facts.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AmdCapabilities {
    pub half_arithmetic: bool,
    pub ocp_fp8_conversion: bool,
    pub gfx12_wave32_wmma: bool,
    pub bf16_matrix: Bf16MatrixAbi,
}

/// Inputs from one compilation. `arch` is `CARGO_CFG_TARGET_ARCH` and
/// `cfg_features` is `CARGO_CFG_TARGET_FEATURE`; neither is inferred from the
/// processor named in `flags`.
#[derive(Clone, Copy, Debug)]
pub struct TargetCapabilities<'a> {
    arch: &'a str,
    flags: CodegenFlags<'a>,
    cfg_features: &'a str,
    cpu: Option<&'a str>,
    ptx: Option<u32>,
    wave64: Option<bool>,
}

impl<'a> TargetCapabilities<'a> {
    pub const fn new(arch: &'a str, flags: CodegenFlags<'a>, cfg_features: &'a str) -> Self {
        Self::from_parts(arch, flags, cfg_features, None, None, None)
    }

    pub(crate) const fn from_parts(
        arch: &'a str,
        flags: CodegenFlags<'a>,
        cfg_features: &'a str,
        cpu: Option<&'a str>,
        ptx: Option<u32>,
        wave64: Option<bool>,
    ) -> Self {
        Self {
            arch,
            flags,
            cfg_features,
            cpu,
            ptx,
            wave64,
        }
    }

    /// Whether the compilation meets the current gate for this CUDA form.
    pub fn cuda(self, capability: CudaCapability) -> bool {
        let (gate, ptx) = capability.requirement();
        self.arch == "nvptx64"
            && gate.enabled(self.cfg_features)
            && ptx.is_none_or(|minimum| {
                self.ptx
                    .or_else(|| self.flags.ptx_level())
                    .is_some_and(|level| level >= minimum)
            })
    }

    /// Native F16 FMA/add/sub/mul, not a promise of native division or sqrt.
    /// Conversion-only CPU features such as F16C and Zfhmin do not qualify.
    pub fn half_arithmetic(self) -> bool {
        match self.arch {
            "nvptx64" => self.cuda(CudaCapability::HalfArithmetic),
            "amdgpu" => self.amdgpu().half_arithmetic,
            "aarch64" => has_cfg(self.cfg_features, "fp16"),
            "x86_64" => has_cfg(self.cfg_features, "avx512fp16"),
            "riscv64" => has_cfg(self.cfg_features, "zfh"),
            _ => false,
        }
    }

    /// Preserve the reviewed AMD encoding policy, including explicit disables
    /// and the requirement for one explicit wave size on matrix paths.
    pub fn amdgpu(self) -> AmdCapabilities {
        if self.arch != "amdgpu" {
            return AmdCapabilities::default();
        }
        amdgpu(
            self.cpu.or_else(|| self.flags.target_cpu()).unwrap_or(""),
            self.flags,
            self.wave64.or_else(|| self.flags.amdgpu_wave64()),
        )
    }
}

fn has_cfg(features: &str, required: &str) -> bool {
    features.split(',').any(|feature| feature == required)
}

// Processor/feature policy reviewed against LLVM 23 AMDGPU.td.
fn amdgpu(cpu: &str, flags: CodegenFlags<'_>, wave64: Option<bool>) -> AmdCapabilities {
    // Reviewed LLVM 23 processors with 16-bit-insts. Unknown/alias/generic
    // processors stay portable, even when a feature is manually forced on.
    let half = matches!(
        cpu,
        "gfx801"
            | "gfx802"
            | "gfx803"
            | "gfx805"
            | "gfx810"
            | "gfx900"
            | "gfx902"
            | "gfx904"
            | "gfx906"
            | "gfx908"
            | "gfx909"
            | "gfx90a"
            | "gfx90c"
            | "gfx942"
            | "gfx950"
            | "gfx1010"
            | "gfx1011"
            | "gfx1012"
            | "gfx1013"
            | "gfx1030"
            | "gfx1031"
            | "gfx1032"
            | "gfx1033"
            | "gfx1034"
            | "gfx1035"
            | "gfx1036"
            | "gfx1100"
            | "gfx1101"
            | "gfx1102"
            | "gfx1103"
            | "gfx1150"
            | "gfx1151"
            | "gfx1152"
            | "gfx1153"
            | "gfx1154"
            | "gfx1170"
            | "gfx1171"
            | "gfx1172"
            | "gfx1200"
            | "gfx1201"
            | "gfx1250"
            | "gfx1251"
    ) && flags.target_feature("16-bit-insts") != Some(false);
    // RDNA4's OCP encodings match E4M3FN/E5M2. gfx942's FNUZ instructions
    // have different biases and zero/NaN encodings and must not use this path.
    let fp8 = matches!(cpu, "gfx1200" | "gfx1201")
        && flags.target_feature("fp8-conversion-insts") != Some(false)
        && flags.target_feature("gfx12-insts") != Some(false);
    let wmma = matches!(cpu, "gfx1200" | "gfx1201")
        && flags.target_feature("wmma-128b-insts") != Some(false)
        && flags.target_feature("gfx11-insts") != Some(false)
        && flags.target_feature("gfx12-insts") != Some(false)
        && flags.target_feature("gfx1250-insts") != Some(true)
        && flags.target_feature("gfx13-insts") != Some(true)
        && wave64 == Some(false);
    let matrix = if wmma {
        Bf16MatrixAbi::Gfx12Wave32
    } else if matches!(
        cpu,
        "gfx1100" | "gfx1101" | "gfx1102" | "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152" | "gfx1153" | "gfx1154"
    ) && flags.target_feature("wmma-256b-insts") != Some(false)
        && wave64 == Some(false)
    {
        Bf16MatrixAbi::Gfx11Wave32
    } else if matches!(cpu, "gfx90a" | "gfx942")
        && flags.target_feature("mai-insts") != Some(false)
        && flags.target_feature("gfx90a-insts") != Some(false)
        && wave64 == Some(true)
    {
        Bf16MatrixAbi::MfmaBf16Wave64
    } else {
        Bf16MatrixAbi::Portable
    };
    AmdCapabilities {
        half_arithmetic: half,
        ocp_fp8_conversion: fp8,
        gfx12_wave32_wmma: wmma,
        bf16_matrix: matrix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn amd_tuple(encoded: &str) -> (bool, bool, bool, u8) {
        let facts = TargetCapabilities::new("amdgpu", CodegenFlags::from_encoded(encoded), "").amdgpu();
        (
            facts.half_arithmetic,
            facts.ocp_fp8_conversion,
            facts.gfx12_wave32_wmma,
            facts.bf16_matrix as u8,
        )
    }

    #[test]
    fn device_flags_select_only_reviewed_encodings_and_respect_overrides() {
        for (flags, expected) in [
            ("", (false, false)),
            ("-Ctarget-cpu=generic", (false, false)),
            ("-Ctarget-cpu=gfx700", (false, false)),
            ("-Ctarget-cpu=gfx9999", (false, false)),
            ("-Ctarget-cpu=gfx1036", (true, false)),
            ("-C\x1ftarget-cpu=gfx1201", (true, true)),
            ("-Ctarget-cpu=gfx942", (true, false)),
            ("-Ctarget-cpu=gfx950", (true, false)),
            ("-Ctarget-cpu=gfx1201\x1f-Ctarget-cpu=gfx1036", (true, false)),
            ("--codegen=target-cpu=gfx1201", (true, true)),
            ("--codegen\x1ftarget_cpu=gfx1201", (true, true)),
            (
                "-Ctarget_cpu=gfx1201\x1f--codegen=target_feature=-16-bit-insts",
                (false, true),
            ),
            (
                "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=-fp8-conversion-insts",
                (true, false),
            ),
            (
                "-Ctarget-cpu=gfx1036\x1f-Ctarget-feature=+fp8-conversion-insts",
                (true, false),
            ),
            (
                "-Ctarget-cpu=gfx1201\x1f-C\x1ftarget-feature=-16-bit-insts",
                (false, true),
            ),
            (
                "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=-16-bit-insts,+16-bit-insts",
                (true, true),
            ),
        ] {
            let (half, fp8, wmma, _) = amd_tuple(flags);
            assert_eq!((half, fp8), expected, "{flags:?}");
            assert!(!wmma);
        }
        for (flags, expected) in [
            (
                "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
                true,
            ),
            ("-Ctarget-cpu=gfx1100\x1f-Ctarget-feature=+wavefrontsize32", false),
            ("-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize64", false),
            (
                "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-wmma-128b-insts",
                false,
            ),
        ] {
            assert_eq!(amd_tuple(flags).2, expected, "{flags:?}");
        }
        for (flags, expected) in [
            (
                "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
                2,
            ),
            (
                "-Ctarget-cpu=gfx1100\x1f-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
                1,
            ),
            (
                "-Ctarget-cpu=gfx1100\x1f-Ctarget-feature=+wavefrontsize32,-wmma-256b-insts",
                0,
            ),
            ("-Ctarget-cpu=gfx1100\x1f-Ctarget-feature=+wavefrontsize64", 0),
            (
                "-Ctarget-cpu=gfx90a\x1f-Ctarget-feature=+wavefrontsize64,-wavefrontsize32",
                3,
            ),
            ("-Ctarget-cpu=gfx942\x1f-Ctarget-feature=+wavefrontsize64,-mai-insts", 0),
            ("-Ctarget-cpu=gfx942\x1f-Ctarget-feature=+wavefrontsize32", 0),
            (
                "-Ctarget-cpu=gfx1030\x1f-Ctarget-feature=+wavefrontsize32,+wmma-256b-insts",
                0,
            ),
        ] {
            assert_eq!(amd_tuple(flags).3, expected, "{flags:?}");
        }
    }
}
