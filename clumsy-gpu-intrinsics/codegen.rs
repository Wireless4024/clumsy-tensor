//! Direct TableGen backend shared by build.rs and its tests.
//! Only selection/target policy is handwritten. Signatures and LLVM names are
//! resolved from .td records, not repeated in a manifest or an intermediate TSV.
use clumsy_rustflags::capabilities::CudaGate;
use std::{
    collections::BTreeSet,
    error::Error,
    path::Path,
};
use tblgen::{
    Record,
    TableGenParser,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub const INPUTS: &[&str] = &[
    "IntrinsicsNVVM-23.td",
    "IntrinsicsAMDGPU-23.td",
    "llvm/IR/Intrinsics.td",
    "llvm/CodeGen/ValueTypes.td",
    "llvm/CodeGen/SDNodeProperties.td",
];
const SOURCE: &str =
    "#define TEST_INTRINSICS_SUPPRESS_DEFS\ninclude \"llvm/IR/Intrinsics.td\"\ninclude \"IntrinsicsNVVM-23.td\"\n";
const AMDGPU_SOURCE: &str =
    "#define TEST_INTRINSICS_SUPPRESS_DEFS\ninclude \"llvm/IR/Intrinsics.td\"\ninclude \"IntrinsicsAMDGPU-23.td\"\n";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Gate {
    Amdgpu,
    Nvptx,
    Sm70,
    Sm75,
    Sm80,
    Sm89,
    BlackwellA,
}
impl Gate {
    fn cfg(self) -> String {
        match self {
            Self::Amdgpu => "target_arch = \"amdgpu\"".to_owned(),
            Self::Nvptx => "target_arch = \"nvptx64\"".to_owned(),
            Self::Sm70 => CudaGate::Sm70.to_string(),
            Self::Sm75 => CudaGate::Sm75.to_string(),
            Self::Sm80 => CudaGate::Sm80.to_string(),
            Self::Sm89 => CudaGate::Sm89.to_string(),
            Self::BlackwellA => CudaGate::BlackwellA.to_string(),
        }
    }
    /// The gate as the capability table prints it, read back from the `cfg`
    /// the declarations carry so the two cannot disagree.
    #[cfg(test)]
    fn label(self) -> String {
        let cfg = self.cfg();
        let names: Vec<&str> = cfg.split('"').skip(1).step_by(2).collect();
        match names.as_slice() {
            [arch] if cfg.starts_with("target_arch") => format!("Any `{arch}`"),
            [processor] => format!("`{processor}+`"),
            processors => processors
                .iter()
                .map(|processor| format!("`{processor}`"))
                .collect::<Vec<_>>()
                .join(", "),
        }
    }
}

// This list contains no signatures or repeated LLVM symbol names.
// The one reviewed ex2 overload keeps its existing public F32 name below.
// Target requirements come from the reviewed PTX instruction contract, not TD.
const SELECTED: &[(&str, Gate)] = &[
    ("int_nvvm_div_rn_f", Gate::Nvptx),
    ("int_nvvm_div_approx_f", Gate::Nvptx),
    ("int_nvvm_lg2_approx_f", Gate::Nvptx),
    ("int_nvvm_ex2_approx", Gate::Nvptx),
    ("int_nvvm_ex2_approx_ftz", Gate::Nvptx),
    ("int_nvvm_saturate_f", Gate::Nvptx),
    ("int_nvvm_fma_rn_f", Gate::Nvptx),
    ("int_nvvm_fma_rm_f", Gate::Nvptx),
    ("int_nvvm_prmt", Gate::Nvptx),
    // DP4A is SM61+, but SM70 is the first SM feature exposed by rustc's NVPTX cfg.
    ("int_nvvm_idp4a_s_s", Gate::Sm70),
    ("int_nvvm_sin_approx_f", Gate::Nvptx),
    ("int_nvvm_cos_approx_f", Gate::Nvptx),
    ("int_nvvm_rcp_rn_f", Gate::Nvptx),
    ("int_nvvm_rcp_approx_ftz_f", Gate::Nvptx),
    ("int_nvvm_sqrt_approx_f", Gate::Nvptx),
    ("int_nvvm_sqrt_approx_ftz_f", Gate::Nvptx),
    ("int_nvvm_rsqrt_approx_f", Gate::Nvptx),
    ("int_nvvm_rsqrt_approx_ftz_d", Gate::Nvptx),
    ("int_nvvm_read_ptx_sreg_laneid", Gate::Nvptx),
    ("int_nvvm_read_ptx_sreg_globaltimer", Gate::Nvptx),
    ("int_nvvm_f2i_rn", Gate::Nvptx),
    ("int_nvvm_shfl_sync_idx_i32", Gate::Nvptx),
    ("int_nvvm_shfl_sync_up_i32", Gate::Nvptx),
    ("int_nvvm_shfl_sync_down_i32", Gate::Nvptx),
    ("int_nvvm_shfl_sync_bfly_i32", Gate::Nvptx),
    ("int_nvvm_shfl_sync_idx_i32p", Gate::Nvptx),
    ("int_nvvm_shfl_sync_up_i32p", Gate::Nvptx),
    ("int_nvvm_shfl_sync_down_i32p", Gate::Nvptx),
    ("int_nvvm_shfl_sync_bfly_i32p", Gate::Nvptx),
    ("int_nvvm_vote_ballot_sync", Gate::Nvptx),
    ("int_nvvm_vote_any_sync", Gate::Nvptx),
    ("int_nvvm_vote_all_sync", Gate::Nvptx),
    ("int_nvvm_vote_uni_sync", Gate::Nvptx),
    ("int_nvvm_match_any_sync_i32", Gate::Nvptx),
    ("int_nvvm_match_any_sync_i64", Gate::Nvptx),
    ("int_nvvm_match_all_sync_i32p", Gate::Nvptx),
    ("int_nvvm_match_all_sync_i64p", Gate::Nvptx),
    ("int_nvvm_activemask", Gate::Nvptx),
    ("int_nvvm_bar_warp_sync", Gate::Nvptx),
    ("int_nvvm_redux_sync_add", Gate::Sm80),
    ("int_nvvm_redux_sync_min", Gate::Sm80),
    ("int_nvvm_redux_sync_max", Gate::Sm80),
    ("int_nvvm_redux_sync_umin", Gate::Sm80),
    ("int_nvvm_redux_sync_umax", Gate::Sm80),
    ("int_nvvm_redux_sync_and", Gate::Sm80),
    ("int_nvvm_redux_sync_or", Gate::Sm80),
    ("int_nvvm_redux_sync_xor", Gate::Sm80),
    ("int_nvvm_cp_async_commit_group", Gate::Sm80),
    ("int_nvvm_cp_async_wait_group", Gate::Sm80),
    ("int_nvvm_cp_async_wait_all", Gate::Sm80),
    ("int_nvvm_ldmatrix_sync_aligned_m8n8_x2_b16", Gate::Sm75),
    ("int_nvvm_ldmatrix_sync_aligned_m8n8_x2_trans_b16", Gate::Sm75),
    ("int_nvvm_ldmatrix_sync_aligned_m8n8_x4_b16", Gate::Sm75),
    ("int_nvvm_ldmatrix_sync_aligned_m8n8_x4_trans_b16", Gate::Sm75),
    ("int_nvvm_f2tf32_rna", Gate::Sm80),
    ("int_nvvm_mma_m16n8k8_row_col_tf32", Gate::Sm80),
    ("int_nvvm_mma_m16n8k16_row_col_f32_f32", Gate::Sm80),
    ("int_nvvm_mma_m16n8k16_row_col_f16_f16", Gate::Sm80),
    ("int_nvvm_mma_m16n8k16_row_col_bf16", Gate::Sm80),
    ("int_nvvm_mma_m16n8k16_row_col_s8", Gate::Sm80),
    ("int_nvvm_mma_m16n8k32_row_col_s8", Gate::Sm80),
    // The FP8 forms also need PTX 8.4, and 8.7 with an F16 accumulator. A gate
    // names a processor, not a level: the caller owns the level, as
    // `clumsy-compute` does with `clumsy_min_ptx`.
    ("int_nvvm_mma_m16n8k32_row_col_f32_e4m3_e4m3_f32", Gate::Sm89),
    ("int_nvvm_mma_m16n8k32_row_col_f16_e4m3_e4m3_f16", Gate::Sm89),
    ("int_nvvm_mma_m16n8k32_row_col_f32_e5m2_e5m2_f32", Gate::Sm89),
    ("int_nvvm_mma_m16n8k32_row_col_f16_e5m2_e5m2_f16", Gate::Sm89),
    ("int_nvvm_f2h_rn", Gate::Sm70),
    ("int_nvvm_fma_rn_f16", Gate::Sm70),
    ("int_nvvm_fma_rn_f16x2", Gate::Sm70),
    ("int_nvvm_f2bf16_rn", Gate::Sm80),
    // The packed FP8 conversions also need PTX 8.1; the caller owns that too.
    ("int_nvvm_ff_to_e4m3x2_rn", Gate::Sm89),
    ("int_nvvm_ff_to_e5m2x2_rn", Gate::Sm89),
    ("int_nvvm_f16x2_to_e4m3x2_rn", Gate::Sm89),
    ("int_nvvm_f16x2_to_e5m2x2_rn", Gate::Sm89),
    ("int_nvvm_e4m3x2_to_f16x2_rn", Gate::Sm89),
    ("int_nvvm_e5m2x2_to_f16x2_rn", Gate::Sm89),
    ("int_nvvm_ff_to_e2m1x2_rn_satfinite", Gate::BlackwellA),
    ("int_nvvm_e2m1x2_to_f16x2_rn", Gate::BlackwellA),
    ("int_nvvm_ff_to_ue8m0x2_rp_satfinite", Gate::BlackwellA),
];

// Reviewed AMDGPU records from the same pinned LLVM 23.1.3 release. Start
// with pointer-free scalar IDs and explicitly instantiated wave primitives. Broader
// ABI-sensitive AMD overloads and convergent LDS/memory operations require
// separate review before adding them to this list.
const AMDGPU_SELECTED: &[(&str, Gate)] = &[
    ("int_amdgcn_workitem_id_x", Gate::Amdgpu),
    ("int_amdgcn_workitem_id_y", Gate::Amdgpu),
    ("int_amdgcn_workitem_id_z", Gate::Amdgpu),
    ("int_amdgcn_workgroup_id_x", Gate::Amdgpu),
    ("int_amdgcn_workgroup_id_y", Gate::Amdgpu),
    ("int_amdgcn_workgroup_id_z", Gate::Amdgpu),
    ("int_amdgcn_wavefrontsize", Gate::Amdgpu),
    ("int_amdgcn_rcp", Gate::Amdgpu),
    ("int_amdgcn_sqrt", Gate::Amdgpu),
    ("int_amdgcn_exp2", Gate::Amdgpu),
    ("int_amdgcn_log", Gate::Amdgpu),
    ("int_amdgcn_wmma_f32_16x16x16_bf16", Gate::Amdgpu),
    ("int_amdgcn_wmma_f32_16x16x16_f16", Gate::Amdgpu),
    ("int_amdgcn_wmma_f16_16x16x16_f16", Gate::Amdgpu),
    ("int_amdgcn_wmma_i32_16x16x16_iu8", Gate::Amdgpu),
    ("int_amdgcn_sudot4", Gate::Amdgpu),
    ("int_amdgcn_wmma_f32_16x16x16_fp8_fp8", Gate::Amdgpu),
    ("int_amdgcn_wmma_f32_16x16x16_bf8_bf8", Gate::Amdgpu),
    ("int_amdgcn_mfma_f32_16x16x16bf16_1k", Gate::Amdgpu),
    ("int_amdgcn_mbcnt_lo", Gate::Amdgpu),
    ("int_amdgcn_mbcnt_hi", Gate::Amdgpu),
    ("int_amdgcn_perm", Gate::Amdgpu),
    ("int_amdgcn_ballot", Gate::Amdgpu),
    ("int_amdgcn_readlane", Gate::Amdgpu),
    ("int_amdgcn_ds_swizzle", Gate::Amdgpu),
    ("int_amdgcn_wave_shuffle", Gate::Amdgpu),
    ("int_amdgcn_wave_barrier", Gate::Amdgpu),
    ("int_amdgcn_s_barrier", Gate::Amdgpu),
    ("int_amdgcn_cvt_pk_fp8_f32", Gate::Amdgpu),
    ("int_amdgcn_cvt_pk_bf8_f32", Gate::Amdgpu),
    ("int_amdgcn_cvt_f32_fp8", Gate::Amdgpu),
    ("int_amdgcn_cvt_f32_bf8", Gate::Amdgpu),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Ty {
    Void,
    I1,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
    BFloat,
    V2F16,
    V2I32,
    V4I32,
    V8I32,
    V4I16,
    V8I16,
    V8F16,
    V16I16,
    V4F32,
    V8F32,
    P0,
    I32Pred,
    I32x2,
    I32x4,
    F32x4,
    V2F16x2,
}
impl Ty {
    fn resolve(record: Record<'_>, overloads: &[Self]) -> Result<Self> {
        if record.subclass_of("LLVMMatchType") {
            return overloads
                .get(usize::try_from(record.int_value("OverloadIndex")?)?)
                .copied()
                .ok_or_else(|| "unsupported overload reference".into());
        }
        let overload = overloads.first().copied();
        Ok(match record.name()? {
            "llvm_anyfloat_ty" if overload == Some(Self::V8F32) => Self::V8F32,
            "llvm_anyfloat_ty" if overload == Some(Self::V8F16) => Self::V8F16,
            "llvm_anyint_ty" if overloads == [Self::V8I32] => Self::V8I32,
            "llvm_anyint_ty" if overloads.len() == 2 && matches!(overload, Some(Self::V8F32 | Self::V8I32)) => {
                overloads[1]
            }
            "llvm_anyfloat_ty" if overload == Some(Self::F32) => Self::F32,
            "llvm_anyfloat_ty" if overload == Some(Self::F64) => Self::F64,
            "llvm_anyint_ty" if overload == Some(Self::I64) => Self::I64,
            "llvm_any_ty" if overload == Some(Self::I32) => Self::I32,
            "llvm_anyptr_ty" if overload == Some(Self::P0) => Self::P0,
            "llvm_i1_ty" => Self::I1,
            "llvm_i16_ty" => Self::I16,
            "llvm_i32_ty" => Self::I32,
            "llvm_i64_ty" => Self::I64,
            "llvm_half_ty" => Self::F16,
            "llvm_float_ty" => Self::F32,
            "llvm_double_ty" => Self::F64,
            // rustc explicitly adapts u16 to LLVM bfloat for intrinsic linking.
            "llvm_bfloat_ty" => Self::BFloat,
            "llvm_v2f16_ty" => Self::V2F16,
            "llvm_v4i16_ty" => Self::V4I16,
            "llvm_v4f32_ty" => Self::V4F32,
            name => return Err(format!("unsupported LLVM ABI type: {name}").into()),
        })
    }
    fn abi(self) -> &'static str {
        match self {
            Self::Void => "()",
            Self::I1 => "bool",
            Self::I16 | Self::BFloat => "u16",
            Self::I32 => "u32",
            Self::I64 => "u64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::V2F16 => "__V2F16",
            Self::V2I32 => "__V2I32",
            Self::V4I32 => "__V4I32",
            Self::V8I32 => "__V8I32",
            Self::V4I16 => "__V4I16",
            Self::V8I16 => "__V8I16",
            Self::V8F16 => "__V8F16",
            Self::V16I16 => "__V16I16",
            Self::V4F32 => "__V4F32",
            Self::V8F32 => "__V8F32",
            Self::P0 => "*const u8",
            Self::I32Pred => "__I32Pred",
            Self::I32x2 => "__I32x2",
            Self::I32x4 => "__I32x4",
            Self::F32x4 => "__F32x4",
            Self::V2F16x2 => "__V2F16x2",
        }
    }
    fn public(self) -> &'static str {
        match self {
            Self::F16 => "u16",
            Self::I1 | Self::V2F16 => "u32",
            Self::I32Pred | Self::I32x2 | Self::V2F16x2 | Self::V2I32 => "[u32; 2]",
            Self::V8I32 => "[u32; 8]",
            Self::I32x4 | Self::V4I32 => "[u32; 4]",
            Self::V4I16 => "[u32; 2]",
            Self::V8I16 | Self::V8F16 => "[u32; 4]",
            Self::V16I16 => "[u32; 8]",
            Self::V4F32 => "[f32; 4]",
            Self::V8F32 => "[f32; 8]",
            Self::F32x4 => "[f32; 4]",
            _ => self.abi(),
        }
    }
    fn fields(self) -> &'static [Self] {
        match self {
            Self::I32Pred => &[Self::I32, Self::I1],
            Self::I32x2 => &[Self::I32; 2],
            Self::I32x4 => &[Self::I32; 4],
            Self::F32x4 => &[Self::F32; 4],
            Self::V2F16x2 => &[Self::V2F16; 2],
            _ => &[],
        }
    }
    fn has_vector(self) -> bool {
        matches!(
            self,
            Self::V2F16
                | Self::V2I32
                | Self::V4I32
                | Self::V8I32
                | Self::V4I16
                | Self::V8I16
                | Self::V8F16
                | Self::V16I16
                | Self::V4F32
                | Self::V8F32
        ) || self.fields().contains(&Self::V2F16)
    }
    fn output(self, call: &str) -> String {
        match self {
            Self::V2F16 => format!("core::mem::transmute::<abi::__V2F16, u32>({call})"),
            Self::V2I32
            | Self::V4I32
            | Self::V8I32
            | Self::V4I16
            | Self::V8I16
            | Self::V8F16
            | Self::V16I16
            | Self::V4F32
            | Self::V8F32 => {
                format!("core::mem::transmute::<abi::{}, {}>({call})", self.abi(), self.public())
            }
            Self::F16 => format!("({call}).to_bits()"),
            Self::I1 => format!("u32::from({call})"),
            _ if !self.fields().is_empty() => {
                let fields = self
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| ty.output(&format!("value.f{i}")))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{{ let value = {call}; [{fields}] }}")
            }
            _ => call.to_owned(),
        }
    }
    fn input(self, name: &str) -> String {
        match self {
            Self::I1 => format!("{name} != 0"),
            Self::F16 => format!("f16::from_bits({name})"),
            Self::V2F16 => format!("core::mem::transmute::<u32, abi::__V2F16>({name})"),
            Self::V2I32
            | Self::V4I32
            | Self::V8I32
            | Self::V4I16
            | Self::V8I16
            | Self::V8F16
            | Self::V16I16
            | Self::V4F32
            | Self::V8F32 => {
                format!("core::mem::transmute::<{}, abi::{}>({name})", self.public(), self.abi())
            }
            _ => name.to_owned(),
        }
    }
}

struct Binding {
    name: String,
    llvm_name: String,
    gate: Gate,
    result: Ty,
    parameters: Vec<Ty>,
    immediates: BTreeSet<usize>,
}
impl Binding {
    /// Everything after the name in the public declaration: immediates as
    /// const generics, the remaining parameters, then the result.
    fn signature(&self) -> String {
        let args = self
            .parameters
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.immediates.contains(i))
            .map(|(i, ty)| format!("arg{i}: {}", ty.public()))
            .collect::<Vec<_>>()
            .join(", ");
        let generics = if self.immediates.is_empty() {
            String::new()
        } else {
            format!(
                "<{}>",
                self.immediates
                    .iter()
                    .map(|i| format!("const ARG{i}: {}", self.parameters[*i].public()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let result = if self.result == Ty::Void {
            String::new()
        } else {
            format!(" -> {}", self.result.public())
        };
        format!("{generics}({args}){result}")
    }
}

// Review effects separately from numerical signatures. These are validation
// rules, not attributes added to Rust declarations: LLVM recognizes the actual
// intrinsic and supplies its own effects/convergence attributes. In particular,
// collectives are never relabelled NoMem/Speculatable to fit the conversion case.
fn expected_properties(name: &str) -> BTreeSet<String> {
    let names: &[&str] = match name {
        "lg2_approx_f" | "ex2_approx" | "ex2_approx_ftz" => &["IntrNoMem"],
        "div_rn_f" | "div_approx_f" | "sin_approx_f" | "cos_approx_f" | "rcp_rn_f" | "rcp_approx_ftz_f"
        | "sqrt_approx_f" | "sqrt_approx_ftz_f" | "rsqrt_approx_f" | "rsqrt_approx_ftz_d" => {
            &["IntrNoMem", "IntrNoCreateUndefOrPoison"]
        }
        "read_ptx_sreg_laneid" => &["IntrNoMem", "IntrSpeculatable", "NoUndef", "Range"],
        "read_ptx_sreg_globaltimer" => &[
            "IntrInaccessibleMemOnly",
            "IntrNoCallback",
            "IntrNoFree",
            "IntrWillReturn",
            "NoUndef",
        ],
        "bar_warp_sync" => &["IntrConvergent", "IntrNoCallback"],
        n if n.starts_with("ldmatrix_sync_aligned_") => &[
            "IntrReadMem",
            "IntrArgMemOnly",
            "IntrNoCallback",
            "IntrConvergent",
            "ReadOnly",
            "NoCapture",
        ],
        n if n.starts_with("mma_") => &["IntrNoMem", "IntrNoCallback"],
        "cp_async_commit_group" | "cp_async_wait_all" => &[],
        "cp_async_wait_group" => &["ImmArg"],
        "activemask" => &[
            "IntrInaccessibleMemOnly",
            "IntrConvergent",
            "IntrNoCallback",
            "IntrHasSideEffects",
        ],
        n if n.starts_with("shfl_sync_")
            || n.starts_with("vote_")
            || n.starts_with("match_any_sync_")
            || n.starts_with("match_all_sync_")
            || n.starts_with("redux_sync_") =>
        {
            &["IntrInaccessibleMemOnly", "IntrConvergent", "IntrNoCallback"]
        }
        _ => &["IntrNoMem", "IntrSpeculatable", "IntrNoCreateUndefOrPoison"],
    };
    names.iter().map(|s| (*s).to_owned()).collect()
}

pub fn generate(source: &Path) -> Result<String> {
    generate_source(source, SOURCE, SELECTED)
}
pub fn generate_amdgpu(source: &Path) -> Result<String> {
    generate_source(source, AMDGPU_SOURCE, AMDGPU_SELECTED)
}

/// The binding tables of `CAPABILITIES.md`: one row per binding, from the
/// same resolved records the Rust declarations are rendered from. A processor
/// gate is all a selection carries, so a PTX level or an AMD processor feature
/// that an instruction also needs is not in these tables.
#[cfg(test)]
pub fn document(source: &Path) -> Result<String> {
    use std::fmt::Write as _;
    let mut out = String::from(
        "<!-- Generated by `document` in clumsy-gpu-intrinsics/codegen.rs from its selection lists and the pinned LLVM TableGen records. Do not edit. -->\n",
    );
    for (heading, module, text, selected) in [
        ("CUDA bindings", "nvvm", SOURCE, SELECTED),
        ("HIP bindings", "amdgpu", AMDGPU_SOURCE, AMDGPU_SELECTED),
    ] {
        let bindings = resolve(source, text, selected)?;
        let gates: BTreeSet<_> = bindings.iter().map(|binding| binding.gate).collect();
        write!(
            out,
            "\n## {heading}\n\n{} bindings in `clumsy_gpu_intrinsics::{module}`",
            bindings.len()
        )?;
        // A target with one gate states it once instead of in every row.
        let shared = (gates.len() == 1).then(|| bindings[0].gate);
        match shared {
            Some(gate) => writeln!(out, ", all with one gate: {}.", gate.label())?,
            None => {
                out.push_str(".\n\n| Gate | Bindings |\n| --- | --- |\n");
                for &gate in &gates {
                    let count = bindings.iter().filter(|binding| binding.gate == gate).count();
                    writeln!(out, "| {} | {count} |", gate.label())?;
                }
            }
        }
        out.push_str(if shared.is_some() {
            "\n| Binding | LLVM intrinsic |\n| --- | --- |\n"
        } else {
            "\n| Binding | LLVM intrinsic | Gate |\n| --- | --- | --- |\n"
        });
        for &gate in &gates {
            for binding in bindings.iter().filter(|binding| binding.gate == gate) {
                write!(
                    out,
                    "| `{}{}` | `{}` |",
                    binding.name,
                    binding.signature(),
                    binding.llvm_name
                )?;
                if shared.is_none() {
                    write!(out, " {} |", gate.label())?;
                }
                out.push('\n');
            }
        }
    }
    Ok(out)
}

fn expected_amd_properties(name: &str) -> Option<BTreeSet<String>> {
    let names: &[&str] = match name {
        "workitem_id_x" | "workitem_id_y" | "workitem_id_z" | "wavefrontsize" => {
            &["NoUndef", "Range", "IntrNoMem", "IntrSpeculatable"]
        }
        "workgroup_id_x" | "workgroup_id_y" | "workgroup_id_z" => &["NoUndef", "IntrNoMem", "IntrSpeculatable"],
        "rcp" | "sqrt" | "exp2" | "log" => &["IntrNoMem", "IntrSpeculatable", "IntrNoCreateUndefOrPoison"],
        "wmma_f32_16x16x16_f16"
        | "wmma_f32_16x16x16_bf16"
        | "wmma_f32_16x16x16_fp8_fp8"
        | "wmma_f32_16x16x16_bf8_bf8" => &[
            "IntrNoMem",
            "IntrConvergent",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
            "IntrNoCreateUndefOrPoison",
        ],
        "mfma_f32_16x16x16bf16_1k" => &["IntrNoMem", "IntrConvergent", "IntrNoCreateUndefOrPoison", "ImmArg"],
        "wmma_i32_16x16x16_iu8" | "wmma_f16_16x16x16_f16" => &[
            "IntrNoMem",
            "IntrConvergent",
            "ImmArg",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
            "IntrNoCreateUndefOrPoison",
        ],
        "sudot4" => &["IntrNoMem", "IntrSpeculatable", "IntrNoCreateUndefOrPoison", "ImmArg"],
        "mbcnt_lo" | "mbcnt_hi" => &["IntrNoMem", "IntrNoCreateUndefOrPoison"],
        "perm" => &[
            "IntrNoMem",
            "IntrSpeculatable",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
        ],
        "ballot" => &[
            "IntrNoMem",
            "IntrConvergent",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
            "IntrNoCreateUndefOrPoison",
        ],
        "readlane" => &[
            "IntrNoMem",
            "IntrConvergent",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
        ],
        "ds_swizzle" => &[
            "IntrNoMem",
            "IntrConvergent",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
            "ImmArg",
        ],
        "wave_shuffle" => &["IntrNoMem", "IntrConvergent"],
        "wave_barrier" | "s_barrier" => &[
            "IntrNoMem",
            "IntrHasSideEffects",
            "IntrConvergent",
            "IntrWillReturn",
            "IntrNoCallback",
            "IntrNoFree",
        ],
        "cvt_pk_fp8_f32" | "cvt_pk_bf8_f32" => {
            &["IntrNoMem", "IntrSpeculatable", "IntrNoCreateUndefOrPoison", "ImmArg"]
        }
        "cvt_f32_fp8" | "cvt_f32_bf8" => &["IntrNoMem", "ImmArg"],
        _ => return None,
    };
    Some(names.iter().map(|s| (*s).to_owned()).collect())
}

fn generate_source(source: &Path, text: &str, selected: &[(&str, Gate)]) -> Result<String> {
    Ok(render(&resolve(source, text, selected)?))
}

/// Resolve each selected record's LLVM name, signature and immediates from
/// TableGen, and check its reviewed properties.
fn resolve(source: &Path, text: &str, selected: &[(&str, Gate)]) -> Result<Vec<Binding>> {
    let keeper = TableGenParser::new()
        .add_include_directory(source.to_str().ok_or("non-UTF8 TableGen path")?)
        .add_source(text)?
        .parse()?;
    let mut seen = BTreeSet::new();
    let mut public_names = BTreeSet::new();
    let mut bindings = Vec::new();
    for &(key, gate) in selected {
        let (target, name) = if let Some(name) = key.strip_prefix("int_nvvm_") {
            ("nvvm", name)
        } else if let Some(name) = key.strip_prefix("int_amdgcn_") {
            ("amdgcn", name)
        } else {
            return Err(format!("unrecognized LLVM intrinsic record: {key}").into());
        };
        if (target == "nvvm" && gate == Gate::Amdgpu) || (target == "amdgcn" && gate != Gate::Amdgpu) {
            return Err(format!("wrong target gate for {key}").into());
        }
        if name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || name.as_bytes()[0].is_ascii_digit()
            || !seen.insert(key)
        {
            return Err(format!("invalid or duplicate selection: {key}").into());
        }
        let record = keeper.def(key)?;
        if !record.subclass_of("Intrinsic") || record.str_value("TargetPrefix")? != target {
            return Err(format!("expected {target} intrinsic: {key}").into());
        }
        let f32_overload = matches!(key, "int_nvvm_ex2_approx" | "int_nvvm_ex2_approx_ftz");
        let matrix_load = target == "nvvm" && name.starts_with("ldmatrix_sync_aligned_");
        let wmma_result = match key {
            "int_amdgcn_wmma_f16_16x16x16_f16" => Some(Ty::V8F16),
            "int_amdgcn_wmma_i32_16x16x16_iu8" => Some(Ty::V8I32),
            "int_amdgcn_wmma_f32_16x16x16_bf16"
            | "int_amdgcn_wmma_f32_16x16x16_f16"
            | "int_amdgcn_wmma_f32_16x16x16_fp8_fp8"
            | "int_amdgcn_wmma_f32_16x16x16_bf8_bf8" => Some(Ty::V8F32),
            _ => None,
        };
        let wmma = wmma_result.is_some();
        let integer_wmma = wmma_result == Some(Ty::V8I32);
        let half_wmma = wmma_result == Some(Ty::V8F16);
        let amd_overloads: &[Option<Ty>] = match key {
            "int_amdgcn_wmma_f32_16x16x16_bf16" => &[Some(Ty::V8I16), Some(Ty::V16I16)],
            "int_amdgcn_wmma_f32_16x16x16_f16" | "int_amdgcn_wmma_f16_16x16x16_f16" => &[Some(Ty::V8F16)],
            "int_amdgcn_wmma_f32_16x16x16_fp8_fp8" | "int_amdgcn_wmma_f32_16x16x16_bf8_bf8" => &[Some(Ty::V2I32)],
            "int_amdgcn_wmma_i32_16x16x16_iu8" => &[Some(Ty::V2I32), Some(Ty::V4I32)],
            "int_amdgcn_rcp" | "int_amdgcn_exp2" | "int_amdgcn_log" => &[Some(Ty::F32)],
            "int_amdgcn_sqrt" => &[Some(Ty::F32), Some(Ty::F64)],
            "int_amdgcn_ballot" => &[Some(Ty::I64)],
            "int_amdgcn_readlane" | "int_amdgcn_wave_shuffle" => &[Some(Ty::I32)],
            _ => &[None],
        };
        for &amd_overload in amd_overloads {
            let overload = if f32_overload {
                Some(Ty::F32)
            } else if matrix_load {
                Some(Ty::P0)
            } else {
                amd_overload
            };
            let type_info = record.def_value("TypeInfo")?;
            let returns = record.list_of_defs_value("RetTypes")?;
            let parameter_types = record.list_of_defs_value("ParamTypes")?;
            if f32_overload {
                // Only the reviewed unary F32 ex2 instantiation is supported.
                // https://github.com/llvm/llvm-project/blob/llvmorg-23.1.3/llvm/test/CodeGen/NVPTX/f32-ex2.ll
                let overload_types = type_info.list_of_defs_value("OverloadTypes")?;
                if !type_info.bit_value("isOverloaded")?
                    || overload_types.len() != 1
                    || overload_types[0].name()? != "llvm_anyfloat_ty"
                    || returns.len() != 1
                    || returns[0].name()? != "llvm_anyfloat_ty"
                    || parameter_types.len() != 1
                    || !parameter_types[0].subclass_of("LLVMMatchType")
                    || parameter_types[0].int_value("OverloadIndex")? != 0
                {
                    return Err(format!("unsupported F32 ex2 overload shape: {key}").into());
                }
            } else if matrix_load {
                // Generic-address-space pointer to shared storage; LLVM also has a
                // .p3 overload, but ordinary Rust raw pointers do not have that ABI.
                let types = type_info.list_of_defs_value("OverloadTypes")?;
                if !type_info.bit_value("isOverloaded")?
                    || types.len() != 1
                    || types[0].name()? != "llvm_anyptr_ty"
                    || parameter_types.len() != 1
                    || parameter_types[0].name()? != "llvm_anyptr_ty"
                {
                    return Err(format!("unsupported ldmatrix pointer overload: {key}").into());
                }
            } else if integer_wmma {
                let types = type_info.list_of_defs_value("OverloadTypes")?;
                if !type_info.bit_value("isOverloaded")?
                    || types.len() != 2
                    || types[0].name()? != "llvm_anyint_ty"
                    || types[1].name()? != "llvm_anyint_ty"
                    || returns.len() != 1
                    || returns[0].name()? != "llvm_anyint_ty"
                    || parameter_types.len() != 6
                    || parameter_types[0].name()? != "llvm_i1_ty"
                    || parameter_types[1].name()? != "llvm_anyint_ty"
                    || parameter_types[2].name()? != "llvm_i1_ty"
                    || parameter_types[5].name()? != "llvm_i1_ty"
                    || !parameter_types[3].subclass_of("LLVMMatchType")
                    || parameter_types[3].int_value("OverloadIndex")? != 1
                    || !parameter_types[4].subclass_of("LLVMMatchType")
                    || parameter_types[4].int_value("OverloadIndex")? != 0
                {
                    return Err(format!("unsupported integer WMMA overload shape: {key}").into());
                }
            } else if wmma {
                // The gfx11/gfx12 wave32 instantiations use true LLVM vectors,
                // not the flat aggregate return ABI of NVIDIA's m16n8 atom.
                let ab = if amd_overload == Some(Ty::V8F16) {
                    "llvm_anyfloat_ty"
                } else {
                    "llvm_anyint_ty"
                };
                let types = type_info.list_of_defs_value("OverloadTypes")?;
                if !type_info.bit_value("isOverloaded")?
                    || types.len() != 2
                    || types[0].name()? != "llvm_anyfloat_ty"
                    || types[1].name()? != ab
                    || returns.len() != 1
                    || returns[0].name()? != "llvm_anyfloat_ty"
                    || parameter_types.len() != 3 + usize::from(half_wmma)
                    || (half_wmma && parameter_types[3].name()? != "llvm_i1_ty")
                    || parameter_types[0].name()? != ab
                    || !parameter_types[1].subclass_of("LLVMMatchType")
                    || parameter_types[1].int_value("OverloadIndex")? != 1
                    || !parameter_types[2].subclass_of("LLVMMatchType")
                    || parameter_types[2].int_value("OverloadIndex")? != 0
                {
                    return Err(format!("unsupported WMMA overload shape: {key}").into());
                }
            } else if let Some(ty) = amd_overload {
                // Pinned IntrinsicsAMDGPU-23.td: ballot i64(i1), and the two
                // reviewed i32(i32, i32) lane operations, F32 reciprocal and F32/F64 sqrt.
                // No pointer/vector overloads.
                let expected = match ty {
                    Ty::F32 | Ty::F64 => "llvm_anyfloat_ty",
                    Ty::I64 => "llvm_anyint_ty",
                    _ => "llvm_any_ty",
                };
                let types = type_info.list_of_defs_value("OverloadTypes")?;
                let params_match = if matches!(ty, Ty::F32 | Ty::F64) {
                    parameter_types.len() == 1
                        && parameter_types[0].subclass_of("LLVMMatchType")
                        && parameter_types[0].int_value("OverloadIndex")? == 0
                } else if ty == Ty::I64 {
                    parameter_types.len() == 1 && parameter_types[0].name()? == "llvm_i1_ty"
                } else {
                    parameter_types.len() == 2
                        && parameter_types[0].subclass_of("LLVMMatchType")
                        && parameter_types[0].int_value("OverloadIndex")? == 0
                        && parameter_types[1].name()? == "llvm_i32_ty"
                };
                if !type_info.bit_value("isOverloaded")?
                    || types.len() != 1
                    || types[0].name()? != expected
                    || returns.len() != 1
                    || returns[0].name()? != expected
                    || !params_match
                {
                    return Err(format!("unsupported AMDGPU overload shape: {key}").into());
                }
            } else if type_info.bit_value("isOverloaded")? {
                return Err(format!("expected non-overloaded GPU intrinsic: {key}").into());
            }
            let single = overload.into_iter().collect::<Vec<_>>();
            let wmma_types = [wmma_result.unwrap_or(Ty::V8F32), amd_overload.unwrap_or(Ty::V8I16)];
            let overloads = if wmma { &wmma_types[..] } else { single.as_slice() };
            let returns = returns
                .into_iter()
                .map(|ty| Ty::resolve(ty, if integer_wmma { &overloads[..1] } else { overloads }))
                .collect::<Result<Vec<_>>>()?;
            let result = match returns.as_slice() {
                [] => Ty::Void,
                [one] => *one,
                [Ty::I32, Ty::I1]
                    if target == "nvvm" && (name.starts_with("shfl_sync_") || name.starts_with("match_all_sync_")) =>
                {
                    Ty::I32Pred
                }
                fields if target == "nvvm" && (matrix_load || name.starts_with("mma_")) => {
                    // Only reviewed flat LLVM structs. Their fields come from TD;
                    // arrays are public adapters, never an extern intrinsic ABI.
                    [Ty::I32x2, Ty::I32x4, Ty::F32x4, Ty::V2F16x2]
                        .into_iter()
                        .find(|ty| ty.fields() == fields)
                        .ok_or_else(|| format!("unsupported aggregate result for {key}"))?
                }
                _ => return Err(format!("unsupported result count for {key}").into()),
            };
            let parameters = parameter_types
                .into_iter()
                .enumerate()
                .map(|(i, ty)| {
                    Ty::resolve(
                        ty,
                        if i == 0 && amd_overload == Some(Ty::V8F16) {
                            &overloads[1..]
                        } else {
                            overloads
                        },
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let mut properties = BTreeSet::new();
            let mut immediates = BTreeSet::new();
            for property in record.list_of_defs_value("IntrProperties")? {
                let class = ["ImmArg", "NoUndef", "Range", "ReadOnly", "NoCapture"]
                    .into_iter()
                    .find(|c| property.subclass_of(c));
                if let Some(class) = class {
                    let index = property.int_value("ArgNo")?;
                    if class == "ImmArg" {
                        if property.def_value("Default")?.name()? != "NoDefault" {
                            return Err(format!("unreviewed immediate default for {key}").into());
                        }
                        let index = usize::try_from(index - 1)?;
                        if !matches!(parameters.get(index), Some(Ty::I32 | Ty::I1)) {
                            return Err(format!("unsupported immediate for {key}").into());
                        }
                        immediates.insert(index);
                    } else if matches!(class, "ReadOnly" | "NoCapture") {
                        if !matrix_load || index != 1 || parameters.as_slice() != [Ty::P0] {
                            return Err(format!("unreviewed pointer attribute for {key}").into());
                        }
                    } else if index != 0 {
                        return Err(format!("unreviewed argument attribute for {key}").into());
                    }
                    properties.insert(class.to_owned());
                } else {
                    properties.insert(property.name()?.to_owned());
                }
            }
            let expected = if target == "amdgcn" {
                expected_amd_properties(name).ok_or_else(|| format!("unreviewed AMDGPU intrinsic: {key}"))?
            } else {
                expected_properties(name)
            };
            if properties != expected {
                return Err(format!("unreviewed intrinsic properties for {key}: {properties:?}").into());
            }
            let explicit = record.str_value("LLVMName")?;
            let mut llvm_name = if explicit.is_empty() {
                format!("llvm.{target}.{}", name.replace('_', "."))
            } else {
                explicit.to_owned()
            };
            if f32_overload {
                llvm_name.push_str(".f32");
            }
            if matrix_load {
                llvm_name.push_str(".p0");
            }
            if wmma {
                llvm_name.push_str(match amd_overload {
                    Some(Ty::V2I32) if integer_wmma => ".v8i32.v2i32",
                    Some(Ty::V4I32) if integer_wmma => ".v8i32.v4i32",
                    Some(Ty::V16I16) => ".v8f32.v16i16",
                    Some(Ty::V8F16) if half_wmma => ".v8f16.v8f16",
                    Some(Ty::V8F16) => ".v8f32.v8f16",
                    Some(Ty::V2I32) => ".v8f32.v2i32",
                    _ => ".v8f32.v8i16",
                });
            } else if let Some(ty) = amd_overload {
                llvm_name.push_str(match ty {
                    Ty::F32 => ".f32",
                    Ty::F64 => ".f64",
                    Ty::I64 => ".i64",
                    _ => ".i32",
                });
            }
            if !llvm_name.starts_with(&format!("llvm.{target}."))
                || !llvm_name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_')
            {
                return Err(format!("invalid LLVM symbol: {llvm_name}").into());
            }
            let name = if wmma {
                if matches!(amd_overload, Some(Ty::V16I16 | Ty::V4I32)) {
                    format!("{name}_gfx11")
                } else {
                    name.to_owned()
                }
            } else if f32_overload {
                format!("{name}_f")
            } else if let Some(ty) = amd_overload {
                format!(
                    "{name}_{}",
                    match ty {
                        Ty::F32 => "f32",
                        Ty::F64 => "f64",
                        Ty::I64 => "i64",
                        _ => "i32",
                    }
                )
            } else {
                name.to_owned()
            };
            if !public_names.insert(name.clone()) {
                return Err(format!("duplicate public wrapper: {name}").into());
            }
            bindings.push(Binding {
                name,
                llvm_name,
                gate,
                result,
                parameters,
                immediates,
            });
        }
    }
    if bindings.is_empty() {
        return Err("empty intrinsic selection".into());
    }
    Ok(bindings)
}

fn render(bindings: &[Binding]) -> String {
    let mut out = String::from(
        "// @generated directly from LLVM TableGen by clumsy-gpu-intrinsics/codegen.rs.\n// LLVM-derived definitions: Apache-2.0 WITH LLVM-exception.\n// No numerical datatype, rounding policy, or public vector abstraction.\n\nmod abi {\n",
    );
    for (ty, element, len, align) in [
        (Ty::V2F16, "f16", 2, 4),
        (Ty::V2I32, "u32", 2, 8),
        (Ty::V4I32, "u32", 4, 16),
        (Ty::V8I32, "u32", 8, 32),
        (Ty::V4I16, "u16", 4, 8),
        (Ty::V8I16, "u16", 8, 16),
        (Ty::V8F16, "f16", 8, 16),
        (Ty::V16I16, "u16", 16, 32),
        (Ty::V4F32, "f32", 4, 16),
        (Ty::V8F32, "f32", 8, 32),
    ] {
        let vector_gates: BTreeSet<_> = bindings
            .iter()
            .filter(|b| b.result == ty || b.result.fields().contains(&ty) || b.parameters.contains(&ty))
            .map(|b| b.gate)
            .collect();
        if !vector_gates.is_empty() {
            let gates = vector_gates.iter().map(|g| g.cfg()).collect::<Vec<_>>().join(", ");
            out.push_str(&format!("    #[cfg(any({gates}))]\n"));
            out.push_str(&format!("    // Private LLVM vector ABI, not a platform C array.\n    #[derive(Clone, Copy)]\n    #[repr(simd)]\n    pub(super) struct {}([{element}; {len}]);\n",ty.abi()));
            out.push_str(&format!("    #[cfg(any({gates}))]\n"));
            out.push_str(&format!("    const _: () = {{\n        assert!(cfg!(target_endian = \"little\"));\n        assert!(core::mem::size_of::<{}>() == {align});\n        assert!(core::mem::align_of::<{}>() == {align});\n    }};\n",ty.abi(),ty.abi()));
        }
    }
    let aggregates: BTreeSet<_> = bindings
        .iter()
        .map(|b| b.result)
        .filter(|ty| !ty.fields().is_empty())
        .collect();
    for ty in aggregates {
        let gates: BTreeSet<_> = bindings.iter().filter(|b| b.result == ty).map(|b| b.gate).collect();
        let gates = gates.iter().map(|g| g.cfg()).collect::<Vec<_>>().join(", ");
        let fields = ty
            .fields()
            .iter()
            .enumerate()
            .map(|(i, f)| format!("pub(super) f{i}: {}", f.abi()))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!("    #[cfg(any({gates}))]\n    // Flat LLVM intrinsic return struct; never platform C sret or an LLVM array.\n    #[repr(C)]\n    pub(super) struct {} {{ {fields} }}\n",ty.abi()));
    }
    for gate in [
        Gate::Amdgpu,
        Gate::Nvptx,
        Gate::Sm70,
        Gate::Sm75,
        Gate::Sm80,
        Gate::Sm89,
        Gate::BlackwellA,
    ] {
        let group: Vec<_> = bindings.iter().filter(|b| b.gate == gate).collect();
        if group.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "    #[cfg({})]\n    unsafe extern \"llvm-intrinsic\" {{\n",
            gate.cfg()
        ));
        for binding in group {
            if binding.result.has_vector() || binding.parameters.iter().any(|ty| ty.has_vector()) {
                out.push_str(
                    "                #[allow(improper_ctypes, reason = \"LLVM vector ABI, not platform C ABI\")]\n",
                );
            }
            let args = binding
                .parameters
                .iter()
                .enumerate()
                .map(|(i, ty)| format!("arg{i}: {}", ty.abi()))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "                #[link_name = \"{}\"]\n                pub(super) fn {}({args}) -> {};\n",
                binding.llvm_name,
                binding.name,
                binding.result.abi()
            ));
        }
        out.push_str("    }\n");
    }
    out.push_str("}\n\n");
    for gate in [
        Gate::Amdgpu,
        Gate::Nvptx,
        Gate::Sm70,
        Gate::Sm75,
        Gate::Sm80,
        Gate::Sm89,
        Gate::BlackwellA,
    ] {
        let group: Vec<_> = bindings.iter().filter(|b| b.gate == gate).collect();
        if group.is_empty() {
            continue;
        }
        for binding in group {
            let passed = binding
                .parameters
                .iter()
                .enumerate()
                .map(|(i, ty)| {
                    ty.input(&if binding.immediates.contains(&i) {
                        format!("ARG{i}")
                    } else {
                        format!("arg{i}")
                    })
                })
                .collect::<Vec<_>>()
                .join(", ");
            let call = format!("abi::{}({passed})", binding.name);
            let result = binding.result.output(&call);
            out.push_str(&format!(
                "        /// `{}`. All bit containers are primitive integers.\n",
                binding.llvm_name
            ));
            if binding.name.starts_with("redux_sync_") {
                out.push_str("        /// Argument 0 is the value; argument 1 is the member mask (not mask-first).\n");
            }
            if binding.result == Ty::I32Pred {
                if binding.name.starts_with("shfl_sync_") {
                    out.push_str("        /// Returns [shuffled word, in-range predicate]; the predicate does not test lane participation.\n");
                } else {
                    out.push_str("        /// Requires SM70+. Returns [member mask, 1] on a unanimous bitwise match, otherwise [0, 0].\n");
                }
            }
            if binding.name.starts_with("ff_to_") {
                out.push_str("        /// The first F32 argument supplies the high lane, the second the low lane.\n");
            }
            if matches!(binding.name.as_str(), "div_rn_f" | "div_approx_f") {
                out.push_str("        /// F32 division: argument 0 is numerator, argument 1 is denominator.\n        /// This binding does not request flush-to-zero.\n");
            }
            if binding.result == Ty::V2F16
                || binding.result.fields().contains(&Ty::V2F16)
                || binding.parameters.contains(&Ty::V2F16)
            {
                out.push_str("        /// u32 contains two half encodings; low lane is in bits 0..16.\n");
            }
            out.push_str("        ///\n        /// # Safety\n        /// The device must support the compiled target, and the compiler must\n        /// recognize this LLVM intrinsic ABI. This is not an external C function.\n");
            if binding.name.starts_with("ldmatrix_") {
                out.push_str("        /// Argument 0 is a generic pointer into live shared memory, with each row\n        /// naturally aligned to 16 bytes and published by the producer. All 32 lanes\n        /// must execute the same instruction convergently; this is not a barrier.\n");
            } else if binding.name.starts_with("mma_") {
                out.push_str("        /// All 32 lanes must execute the same instruction convergently with\n        /// correctly partitioned register fragments. No memory is accessed.\n");
            } else if binding.name.starts_with("wmma_") {
                if binding.result == Ty::V8I32 {
                    if binding.parameters.contains(&Ty::V4I32) {
                        out.push_str("        /// Requires wave32 four-word integer WMMA. A/B contain sixteen byte codes replicated between half-waves.\n");
                    } else {
                        out.push_str("        /// Requires wave32 two-word integer WMMA. A/B contain eight byte codes per lane.\n");
                    }
                    out.push_str("        /// C/D contain eight I32 accumulators. ARG0/ARG2 select signed operands, ARG5 clamp.\n");
                } else if binding.name.ends_with("_gfx11") {
                    out.push_str("        /// Requires gfx11 wmma-256b-insts and wave32. All 32 lanes participate.\n        /// A/B contain sixteen BF16 encodings, replicated between half-waves;\n        /// C/D contain eight F32 accumulators in the gfx11 register layout.\n");
                } else if binding.result == Ty::V8F16 {
                    out.push_str("        /// Requires gfx12 wave32 WMMA. All lanes participate. A/B/C/D contain eight FP16 encodings, low half first. ARG3 (op_sel) must be zero.\n");
                } else if binding.parameters.contains(&Ty::V8F16) {
                    out.push_str("        /// Requires gfx12 wave32 WMMA. A/B contain eight FP16 encodings, low half first; C/D are eight F32 accumulators.\n");
                } else if binding.parameters.contains(&Ty::V2I32) {
                    out.push_str("        /// Requires gfx12 wmma-128b-insts and wave32 (FP8_WMMA_NATIVE).\n        /// All 32 lanes participate. A/B contain eight OCP FP8 encodings, low byte first;\n        /// C/D contain eight F32 accumulators in the gfx12 register layout.\n");
                } else {
                    out.push_str("        /// Requires gfx12 wmma-128b-insts and wave32 (HALF_WMMA_NATIVE).\n        /// All 32 lanes participate. A/B contain eight BF16 encodings, low half first;\n        /// C/D contain eight F32 accumulators in the gfx12 register layout.\n");
                }
            } else if binding.name.starts_with("mfma_") {
                out.push_str("        /// Requires the BF16 1k MFMA feature and a convergent full wave64.\n        /// A/B contain four BF16 encodings; C/D contain four F32 accumulators.\n        /// ARG3/ARG4/ARG5 are the instruction's cbsz/abid/blgp immediate controls.\n");
            } else if gate == Gate::Amdgpu && binding.name.starts_with("cvt_") {
                out.push_str("        /// FP8 encoding is processor-specific: gfx942 uses FNUZ, gfx12 uses OCP.\n");
                if binding.name.starts_with("cvt_pk_") {
                    out.push_str(
                        "        /// Packed F32 inputs are low lane first; ARG3 selects the destination word.\n",
                    );
                } else {
                    out.push_str("        /// ARG1 selects the source byte, starting at the least significant byte.\n");
                }
            } else if gate == Gate::Amdgpu && binding.name == "perm" {
                out.push_str("        /// Requires gfx8-insts. This byte permutation is lane-local and does not\n        /// require full-wave participation. Selector bytes 0..3 address arg1,\n        /// 4..7 address arg0; other values use the instruction's special selectors.\n");
            } else if gate == Gate::Amdgpu {
                out.push_str("        /// AMDGPU preload register and wave-operation contracts apply.\n        /// These scalar bindings do not allocate or synchronize memory.\n");
                match binding.name.as_str() {
                    "readlane_i32" => out.push_str(
                        "        /// Source lane must be uniform across active callers and hold a defined value.\n",
                    ),
                    "ds_swizzle" => out.push_str(
                        "        /// ARG1 is the 16-bit DS swizzle control. Every selected source lane\n        /// must be active and hold a defined value; no LDS storage is accessed.\n",
                    ),
                    "wave_shuffle_i32" => out
                        .push_str("        /// Source may vary by lane; reading an inactive source produces poison.\n"),
                    "wave_barrier" | "s_barrier" => out.push_str(
                        "        /// Execution barrier only: pair with appropriately scoped release/acquire fences.\n",
                    ),
                    _ => {}
                }
            } else {
                out.push_str("        /// Collective masks/participation and copy ordering/lifetimes must obey\n        /// the named PTX instruction. Predicates use nonzero inputs and 0/1 outputs.\n");
            }
            let signature = binding.signature();
            let mut checks = String::new();
            for &index in &binding.immediates {
                if binding.name == "wmma_f16_16x16x16_f16" {
                    checks.push_str("            const { assert!(ARG3 == 0, \"gfx12 requires op_sel = 0\"); }\n");
                } else if binding.parameters[index] == Ty::I1 {
                    checks.push_str(&format!(
                        "            const {{ assert!(ARG{index} <= 1, \"word selector must be 0 or 1\"); }}\n"
                    ));
                }
            }
            if matches!(binding.name.as_str(), "cvt_f32_fp8" | "cvt_f32_bf8") {
                checks.push_str("            const { assert!(ARG1 < 4, \"byte selector must be 0..4\"); }\n");
            }
            if binding.name == "ds_swizzle" {
                checks.push_str("            const { assert!(ARG1 <= u16::MAX as u32, \"DS swizzle control must fit 16 bits\"); }\n");
            }
            out.push_str(&format!("        #[cfg({})]\n        #[inline(always)]\n        pub unsafe fn {}{signature} {{\n{checks}            {result}\n        }}\n\n", gate.cfg(), binding.name));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tablegen")
    }
    fn synthetic(result: &str, params: &str, properties: &str) -> String {
        format!(
            "#define TEST_INTRINSICS_SUPPRESS_DEFS\ninclude \"llvm/IR/Intrinsics.td\"\nlet TargetPrefix = \"nvvm\" in def int_nvvm_direct_test : DefaultAttrsIntrinsic<[{result}], [{params}], [{properties}]>;\n"
        )
    }
    #[test]
    fn tablegen_types_are_the_source_of_signatures() {
        let selected = [("int_nvvm_direct_test", Gate::Sm70)];
        let a = generate_source(
            &source(),
            &synthetic(
                "llvm_i16_ty",
                "llvm_float_ty",
                "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
            ),
            &selected,
        )
        .unwrap();
        let b = generate_source(
            &source(),
            &synthetic(
                "llvm_float_ty",
                "llvm_i16_ty",
                "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
            ),
            &selected,
        )
        .unwrap();
        assert!(a.contains("pub unsafe fn direct_test(arg0: f32) -> u16"));
        assert!(b.contains("pub unsafe fn direct_test(arg0: u16) -> f32"));
        assert!(!a.contains("struct __V2F16"));
    }
    #[test]
    fn invalid_contracts_are_rejected_before_rust_is_emitted() {
        let selected = [("int_nvvm_direct_test", Gate::Sm70)];
        for (result, params, props, message) in [
            (
                "llvm_anyfloat_ty",
                "llvm_i16_ty",
                "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
                "non-overloaded",
            ),
            (
                "llvm_v2bf16_ty",
                "llvm_i16_ty",
                "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
                "unsupported LLVM ABI type",
            ),
            (
                "llvm_i16_ty",
                "llvm_float_ty",
                "IntrReadMem",
                "unreviewed intrinsic properties",
            ),
            (
                "llvm_i16_ty, llvm_i16_ty",
                "llvm_float_ty",
                "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
                "result count",
            ),
        ] {
            let error = generate_source(&source(), &synthetic(result, params, props), &selected).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
    }
    #[test]
    fn matrix_returns_use_flat_structs_and_preserve_packed_half_bits() {
        let output = generate_source(
            &source(),
            SOURCE,
            &[
                ("int_nvvm_ldmatrix_sync_aligned_m8n8_x2_b16", Gate::Sm75),
                ("int_nvvm_ldmatrix_sync_aligned_m8n8_x2_trans_b16", Gate::Sm75),
                ("int_nvvm_ldmatrix_sync_aligned_m8n8_x4_b16", Gate::Sm75),
                ("int_nvvm_ldmatrix_sync_aligned_m8n8_x4_trans_b16", Gate::Sm75),
                ("int_nvvm_mma_m16n8k16_row_col_f32_f32", Gate::Sm80),
                ("int_nvvm_mma_m16n8k16_row_col_f16_f16", Gate::Sm80),
            ],
        )
        .unwrap();
        for (name, n) in [("x2", 2), ("x2_trans", 2), ("x4", 4), ("x4_trans", 4)] {
            assert!(output.contains(&format!(
                "pub unsafe fn ldmatrix_sync_aligned_m8n8_{name}_b16(arg0: *const u8) -> [u32; {n}]"
            )));
            assert!(output.contains(&format!(
                "llvm.nvvm.ldmatrix.sync.aligned.m8n8.{}.b16.p0",
                name.replace('_', ".")
            )));
        }
        assert!(output.contains("struct __V2F16x2 { pub(super) f0: __V2F16, pub(super) f1: __V2F16 }"));
        assert!(output.contains("pub(super) fn mma_m16n8k16_row_col_f16_f16(arg0: __V2F16"));
        assert!(output.contains("arg7: __V2F16) -> __V2F16x2"));
        assert!(output.contains("arg9: f32) -> __F32x4"));
        assert!(output.contains("core::mem::transmute::<abi::__V2F16, u32>(value.f0)"));
        assert!(output.contains("arg7: u32) -> [u32; 2]"));
        assert!(output.contains("arg9: f32) -> [f32; 4]"));
        assert!(
            !output
                .lines()
                .any(|l| l.contains("pub(super) fn") && l.contains("-> ["))
        );
        let key = "int_nvvm_mma_direct_test";
        for result in ["llvm_i32_ty, llvm_float_ty", "llvm_i32_ty, llvm_i32_ty, llvm_i32_ty"] {
            let text =
                synthetic(result, "llvm_i32_ty", "IntrNoMem, IntrNoCallback").replace("int_nvvm_direct_test", key);
            assert!(
                generate_source(&source(), &text, &[(key, Gate::Sm80)])
                    .unwrap_err()
                    .to_string()
                    .contains("aggregate result")
            );
        }
    }
    #[test]
    fn matrix_load_pointer_and_memory_contracts_fail_closed() {
        let key = "int_nvvm_ldmatrix_sync_aligned_m8n8_x2_b16";
        let props = "IntrReadMem, IntrArgMemOnly, IntrNoCallback, IntrConvergent, ReadOnly<ArgIndex<0>>, NoCapture<ArgIndex<0>>";
        for (params, properties, error) in [
            ("llvm_i64_ty", props.to_owned(), "pointer overload"),
            ("llvm_anyptr_ty, llvm_i32_ty", props.to_owned(), "pointer overload"),
            (
                "llvm_anyptr_ty",
                props.replace("IntrReadMem", "IntrNoMem"),
                "intrinsic properties",
            ),
            (
                "llvm_anyptr_ty",
                props.replace("ReadOnly<ArgIndex<0>>", "ReadOnly<ArgIndex<1>>"),
                "pointer attribute",
            ),
        ] {
            let text = synthetic("llvm_i32_ty, llvm_i32_ty", params, &properties).replace("int_nvvm_direct_test", key);
            let e = generate_source(&source(), &text, &[(key, Gate::Sm75)]).unwrap_err();
            assert!(e.to_string().contains(error), "{e}");
        }
    }
    #[test]
    fn selection_is_not_a_second_signature_table() {
        let repeated = [SELECTED[0], SELECTED[0]];
        assert!(
            generate_source(&source(), SOURCE, &repeated)
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
        assert!(generate_source(&source(), SOURCE, &[]).is_err());
    }
    #[test]
    fn division_signatures_effects_and_argument_docs_come_from_their_records() {
        let output = generate_source(
            &source(),
            SOURCE,
            &[
                ("int_nvvm_div_rn_f", Gate::Nvptx),
                ("int_nvvm_div_approx_f", Gate::Nvptx),
            ],
        )
        .unwrap();
        assert!(output.contains("pub unsafe fn div_rn_f(arg0: f32, arg1: f32) -> f32"));
        assert!(output.contains("pub unsafe fn div_approx_f(arg0: f32, arg1: f32) -> f32"));
        assert!(output.contains("llvm.nvvm.div.rn.f"));
        assert!(output.contains("llvm.nvvm.div.approx.f"));
        assert!(!output.contains("high lane"));
        let wrong = synthetic(
            "llvm_float_ty",
            "llvm_float_ty, llvm_float_ty",
            "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
        )
        .replace("int_nvvm_direct_test", "int_nvvm_div_approx_f");
        assert!(generate_source(&source(), &wrong, &[("int_nvvm_div_approx_f", Gate::Nvptx)]).is_err());
    }
    #[test]
    fn collective_effects_and_immediates_are_not_conversion_contracts() {
        let selected = [("int_nvvm_vote_any_sync", Gate::Nvptx)];
        let source_text = synthetic(
            "llvm_i1_ty",
            "llvm_i32_ty, llvm_i1_ty",
            "IntrNoMem, IntrSpeculatable, IntrNoCreateUndefOrPoison",
        )
        .replace("int_nvvm_direct_test", "int_nvvm_vote_any_sync");
        assert!(
            generate_source(&source(), &source_text, &selected)
                .unwrap_err()
                .to_string()
                .contains("unreviewed intrinsic properties")
        );
        let selected = [("int_nvvm_cp_async_wait_group", Gate::Sm80)];
        let source_text = synthetic("", "llvm_i64_ty", "ImmArg<ArgIndex<0>>")
            .replace("int_nvvm_direct_test", "int_nvvm_cp_async_wait_group");
        assert!(
            generate_source(&source(), &source_text, &selected)
                .unwrap_err()
                .to_string()
                .contains("unsupported immediate")
        );
    }
    #[test]
    fn power_approximation_leaves_keep_the_pinned_unary_signatures_and_effects() {
        let selected = [
            ("int_nvvm_lg2_approx_f", Gate::Nvptx),
            ("int_nvvm_ex2_approx", Gate::Nvptx),
        ];
        let output = generate_source(&source(), SOURCE, &selected).unwrap();
        for (name, symbol) in [("lg2", "llvm.nvvm.lg2.approx.f"), ("ex2", "llvm.nvvm.ex2.approx.f32")] {
            assert!(output.contains(&format!("pub unsafe fn {name}_approx_f(arg0: f32) -> f32")));
            assert!(output.contains(&format!("#[link_name = \"{symbol}\"]")));
        }
        assert!(!output.contains("ftz"));
        for (key, result, params) in [
            ("int_nvvm_lg2_approx_f", "llvm_float_ty", "llvm_float_ty"),
            ("int_nvvm_ex2_approx", "llvm_anyfloat_ty", "LLVMMatchType<0>"),
        ] {
            for extra in ["IntrSpeculatable", "IntrNoCreateUndefOrPoison"] {
                let wrong =
                    synthetic(result, params, &format!("IntrNoMem, {extra}")).replace("int_nvvm_direct_test", key);
                let error = generate_source(&source(), &wrong, &[(key, Gate::Nvptx)]).unwrap_err();
                assert!(error.to_string().contains("unreviewed intrinsic properties"), "{error}");
            }
        }
    }
    #[test]
    fn ex2_only_instantiates_the_reviewed_f32_overload_shape() {
        let selected = [("int_nvvm_ex2_approx", Gate::Nvptx)];
        for (result, params) in [
            ("llvm_float_ty", "llvm_float_ty"),
            ("llvm_anyint_ty", "LLVMMatchType<0>"),
            ("llvm_anyfloat_ty", "llvm_anyfloat_ty"),
            ("llvm_anyfloat_ty", "LLVMMatchType<1>"),
            ("llvm_anyfloat_ty", "LLVMScalarOrSameVectorWidth<0, llvm_float_ty>"),
            ("llvm_anyfloat_ty", "LLVMMatchType<0>, LLVMMatchType<0>"),
            ("LLVMMatchType<0>", "llvm_anyfloat_ty"),
        ] {
            let text = synthetic(result, params, "IntrNoMem").replace("int_nvvm_direct_test", "int_nvvm_ex2_approx");
            let error = generate_source(&source(), &text, &selected).unwrap_err();
            assert!(error.to_string().contains("F32 ex2 overload shape"), "{error}");
        }
    }
    #[test]
    fn llvm23_defined_input_properties_remain_required() {
        for (key, result, params, properties) in [
            (
                "int_nvvm_div_rn_f",
                "llvm_float_ty",
                "llvm_float_ty, llvm_float_ty",
                "IntrNoMem",
            ),
            (
                "int_nvvm_f2h_rn",
                "llvm_half_ty",
                "llvm_float_ty",
                "IntrNoMem, IntrSpeculatable",
            ),
        ] {
            let text = synthetic(result, params, properties).replace("int_nvvm_direct_test", key);
            let error = generate_source(&source(), &text, &[(key, Gate::Nvptx)]).unwrap_err();
            assert!(error.to_string().contains("unreviewed intrinsic properties"), "{error}");
        }
    }
    #[test]
    fn defaulted_immediates_require_a_separate_review() {
        let text = synthetic("", "llvm_i32_ty", "ImmArg<ArgIndex<0>, DefaultValue<0>>")
            .replace("int_nvvm_direct_test", "int_nvvm_cp_async_wait_group");
        let error = generate_source(&source(), &text, &[("int_nvvm_cp_async_wait_group", Gate::Sm80)]).unwrap_err();
        assert!(error.to_string().contains("unreviewed immediate default"), "{error}");
    }
    #[test]
    fn overload_compatibility_names_cannot_collide() {
        let text = synthetic("llvm_anyfloat_ty", "LLVMMatchType<0>", "IntrNoMem")
            .replace("int_nvvm_direct_test", "int_nvvm_ex2_approx")
            + "let TargetPrefix = \"nvvm\" in def int_nvvm_ex2_approx_f : PureIntrinsic<[llvm_float_ty], [llvm_float_ty]>;\n";
        let selected = [
            ("int_nvvm_ex2_approx", Gate::Nvptx),
            ("int_nvvm_ex2_approx_f", Gate::Nvptx),
        ];
        let error = generate_source(&source(), &text, &selected).unwrap_err();
        assert!(error.to_string().contains("duplicate public wrapper"), "{error}");
    }

    #[test]
    fn amd_selected_properties_and_llvm_symbols_come_from_tablegen() {
        let selected = [("int_amdgcn_workgroup_id_x", Gate::Amdgpu)];
        let header = "#define TEST_INTRINSICS_SUPPRESS_DEFS\ninclude \"llvm/IR/Intrinsics.td\"\n";
        let valid = format!(
            "{header}let TargetPrefix = \"amdgcn\" in def int_amdgcn_workgroup_id_x : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [NoUndef<RetIndex>, IntrNoMem, IntrSpeculatable]>;\n"
        );
        let output = generate_source(&source(), &valid, &selected).unwrap();
        assert!(output.contains("#[link_name = \"llvm.amdgcn.workgroup.id.x\"]"));
        assert!(output.contains("pub unsafe fn workgroup_id_x() -> u32"));

        let wrong = valid.replace("IntrNoMem", "IntrReadMem");
        let error = generate_source(&source(), &wrong, &selected).unwrap_err();
        assert!(error.to_string().contains("unreviewed intrinsic properties"), "{error}");
        let changed_type = valid.replace("[llvm_i32_ty]", "[llvm_i64_ty]");
        let output = generate_source(&source(), &changed_type, &selected).unwrap();
        assert!(output.contains("pub unsafe fn workgroup_id_x() -> u64"));
    }
    #[test]
    fn amd_overloads_reject_changed_shapes_and_convergence_contracts() {
        let header = "#define TEST_INTRINSICS_SUPPRESS_DEFS\ninclude \"llvm/IR/Intrinsics.td\"\n";
        for (key, result, params, properties) in [
            (
                "int_amdgcn_ballot",
                "llvm_anyint_ty",
                "llvm_i1_ty",
                "IntrNoMem, IntrConvergent, IntrNoCreateUndefOrPoison, IntrWillReturn, IntrNoCallback, IntrNoFree",
            ),
            (
                "int_amdgcn_readlane",
                "llvm_any_ty",
                "LLVMMatchType<0>, llvm_i32_ty",
                "IntrNoMem, IntrConvergent, IntrWillReturn, IntrNoCallback, IntrNoFree",
            ),
            (
                "int_amdgcn_wave_shuffle",
                "llvm_any_ty",
                "LLVMMatchType<0>, llvm_i32_ty",
                "IntrNoMem, IntrConvergent",
            ),
        ] {
            let base = if key == "int_amdgcn_wave_shuffle" {
                "DefaultAttrsIntrinsic"
            } else {
                "Intrinsic"
            };
            let valid = format!(
                "{header}let TargetPrefix = \"amdgcn\" in def {key} : {base}<[{result}], [{params}], [{properties}]>;\n"
            );
            let selected = [(key, Gate::Amdgpu)];
            generate_source(&source(), &valid, &selected).unwrap_or_else(|e| panic!("{key}: {e}"));
            for wrong in [
                valid.replace(result, "llvm_i32_ty"),
                valid.replace("IntrConvergent", "IntrSpeculatable"),
            ] {
                assert!(generate_source(&source(), &wrong, &selected).is_err(), "{key}");
            }
            if params.contains("LLVMMatchType") {
                let wrong = valid.replace("LLVMMatchType<0>", "LLVMMatchType<1>");
                assert!(generate_source(&source(), &wrong, &selected).is_err(), "{key}");
            }
        }
    }
}
