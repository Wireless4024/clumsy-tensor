#![cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu")))]
#[path = "../codegen.rs"]
mod codegen;
use clumsy_rustflags::{
    CodegenFlags,
    capabilities::TargetCapabilities,
};

#[test]
fn direct_build_output_is_reproducible_and_public_signatures_are_primitive() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tablegen");
    for input in codegen::INPUTS {
        assert!(source.join(input).is_file());
    }
    let rendered = codegen::generate(&source).unwrap();
    assert_eq!(rendered, include_str!(concat!(env!("OUT_DIR"), "/generated-nvvm.rs")));
    let signatures: Vec<_> = rendered
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("pub unsafe fn "))
        .collect();
    assert_eq!(signatures.len(), 78);
    assert!(rendered.contains("pub unsafe fn read_ptx_sreg_globaltimer() -> u64"));
    assert!(rendered.contains("pub unsafe fn f2i_rn(arg0: f32) -> u32"));
    for k in [16, 32] {
        assert!(rendered.contains(&format!("llvm.nvvm.mma.m16n8k{k}.row.col.s8")));
    }
    assert!(rendered.contains("#[link_name = \"llvm.nvvm.idp4a.s.s\"]"));
    assert!(rendered.contains("pub unsafe fn idp4a_s_s(arg0: u32, arg1: u32, arg2: u32) -> u32"));
    assert!(rendered.contains("#[link_name = \"llvm.nvvm.prmt\"]"));
    assert!(rendered.contains("pub unsafe fn prmt(arg0: u32, arg1: u32, arg2: u32) -> u32"));
    assert!(rendered.contains("pub unsafe fn div_rn_f(arg0: f32, arg1: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn div_approx_f(arg0: f32, arg1: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn lg2_approx_f(arg0: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn ex2_approx_f(arg0: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn ex2_approx_ftz_f(arg0: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn saturate_f(arg0: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn fma_rm_f(arg0: f32, arg1: f32, arg2: f32) -> f32"));
    assert!(rendered.contains("#[link_name = \"llvm.nvvm.ex2.approx.f32\"]"));
    assert!(!rendered.contains("#[link_name = \"llvm.nvvm.ex2.approx.f\"]"));
    assert!(rendered.contains("pub unsafe fn sin_approx_f(arg0: f32) -> f32"));
    assert!(rendered.contains("pub unsafe fn cos_approx_f(arg0: f32) -> f32"));
    for name in [
        "rcp_rn_f",
        "rcp_approx_ftz_f",
        "sqrt_approx_f",
        "sqrt_approx_ftz_f",
        "rsqrt_approx_f",
    ] {
        assert!(rendered.contains(&format!("pub unsafe fn {name}(arg0: f32) -> f32")));
        assert!(rendered.contains(&format!("llvm.nvvm.{}", name.replace('_', "."))));
    }
    assert!(rendered.contains("pub unsafe fn rsqrt_approx_ftz_d(arg0: f64) -> f64"));
    assert!(rendered.contains("#[link_name = \"llvm.nvvm.rsqrt.approx.ftz.d\"]"));
    assert!(rendered.contains("pub unsafe fn fma_rn_f16(arg0: u16, arg1: u16, arg2: u16) -> u16"));
    assert!(rendered.contains("pub unsafe fn fma_rn_f16x2(arg0: u32, arg1: u32, arg2: u32) -> u32"));
    assert!(rendered.contains("pub unsafe fn cp_async_wait_group<const ARG0: u32>() {"));
    assert!(rendered.contains("abi::cp_async_wait_group(ARG0)"));
    assert!(rendered.contains("pub unsafe fn vote_any_sync(arg0: u32, arg1: u32) -> u32"));
    assert!(rendered.contains("u32::from(abi::vote_any_sync(arg0, arg1 != 0))"));
    assert!(rendered.contains("pub unsafe fn match_any_sync_i64(arg0: u32, arg1: u64) -> u32"));
    for mode in ["idx", "up", "down", "bfly"] {
        assert!(rendered.contains(&format!(
            "pub unsafe fn shfl_sync_{mode}_i32p(arg0: u32, arg1: u32, arg2: u32, arg3: u32) -> [u32; 2]"
        )));
    }
    for width in [32, 64] {
        assert!(rendered.contains(&format!(
            "pub unsafe fn match_all_sync_i{width}p(arg0: u32, arg1: u{width}) -> [u32; 2]"
        )));
    }
    assert!(rendered.contains("struct __I32Pred { pub(super) f0: u32, pub(super) f1: bool }"));
    assert!(rendered.contains("[value.f0, u32::from(value.f1)]"));
    for line in signatures {
        let arguments = line.split_once('(').unwrap().1.split_once(')').unwrap();
        for arg in arguments.0.split(',').filter(|s| !s.is_empty()) {
            let ty = arg.split_once(':').unwrap().1.trim();
            assert!(
                ["f32", "f64", "u16", "u32", "u64", "*const u8"].contains(&ty),
                "nonprimitive input: {line}"
            );
        }
        let result = arguments
            .1
            .trim()
            .strip_prefix("-> ")
            .unwrap_or("()")
            .trim_end_matches(" {");
        assert!(
            [
                "f32", "f64", "u16", "u32", "u64", "()", "[u32; 2]", "[u32; 4]", "[f32; 4]"
            ]
            .contains(&result),
            "nonprimitive result: {line}"
        );
    }
    assert!(!rendered.contains("core::simd") && !rendered.contains("std::simd"));
    assert!(!rendered.contains("CudaPacked") && !rendered.contains("crate::types"));
    assert_eq!(rendered.matches("pub(super) struct __V2F16(").count(), 1);
    assert!(rendered.contains("core::mem::transmute::<u32, abi::__V2F16>"));
    assert!(rendered.contains("core::mem::transmute::<abi::__V2F16, u32>"));
    let root = source.parent().unwrap();
    for removed in ["bindings.tsv", "intrinsics.tsv", "src/types.rs", "src/generated.rs"] {
        assert!(!root.join(removed).exists(), "obsolete generation input: {removed}");
    }
}

#[test]
fn amdgpu_bindings_are_tablegen_derived_and_match_build_output() {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tablegen");
    let rendered = codegen::generate_amdgpu(&source).unwrap();
    assert_eq!(rendered, include_str!(concat!(env!("OUT_DIR"), "/generated-amdgpu.rs")));
    let signatures: Vec<_> = rendered
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("pub unsafe fn "))
        .collect();
    assert_eq!(signatures.len(), 35);
    assert!(rendered.contains("#[link_name = \"llvm.amdgcn.ds.swizzle\"]"));
    assert!(rendered.contains("pub unsafe fn ds_swizzle<const ARG1: u32>(arg0: u32) -> u32"));
    assert!(rendered.contains("abi::ds_swizzle(arg0, ARG1)"));
    assert!(rendered.contains("assert!(ARG1 <= u16::MAX as u32"));
    assert!(
        rendered.contains(
            "pub unsafe fn wmma_f32_16x16x16_f16(arg0: [u32; 4], arg1: [u32; 4], arg2: [f32; 8]) -> [f32; 8]"
        )
    );
    assert!(rendered.contains("llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16"));
    assert!(rendered.contains("fn wmma_f32_16x16x16_f16(arg0: __V8F16, arg1: __V8F16, arg2: __V8F32) -> __V8F32"));
    assert!(rendered.contains("llvm.amdgcn.wmma.f16.16x16x16.f16.v8f16.v8f16"));
    assert!(rendered.contains("pub unsafe fn wmma_f16_16x16x16_f16<const ARG3: u32>(arg0: [u32; 4], arg1: [u32; 4], arg2: [u32; 4]) -> [u32; 4]"));
    assert!(rendered.contains("assert!(ARG3 == 0"));
    assert!(rendered.contains("llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32"));
    assert!(rendered.contains("llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32"));
    assert!(rendered.contains("pub unsafe fn wmma_i32_16x16x16_iu8_gfx11<const ARG0: u32, const ARG2: u32, const ARG5: u32>(arg1: [u32; 4], arg3: [u32; 4], arg4: [u32; 8]) -> [u32; 8]"));
    assert!(rendered.contains("pub unsafe fn wmma_i32_16x16x16_iu8<const ARG0: u32, const ARG2: u32, const ARG5: u32>(arg1: [u32; 2], arg3: [u32; 2], arg4: [u32; 8]) -> [u32; 8]"));
    assert!(rendered.contains("pub unsafe fn sudot4<const ARG0: u32, const ARG2: u32, const ARG5: u32>(arg1: u32, arg3: u32, arg4: u32) -> u32"));
    assert!(
        rendered.contains(
            "pub unsafe fn wmma_f32_16x16x16_bf16(arg0: [u32; 4], arg1: [u32; 4], arg2: [f32; 8]) -> [f32; 8]"
        )
    );
    assert!(rendered.contains("llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v8i16"));
    assert!(rendered.contains("struct __V8I16([u16; 8])") && rendered.contains("struct __V8F32([f32; 8])"));
    assert!(rendered.contains(
        "pub unsafe fn wmma_f32_16x16x16_bf16_gfx11(arg0: [u32; 8], arg1: [u32; 8], arg2: [f32; 8]) -> [f32; 8]"
    ));
    assert!(rendered.contains("llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16"));
    for encoding in ["fp8", "bf8"] {
        let function = format!("wmma_f32_16x16x16_{encoding}_{encoding}");
        assert!(rendered.contains(&format!(
            "pub unsafe fn {function}(arg0: [u32; 2], arg1: [u32; 2], arg2: [f32; 8]) -> [f32; 8]"
        )));
        assert!(rendered.contains(&format!(
            "#[link_name = \"llvm.amdgcn.wmma.f32.16x16x16.{encoding}.{encoding}.v8f32.v2i32\"]"
        )));
        assert!(rendered.contains(&format!(
            "pub(super) fn {function}(arg0: __V2I32, arg1: __V2I32, arg2: __V8F32) -> __V8F32;"
        )));
    }
    assert_eq!(rendered.matches("struct __V2I32(").count(), 1);
    assert!(rendered.contains("#[repr(simd)]\n    pub(super) struct __V2I32([u32; 2]);"));
    assert!(rendered.contains("assert!(core::mem::size_of::<__V2I32>() == 8);"));
    assert!(rendered.contains("assert!(core::mem::align_of::<__V2I32>() == 8);"));
    assert!(rendered.contains("core::mem::transmute::<[u32; 2], abi::__V2I32>(arg0)"));
    assert!(rendered.contains("core::mem::transmute::<[u32; 2], abi::__V2I32>(arg1)"));
    assert!(rendered.contains("core::mem::transmute::<abi::__V8F32, [f32; 8]>"));
    assert!(rendered.contains("pub unsafe fn mfma_f32_16x16x16bf16_1k<const ARG3: u32, const ARG4: u32, const ARG5: u32>(arg0: [u32; 2], arg1: [u32; 2], arg2: [f32; 4]) -> [f32; 4]"));
    assert!(rendered.contains("llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
    assert!(rendered.contains("struct __V4I16([u16; 4])") && rendered.contains("struct __V4F32([f32; 4])"));
    assert!(rendered.contains("pub unsafe fn rcp_f32(arg0: f32) -> f32"));
    assert!(rendered.contains("#[link_name = \"llvm.amdgcn.rcp.f32\"]"));
    for ty in ["f32", "f64"] {
        assert!(rendered.contains(&format!("pub unsafe fn sqrt_{ty}(arg0: {ty}) -> {ty}")));
        assert!(rendered.contains(&format!("#[link_name = \"llvm.amdgcn.sqrt.{ty}\"]")));
    }
    for encoding in ["fp8", "bf8"] {
        assert!(rendered.contains(&format!(
            "pub unsafe fn cvt_pk_{encoding}_f32<const ARG3: u32>(arg0: f32, arg1: f32, arg2: u32) -> u32"
        )));
        assert!(rendered.contains(&format!("abi::cvt_pk_{encoding}_f32(arg0, arg1, arg2, ARG3 != 0)")));
        assert!(rendered.contains(&format!(
            "pub unsafe fn cvt_f32_{encoding}<const ARG1: u32>(arg0: u32) -> f32"
        )));
    }
    assert!(rendered.contains("assert!(ARG3 <= 1"));
    assert!(rendered.contains("assert!(ARG1 < 4"));
    for (prefix, result) in [("workitem_id", "u32"), ("workgroup_id", "u32")] {
        for axis in ["x", "y", "z"] {
            let function = format!("{prefix}_{axis}");
            let symbol = format!("llvm.amdgcn.{}.{axis}", prefix.replace('_', "."));
            assert!(rendered.contains(&format!("pub unsafe fn {function}() -> {result}")));
            assert!(rendered.contains(&format!("#[link_name = \"{symbol}\"]")));
        }
    }
    for (function, args) in [
        ("wavefrontsize", ""),
        ("mbcnt_lo", "arg0: u32, arg1: u32"),
        ("mbcnt_hi", "arg0: u32, arg1: u32"),
        ("perm", "arg0: u32, arg1: u32, arg2: u32"),
    ] {
        assert!(rendered.contains(&format!("pub unsafe fn {function}({args}) -> u32")));
        assert!(rendered.contains(&format!(
            "#[link_name = \"llvm.amdgcn.{}\"]",
            function.replace('_', ".")
        )));
    }
    assert!(rendered.contains("target_arch = \"amdgpu\""));
    for (name, args, result, symbol) in [
        ("ballot_i64", "arg0: u32", " -> u64", "ballot.i64"),
        ("readlane_i32", "arg0: u32, arg1: u32", " -> u32", "readlane.i32"),
        (
            "wave_shuffle_i32",
            "arg0: u32, arg1: u32",
            " -> u32",
            "wave.shuffle.i32",
        ),
        ("wave_barrier", "", "", "wave.barrier"),
        ("s_barrier", "", "", "s.barrier"),
    ] {
        assert!(rendered.contains(&format!("pub unsafe fn {name}({args}){result}")));
        assert!(rendered.contains(&format!("#[link_name = \"llvm.amdgcn.{symbol}\"]")));
    }
    assert!(!rendered.contains("target_arch = \"nvptx64\""));
    assert!(!rendered.contains("llvm.nvvm"));
}

#[test]
fn document_is_current() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest.join("CAPABILITIES.md");
    let expected = codegen::document(&manifest.join("tablegen")).unwrap();
    if std::env::var("CLUMSY_UPDATE_CAPABILITIES").as_deref() == Ok("1") {
        std::fs::write(&path, &expected).unwrap();
    }
    assert_eq!(
        std::fs::read_to_string(path).unwrap(),
        expected,
        "regenerate with CLUMSY_UPDATE_CAPABILITIES=1 after reviewing the selection change"
    );
}

#[test]
fn fp8_wmma_capability_requires_reviewed_wave32_and_not_conversion() {
    for (flags, expected) in [
        (
            "-Ctarget-cpu=gfx1200\x1f-Ctarget-feature=+wavefrontsize32,-wavefrontsize64",
            true,
        ),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-fp8-conversion-insts",
            true,
        ),
        ("-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize64", false),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,+wavefrontsize64",
            false,
        ),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-wmma-128b-insts",
            false,
        ),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-gfx11-insts",
            false,
        ),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-gfx12-insts",
            false,
        ),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,+gfx1250-insts",
            false,
        ),
        (
            "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,+gfx13-insts",
            false,
        ),
        ("-Ctarget-cpu=gfx1201", false),
        (
            "-Ctarget-cpu=gfx942\x1f-Ctarget-feature=+wavefrontsize32,+wmma-128b-insts",
            false,
        ),
        (
            "-Ctarget-cpu=gfx1250\x1f-Ctarget-feature=+wavefrontsize32,+wmma-128b-insts",
            false,
        ),
    ] {
        let facts = TargetCapabilities::new("amdgpu", CodegenFlags::from_encoded(flags), "").amdgpu();
        assert_eq!(facts.gfx12_wave32_wmma, expected, "{flags:?}");
    }
    let flags =
        CodegenFlags::from_encoded("-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,-fp8-conversion-insts");
    let facts = TargetCapabilities::new("amdgpu", flags, "").amdgpu();
    assert!(!facts.ocp_fp8_conversion && facts.gfx12_wave32_wmma);
}
