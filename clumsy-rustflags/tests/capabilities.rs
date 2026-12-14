use clumsy_rustflags::{
    CodegenFlags,
    capabilities::{
        AmdCapabilities,
        Bf16MatrixAbi,
        CudaCapability as C,
        CudaGate,
        TargetCapabilities,
    },
};

fn target<'a>(arch: &'a str, encoded: &'a str, cfg: &'a str) -> TargetCapabilities<'a> {
    TargetCapabilities::new(arch, CodegenFlags::from_encoded(encoded), cfg)
}

#[test]
fn cuda_instruction_forms_keep_their_cfg_and_ptx_boundaries() {
    let volta = target("nvptx64", "-Ctarget-feature=+ptx88", "sm_70");
    assert!(volta.cuda(C::HalfArithmetic) && volta.cuda(C::Dp4a));
    assert!(!volta.cuda(C::LdMatrix) && !volta.cuda(C::TanhApprox));
    let turing = target("nvptx64", "-Ctarget-feature=+ptx88", "sm_70,sm_75");
    assert!(turing.cuda(C::LdMatrix) && turing.cuda(C::TanhApprox));
    assert!(!turing.cuda(C::AsyncCopy) && !turing.cuda(C::ReduxSync));

    let ampere = target("nvptx64", "-Ctarget-feature=+ptx73", "sm_70,sm_75,sm_80");
    for instruction in [
        C::AsyncCopy,
        C::ReduxSync,
        C::Tf32RnaConversion,
        C::MmaM16N8K16F16F32,
        C::MmaM16N8K16F16F16,
        C::MmaM16N8K16Bf16F32,
        C::MmaM16N8K16I8,
        C::MmaM16N8K32I8,
        C::MmaM16N8K8Tf32,
    ] {
        assert!(ampere.cuda(instruction), "{instruction:?}");
    }
    assert!(!ampere.cuda(C::AsyncCopyL2Prefetch));
    assert!(target("nvptx64", "-Ctarget-feature=+ptx74", "sm_80").cuda(C::AsyncCopyL2Prefetch));

    for (flags, conversion, f32_accumulator, f16_accumulator) in [
        ("", false, false, false),
        ("-Ctarget-feature=+ptx80", false, false, false),
        ("-Ctarget-feature=+ptx81", true, false, false),
        ("-Ctarget-feature=+ptx84", true, true, false),
        ("-Ctarget-feature=+ptx87", true, true, true),
        (
            "-Ctarget-feature=+ptx84,+ptx87\x1f-Ctarget-feature=-ptx87",
            true,
            true,
            false,
        ),
        (
            "-Ctarget-feature=+ptx80,+ptx88\x1f-Ctarget-feature=-ptx88",
            false,
            false,
            false,
        ),
    ] {
        let ada = target("nvptx64", flags, "sm_70,sm_75,sm_80,sm_89");
        assert_eq!(ada.cuda(C::OcpFp8Conversion), conversion, "{flags:?}");
        assert_eq!(ada.cuda(C::MmaM16N8K32Fp8F32), f32_accumulator, "{flags:?}");
        assert_eq!(ada.cuda(C::MmaM16N8K32Fp8F16), f16_accumulator, "{flags:?}");
    }
    assert!(!target("nvptx64", "-Ctarget-feature=+ptx88", "sm_80").cuda(C::OcpFp8Conversion));
}

#[test]
fn cuda_uses_actual_cfg_features_without_ordering_architecture_suffixes() {
    for cpu in ["sm_89", "sm_100a", "sm_103a", "sm_110a", "sm_121a", "sm_120f"] {
        let flags = format!("-Ctarget-cpu={cpu}\x1f-Ctarget-feature=+ptx88");
        let missing_cfg = target("nvptx64", &flags, "");
        assert!(!missing_cfg.half_arithmetic());
        assert!(!missing_cfg.cuda(C::OcpFp8Conversion));
        assert!(!missing_cfg.cuda(C::Fp4Conversion));
    }
    for (cfg, enabled) in [
        ("sm_100a", true),
        ("sm_101a", true),
        ("sm_120a", true),
        ("sm_100", false),
        ("sm_103a", false),
        ("sm_110a", false),
        ("sm_121a", false),
        ("sm_120f", false),
        ("sm_120a_extra", false),
    ] {
        // These exact source gates have no additional PTX floor.
        let facts = target("nvptx64", "", cfg);
        assert_eq!(facts.cuda(C::Fp4Conversion), enabled, "{cfg}");
        assert_eq!(facts.cuda(C::E8m0Conversion), enabled, "{cfg}");
    }
    assert_eq!(
        CudaGate::BlackwellA.to_string(),
        "any(target_feature = \"sm_100a\", target_feature = \"sm_101a\", target_feature = \"sm_120a\")"
    );
}

#[test]
fn half_arithmetic_keeps_cpu_arithmetic_and_conversion_features_distinct() {
    for (arch, cfg, expected) in [
        ("aarch64", "fp16", true),
        ("aarch64", "neon", false),
        ("x86_64", "avx512fp16", true),
        ("x86_64", "f16c", false),
        ("riscv64", "zfh", true),
        ("riscv64", "zfhmin", false),
        ("riscv32", "zfh", false),
        ("x86", "avx512fp16", false),
        ("unknown", "fp16,avx512fp16,zfh,sm_70", false),
    ] {
        assert_eq!(target(arch, "", cfg).half_arithmetic(), expected, "{arch}/{cfg}");
    }
}

#[test]
fn amd_encoding_and_architecture_are_not_implied_by_forced_features() {
    for cpu in ["generic", "gfx1201-extra", "gfx9999"] {
        let flags = format!(
            "-Ctarget-cpu={cpu}\x1f-Ctarget-feature=+16-bit-insts,+fp8-conversion-insts,+wmma-128b-insts,+wavefrontsize32"
        );
        assert_eq!(target("amdgpu", &flags, "").amdgpu(), AmdCapabilities::default());
    }
    for cpu in ["gfx942", "gfx950"] {
        let flags = format!("-Ctarget-cpu={cpu}\x1f-Ctarget-feature=+fp8-conversion-insts,+wavefrontsize32");
        let amd = target("amdgpu", &flags, "").amdgpu();
        assert!(amd.half_arithmetic);
        assert!(!amd.ocp_fp8_conversion && !amd.gfx12_wave32_wmma);
        assert_eq!(amd.bf16_matrix, Bf16MatrixAbi::Portable);
    }
    let flags = "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,+wavefrontsize64";
    assert_eq!(
        target("amdgpu", flags, "").amdgpu().bf16_matrix,
        Bf16MatrixAbi::Portable
    );
    let flags = "-Ctarget-cpu=gfx1201\x1f-Ctarget-feature=+wavefrontsize32,+wavefrontsize64\x1f-Ctarget-feature=-wavefrontsize64";
    assert_eq!(
        target("amdgpu", flags, "").amdgpu().bf16_matrix,
        Bf16MatrixAbi::Gfx12Wave32
    );
    for arch in ["x86_64", "nvptx64", "unknown"] {
        assert_eq!(target(arch, flags, "").amdgpu(), AmdCapabilities::default());
    }
    assert!(!target("amdgpu", "-Ctarget-feature=+ptx88", "sm_89").cuda(C::OcpFp8Conversion));
}
